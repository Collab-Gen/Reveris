"""Four-stage Reveris training with sharded model state and optional token parallelism."""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from diffusers.optimization import get_cosine_schedule_with_warmup
from safetensors.torch import load_file
from torch.distributed.fsdp import (
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from .flow import (
    Conditions,
    distribution_loss,
    dropout_state,
    fake_loss,
    simulated_clean,
    student_sigmas,
    teacher_loss,
    training_sigmas,
)
from .transformer import WanBlock
from .weights import load_transformer, save_transformer

FAKE_UPDATES = 5
STEPS = {1: 6000, 2: 6000, 3: 6000, 4: 600}
WARMUP = {1: 500, 2: 200, 3: 500, 4: 100}


def configure(model, stage, frozen=False):
    model.requires_grad_(False)
    model.train(not frozen)
    if frozen:
        return
    if stage == 4:
        model.requires_grad_(True)
    else:
        for idx in model.ref_block_indices:
            block = model.blocks[idx]
            if stage in (1, 3):
                block.attn1.requires_grad_(True)
            if stage in (2, 3):
                block.ref_amp.requires_grad_(True)
                block.ref_amp_gate.requires_grad_(True)
    model.enable_gradient_checkpointing()


def sequence_group(size):
    world = dist.get_world_size()
    if size < 1 or world % size:
        raise ValueError("--sp-size must divide the total number of training processes")
    if size == 1:
        return None
    group = None
    for start in range(0, world, size):
        ranks = list(range(start, start + size))
        current = dist.new_group(ranks)
        if dist.get_rank() in ranks:
            group = current
    return group


def build_model(args, device, group, *, frozen=False):
    # Rank zero reads the checkpoint on CPU. FSDP materializes and broadcasts
    # one block at a time on the other ranks before sharding over the world.
    cuda = device.type == "cuda"
    model = load_transformer(
        args.init,
        args.stage,
        torch.float32,
        materialize=not cuda or dist.get_rank() == 0,
    )
    configure(model, args.stage, frozen)
    model.sp_group = group
    policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={WanBlock})
    precision = (
        MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
            cast_root_forward_inputs=False,
        )
        if cuda
        else None
    )
    if dist.get_rank() == 0:
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Stage {args.stage} trainable parameters: {count:,}", flush=True)
    return FSDP(
        model,
        auto_wrap_policy=policy,
        device_id=device,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=precision,
        param_init_fn=lambda m: m.to_empty(device=device, recurse=False),
        sync_module_states=cuda,
        use_orig_params=True,
        limit_all_gathers=True,
        forward_prefetch=False,
        backward_prefetch=None,
    )


def optimizer(model, stage, steps, *, fake=False):
    weights = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if stage == 2:
        groups = [
            dict(params=[p for n, p in weights if "ref_amp_gate" in n], lr=1e-4),
            dict(params=[p for n, p in weights if n.endswith(".ref_amp")], lr=1e-3),
        ]
    else:
        groups = [dict(params=[p for _, p in weights], lr=1e-6)]
    opt = torch.optim.AdamW(
        groups,
        betas=(0.9, 0.99),
        weight_decay=0.0 if stage == 2 else 1e-4,
        foreach=False,
    )
    factor = FAKE_UPDATES if fake else 1
    # Stage IV takes the first 600 student updates of the longer cosine schedule.
    horizon = max(6000, steps) if stage == 4 else steps
    warmup = min(WARMUP[stage], horizon - 1)
    sched = get_cosine_schedule_with_warmup(opt, warmup * factor, horizon * factor)
    return opt, sched


def update(loss, model, optim, *, clip):
    opt, sched = optim
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    if clip:
        model.clip_grad_norm_(1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)


def batches(cache, device, dp_rank, dp_size, seed):
    """A rank's entire SP group reads the same pair and samples the same noise."""
    pairs = json.loads((cache / "pairs.json").read_text())
    keys = sorted(pairs)
    if not keys or any(not pairs[k] for k in keys):
        raise ValueError("Empty pair list. Run reveris.prepare first.")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    def read(key):
        values = load_file(str(cache / f"{key}.safetensors"), device="cpu")
        return {k: v.unsqueeze(0).to(device=device, dtype=dtype) for k, v in values.items()}

    null = read("null")
    order = random.Random(seed)
    choice = random.Random(seed + dp_rank)
    while True:
        order.shuffle(keys)
        for start in range(0, len(keys), dp_size):
            key = keys[(start + dp_rank) % len(keys)]
            target, ref = read(key), read(choice.choice(pairs[key]))
            yield target["clean"], Conditions.from_cache(target, ref, null)


def export(model, args, step):
    out = args.output / f"checkpoint-{step}"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    dist.barrier()
    settings = FullStateDictConfig(offload_to_cpu=next(model.parameters()).is_cuda, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, settings):
        state = model.state_dict()
    if dist.get_rank() == 0:
        save_transformer(out, model.module.config, state, args.stage, student_sigmas())
        print(f"Saved {out}", flush=True)
    dist.barrier()


def train(args, device):
    rank = dist.get_rank()
    dp_rank = rank // args.sp_size
    group = sequence_group(args.sp_size)
    dp_size = dist.get_world_size() // args.sp_size
    if rank == 0:
        print(
            f"Stage {args.stage} | DP {dp_size} | SP {args.sp_size} | updates {args.steps}",
            flush=True,
        )
    torch.manual_seed(args.seed)
    model = build_model(args, device, group)
    main_opt = optimizer(model, args.stage, args.steps)
    if args.stage == 4:
        teacher = build_model(args, device, group, frozen=True)
        fake = build_model(args, device, group)
        fake_opt = optimizer(fake, args.stage, args.steps, fake=True)
    data = batches(args.cache, device, dp_rank, dp_size, args.seed)
    # All ranks must simulate the same number of forwards for FSDP collectives.
    select = random.Random(args.seed)
    dropout = random.Random(args.seed + dp_rank)
    rng = torch.Generator(device=device).manual_seed(args.seed + dp_rank)
    levels = training_sigmas(device)
    phases = student_sigmas(device)

    for step in range(1, args.steps + 1):
        if args.stage < 4:
            clean, cond = next(data)
            state = dropout_state(dropout.random()) if args.stage == 3 else 3
            loss = teacher_loss(model, clean, cond, levels, state, rng)
            update(loss, model, main_opt, clip=True)
            metrics = loss.detach().reshape(1)
        else:
            auxiliary = torch.zeros((), device=device)
            for j in range(FAKE_UPDATES):
                _, cond = next(data)
                index = select.randrange(4)
                with torch.set_grad_enabled(j == 0):
                    generated = simulated_clean(model, cond, phases, index, rng)
                if j == 0:
                    loss = distribution_loss(teacher, fake, generated, cond, levels, rng)
                    update(loss, model, main_opt, clip=False)
                aux = fake_loss(fake, generated.detach(), cond, levels, rng)
                update(aux, fake, fake_opt, clip=False)
                auxiliary += aux.detach() / FAKE_UPDATES
                del generated
            metrics = torch.stack((loss.detach(), auxiliary))
        if step == 1 or step % 10 == 0 or step == args.steps:
            dist.all_reduce(metrics)
            metrics /= dist.get_world_size()
            if rank == 0:
                msg = f"[{step}/{args.steps}] loss={metrics[0].item():.6f}"
                if args.stage == 4:
                    msg += f" fake={metrics[1].item():.6f}"
                print(msg, flush=True)
        if step == args.steps or (args.save_every and step % args.save_every == 0):
            export(model, args, step)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=STEPS, required=True)
    parser.add_argument(
        "--init",
        type=Path,
        required=True,
        help="Wan transformer/ for I or previous checkpoint directory for II–IV",
    )
    parser.add_argument("--cache", type=Path, required=True, help="Output of reveris.prepare")
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory on shared storage"
    )
    parser.add_argument("--steps", type=int, help="Updates (default 6000 for I–III, 600 for IV)")
    parser.add_argument(
        "--sp-size", type=int, default=1, help="Processes per sequence-parallel group"
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Export weights every N updates (default final only)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps is None:
        args.steps = STEPS[args.stage]
    if min(args.steps, args.sp_size) < 1 or args.save_every < 0:
        parser.error("Steps and SP size must be positive. Save interval cannot be negative.")
    if not (args.cache / "pairs.json").is_file() or not (args.cache / "null.safetensors").is_file():
        parser.error("Incomplete condition cache. Run reveris.prepare first.")
    marker = args.init / "stage.json"
    if marker.is_file() and json.loads(marker.read_text())["stage"] != args.stage - 1:
        parser.error("--init must point to the preceding training stage")
    if args.output.exists() and any(args.output.glob("checkpoint-*")):
        parser.error("Choose a new --output. Checkpoints already exist here.")
    return args


def main():
    args = parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(hours=1))
    try:
        train(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
