"""Load Wan and Reveris weights locally, including sharded Diffusers checkpoints."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from uuid import uuid4

import torch
from huggingface_hub import save_torch_state_dict
from safetensors import safe_open

from .transformer import WanTransformer3DModel

PREFIX = "diffusion_pytorch_model"
OBJECTIVE = "dmd2_flow_backward_simulation_no_gan_v1"


def transformer_path(root: Path):
    folder = root / "transformer_prior" if (root / "transformer_prior").is_dir() else root
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"No transformer config.json under {root}")
    return folder


def check_student(root, sigmas):
    folder = transformer_path(root)
    path = folder / "dmd2_inference.json"
    if not path.is_file():
        raise ValueError(f"{path} is missing. Inference requires the Stage IV student.")
    meta = json.loads(path.read_text())
    if (
        meta.get("objective") != OBJECTIVE
        or meta.get("sampler") != "dmd2_flow_renoise"
        or meta.get("cfg_mode") != "full_cond"
        or len(meta.get("inference_sigmas", [])) != 5
        or not torch.allclose(
            torch.tensor(meta["inference_sigmas"], dtype=torch.float32),
            sigmas.cpu(),
            atol=1e-6,
        )
    ):
        raise ValueError(f"Incompatible Stage IV sampling metadata in {path}")


def shards(folder):
    index = folder / f"{PREFIX}.safetensors.index.json"
    if index.is_file():
        filenames = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        for name in filenames:
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name in {index}")
            yield folder / name
    else:
        yield folder / f"{PREFIX}.safetensors"


def load_transformer(root, stage, dtype, *, materialize=True):
    """Initialize a training stage, or load the final student with stage=4.

    Only Stage II creates parameters absent from its input. Allocate those
    parameters explicitly so a missing pretrained tensor can never go unnoticed.
    """
    folder = transformer_path(root)
    cfg = json.loads((folder / "config.json").read_text())
    config = {
        k: v
        for k, v in cfg.items()
        if k in inspect.signature(WanTransformer3DModel.__init__).parameters
    }
    config["modulation"] = stage != 1
    if not config.get("ref_block_indices"):
        config["ref_block_indices"] = list(range(0, config["num_layers"], 4))
    with torch.device("meta"):
        model = WanTransformer3DModel(**config)
    if not materialize:
        return model if next(model.parameters()).dtype == dtype else model.to(dtype=dtype)
    expected = model.state_dict()
    weights = {}
    for shard in shards(folder):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                # Some base Wan exports include an unused image-query norm.
                if stage == 1 and key.endswith(".attn2.norm_added_q.weight"):
                    continue
                if key not in expected or key in weights:
                    raise ValueError(f"Unexpected or duplicate parameter {key} in {shard}")
                if stage == 2 and ".ref_amp" in key:
                    raise ValueError("Initialize Stage II from Stage I, before modulation is added")
                weights[key] = f.get_tensor(key).to(dtype=dtype)
    if stage == 2:
        for key, value in expected.items():
            if ".ref_amp" in key:
                weights[key] = torch.zeros(value.shape, dtype=dtype)
    model.load_state_dict(weights, strict=True, assign=True)
    return model


def save_transformer(root, config, state, stage, sigmas):
    """Publish an inference-ready folder only after all shards are written."""
    if root.exists():
        raise FileExistsError(root)
    tmp = root.parent / f".{root.name}.{uuid4().hex}"
    folder = tmp / "transformer_prior"
    folder.mkdir(parents=True)
    # Do not serialize training-machine paths or optimizer state into model weights.
    cfg = {k: v for k, v in config.items() if not k.startswith("_")}
    cfg["_class_name"] = "WanTransformer3DModel"
    (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for k in list(state):
        state[k] = state[k].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    save_torch_state_dict(
        state,
        save_directory=folder,
        max_shard_size="2GB",
        filename_pattern=PREFIX + "{suffix}.safetensors",
        metadata={"format": "pt"},
    )
    if stage == 4:
        meta = dict(
            objective=OBJECTIVE,
            inference_sigmas=sigmas.cpu().tolist(),
            sampler="dmd2_flow_renoise",
            cfg_mode="full_cond",
        )
        (folder / "dmd2_inference.json").write_text(json.dumps(meta, indent=2) + "\n")
    (tmp / "stage.json").write_text(json.dumps({"stage": stage}) + "\n")
    os.rename(tmp, root)
