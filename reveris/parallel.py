"""Differentiable sequence splitting for the target and reference streams.

The gather backward sums gradients from all peers. FSDP averages over the
whole world, so the loss must not be divided by the sequence group size.
"""

import torch
import torch.distributed as dist


class _GatherTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group, total_tokens):
        ctx.group = group
        ctx.rank = dist.get_rank(group)
        ctx.size = dist.get_world_size(group)
        total_tokens = value.shape[1] * ctx.size if total_tokens is None else total_tokens
        quotient, remainder = divmod(total_tokens, ctx.size)
        ctx.sizes = [quotient + int(rank < remainder) for rank in range(ctx.size)]
        if value.shape[1] != ctx.sizes[ctx.rank]:
            raise ValueError("Local SP shard length does not match the global token count")
        maximum = max(ctx.sizes)
        if value.shape[1] < maximum:
            padding = value.new_zeros((value.shape[0], maximum - value.shape[1], *value.shape[2:]))
            value = torch.cat((value, padding), dim=1)
        outputs = [torch.empty_like(value) for _ in range(ctx.size)]
        dist.all_gather(outputs, value.contiguous(), group=group)
        # Remove communication-only padding BEFORE attention: no padded keys
        # participate in softmax and no attention mask/algorithm change is needed.
        return torch.cat([part[:, :length] for part, length in zip(outputs, ctx.sizes)], dim=1)

    @staticmethod
    def backward(ctx, gradient):
        # Each peer used global KV/output; add all of their contributions to
        # the owner shard. all_reduce+slice is portable on NCCL and Gloo.
        gradient = gradient.contiguous().clone()
        dist.all_reduce(gradient, group=ctx.group)
        start = sum(ctx.sizes[: ctx.rank])
        return gradient.narrow(1, start, ctx.sizes[ctx.rank]).contiguous(), None, None


def gather_tokens(value, group, total_tokens=None):
    return _GatherTokens.apply(value, group, total_tokens)


def shard_tokens(value, group):
    size = dist.get_world_size(group)
    if value.shape[1] < size:
        raise ValueError(f"SP={size} exceeds the token count {value.shape[1]}")
    return torch.tensor_split(value, size, dim=1)[dist.get_rank(group)].contiguous()
