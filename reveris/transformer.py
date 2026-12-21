# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wan I2V with joint reference attention and target-conditioned key bias.

Adapted from the Wan implementation in Diffusers. All projection names match
the original checkpoint. Reference tokens precede target tokens in attention.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import (
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
    get_1d_rotary_pos_embed,
)
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm
from torch.utils.checkpoint import checkpoint

from .parallel import gather_tokens, shard_tokens


def rotate(value, rotary):
    if rotary is None:
        return value
    cosine, sine = rotary
    even, odd = value.unflatten(-1, (-1, 2)).unbind(-1)
    result = torch.stack(
        (
            even * cosine[..., 0::2] - odd * sine[..., 1::2],
            even * sine[..., 0::2] + odd * cosine[..., 1::2],
        ),
        dim=-1,
    )
    return result.flatten(-2).to(value.dtype)


def attention(query, key, value):
    return F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        dropout_p=0.0,
        is_causal=False,
    ).transpose(1, 2)


def _flash_attn_with_ref_key_bias(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ref_motion_weight: torch.Tensor,
    effective_amp: torch.Tensor,
    s_ref: int,
) -> torch.Tensor:
    """Run RefAmp attention through FlashAttention without an attention mask.

    The original score modification is

        q @ k.T / sqrt(D) + effective_amp[b, h] * motion[b, key_index].

    It is represented exactly as an extra Q/K dot-product dimension.  Q/K/V
    are padded to a FlashAttention-compatible multiple of eight, and the
    explicit ``scale`` remains based on the original head dimension ``D``.
    Gradients therefore flow to ``effective_amp`` without asking SDPA to
    materialize or reduce a broadcast [B, H, S_q, S_kv] mask gradient.
    """

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("RefAmp FlashAttention expects [B, H, S, D] Q/K/V tensors")

    batch_size, num_heads, query_length, head_dim = query.shape
    if key.shape[:2] != (batch_size, num_heads) or value.shape[:2] != (
        batch_size,
        num_heads,
    ):
        raise ValueError("RefAmp FlashAttention Q/K/V batch and head dimensions differ")
    if key.shape[2] != value.shape[2] or key.shape[3] != head_dim:
        raise ValueError("RefAmp FlashAttention K/V sequence or head dimensions differ")
    if value.shape[3] != head_dim:
        raise ValueError("RefAmp FlashAttention requires equal Q/K/V head dimensions")
    if ref_motion_weight.shape != (batch_size, s_ref):
        raise ValueError(
            "`ref_motion_weight` must have shape "
            f"({batch_size}, {s_ref}), got {tuple(ref_motion_weight.shape)}"
        )
    if effective_amp.shape != (batch_size, num_heads):
        raise ValueError(
            "`effective_amp` must have shape "
            f"({batch_size}, {num_heads}), got {tuple(effective_amp.shape)}"
        )

    kv_length = key.shape[2]
    if s_ref > kv_length:
        raise ValueError(f"s_ref={s_ref} exceeds key sequence length {kv_length}")

    # At least one new dimension is required for amp*motion. Padding the
    # augmented head dimension to a multiple of eight keeps FlashAttention on
    # its fused CUDA path (128 -> 136 for Wan-14B).
    augmented_head_dim = math.ceil((head_dim + 1) / 8) * 8
    padding_dims = augmented_head_dim - head_dim

    amp_dimension = effective_amp.to(device=query.device, dtype=query.dtype).unsqueeze(
        -1
    ).unsqueeze(-1).expand(batch_size, num_heads, query_length, 1) * math.sqrt(head_dim)
    query_padding = query.new_zeros(batch_size, num_heads, query_length, padding_dims - 1)
    augmented_query = torch.cat([query, amp_dimension, query_padding], dim=-1)

    motion = ref_motion_weight.to(device=key.device, dtype=key.dtype)
    motion = torch.cat([motion, motion.new_zeros(batch_size, kv_length - s_ref)], dim=-1)
    motion_dimension = motion[:, None, :, None].expand(batch_size, num_heads, kv_length, 1)
    key_padding = key.new_zeros(batch_size, num_heads, kv_length, padding_dims - 1)
    augmented_key = torch.cat([key, motion_dimension, key_padding], dim=-1)
    augmented_value = F.pad(value, (0, padding_dims))

    from contextlib import nullcontext

    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]) if query.is_cuda else nullcontext():
        augmented_output = F.scaled_dot_product_attention(
            augmented_query,
            augmented_key,
            augmented_value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=head_dim**-0.5,
        )
    return augmented_output[..., :head_dim]


class WanAttention(nn.Module):
    def __init__(self, dim, heads, eps, image_dim=None):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim), nn.Dropout(0.0)])
        self.norm_q = nn.RMSNorm(dim, eps=eps)
        self.norm_k = nn.RMSNorm(dim, eps=eps)
        if image_dim is not None:
            self.add_k_proj = nn.Linear(image_dim, dim)
            self.add_v_proj = nn.Linear(image_dim, dim)
            self.norm_added_k = nn.RMSNorm(dim, eps=eps)

    def forward(
        self,
        states,
        *,
        context=None,
        rotary=None,
        ref_tokens=0,
        motion=None,
        amplitude=None,
        group=None,
        total_tokens=None,
    ):
        shape = (self.heads, -1)
        q = rotate(self.norm_q(self.to_q(states)).unflatten(2, shape), rotary)
        if context is not None:
            # Text and CLIP have independent softmax normalizers.
            image, context = context[:, :-512], context[:, -512:]
            image_k = self.norm_added_k(self.add_k_proj(image)).unflatten(2, shape)
            image_v = self.add_v_proj(image).unflatten(2, shape)
            image_out = attention(q, image_k, image_v)
        source = states if context is None else context
        k = rotate(self.norm_k(self.to_k(source)).unflatten(2, shape), rotary)
        v = self.to_v(source).unflatten(2, shape)
        if group is not None:
            # Gathering both streams together interleaves [ref, target] pairs.
            def gather(x):
                if not ref_tokens:
                    return gather_tokens(x, group, total_tokens)
                return torch.cat(
                    (
                        gather_tokens(x[:, :ref_tokens], group, total_tokens),
                        gather_tokens(x[:, ref_tokens:], group, total_tokens),
                    ),
                    dim=1,
                )

            k, v = gather(k), gather(v)
        if amplitude is not None:
            ref_out = attention(q[:, :ref_tokens], k, v)
            target_out = _flash_attn_with_ref_key_bias(
                q[:, ref_tokens:].transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                motion,
                amplitude,
                total_tokens,
            ).transpose(1, 2)
            out = torch.cat((ref_out, target_out), dim=1)
        else:
            out = attention(q, k, v)
        if context is not None:
            out = out + image_out
        return self.to_out[1](self.to_out[0](out.flatten(2).to(q.dtype)))


class WanImageEmbedding(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, pos_embed_seq_len=None):
        super().__init__()

        self.norm1 = FP32LayerNorm(in_features)
        self.ff = FeedForward(in_features, out_features, mult=1, activation_fn="gelu")
        self.norm2 = FP32LayerNorm(out_features)
        if pos_embed_seq_len is not None:
            self.pos_embed = nn.Parameter(torch.zeros(1, pos_embed_seq_len, in_features))
        else:
            self.pos_embed = None

    def forward(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is not None:
            batch_size, seq_len, embed_dim = encoder_hidden_states_image.shape
            encoder_hidden_states_image = encoder_hidden_states_image.view(
                -1, 2 * seq_len, embed_dim
            )
            encoder_hidden_states_image = encoder_hidden_states_image + self.pos_embed

        hidden_states = self.norm1(encoder_hidden_states_image)
        hidden_states = self.ff(hidden_states)
        hidden_states = self.norm2(hidden_states)
        return hidden_states


class WanTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        time_freq_dim: int,
        time_proj_dim: int,
        text_embed_dim: int,
        image_embed_dim: int | None = None,
        pos_embed_seq_len: int | None = None,
    ):
        super().__init__()

        self.timesteps_proj = Timesteps(
            num_channels=time_freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim, time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim, dim, act_fn="gelu_tanh")

        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = WanImageEmbedding(
                image_embed_dim, dim, pos_embed_seq_len=pos_embed_seq_len
            )

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        timestep_seq_len: int | None = None,
    ):
        timestep = self.timesteps_proj(timestep)
        if timestep_seq_len is not None:
            timestep = timestep.unflatten(0, (-1, timestep_seq_len))

        # FSDP can expose Tensor views (not registered Parameters) during
        # checkpoint recomputation; inspect the actual weight used by Linear.
        time_embedder_dtype = self.time_embedder.linear_1.weight.dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
        timestep_proj = self.time_proj(self.act_fn(temb))

        encoder_hidden_states = self.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)

        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image


class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size: tuple[int, int, int],
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.theta = theta

        h_dim = w_dim = 2 * (attention_head_dim // 6)
        t_dim = attention_head_dim - h_dim - w_dim

        self.t_dim = t_dim
        self.h_dim = h_dim
        self.w_dim = w_dim

    def _get_1d_rope(
        self,
        dim: int,
        positions: torch.Tensor | int,
        device: torch.device,
    ):
        freqs_dtype = torch.float32 if torch.backends.mps.is_available() else torch.float64

        freqs_cos, freqs_sin = get_1d_rotary_pos_embed(
            dim,
            positions,
            self.theta,
            use_real=True,
            repeat_interleave_real=True,
            freqs_dtype=freqs_dtype,
        )

        return freqs_cos.to(device), freqs_sin.to(device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temporal_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Place reference times before target time zero."""
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size

        ppf = num_frames // p_t
        pph = height // p_h
        ppw = width // p_w

        device = hidden_states.device

        t_positions = torch.arange(
            temporal_offset,
            temporal_offset + ppf,
            device=device,
        )

        h_positions = torch.arange(pph, device=device)
        w_positions = torch.arange(ppw, device=device)

        cos_t, sin_t = self._get_1d_rope(self.t_dim, t_positions, device)
        cos_h, sin_h = self._get_1d_rope(self.h_dim, h_positions, device)
        cos_w, sin_w = self._get_1d_rope(self.w_dim, w_positions, device)

        cos_t = cos_t.view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        sin_t = sin_t.view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)

        cos_h = cos_h.view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        sin_h = sin_h.view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)

        cos_w = cos_w.view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
        sin_w = sin_w.view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freqs_cos = torch.cat([cos_t, cos_h, cos_w], dim=-1)
        freqs_sin = torch.cat([sin_t, sin_h, sin_w], dim=-1)

        freqs_cos = freqs_cos.reshape(1, ppf * pph * ppw, 1, -1)
        freqs_sin = freqs_sin.reshape(1, ppf * pph * ppw, 1, -1)

        return freqs_cos, freqs_sin


class WanBlock(nn.Module):
    """A shared Wan block. Only interaction blocks process both streams."""

    def __init__(
        self,
        dim,
        ffn_dim,
        heads,
        eps,
        added_kv_proj_dim,
        cross_attn_norm,
        interaction,
        modulation,
        ref_amp_init,
    ):
        super().__init__()
        self.interaction = interaction
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = WanAttention(dim, heads, eps)
        self.norm2 = (
            FP32LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        )
        self.attn2 = WanAttention(dim, heads, eps, added_kv_proj_dim)
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.ffn = FeedForward(dim, inner_dim=ffn_dim, activation_fn="gelu-approximate")
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        if interaction and modulation:
            self.ref_amp = nn.Parameter(torch.full((heads,), float(ref_amp_init)))
            self.ref_amp_gate = nn.Linear(dim, heads)
            nn.init.zeros_(self.ref_amp_gate.weight)
            nn.init.zeros_(self.ref_amp_gate.bias)

    def forward(
        self,
        target,
        context,
        temb,
        rotary,
        total_tokens,
        group,
        reference=None,
        ref_context=None,
        ref_temb=None,
        ref_rotary=None,
        motion=None,
    ):
        amp = None
        if self.interaction:
            if motion is not None:
                gate = torch.sigmoid(self.ref_amp_gate(context.mean(dim=1)))
                amp = self.ref_amp.unsqueeze(0) * gate
            # Use the batch axis for per-stream layers, the token axis for self-attention.
            states = torch.cat((target, reference), dim=0)
            context = torch.cat((context, ref_context), dim=0)
            temb = torch.cat((temb, ref_temb), dim=0)
            rotary = tuple(torch.cat((r, t), dim=1) for r, t in zip(ref_rotary, rotary))
        else:
            states = target
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            self.scale_shift_table + temb.float()
        ).chunk(6, dim=1)
        h = (self.norm1(states.float()) * (1 + scale) + shift).type_as(states)
        if self.interaction:
            main, ref = h.chunk(2, dim=0)
            h = torch.cat((ref, main), dim=1)
        h = self.attn1(
            h,
            rotary=rotary,
            ref_tokens=target.shape[1] if self.interaction else 0,
            motion=motion,
            amplitude=amp,
            group=group,
            total_tokens=total_tokens,
        )
        if self.interaction:
            ref, main = h.chunk(2, dim=1)
            h = torch.cat((main, ref), dim=0)
        states = (states.float() + h * gate).type_as(states)
        states = states + self.attn2(self.norm2(states.float()).type_as(states), context=context)
        h = (self.norm3(states.float()) * (1 + ff_scale) + ff_shift).type_as(states)
        states = (states.float() + self.ffn(h).float() * ff_gate).type_as(states)
        return states.chunk(2, dim=0) if self.interaction else states


class WanTransformer3DModel(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        patch_size: tuple[int, ...] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: str | None = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: int | None = None,
        added_kv_proj_dim: int | None = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: int | None = None,
        ref_block_indices: tuple[int, ...] | None = None,
        ref_amp_init: float = 0.0,
        ref_amp_motion_clip: float = 3.0,
        modulation: bool = True,
    ) -> None:
        super().__init__()
        if ref_block_indices is None:
            ref_block_indices = tuple(range(0, num_layers, 4))
        if not ref_block_indices or not set(ref_block_indices).issubset(range(num_layers)):
            raise ValueError("Invalid reference interaction blocks")
        if qk_norm != "rms_norm_across_heads" or not added_kv_proj_dim or not image_dim:
            raise ValueError("Expected a Wan 2.1 image-to-video model")

        inner_dim = num_attention_heads * attention_head_dim
        out_channels = out_channels or in_channels

        # 1. Patch & position embedding
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, rope_max_seq_len)
        self.patch_embedding = nn.Conv3d(
            in_channels, inner_dim, kernel_size=patch_size, stride=patch_size
        )

        # 2. Condition embeddings
        # image_embedding_dim=1280 for I2V model
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )
        self.ref_block_indices = ref_block_indices

        self.blocks = nn.ModuleList(
            [
                WanBlock(
                    inner_dim,
                    ffn_dim,
                    num_attention_heads,
                    eps,
                    added_kv_proj_dim,
                    cross_attn_norm,
                    i in ref_block_indices,
                    modulation,
                    ref_amp_init,
                )
                for i in range(num_layers)
            ]
        )
        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)
        self.gradient_checkpointing = False
        self.sp_group = None

    def _build_ref_motion_weight(self, ref_hidden_states: torch.Tensor) -> torch.Tensor:
        motion_channels = getattr(self.config, "out_channels", None) or ref_hidden_states.shape[1]
        motion_channels = min(int(motion_channels), ref_hidden_states.shape[1])
        ref_latents = ref_hidden_states[:, :motion_channels].float()

        batch_size, _, num_frames, height, width = ref_latents.shape
        motion = ref_latents.new_zeros(batch_size, 1, num_frames, height, width)
        if num_frames > 1:
            frame_motion = (
                (ref_latents[:, :, 1:] - ref_latents[:, :, :-1])
                .pow(2)
                .mean(dim=1, keepdim=True)
                .sqrt()
            )
            motion[:, :, 1:] = frame_motion
            motion[:, :, :1] = frame_motion[:, :, :1]

        motion = F.avg_pool3d(
            motion, kernel_size=self.config.patch_size, stride=self.config.patch_size
        )
        motion = motion.flatten(1)
        motion_mean = motion.mean(dim=1, keepdim=True)
        motion = torch.where(
            motion_mean > 1e-6,
            motion / motion_mean.clamp_min(1e-6),
            torch.zeros_like(motion),
        )

        motion_clip = getattr(self.config, "ref_amp_motion_clip", 0.0)
        if motion_clip is not None and motion_clip > 0:
            motion = motion.clamp(0.0, float(motion_clip))
        motion = motion.to(dtype=ref_hidden_states.dtype)
        return motion

    def _condition(self, timestep, text, image):
        if text.ndim != 3 or text.shape[1] != 512 or image.ndim != 3 or not image.shape[1]:
            raise ValueError("Expected 512 UMT5 tokens and non-empty CLIP embeddings")
        temb, projection, text, image = self.condition_embedder(timestep, text, image)
        return temb, projection.unflatten(1, (6, -1)), torch.cat((image, text), dim=1)

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image,
        ref_hidden_states,
        ref_encoder_hidden_states,
        ref_encoder_hidden_states_image,
    ):
        if hidden_states.shape != ref_hidden_states.shape:
            raise ValueError("Target and reference grids must match")
        b, _, frames, height, width = hidden_states.shape
        pt, ph, pw = self.config.patch_size
        t, h, w = frames // pt, height // ph, width // pw
        n = t * h * w
        group = self.sp_group
        motion = (
            self._build_ref_motion_weight(ref_hidden_states) if self.config.modulation else None
        )

        def tokens(x, offset):
            rotary = self.rope(x, temporal_offset=offset)
            x = self.patch_embedding(x).flatten(2).transpose(1, 2)
            if group is not None:
                x = shard_tokens(x, group)
                rotary = tuple(shard_tokens(freq, group) for freq in rotary)
            return x, rotary

        reference, ref_rope = tokens(ref_hidden_states, -t)
        target, rope = tokens(hidden_states, 0)
        emb, temb, context = self._condition(
            timestep, encoder_hidden_states, encoder_hidden_states_image
        )
        _, ref_temb, ref_context = self._condition(
            torch.zeros_like(timestep),
            ref_encoder_hidden_states,
            ref_encoder_hidden_states_image,
        )

        for i, block in enumerate(self.blocks):
            args = (target, context, temb, rope, n, group)
            if i in self.ref_block_indices:
                args += (reference, ref_context, ref_temb, ref_rope, motion)
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                out = checkpoint(block, *args, use_reentrant=False)
            else:
                out = block(*args)
            if i in self.ref_block_indices:
                target, reference = out
            else:
                target = out

        shift, scale = (self.scale_shift_table + emb.unsqueeze(1)).chunk(2, dim=1)
        target = (self.norm_out(target.float()) * (1 + scale) + shift).type_as(target)
        target = self.proj_out(target)
        if group is not None:
            target = gather_tokens(target, group, n)
        target = target.reshape(b, t, h, w, pt, ph, pw, -1)
        return target.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
