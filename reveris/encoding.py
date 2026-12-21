"""Frozen Wan encoders and the RGB processing shared by caching and sampling."""

from __future__ import annotations

import html
from itertools import islice
from pathlib import Path

import av
import ftfy
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from PIL import Image
from transformers import (
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModel,
    UMT5EncoderModel,
)

FRAMES, HEIGHT, WIDTH, FPS = 49, 480, 832, 16
TEXT_LENGTH = 512


def resize(frames):
    """RGB uint8 (T,C,H,W) -> normalized float video at the training resolution."""
    return F.interpolate(
        frames.float() / 127.5 - 1,
        (HEIGHT, WIDTH),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def sample_video(path):
    """Sample evenly, with the endpoints included. Bound memory for long videos."""

    def stream():
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream in {path}")
            yield from islice(container.decode(video=0), 4096)

    length = sum(1 for _ in stream())
    if not length:
        raise ValueError(f"No frames in {path}")
    indices = np.linspace(0, length - 1, FRAMES, dtype=int).tolist()
    wanted = set(indices)
    selected = {
        i: torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
        for i, frame in enumerate(stream())
        if i in wanted
    }
    return torch.stack([selected[i] for i in indices])


def as_pil(frame):
    rgb = ((frame + 1) * 0.5).clamp(0, 1).mul(255).permute(1, 2, 0).numpy().astype(np.uint8)
    return Image.fromarray(rgb)


def clip_pixels(frame):
    # Training uses the original first frame, before the 480p video resize.
    pixels = F.interpolate(
        frame[None].float() / 255, (224, 224), mode="bicubic", align_corners=False
    )
    mean = pixels.new_tensor([0.48145466, 0.4578275, 0.40821073])
    std = pixels.new_tensor([0.26862954, 0.26130258, 0.27577711])
    return (pixels.clamp(0, 1) - mean[:, None, None]) / std[:, None, None]


def first_frame(video):
    return torch.cat([video[:, :, :1], torch.zeros_like(video[:, :, 1:])], dim=2)


def masked(first):
    mask = first.new_zeros((first.shape[0], 4, *first.shape[2:]))
    mask[:, :, 0] = 1
    return torch.cat((mask, first), dim=1)


def clean_prompt(text):
    text = html.unescape(html.unescape(ftfy.fix_text(text)))
    return " ".join(text.split())


class Encoders:
    """Use one set of frozen UMT5, CLIP and VAE weights, independent of the DiT."""

    def __init__(self, base: Path, device, dtype=torch.bfloat16, *, inference=False):
        self.device, self.dtype = device, dtype
        self.inference = inference
        self.tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)

        def load(cls, component):
            load_dtype = {"torch_dtype": dtype} if cls is AutoencoderKLWan else {"dtype": dtype}
            return (
                cls.from_pretrained(base / component, local_files_only=True, **load_dtype)
                .eval()
                .requires_grad_(False)
            )

        self.text = load(UMT5EncoderModel, "text_encoder")
        self.image = load(CLIPVisionModel, "image_encoder")
        self.vae = load(AutoencoderKLWan, "vae")
        if inference:
            self.processor = CLIPImageProcessor.from_pretrained(
                base / "image_processor", local_files_only=True
            )
        else:
            for module in (self.text, self.image, self.vae):
                module.to(device)

    def encode_text(self, text):
        tokens = self.tokenizer(
            [text],
            padding="max_length",
            max_length=TEXT_LENGTH,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)
        output = self.text(tokens.input_ids, tokens.attention_mask).last_hidden_state
        return output.masked_fill(~tokens.attention_mask.bool().unsqueeze(-1), 0).to(self.dtype)

    def encode_image(self, pixels):
        return (
            self.image(pixels.to(self.device, self.dtype), output_hidden_states=True)
            .hidden_states[-2]
            .to(self.dtype)
        )

    def stats(self, dtype):
        cfg = self.vae.config
        mean = torch.tensor(cfg.latents_mean).view(1, -1, 1, 1, 1)
        std = torch.tensor(cfg.latents_std).view(1, -1, 1, 1, 1)
        # The Wan sampler takes the reciprocal in the working dtype. The
        # training cache computes it in FP32 before the BF16 cast.
        scale = (
            1.0 / std.to(self.device, dtype)
            if self.inference
            else (1.0 / std).to(self.device, dtype)
        )
        return mean.to(self.device, dtype), scale

    def encode_video(self, video, *, source=False):
        latent = self.vae.encode(video.to(self.device, self.dtype)).latent_dist.mode()
        # The sampling pipeline builds the source condition in FP32 alongside the initial noise.
        dtype = torch.float32 if source else self.dtype
        mean, scale = self.stats(dtype)
        return (latent.to(dtype) - mean) * scale

    def decode(self, latents):
        mean, scale = self.stats(self.dtype)
        video = self.vae.decode(latents.to(self.dtype) / scale + mean, return_dict=False)[0]
        return (
            (video[0].float() / 2 + 0.5)
            .clamp(0, 1)
            .mul(255)
            .round()
            .byte()
            .permute(1, 2, 3, 0)
            .cpu()
            .numpy()
        )

    def encode_clip(self, frames, caption):
        video = resize(frames).transpose(0, 1).unsqueeze(0)
        return dict(
            clean=self.encode_video(video),
            first=self.encode_video(first_frame(video)),
            image=self.encode_image(clip_pixels(frames[0])),
            text=self.encode_text(caption),
        )

    def null_inputs(self):
        # Encode null inputs once. A zero embedding is not an encoded empty caption.
        return dict(
            clean=self.encode_video(
                torch.zeros(1, 3, FRAMES, HEIGHT, WIDTH, device=self.device, dtype=self.dtype)
            ),
            image=self.encode_image(torch.zeros(1, 3, 224, 224)),
            text=self.encode_text(""),
        )
