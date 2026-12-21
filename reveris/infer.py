"""Transfer one reference effect using the four-step Reveris student."""

from __future__ import annotations

import argparse
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageOps

from .encoding import (
    FPS,
    FRAMES,
    Encoders,
    as_pil,
    clean_prompt,
    first_frame,
    masked,
    resize,
    sample_video,
)
from .flow import Conditions, sample_student, student_sigmas
from .weights import check_student, load_transformer


def save_video(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height = rgb.shape[2], rgb.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "17"}
        for pixels in rgb:
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def pixels(images):
    a = np.stack([np.asarray(im, dtype=np.float32) for im in images])
    return torch.from_numpy(a / 127.5 - 1).permute(3, 0, 1, 2).unsqueeze(0)


@torch.inference_mode()
def generate(args, device):
    check_student(args.student, student_sigmas())
    with Image.open(args.image) as image:
        rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    source = as_pil(resize(torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0))[0])
    reference = [as_pil(x) for x in resize(sample_video(args.reference))]
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    enc = Encoders(args.base, device, dtype, inference=True)

    # Stage the encoders separately so they need not share GPU memory with the DiT.
    enc.text.to(device)
    target_text = enc.encode_text(clean_prompt(args.prompt))
    ref_text = enc.encode_text(clean_prompt(args.ref_prompt))
    del enc.text, enc.tokenizer
    enc.image.to(device)

    def embed(frame):
        return enc.encode_image(enc.processor(images=frame, return_tensors="pt").pixel_values)

    target_image, ref_image = embed(source), embed(reference[0])
    del enc.image
    enc.vae.to(device)
    source_latent = enc.encode_video(
        first_frame(pixels([source]).expand(-1, -1, FRAMES, -1, -1)), source=True
    )
    ref_pixels = pixels(reference)
    ref_latent = enc.encode_video(ref_pixels)
    ref_first = enc.encode_video(first_frame(ref_pixels))
    conditions = Conditions(
        masked(source_latent).to(dtype),
        target_image,
        target_text,
        torch.cat((ref_latent, masked(ref_first)), dim=1),
        ref_image,
        ref_text,
    )
    enc.vae.cpu()
    del ref_pixels, reference
    model = (
        load_transformer(args.student, stage=4, dtype=dtype).requires_grad_(False).eval().to(device)
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    output = sample_student(model, conditions, generator)
    if not torch.isfinite(output).all():
        raise FloatingPointError("Student produced non-finite latents")
    del model
    enc.vae.to(device)
    return enc.decode(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Wan 2.1 I2V 14B 480P Diffusers directory",
    )
    parser.add_argument(
        "--student",
        type=Path,
        required=True,
        help="Stage IV checkpoint or transformer_prior folder",
    )
    parser.add_argument("--image", type=Path, required=True, help="Source still image")
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference video demonstrating the effect",
    )
    parser.add_argument("--prompt", required=True, help="Target video description")
    parser.add_argument("--ref-prompt", required=True, help="Caption describing the reference clip")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/reveris.mp4"))
    args = parser.parse_args()
    if not args.image.is_file() or not args.reference.is_file():
        parser.error("Supply a readable --image and --reference")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A BF16-capable CUDA GPU is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rgb = generate(args, torch.device("cuda", 0))
    save_video(args.output, rgb)
    print(f"Wrote {args.output} ({len(rgb)} frames at {FPS} fps)")


if __name__ == "__main__":
    main()
