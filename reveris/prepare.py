"""Turn one or more clip tables into reusable Wan training conditions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import torch
from safetensors.torch import save_file
from tqdm import tqdm

from .encoding import Encoders, sample_video


def read_clips(tables):
    """Keep references within each training split and resolve paths beside the CSV."""
    clips = {}
    for table in tables:
        table = table.resolve()
        with table.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            required = {"video_paths", "tar_video_caption", "ref_video_paths"}
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{table} lacks columns {sorted(missing)}")
            rows = {}
            for line, row in enumerate(reader, 2):
                if row.get("split", "train") != "train":
                    continue
                name = row["video_paths"]
                caption = row["tar_video_caption"]
                refs = json.loads(row["ref_video_paths"])
                if (
                    not name
                    or not caption
                    or not caption.strip()
                    or not isinstance(refs, list)
                    or not all(isinstance(r, str) for r in refs)
                ):
                    raise ValueError(
                        f"Invalid clip, caption or reference list at {table} line {line}"
                    )
                if name in rows:
                    raise ValueError(f"Repeated video {name} in {table}")
                rows[name] = (caption.strip(), refs)
            keys = {}
            for name, (caption, _) in rows.items():
                path = (table.parent / name).resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                stat = path.stat()
                # Changing the source or its caption invalidates only this clip.
                key = hashlib.sha256(
                    json.dumps([str(path), stat.st_size, stat.st_mtime_ns, caption]).encode()
                ).hexdigest()
                keys[name] = key
                clips[key] = (path, caption, [])
            for name, (_, refs) in rows.items():
                for ref in dict.fromkeys(refs):
                    if ref not in rows:
                        raise ValueError(
                            f"{table}: reference {ref!r} for {name!r} needs its own training row"
                        )
                    if ref == name:
                        raise ValueError(f"{table}: self-reference for {name!r}")
                    clips[keys[name]][2].append(keys[ref])
    if not any(refs for _, _, refs in clips.values()):
        raise ValueError("No target and reference pairs in the training split")
    return clips


def save_cache(values, dest):
    temp = dest.with_name(f".{dest.name}.{uuid4().hex}")
    save_file({k: v[0].cpu().contiguous() for k, v in values.items()}, str(temp))
    temp.replace(dest)


@torch.inference_mode()
def prepare(args):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    clips = read_clips(args.csv)
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    encoders = Encoders(args.base, device)
    if rank == 0:
        save_cache(encoders.null_inputs(), cache / "null.safetensors")
        pairs = {key: refs for key, (_, _, refs) in clips.items() if refs}
        temp = cache / ".pairs.tmp"
        temp.write_text(json.dumps(pairs, indent=2) + "\n")
        temp.replace(cache / "pairs.json")
    jobs = list(clips.items())[rank::world]
    for key, (path, caption, _) in tqdm(jobs, desc=f"Encoding on rank {rank}", disable=rank != 0):
        filename = cache / f"{key}.safetensors"
        if not filename.exists():
            save_cache(encoders.encode_clip(sample_video(path), caption), filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Wan 2.1 I2V 14B 480P Diffusers directory",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        nargs="+",
        required=True,
        help="Clip tables with captions and reference lists",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Shared output directory for cached conditions",
    )
    args = parser.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
