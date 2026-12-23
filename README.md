<div align="center">
<h2>Reveris: Adaptive Reference Conditioning for Few-Step Visual Effect Transfer</h2>

**Jiayang Xu**<sup>&#42;</sup> · **Majun Zhang**<sup>&#42;</sup> · **Siyu Chen** · **Changhao Pan** · **Zehan Wang**<sup>‡</sup><br>
**Xiaoda Yang** · **Fan Zhuo** · **Chenyuhao Wen** · **Zhou Zhao**<sup>†</sup>

Zhejiang University, Hangzhou, China

<sup>&#42;</sup> Equal Contribution &emsp; <sup>‡</sup> Project Leader &emsp; <sup>†</sup> Corresponding Author

[jiayangxu@zju.edu.cn](mailto:jiayangxu@zju.edu.cn)

<img src="https://img.shields.io/badge/ICLR-2027-2563eb" alt="ICLR 2027">
<a href="https://arxiv.org/abs/2612.30295"><img src="https://img.shields.io/badge/arXiv-2612.30295-b31b1b" alt="Paper on arXiv"></a>
<a href="https://reveris123.github.io/reveris/"><img src="https://img.shields.io/badge/Project-Video%20Demos-16856b" alt="Project page and videos"></a>
<a href="https://huggingface.co/USERNAME/Reveris" title="Placeholder for the Stage IV weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Coming%20Soon-f5c344" alt="Hugging Face weights coming soon"></a>
<a href="https://modelscope.cn/models/inLine013/Reveris" title="Reveris weights on ModelScope"><img src="https://img.shields.io/badge/ModelScope-Weights-624aff" alt="ModelScope Weights"></a>

[Installation](#installation) &nbsp;·&nbsp; [Inference](#inference) &nbsp;·&nbsp; **[Training commands](#training)**

</div>

**Reveris** transfers a visual effect from a reference video to a new subject in
**four denoising steps**. Give it a source image, a video showing the effect,
and a caption for each scene. The model uses changes in the reference video
to decide where to look and the target image and prompt to decide how strongly
to apply the effect.

![Figure 1. Examples of four-step visual effect transfer with Reveris.](assets/teaser.png)

## News

- 🎉 Reveris has been accepted to **ICLR 2027**.
- 📄 The [paper](https://arxiv.org/abs/2612.30295) and [video demos](https://reveris123.github.io/reveris/) are available.

## Installation

Run the commands from the repository root on Linux. Use an NVIDIA GPU with BF16
support and a driver compatible with CUDA 12.8. Attention uses PyTorch's built-in
FlashAttention kernels.

```bash
conda create -n reveris python=3.11 -y
conda activate reveris
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Model checkpoints

| Model | Used for | Location |
| --- | --- | --- |
| [Wan2.1-I2V-14B-480P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) | Frozen encoders, VAE and Stage I initialization | `checkpoints/Wan2.1-I2V-14B-480P-Diffusers` |
| Reveris four-step student | Stage IV inference | `checkpoints/Reveris` or your own Stage IV export |

**Reveris weights are coming soon.** The Hugging Face badge above is a placeholder.
Until the weights are available, use the checkpoint produced by [Stage IV](#stage-4-few-step-distillation).

```bash
export WAN=checkpoints/Wan2.1-I2V-14B-480P-Diffusers
hf download Wan-AI/Wan2.1-I2V-14B-480P-Diffusers --local-dir "$WAN"
```

For inference only, append `--exclude 'transformer/*'` to the download command.
Keep `tokenizer/`, `text_encoder/`, `image_processor/`, `image_encoder/` and `vae/`.
All Python entry points load weights from local directories.

## Inference

Use the **Stage IV student** on a single GPU. Provide your own source image and
reference clip. For example, to transfer a melting effect from a red cup to a
glass vase, describe the vase in `--prompt` and the cup in `--ref-prompt`.

```bash
export WAN=checkpoints/Wan2.1-I2V-14B-480P-Diffusers
export STUDENT="runs/stage4/checkpoint-${STAGE4_STEPS}"
python -m reveris.infer \
  --base "$WAN" \
  --student "$STUDENT" \
  --image data/source.png \
  --reference data/videos/cup.mp4 \
  --prompt "A glass vase slowly melts into a clear puddle on the table." \
  --ref-prompt "A red cup slowly melts into a red puddle on the table." \
  --seed 42 \
  --output outputs/reveris.mp4
```

Set `STAGE4_STEPS` to the step number of your student checkpoint.
`--student` accepts the checkpoint directory or its `transformer_prior/` folder.
Keep `config.json`, `dmd2_inference.json`, the safetensors weights and their
index together. The student uses the guidance learned during distillation and
runs once per step. The output is a **49-frame, 832 × 480 MP4 at 16 fps**.
Choose a new output path for each run.

## Training

![Figure 3. The shared Wan backbone, adaptive reference conditioning and guided distillation.](assets/method.png)

For each stage, set `NNODES` to the number of nodes and `NPROC_PER_NODE` to the
number of GPUs used per node. In Stage 4, choose an `SP_SIZE` that divides
`NNODES × NPROC_PER_NODE`. Set `STAGE1_STEPS` through `STAGE4_STEPS` to your
training step counts.

Replace `node0` with the first node's hostname or IP. Run each command on all
participating nodes using shared paths for checkpoints, cache and outputs.
Finish each stage before starting the next.

### Stage 1. Reference adaptation

```bash
torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROC_PER_NODE}" \
  --rdzv-backend=c10d --rdzv-endpoint=node0:29500 --rdzv-id=reveris-stage1 \
  -m reveris.train --stage 1 \
  --init checkpoints/Wan2.1-I2V-14B-480P-Diffusers/transformer \
  --cache cache/reveris \
  --output runs/stage1 --steps "${STAGE1_STEPS}"
```

### Stage 2. Modulation calibration

```bash
torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROC_PER_NODE}" \
  --rdzv-backend=c10d --rdzv-endpoint=node0:29500 --rdzv-id=reveris-stage2 \
  -m reveris.train --stage 2 \
  --init "runs/stage1/checkpoint-${STAGE1_STEPS}" \
  --cache cache/reveris \
  --output runs/stage2 --steps "${STAGE2_STEPS}"
```

### Stage 3. Multi-source guidance

```bash
torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROC_PER_NODE}" \
  --rdzv-backend=c10d --rdzv-endpoint=node0:29500 --rdzv-id=reveris-stage3 \
  -m reveris.train --stage 3 \
  --init "runs/stage2/checkpoint-${STAGE2_STEPS}" \
  --cache cache/reveris \
  --output runs/stage3 --steps "${STAGE3_STEPS}"
```

### Stage 4. Few-step distillation

```bash
torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROC_PER_NODE}" \
  --rdzv-backend=c10d --rdzv-endpoint=node0:29500 --rdzv-id=reveris-stage4 \
  -m reveris.train --stage 4 \
  --init "runs/stage3/checkpoint-${STAGE3_STEPS}" \
  --cache cache/reveris \
  --output runs/stage4 --steps "${STAGE4_STEPS}" --sp-size "${SP_SIZE}"
```

Use `runs/stage4/checkpoint-${STAGE4_STEPS}` as `--student` for [inference](#inference).

## Citation

```bibtex
@article{xu2026reveris,
  title   = {Reveris: Adaptive Reference Conditioning for Few-Step Visual Effect Transfer},
  author  = {Xu, Jiayang and Zhang, Majun and Chen, Siyu and Pan, Changhao and
             Wang, Zehan and Yang, Xiaoda and Zhuo, Fan and Wen, Chenyuhao and Zhao, Zhou},
  journal = {arXiv preprint arXiv:2612.30295},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.30295}
}
```

## Acknowledgements

Reveris builds on [Wan2.1](https://github.com/Wan-Video/Wan2.1) and
[Diffusers](https://github.com/huggingface/diffusers). The adapted Wan
transformer retains the [Apache 2.0 license](LICENSE-Diffusers).
