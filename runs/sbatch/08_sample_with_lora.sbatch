#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH --job-name=sample-runA-lora
#SBATCH -o /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.out
#SBATCH -e /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.err

set -euo pipefail
module load rama0.3
module load apptainer/1.3.2

ROOT="/lustre/home/inia/crueda/hpc"
IMG="$ROOT/containers/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$ROOT/env/venvs/sd"

BASE_OUT="$ROOT/runs/outputs/samples_runA_base"
LORA_OUT="$ROOT/runs/outputs/samples_runA_lora"
LORA_DIR="$ROOT/runs/outputs/lora_sorghum_256_runA"  # debe contener pytorch_lora_weights.safetensors

export HF_HOME="$ROOT/.cache/huggingface"
mkdir -p "$HF_HOME"
unset TRANSFORMERS_CACHE
export PYTHONNOUSERSITE=1

apptainer exec --nv --bind "$ROOT":"$ROOT" "$IMG" bash -lc "
set -euo pipefail
source '$VENV/bin/activate'

python - <<'PY'
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline

BASE_OUT = Path('/lustre/home/inia/crueda/hpc/runs/outputs/samples_runA_base')
LORA_OUT = Path('/lustre/home/inia/crueda/hpc/runs/outputs/samples_runA_lora')
LORA_DIR = Path('/lustre/home/inia/crueda/hpc/runs/outputs/lora_sorghum_256_runA')

BASE_OUT.mkdir(parents=True, exist_ok=True)
LORA_OUT.mkdir(parents=True, exist_ok=True)

model_id = 'runwayml/stable-diffusion-v1-5'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = torch.float16 if device == 'cuda' else torch.float32

prompts = [
    'aerial drone photograph, top-down view, agricultural field, natural soil texture, realistic, sorghum plant, early growth stage, morning light',
    'aerial drone photograph, top-down view, agricultural field, natural soil texture, realistic, sorghum plant, early growth stage, noon light',
    'aerial drone photograph, top-down view, agricultural field, natural soil texture, realistic, sorghum plant, late growth stage, afternoon light, soft shadows',
    'aerial drone photograph, top-down view, agricultural field, natural soil texture, realistic, sorghum plant, mixed canopy density, patchy soil'
]
seeds = [123, 999]
H = W = 512

def make_pipe():
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe

@torch.inference_mode()
def gen(pipe, prompt, seed, out_path):
    g = torch.Generator(device=device).manual_seed(seed)
    img = pipe(
        prompt,
        num_inference_steps=30,
        guidance_scale=7.0,
        generator=g,
        height=H,
        width=W
    ).images[0]
    img.save(out_path)

# BASE
pipe = make_pipe()
for i, p in enumerate(prompts, 1):
    for s in seeds:
        gen(pipe, p, s, BASE_OUT / f'base_p{i}_seed{s}.png')
del pipe
torch.cuda.empty_cache()

# LoRA
pipe = make_pipe()
pipe.load_lora_weights(str(LORA_DIR))
# opcional: fusiona para inferencia más rápida (descomenta si quieres)
# pipe.fuse_lora()

for i, p in enumerate(prompts, 1):
    for s in seeds:
        gen(pipe, p, s, LORA_OUT / f'lora_p{i}_seed{s}.png')

print('Wrote BASE:', BASE_OUT)
print('Wrote LORA:', LORA_OUT)
print('Loaded LoRA from:', LORA_DIR)
PY
"
