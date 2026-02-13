#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 00:10:00
#SBATCH --job-name=inspect-lora-step1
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
LORA_DIR="$ROOT/runs/outputs/lora_sorghum_256_runA_bf16fix"  # <-- TU DIR REAL
LORA_FILE="$LORA_DIR/pytorch_lora_weights.safetensors"

export HF_HOME="$ROOT/.cache/huggingface"
mkdir -p "$HF_HOME"
unset TRANSFORMERS_CACHE
export PYTHONNOUSERSITE=1

mkdir -p "$ROOT/runs/logs" "$BASE_OUT" "$LORA_OUT"

apptainer exec --nv --bind "$ROOT":"$ROOT" "$IMG" bash -lc "
set -euo pipefail
source '$VENV/bin/activate'

echo '=== STEP 1: INSPECT LORA FILE ==='
echo 'LORA_DIR='$LORA_DIR
ls -lah '$LORA_DIR' || true
test -f '$LORA_FILE' && ls -lah '$LORA_FILE' || (echo '[ERROR] Missing: '$LORA_FILE; exit 2)

python - <<'PY'
from pathlib import Path
from safetensors.torch import load_file
import torch

p = Path('$LORA_FILE')
sd = load_file(str(p))

print('file:', p)
print('num_keys:', len(sd))

# Resumen de dtypes y shapes
dtypes = {}
total_params = 0
for k, v in sd.items():
    dtypes[str(v.dtype)] = dtypes.get(str(v.dtype), 0) + 1
    total_params += v.numel()

print('total_numel:', total_params)
print('dtypes_count:', dtypes)

# Magnitud media (para ver si hay señal)
vals = []
for k, v in sd.items():
    if v.dtype.is_floating_point:
        vals.append(v.float().abs().mean().item())

mean_abs_avg = (sum(vals) / len(vals)) if vals else None
print('mean_abs_avg:', mean_abs_avg)

# Top 10 keys
print('first_10_keys:')
for k in list(sd.keys())[:10]:
    v = sd[k]
    print(' ', k, tuple(v.shape), v.dtype)

# Chequeo rápido: ¿hay valores exactamente cero en exceso?
# (no es decisivo, pero ayuda)
zeros = 0
for v in sd.values():
    if v.dtype.is_floating_point:
        zeros += (v == 0).sum().item()
print('zero_fraction:', zeros / total_params if total_params else None)

PY

echo '=== (OPTIONAL) YOUR ORIGINAL SAMPLING (BASE vs LoRA) ==='
python - <<'PY'
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline

BASE_OUT = Path('$BASE_OUT')
LORA_OUT = Path('$LORA_OUT')
LORA_DIR = Path('$LORA_DIR')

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
if device == 'cuda':
    torch.cuda.empty_cache()

# LoRA
pipe = make_pipe()
pipe.load_lora_weights(str(LORA_DIR))

for i, p in enumerate(prompts, 1):
    for s in seeds:
        gen(pipe, p, s, LORA_OUT / f'lora_p{i}_seed{s}.png')

print('Wrote BASE:', BASE_OUT)
print('Wrote LORA:', LORA_OUT)
print('Loaded LoRA from:', LORA_DIR)
PY

echo '=== DONE ==='
"
