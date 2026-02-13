#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH --job-name=step2-verify-lora
#SBATCH -o /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.out
#SBATCH -e /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.err

set -euo pipefail
module load rama0.3
module load apptainer/1.3.2

ROOT="/lustre/home/inia/crueda/hpc"
IMG="$ROOT/containers/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$ROOT/env/venvs/sd"

OUTROOT="$ROOT/runs/outputs/step2_verify"
LORA_DIR="$ROOT/runs/outputs/lora_sorghum_256_runA_bf16fix"  # <-- TU DIR REAL

export HF_HOME="$ROOT/.cache/huggingface"
mkdir -p "$HF_HOME"
unset TRANSFORMERS_CACHE
export PYTHONNOUSERSITE=1

mkdir -p "$OUTROOT" "$ROOT/runs/logs"

apptainer exec --nv --bind "$ROOT":"$ROOT" "$IMG" bash -lc "
set -euo pipefail
source '$VENV/bin/activate'

python - <<'PY'
from pathlib import Path
import hashlib
import torch
import numpy as np
from PIL import Image
from diffusers import StableDiffusionPipeline

OUTROOT = Path('/lustre/home/inia/crueda/hpc/runs/outputs/step2_verify')
LORA_DIR = Path('/lustre/home/inia/crueda/hpc/runs/outputs/lora_sorghum_256_runA_bf16fix')

OUTROOT.mkdir(parents=True, exist_ok=True)

model_id = 'runwayml/stable-diffusion-v1-5'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = torch.float16 if device == 'cuda' else torch.float32

prompt = 'aerial drone photograph, top-down view, agricultural field, natural soil texture, realistic, sorghum plant, early growth stage'
seed = 1234
H = W = 512
steps = 30
cfg = 7.0

def sha256_file(p: Path):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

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
def gen(pipe, out_path: Path):
    g = torch.Generator(device=device).manual_seed(seed)
    img = pipe(
        prompt,
        num_inference_steps=steps,
        guidance_scale=cfg,
        generator=g,
        height=H,
        width=W,
    ).images[0]
    img.save(out_path)
    return out_path

def img_to_arr(p: Path):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32)

base_path = OUTROOT / 'base.png'
lora_path = OUTROOT / 'lora_fused.png'

# BASE
pipe = make_pipe()
gen(pipe, base_path)
del pipe
if device == 'cuda':
    torch.cuda.empty_cache()

# LORA: cargar -> forzar adapter -> fusionar
pipe = make_pipe()
pipe.load_lora_weights(str(LORA_DIR))

# Fuerza explícita del adapter en versiones nuevas
try:
    pipe.set_adapters(['default'], adapter_weights=[1.0])
    print('[OK] set_adapters(default, 1.0)')
except Exception as e:
    print('[WARN] set_adapters not available:', repr(e))

# Fusionar para que sea imposible que “no se aplique”
try:
    pipe.fuse_lora()
    print('[OK] fuse_lora()')
except Exception as e:
    print('[WARN] fuse_lora not available:', repr(e))

gen(pipe, lora_path)

# Comparación objetiva
a = img_to_arr(base_path)
b = img_to_arr(lora_path)
mad = float(np.mean(np.abs(a - b)))
mx = float(np.max(np.abs(a - b)))

print('=== FILES ===')
print('BASE:', base_path, 'sha256:', sha256_file(base_path))
print('LORA:', lora_path, 'sha256:', sha256_file(lora_path))

print('=== DIFF ===')
print('mean_abs_diff:', mad)
print('max_abs_diff:', mx)

print('Wrote:', OUTROOT)
PY
"
