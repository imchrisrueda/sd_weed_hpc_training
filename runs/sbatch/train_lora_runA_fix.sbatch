#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH --job-name=lora-sorghum-A-256-bf16fix
#SBATCH -o /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.out
#SBATCH -e /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.err

set -euo pipefail

module load rama0.3
module load apptainer/1.3.2

ROOT="/lustre/home/inia/crueda/hpc"
IMG="$ROOT/containers/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$ROOT/env/venvs/sd"

MAN_SORGHUM="$ROOT/data/manifests/256/sorghum_train.jsonl"
MAN_REG="$ROOT/data/manifests/256/reg_train.jsonl"
OUTDIR="$ROOT/runs/outputs/lora_sorghum_256_runA_bf16fix"

mkdir -p "$ROOT/runs/logs" "$ROOT/runs/outputs"

export HF_HOME="$ROOT/.cache/huggingface"
mkdir -p "$HF_HOME"
unset TRANSFORMERS_CACHE
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONPATH=
unset PYTHONHOME

apptainer exec --nv \
  --bind "$ROOT":"$ROOT" \
  --bind "$HOME":"$HOME" \
  "$IMG" bash -lc "
set -euo pipefail
source '$VENV/bin/activate'

echo '=== ENV ==='
python -V
python - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda', torch.version.cuda, 'avail', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu', torch.cuda.get_device_name(0))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print('tf32 matmul:', torch.backends.cuda.matmul.allow_tf32)
PY

echo '=== INPUTS ==='
ls -lah '$MAN_SORGHUM'
ls -lah '$MAN_REG'
echo 'OUTDIR=$OUTDIR'

echo '=== TRAIN (bf16 UNet, fp16 VAE/TE) ==='
python '$ROOT/src/training/03_training_lora_sorghum.py' \
  --model_id 'runwayml/stable-diffusion-v1-5' \
  --manifest_sorghum '$MAN_SORGHUM' \
  --manifest_reg '$MAN_REG' \
  --out_dir '$OUTDIR' \
  --resolution 256 \
  --rank 8 \
  --lr 2e-5 \
  --batch 4 \
  --grad_accum 2 \
  --max_steps 1500 \
  --warmup_steps 100 \
  --reg_prob 0.10 \
  --late_prob 0.30 \
  --seed 1234 \
  --num_workers 0 \
  --clip_grad 1.0 \
  --weight_decay 0.01 \
  --mixed_precision bf16

echo '=== TRAIN OUTPUTS ==='
ls -lah '$OUTDIR'

echo '=== POST-TRAIN SAMPLE (BASE vs LoRA, various weights) ==='
python - <<'PY'
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline

OUTDIR = Path('$OUTDIR')
SAMPLES = OUTDIR / 'samples'
SAMPLES.mkdir(parents=True, exist_ok=True)

model_id = 'runwayml/stable-diffusion-v1-5'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = torch.float16 if device == 'cuda' else torch.float32

prompt = 'aerial drone photograph, top-down view, agricultural field, natural soil texture, realistic, sorghum plant, early growth stage'
seed = 1234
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
def gen(pipe, out_path):
    g = torch.Generator(device=device).manual_seed(seed)
    img = pipe(prompt, num_inference_steps=30, guidance_scale=7.5, generator=g, height=H, width=W).images[0]
    img.save(out_path)

# BASE
pipe = make_pipe()
gen(pipe, SAMPLES / 'base.png')
del pipe
torch.cuda.empty_cache()

# LoRA
pipe = make_pipe()
pipe.load_lora_weights(str(OUTDIR))

weights = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
for w in weights:
    try:
        pipe.set_adapters(['default'], adapter_weights=[w])
    except Exception:
        pass
    gen(pipe, SAMPLES / f'lora_w{w:.2f}.png')

print('Wrote samples to:', SAMPLES)
PY

echo '=== DONE ==='
"
