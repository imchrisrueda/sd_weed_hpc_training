#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH --job-name=lora-sorghum-A-256-alpha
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
OUTDIR="$ROOT/runs/outputs/lora_sorghum_256_runA_alpha32_fp32save"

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
PY

echo '=== INPUTS ==='
ls -lah '$MAN_SORGHUM'
ls -lah '$MAN_REG'

echo '=== TRAIN ==='
python '$ROOT/src/training/03_training_lora_sorghum.py' \
  --model_id 'runwayml/stable-diffusion-v1-5' \
  --manifest_sorghum '$MAN_SORGHUM' \
  --manifest_reg '$MAN_REG' \
  --out_dir '$OUTDIR' \
  --resolution 256 \
  --rank 8 \
  --lora_alpha 32 \
  --lr 1e-4 \
  --batch 4 \
  --grad_accum 2 \
  --max_steps 1500 \
  --reg_prob 0.10 \
  --late_prob 0.30 \
  --seed 1234 \
  --num_workers 0 \
  --clip_grad 1.0 \
  --mixed_precision bf16 \
  --save_every 250

echo '=== OUTDIR ==='
ls -lah '$OUTDIR'
"
