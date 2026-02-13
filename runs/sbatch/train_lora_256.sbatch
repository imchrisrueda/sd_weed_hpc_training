#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:30:00
#SBATCH --job-name=lora-256-runA
#SBATCH -o /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.out
#SBATCH -e /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.err

set -euo pipefail

module load rama0.3
module load apptainer/1.3.2

ROOT="/lustre/home/inia/crueda/hpc"
IMG="$ROOT/containers/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$ROOT/env/venvs/sd"

RAW="$ROOT/data/raw"
PROC="$ROOT/data/processed"
MAN="$ROOT/data/manifests/256"
OUT="$ROOT/runs/outputs/lora_sorghum_256_runA"   # carpeta final del LoRA

mkdir -p "$ROOT/runs/logs" "$ROOT/runs/outputs" "$MAN"

export HF_HOME="$ROOT/.cache/huggingface"
mkdir -p "$HF_HOME"
unset TRANSFORMERS_CACHE
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONNOUSERSITE=1

apptainer exec --nv --bind "$ROOT":"$ROOT" --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -e
source '$VENV/bin/activate'
cd '$ROOT'

python src/data/00_preprocess_letterbox.py --in_root '$RAW' --out_root '$PROC' --sizes 256
python src/data/01_make_captions.py --root '$PROC/256'

python src/data/02_build_manifests.py \
  --proc_root '$PROC/256' \
  --out_dir '$MAN' \
  --max_maize_late 2000 \
  --val_late_sorghum 25 \
  --val_frac_early 0.10 \
  --seed 1234

python src/training/03_training_lora_sorghum.py \
  --model_id 'runwayml/stable-diffusion-v1-5' \
  --manifest_sorghum '$MAN/sorghum_train.jsonl' \
  --manifest_reg '$MAN/reg_train.jsonl' \
  --out_dir '$OUT' \
  --resolution 256 \
  --rank 8 \
  --lr 1e-4 \
  --batch 4 \
  --grad_accum 1 \
  --max_steps 3000 \
  --reg_prob 0.10 \
  --late_prob 0.30 \
  --seed 1234 \
  --num_workers 0
"