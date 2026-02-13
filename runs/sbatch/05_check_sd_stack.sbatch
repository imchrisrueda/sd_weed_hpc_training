#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 00:05:00
#SBATCH --job-name=sd-stack-check
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
mkdir -p logs

module load rama0.3
module load apptainer/1.3.2

IMG="$HOME/hpc/apptainer_test/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$HOME/venvs/sd"

# Cache HF en HOME (puedes cambiarlo a scratch/proyecto)
export HF_HOME="$HOME/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

# Evita contaminación por ~/.local aunque exista
export PYTHONNOUSERSITE=1

echo "=== HOST ==="
echo "Host: $(hostname)"
echo "Job:  $SLURM_JOB_ID"
echo "Apptainer: $(apptainer --version)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"(no definido)"}"
echo

echo "=== NVIDIA-SMI (host) ==="
nvidia-smi | head -n 30
echo

apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -e
source '$VENV/bin/activate'

python - <<'PY'
import sys
import torch
import diffusers, transformers, accelerate, peft, safetensors, huggingface_hub

print('python:', sys.version.split()[0])
print('torch:', torch.__version__)
print('torch cuda build:', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
print()

print('diffusers:', diffusers.__version__)
print('transformers:', transformers.__version__)
print('accelerate:', accelerate.__version__)
print('peft:', peft.__version__)
print('safetensors:', safetensors.__version__)
print('huggingface_hub:', huggingface_hub.__version__)

# Sanity checks útiles
print('\\nSanity:')
print('  diffusers has StableDiffusionPipeline:', hasattr(diffusers, 'StableDiffusionPipeline'))
print('  hf_home:', huggingface_hub.constants.HF_HOME)

print('\\nOK')
PY
"