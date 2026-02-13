#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH --job-name=sd-model-download
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
mkdir -p logs

module load rama0.3
module load apptainer/1.3.2

IMG="$HOME/hpc/apptainer_test/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$HOME/venvs/sd"

export HF_HOME="$HOME/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONNOUSERSITE=1

MODEL_ID="runwayml/stable-diffusion-v1-5"

apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -e
source '$VENV/bin/activate'
python - <<PY
import os
import torch
from diffusers import StableDiffusionPipeline

model_id = '$MODEL_ID'
print('Descargando/cargando:', model_id)
print('HF_HOME:', os.environ.get('HF_HOME'))

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)
print('OK: modelo disponible en cache')
PY
"