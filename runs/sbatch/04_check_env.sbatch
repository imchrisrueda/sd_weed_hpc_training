#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH -t 00:05:00
#SBATCH --job-name=sd-check-env
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
mkdir -p logs

module load rama0.3
module load apptainer/1.3.2

IMG="$HOME/hpc/apptainer_test/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$HOME/venvs/sd"

apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -e
export PYTHONNOUSERSITE=1
source '$VENV/bin/activate'
python - <<'PY'
import torch, diffusers
print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available())
print('diffusers', diffusers.__version__)
print('OK')
PY
"