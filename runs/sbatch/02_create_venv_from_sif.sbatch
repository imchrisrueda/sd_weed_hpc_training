#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 00:10:00
#SBATCH --job-name=venv-recreate
#SBATCH -o /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.out
#SBATCH -e /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.err

set -euo pipefail
module load rama0.3
module load apptainer/1.3.2

ROOT="/lustre/home/inia/crueda/hpc"
IMG="$ROOT/containers/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$ROOT/env/venvs/sd"

mkdir -p "$ROOT/runs/logs" "$ROOT/env/venvs"

apptainer exec --bind "$ROOT":"$ROOT" --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -euo pipefail

echo 'Container python:' \$(which python)
python -V

# Re-crear venv de forma consistente con el Python del contenedor
rm -rf '$VENV'
python -m venv '$VENV'

# Activar y asegurar pip funcional en el venv
source '$VENV/bin/activate'
python -c 'import sys; print(\"sys.prefix=\", sys.prefix); print(\"exe=\", sys.executable)'

python -m pip install --upgrade pip setuptools wheel
python -m pip -V
"