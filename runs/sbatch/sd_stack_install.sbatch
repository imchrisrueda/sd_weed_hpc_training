#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 00:10:00
#SBATCH --job-name=sd-stack-install
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
mkdir -p logs

module load rama0.3
module load apptainer/1.3.2

IMG="$HOME/hpc/apptainer_test/pytorch_2.2.2_cuda12.1_runtime.sif"

# Asegura que pip instala en HOME y no intenta escribir en la imagen
export PYTHONUSERBASE="$HOME/.local"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_CACHE_DIR=0
export PIP_CACHE_DIR="$HOME/.cache/pip"

echo "=== Python user base ==="
apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" python - <<'PY'
import site, sys
print("python:", sys.version.split()[0])
print("USER_SITE:", site.getusersitepackages())
print("ENABLE_USER_SITE:", site.ENABLE_USER_SITE)
PY
echo

echo "=== Install SD required stack into USER_SITE ==="
apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" python -m pip install --user -U \
  "diffusers>=0.26.0" \
  "transformers>=4.37.0" \
  "accelerate>=0.26.0" \
  "safetensors>=0.4.0" \
  "huggingface_hub>=0.20.0" \
  "peft>=0.8.0"

echo
echo "=== Quick import check ==="
apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" python - <<'PY'
import diffusers, transformers, accelerate, safetensors, huggingface_hub, peft
print("diffusers", diffusers.__version__)
print("transformers", transformers.__version__)
print("accelerate", accelerate.__version__)
print("safetensors", safetensors.__version__)
print("huggingface_hub", huggingface_hub.__version__)
print("peft", peft.__version__)
print("OK")
PY
