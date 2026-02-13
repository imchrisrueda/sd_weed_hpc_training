#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 00:25:00
#SBATCH --job-name=hf-reinstall2
#SBATCH -o /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.out
#SBATCH -e /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.err

set -euo pipefail
module load rama0.3
module load apptainer/1.3.2

ROOT="/lustre/home/inia/crueda/hpc"
IMG="$ROOT/containers/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$ROOT/env/venvs/sd"
REQ="$ROOT/env/sd_requirements.txt"

export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

apptainer exec --bind "$ROOT":"$ROOT" --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -euo pipefail
source '$VENV/bin/activate'

echo 'PY=' \$(which python)
python -m pip -V

# Limpieza fuerte: HF stack
python -m pip uninstall -y accelerate transformers diffusers huggingface_hub safetensors peft tokenizers packaging wheel || true

# Reinstalar tooling mínimo coherente
python -m pip install --upgrade pip setuptools
python -m pip install 'wheel>=0.46.3' 'packaging>=24.0'

# Instalar requirements fijados
python -m pip install -r '$REQ'

echo '--- FREEZE (relevante) ---'
python -m pip freeze | egrep '^(diffusers|transformers|accelerate|huggingface-hub|safetensors|peft|tokenizers|packaging|wheel)=='

echo '--- IMPORT CHECKS ---'
python - <<'PY'
import accelerate, diffusers, transformers, tokenizers, huggingface_hub, packaging, wheel
print('accelerate', accelerate.__version__)
print('diffusers', diffusers.__version__)
print('transformers', transformers.__version__)
print('tokenizers', tokenizers.__version__)
print('huggingface_hub', huggingface_hub.__version__)
print('huggingface_hub file', huggingface_hub.__file__)
from huggingface_hub import split_torch_state_dict_into_shards
print('split_torch_state_dict_into_shards OK')
print('packaging', packaging.__version__)
print('wheel', wheel.__version__)
PY
"