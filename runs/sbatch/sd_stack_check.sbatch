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

echo "=== HOST ==="
echo "Host: $(hostname)"
echo "Job:  $SLURM_JOB_ID"
echo "Apptainer: $(apptainer --version)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"(no definido)"}"
echo

echo "=== NVIDIA-SMI (host) ==="
nvidia-smi | head -n 30
echo

# AJUSTA esta ruta a tu SIF real:
IMG="$HOME/hpc/apptainer_test/pytorch_2.2.2_cuda12.1_runtime.sif"
if [[ ! -f "$IMG" ]]; then
  echo "ERROR: No existe IMG=$IMG"
  exit 2
fi

echo "=== PYTORCH CUDA CHECK (container) ==="
apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" python - <<'PY'
import sys
import torch
print("python:", sys.version.split()[0])
print("torch:", torch.__version__)
print("torch cuda build:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY
echo

echo "=== SD STACK IMPORT CHECK (container) ==="
apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" python - <<'PY'
import importlib, sys

required = [
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "huggingface_hub",
    "PIL",          # pillow
    "numpy",
]

optional = [
    "xformers",
    "bitsandbytes",
    "cv2",
    "torchvision",
]

def try_import(name):
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "unknown")
        return True, ver, None
    except Exception as e:
        return False, None, f"{type(e).__name__}: {e}"

print("Python:", sys.version.split()[0])
print("\n[REQUIRED]")
missing = []
for m in required:
    ok, ver, err = try_import(m)
    if ok:
        print(f"OK   {m:16s}  {ver}")
    else:
        print(f"MISS {m:16s}  {err}")
        missing.append(m)

print("\n[OPTIONAL]")
for m in optional:
    ok, ver, err = try_import(m)
    if ok:
        print(f"OK   {m:16s}  {ver}")
    else:
        print(f"NO   {m:16s}  {err}")

print("\nMissing required:", missing)
if missing:
    raise SystemExit(3)
print("\nSD stack looks OK (imports succeeded).")
PY

echo "OK"
