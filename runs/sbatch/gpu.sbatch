#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 00:05:00
#SBATCH --job-name=gpu-smoke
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
nvidia-smi
echo

IMG="$HOME/hpc/apptainer_test/pytorch_2.2.2_cuda12.1_runtime.sif"
if [[ ! -f "$IMG" ]]; then
  echo "ERROR: No existe IMG=$IMG"
  exit 2
fi

echo "=== CONTAINER GPU CHECK ==="
apptainer exec --nv "$IMG" bash -lc 'ls -l /dev/nvidia* 2>/dev/null || true'
echo

echo "=== PYTORCH CUDA SMOKE ==="
apptainer exec --nv "$IMG" python - <<'PY'
import time
import torch

print("torch:", torch.__version__)
print("torch cuda (build):", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("num gpus:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("gpu0:", torch.cuda.get_device_name(0))
    a = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    b = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.time()
    _ = a @ b
    torch.cuda.synchronize()
    print("matmul ok, seconds:", time.time() - t0)
PY

echo "OK"
