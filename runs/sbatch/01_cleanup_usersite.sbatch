#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH -t 00:02:00
#SBATCH --job-name=sd-clean-usersite
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
mkdir -p logs

echo "Host: $(hostname)"
echo "Job:  $SLURM_JOB_ID"

if [[ -d "$HOME/.local" ]]; then
  TS=$(date +%Y%m%d_%H%M%S)
  echo "Moviendo $HOME/.local -> $HOME/.local.bak_$TS"
  mv "$HOME/.local" "$HOME/.local.bak_$TS"
else
  echo "No existe $HOME/.local, nada que mover."
fi

echo "OK"