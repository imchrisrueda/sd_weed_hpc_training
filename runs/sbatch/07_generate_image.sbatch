#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 00:10:00
#SBATCH --job-name=sd-gen-1img
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
mkdir -p logs outputs

module load rama0.3
module load apptainer/1.3.2

IMG="$HOME/hpc/apptainer_test/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$HOME/venvs/sd"

# Cache HF (debe coincidir con el 06 para reutilizar descarga)
export HF_HOME="$HOME/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

export PYTHONNOUSERSITE=1

MODEL_ID="runwayml/stable-diffusion-v1-5"
PROMPT="aerial drone photograph, top-down view of a sorghum seedling in agricultural field, natural soil texture, realistic lighting, high detail"
NEG_PROMPT="cartoon, illustration, CGI, blurry, low quality, artifacts, watermark, text, logo"
OUT="outputs/sd_${SLURM_JOB_ID}.png"

echo "=== HOST ==="
echo "Host: $(hostname)"
echo "Job:  $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"(no definido)"}"
echo "OUT:  $OUT"
echo

apptainer exec --nv --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -e
source '$VENV/bin/activate'

python - <<PY
import os, time
import torch
from diffusers import StableDiffusionPipeline

model_id = '$MODEL_ID'
prompt = '''$PROMPT'''
neg_prompt = '''$NEG_PROMPT'''
out_path = '$OUT'

print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))

t0 = time.time()

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
pipe = pipe.to(device)

# Aceleración opcional si estuviera disponible (no imprescindible)
try:
    pipe.enable_attention_slicing()
except Exception:
    pass

# Generación
g = torch.Generator(device=device).manual_seed(1234)
image = pipe(
    prompt=prompt,
    negative_prompt=neg_prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=g,
    height=512,
    width=512,
).images[0]

os.makedirs(os.path.dirname(out_path), exist_ok=True)
image.save(out_path)

print('Saved:', out_path)
print('Seconds:', time.time() - t0)
PY
"

echo "OK"
echo "Imagen guardada en: $OUT"