# Entrenamiento SD-LoRA para Plantas en Drago (CSIC)

Proyecto para entrenar un adaptador LoRA sobre Stable Diffusion v1.5 y generar imagenes sinteticas de plantas de cultivo en condiciones agronomicas realistas, usando el cluster Drago (CSIC).

Autor: Christian Rueda-Ayala

## Objetivo

- Entrenar un modelo generativo condicionado por texto para representar especies vegetales concretas.
- Priorizar sorghum como clase objetivo.
- Incluir regularizacion con `maize` y `atriplex` para reducir deriva visual.
- Mantener un flujo reproducible en HPC con Slurm + Apptainer.

## Estructura del proyecto

```text
hpc/
|-- containers/
|   `-- pytorch_2.2.2_cuda12.1_runtime.sif
|-- data/
|   |-- raw/                  # Imagenes originales (early/late por especie)
|   |-- processed/            # Imagenes cuadradas redimensionadas + captions
|   `-- manifests/            # JSONL para entrenamiento/validacion
|-- env/
|   |-- sd_requirements.txt   # Dependencias fijadas
|   `-- venvs/sd/             # Entorno virtual dentro de contenedor
|-- runs/
|   |-- sbatch/               # Jobs Slurm
|   |-- logs/                 # Logs de ejecucion
|   `-- outputs/              # LoRAs, checkpoints y muestras
|-- src/
|   |-- data/                 # Preproceso, captions, manifests
|   `-- training/             # Entrenamiento LoRA
|-- README.md
`-- INSTALL.md
```

## Flujo canonico (recomendado)

1. Preparar entorno:
   - `runs/sbatch/01_cleanup_usersite.sbatch`
   - `runs/sbatch/02_create_venv_from_sif.sbatch`
   - `runs/sbatch/03_install_sd_requirements.sbatch`
   - `runs/sbatch/05_check_sd_stack.sbatch`
2. Preproceso y manifests:
   - `src/data/00_preprocess_letterbox.py`
   - `src/data/01_make_captions.py`
   - `src/data/02_build_manifests.py`
3. Entrenamiento principal:
   - `runs/sbatch/train_lora_final.sbatch`
4. Muestreo y verificacion:
   - `runs/sbatch/08_sample_with_lora.sbatch`
   - `runs/sbatch/09_inspect_lora.sbatch`
   - `runs/sbatch/10_verify_lora_effect.sbatch`

## Estado actual de datos (resumen)

Conteos observados en esta version del proyecto:

- `data/raw/early/sorghum`: 1600 imagenes
- `data/raw/late/sorghum`: 103 imagenes
- `data/raw/early/maize`: 800 imagenes
- `data/raw/late/maize`: 24473 imagenes
- `data/raw/early/atriplex`: 1000 imagenes
- `data/raw/late/atriplex`: 1459 imagenes

Manifests detectados en `data/manifests/256/`:

- `sorghum_train.jsonl`: 1518 registros
- `sorghum_val.jsonl`: 185 registros
- `reg_train.jsonl`: 5259 registros

## Scripts clave

- Datos:
  - `src/data/00_preprocess_letterbox.py`: letterbox a cuadrado + resize.
  - `src/data/01_make_captions.py`: genera `.txt` por imagen.
  - `src/data/02_build_manifests.py`: genera JSONL de train/val y regularizacion.
- Entrenamiento:
  - `src/training/03_training_lora_sorghum.py`: script principal LoRA SD1.5.
  - `src/training/03_training_lora_sorghum_1.py`: variante previa.
  - `src/training/03_training_lora_sorghum_2.py`: variante experimental previa.
- Slurm:
  - `runs/sbatch/train_lora_final.sbatch`: ejecucion recomendada de entrenamiento.
  - `runs/sbatch/train_lora_256_smoke.sbatch`: smoke test corto.
  - `runs/sbatch/train_lora_256.sbatch`: corrida completa alternativa.

## Scripts historicos o de apoyo

Existen jobs con rutas antiguas (`$HOME/hpc/apptainer_test`, `$HOME/venvs/sd`) y utilidades de instalacion/check. Se conservan por trazabilidad, pero para produccion se recomienda priorizar el flujo canonico descrito arriba.

## Salidas esperadas

- Pesos LoRA:
  - `runs/outputs/<run_name>/pytorch_lora_weights.safetensors`
- Checkpoints intermedios (si aplica):
  - `runs/outputs/<run_name>/ckpt_step*/`
- Comparativas base vs LoRA:
  - `runs/outputs/samples_runA_base/`
  - `runs/outputs/samples_runA_lora/`
  - `runs/outputs/step2_verify/`

## Convenciones de trabajo recomendadas

- Mantener rutas absolutas coherentes en Slurm (`/lustre/home/inia/crueda/hpc`).
- Guardar caches HF bajo `hpc/.cache/huggingface`.
- Evitar dependencias de `~/.local` con `PYTHONNOUSERSITE=1`.
- Registrar experimentos por nombre de salida unico en `runs/outputs/`.

## Instalacion

La instalacion operativa esta documentada en `INSTALL.md`.
