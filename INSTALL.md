# Instalacion y puesta en marcha en Drago (CSIC)

Guia operativa para dejar el entorno listo y lanzar entrenamiento SD-LoRA en el cluster Drago.

Autor: Christian Rueda-Ayala

## 1. Prerrequisitos

- Acceso al cluster Drago con Slurm.
- Modulos disponibles:
  - `rama0.3`
  - `apptainer/1.3.2`
- Imagen de contenedor presente:
  - `containers/pytorch_2.2.2_cuda12.1_runtime.sif`
- Estructura de proyecto ubicada en:
  - `/lustre/home/inia/crueda/hpc`

Nota: Los scripts principales usan esa ruta de forma explicita.

## 2. Inicializacion del entorno

Ejecutar desde la raiz del proyecto:

```bash
cd /lustre/home/inia/crueda/hpc
mkdir -p runs/logs
```

## 3. Provision del entorno Python (via Slurm)

Secuencia recomendada:

```bash
sbatch runs/sbatch/01_cleanup_usersite.sbatch
sbatch runs/sbatch/02_create_venv_from_sif.sbatch
sbatch runs/sbatch/03_install_sd_requirements.sbatch
sbatch runs/sbatch/05_check_sd_stack.sbatch
```

Revision de logs:

```bash
ls -lt runs/logs | head
```

## 4. Validacion minima de stack

Los checks deben confirmar:

- `torch.cuda.is_available() == True`
- Import correcto de:
  - `diffusers`
  - `transformers`
  - `accelerate`
  - `safetensors`
  - `peft`

Dependencias fijadas en:

- `env/sd_requirements.txt`

## 5. Preparacion de datos y manifests

Este paso ya esta integrado en algunos jobs de entrenamiento, pero el flujo de datos es:

1. `src/data/00_preprocess_letterbox.py`
2. `src/data/01_make_captions.py`
3. `src/data/02_build_manifests.py`

Rutas esperadas:

- Entrada: `data/raw/`
- Salida imagenes: `data/processed/256/`
- Manifests: `data/manifests/256/`

## 6. Entrenamiento principal

Job recomendado:

```bash
sbatch runs/sbatch/train_lora_final.sbatch
```

Este job usa:

- Modelo base: `runwayml/stable-diffusion-v1-5`
- Script de entrenamiento: `src/training/03_training_lora_sorghum.py`
- Manifests:
  - `data/manifests/256/sorghum_train.jsonl`
  - `data/manifests/256/reg_train.jsonl`
- Salida:
  - `runs/outputs/lora_sorghum_256_runA_alpha32_fp32save/`

## 7. Prueba rapida (opcional)

Para validar pipeline sin corrida larga:

```bash
sbatch runs/sbatch/train_lora_256_smoke.sbatch
```

## 8. Muestreo y verificacion de efecto LoRA

```bash
sbatch runs/sbatch/08_sample_with_lora.sbatch
sbatch runs/sbatch/09_inspect_lora.sbatch
sbatch runs/sbatch/10_verify_lora_effect.sbatch
```

Resultados esperados en:

- `runs/outputs/samples_runA_base/`
- `runs/outputs/samples_runA_lora/`
- `runs/outputs/step2_verify/`

## 9. Monitorizacion en Slurm

```bash
squeue -u "$USER"
sacct -j <job_id> --format=JobID,State,Elapsed,MaxRSS
```

## 10. Troubleshooting

`ModuleNotFoundError` dentro del job:
- Verificar que `03_install_sd_requirements.sbatch` finalizo sin errores.
- Confirmar activacion de venv en el log.

`cuda available: False`:
- Revisar que el job tenga `--gres=gpu:1`.
- Confirmar uso de `apptainer exec --nv`.

Errores por mezcla de paquetes de usuario (`~/.local`):
- Ejecutar `01_cleanup_usersite.sbatch`.
- Mantener `PYTHONNOUSERSITE=1` en jobs.

Error por rutas:
- Confirmar que el proyecto esta en `/lustre/home/inia/crueda/hpc`.
- Si la ruta cambia, actualizar variables `ROOT` en scripts de `runs/sbatch/`.

## 11. Flujo recomendado de produccion

1. Provision entorno (`01`, `02`, `03`, `05`).
2. Entrenamiento (`train_lora_final.sbatch`).
3. Muestreo y QA (`08`, `09`, `10`).
4. Registrar artefactos finales en `runs/outputs/<run_name>/`.
