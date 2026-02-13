#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from accelerate import Accelerator
from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from safetensors.torch import save_file
from diffusers.utils import convert_state_dict_to_diffusers

EXTS = {".jpg", ".jpeg", ".png"}


def load_jsonl(path: Path):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


class MixedManifestDataset(Dataset):
    def __init__(self, sorghum_items, reg_items, reg_prob=0.15, late_prob=0.30, seed=1234):
        self.sorghum_early = [it for it in sorghum_items if it.get("phase") == "early"]
        self.sorghum_late = [it for it in sorghum_items if it.get("phase") == "late"]
        self.reg = reg_items
        self.reg_prob = float(reg_prob)
        self.late_prob = float(late_prob)
        self.rng = random.Random(seed)

        if len(self.sorghum_early) + len(self.sorghum_late) == 0:
            raise RuntimeError("Empty sorghum manifest")
        if len(self.reg) == 0:
            print("[WARN] reg manifest empty; training will be sorghum-only")

    def __len__(self):
        return 10**9

    def _pick_sorghum(self):
        if len(self.sorghum_late) > 0 and self.rng.random() < self.late_prob:
            return self.rng.choice(self.sorghum_late)
        return self.rng.choice(self.sorghum_early if len(self.sorghum_early) else self.sorghum_late)

    def __getitem__(self, idx):
        if len(self.reg) > 0 and self.rng.random() < self.reg_prob:
            it = self.rng.choice(self.reg)
        else:
            it = self._pick_sorghum()

        path = Path(it["path"])
        caption = it["caption"]

        im = Image.open(path).convert("RGB")
        arr = np.array(im, dtype=np.uint8)
        x = torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0
        return {"pixel_values": x, "caption": caption}


def save_lora_safetensors(unet, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    peft_sd = get_peft_model_state_dict(unet)
    diffusers_sd = convert_state_dict_to_diffusers(peft_sd)

    out_path = out_dir / "pytorch_lora_weights.safetensors"
    save_file(diffusers_sd, str(out_path))

    (out_dir / "README.txt").write_text(
        "LoRA-only weights for SD1.5 UNet in Diffusers format.\n"
        "Load with: pipe.load_lora_weights(OUT_DIR)\n",
        encoding="utf-8",
    )
    print("Saved LoRA weights to:", out_path)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--manifest_sorghum", type=Path, required=True)
    ap.add_argument("--manifest_reg", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)

    ap.add_argument("--resolution", type=int, default=256)

    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=1500)

    ap.add_argument("--reg_prob", type=float, default=0.10)
    ap.add_argument("--late_prob", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--warmup_steps", type=int, default=100)

    ap.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])

    # Regularización ligera
    ap.add_argument("--weight_decay", type=float, default=0.01)

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision=None if args.mixed_precision == "no" else args.mixed_precision,
    )
    device = accelerator.device

    # Dtypes coherentes
    mp = args.mixed_precision
    unet_dtype = torch.bfloat16 if mp == "bf16" else (torch.float16 if mp == "fp16" else torch.float32)
    vae_te_dtype = torch.float16  # VAE y TextEncoder en fp16 (estable y eficiente)

    sorghum_items = load_jsonl(args.manifest_sorghum)
    reg_items = load_jsonl(args.manifest_reg)

    ds = MixedManifestDataset(
        sorghum_items,
        reg_items,
        reg_prob=args.reg_prob,
        late_prob=args.late_prob,
        seed=args.seed,
    )

    dl = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Carga del pipeline: UNet en dtype del mixed_precision (bf16 recomendado en H200)
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_id,
        torch_dtype=unet_dtype if mp != "no" else torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.to(device)

    # Forzar VAE y Text Encoder a fp16 (aunque UNet esté en bf16)
    pipe.vae.to(dtype=vae_te_dtype)
    pipe.text_encoder.to(dtype=vae_te_dtype)

    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)

    unet = pipe.unet
    unet.enable_gradient_checkpointing()
    tokenizer = pipe.tokenizer
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    # LoRA
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    unet.enable_adapters()

    lora_params = [p for p in unet.parameters() if p.requires_grad]
    if len(lora_params) == 0:
        raise RuntimeError("No trainable LoRA parameters found. Check target_modules / adapter injection.")

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay)

    # Warmup lineal y luego constante
    def lr_lambda(current_step: int):
        if current_step < args.warmup_steps:
            return float(current_step) / float(max(1, args.warmup_steps))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    unet, optimizer, dl, scheduler = accelerator.prepare(unet, optimizer, dl, scheduler)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    t0 = time.time()
    unet.train()

    for batch in dl:
        with accelerator.accumulate(unet):
            # imágenes en fp16 (para VAE)
            pixel_values = batch["pixel_values"].to(device, dtype=vae_te_dtype)
            captions = batch["caption"]

            inputs = tokenizer(
                list(captions),
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            )
            input_ids = inputs.input_ids.to(device)

            with torch.no_grad():
                latents = pipe.vae.encode(pixel_values).latent_dist.sample() * 0.18215
                encoder_hidden_states = pipe.text_encoder(input_ids)[0]

            # Convertir a dtype del UNet (bf16 recomendado)
            latents = latents.to(dtype=unet_dtype)
            encoder_hidden_states = encoder_hidden_states.to(dtype=unet_dtype)

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample

            # Loss en fp32 por estabilidad numérica
            loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float(), reduction="mean")

            if not torch.isfinite(loss):
                if accelerator.is_main_process:
                    print(f"[NaN] step={step} loss={loss}")
                    with torch.no_grad():
                        print(" latents:", latents.dtype, latents.min().item(), latents.max().item())
                        print(" noise:", noise.dtype, noise.min().item(), noise.max().item())
                        print(" noisy_latents:", noisy_latents.dtype, noisy_latents.min().item(), noisy_latents.max().item())
                        print(" ehs:", encoder_hidden_states.dtype, encoder_hidden_states.min().item(), encoder_hidden_states.max().item())
                        print(" model_pred:", model_pred.dtype, model_pred.min().item(), model_pred.max().item())
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

            accelerator.backward(loss)

            if args.clip_grad and args.clip_grad > 0:
                accelerator.clip_grad_norm_(lora_params, args.clip_grad)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if accelerator.is_main_process and step % 50 == 0:
            dt = time.time() - t0
            lr = scheduler.get_last_lr()[0]
            print(f"step={step} loss={loss.item():.6f} lr={lr:.2e} elapsed={dt/60:.1f}m")

        step += 1
        if step >= args.max_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(unet)
        save_lora_safetensors(unwrapped, args.out_dir)


if __name__ == "__main__":
    main()
