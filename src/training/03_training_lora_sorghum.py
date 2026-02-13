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


def save_lora_safetensors_fp32(unet, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    peft_sd = get_peft_model_state_dict(unet)
    diffusers_sd = convert_state_dict_to_diffusers(peft_sd)

    # Guardar en fp32 para evitar “aplastado” por bf16/fp16
    for k in list(diffusers_sd.keys()):
        v = diffusers_sd[k]
        if torch.is_tensor(v):
            diffusers_sd[k] = v.detach().float().cpu()

    out_path = out_dir / "pytorch_lora_weights.safetensors"
    save_file(diffusers_sd, str(out_path))

    (out_dir / "README.txt").write_text(
        "LoRA-only weights for SD1.5 UNet in Diffusers format (saved in fp32).\n"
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
    ap.add_argument("--lora_alpha", type=int, default=32)  # <-- CLAVE: aumenta delta (alpha/r)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=1500)

    ap.add_argument("--reg_prob", type=float, default=0.10)
    ap.add_argument("--late_prob", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    ap.add_argument("--save_every", type=int, default=0, help="Si >0, guarda checkpoint LoRA cada N steps")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision=None if args.mixed_precision == "no" else args.mixed_precision,
    )
    device = accelerator.device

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

    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,  # base en fp16 por memoria
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.to(device)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)

    unet = pipe.unet
    tokenizer = pipe.tokenizer
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    unet.enable_adapters()

    # --- MUY IMPORTANTE: LoRA params en FP32 (para que el update no se “pierda”) ---
    lora_params = []
    for n, p in unet.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
            lora_params.append(p)
        else:
            p.requires_grad_(False)

    if len(lora_params) == 0:
        raise RuntimeError("No trainable LoRA parameters found. Check target_modules / adapter injection.")

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr)

    unet, optimizer, dl = accelerator.prepare(unet, optimizer, dl)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    t0 = time.time()
    unet.train()

    for batch in dl:
        with accelerator.accumulate(unet):
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float16)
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

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample
            loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float(), reduction="mean")

            accelerator.backward(loss)

            if args.clip_grad and args.clip_grad > 0:
                accelerator.clip_grad_norm_(lora_params, args.clip_grad)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        if accelerator.is_main_process and step % 50 == 0:
            dt = time.time() - t0
            print(f"step={step} loss={loss.item():.6f} lr={args.lr:.2e} elapsed={dt/60:.1f}m")

        # Guardado intermedio opcional (útil para ver cuándo “aparece” el efecto)
        if accelerator.is_main_process and args.save_every and (step > 0) and (step % args.save_every == 0):
            unwrapped = accelerator.unwrap_model(unet)
            ckpt_dir = args.out_dir / f"ckpt_step{step}"
            save_lora_safetensors_fp32(unwrapped, ckpt_dir)

        step += 1
        if step >= args.max_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(unet)
        save_lora_safetensors_fp32(unwrapped, args.out_dir)


if __name__ == "__main__":
    main()
