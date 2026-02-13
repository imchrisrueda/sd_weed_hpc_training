#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png"}


def pad_to_square(im: Image.Image) -> Image.Image:
    w, h = im.size
    if w == h:
        return im

    arr = np.asarray(im)
    if arr.ndim == 2:  # grayscale
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:  # RGBA
        arr = arr[..., :3]

    # Banda de 5px en bordes para estimar un color de fondo similar al suelo
    b = 5
    band = np.concatenate(
        [
            arr[:b, :, :].reshape(-1, 3),
            arr[-b:, :, :].reshape(-1, 3),
            arr[:, :b, :].reshape(-1, 3),
            arr[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    fill = tuple(np.median(band, axis=0).astype(np.uint8).tolist())

    m = max(w, h)
    new_im = Image.new("RGB", (m, m), fill)
    new_im.paste(im, ((m - w) // 2, (m - h) // 2))
    return new_im


def process_one(src: Path, in_root: Path, out_root: Path, sizes: list[int], quality: int):
    rel = src.relative_to(in_root)  # early/sorghum/xxx.png
    im = Image.open(src).convert("RGB")
    im_sq = pad_to_square(im)

    for s in sizes:
        dst = out_root / str(s) / rel.with_suffix(".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)
        im_rs = im_sq.resize((s, s), resample=Image.Resampling.LANCZOS)
        im_rs.save(dst, quality=quality, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", type=Path, required=True, help="Root con datos: early/late/...")
    ap.add_argument("--out_root", type=Path, required=True, help="Root de salida: processed/")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512], help="TamaÃ±os destino (ej: 256 512)")
    ap.add_argument("--quality", type=int, default=95, help="Calidad JPG (85-100)")
    ap.add_argument("--limit", type=int, default=0, help="Procesar solo N imÃ¡genes (0 = todas)")

    # NUEVO: muestreo reproducible
    ap.add_argument("--shuffle", action="store_true", help="Barajar la lista de imÃ¡genes antes de aplicar --limit")
    ap.add_argument("--seed", type=int, default=1234, help="Semilla para el barajado (solo si --shuffle)")

    args = ap.parse_args()

    paths = [p for p in args.in_root.rglob("*") if p.suffix.lower() in EXTS and p.is_file()]

    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(paths)

    if args.limit and args.limit > 0:
        paths = paths[: args.limit]

    print(f"Found {len(paths)} images under {args.in_root}")
    print(f"Writing to {args.out_root} sizes={args.sizes} quality={args.quality}")
    if args.shuffle:
        print(f"Shuffle enabled (seed={args.seed})")
    if args.limit and args.limit > 0:
        print(f"Limit enabled (n={args.limit})")

    n_ok, n_fail = 0, 0
    for i, p in enumerate(paths, 1):
        try:
            process_one(p, args.in_root, args.out_root, args.sizes, args.quality)
            n_ok += 1
        except Exception as e:
            n_fail += 1
            print(f"[WARN] {p}: {e}")

        if i % 200 == 0:
            print(f"Processed {i}/{len(paths)} (ok={n_ok}, fail={n_fail})")

    print(f"DONE ok={n_ok} fail={n_fail}")


if __name__ == "__main__":
    main()