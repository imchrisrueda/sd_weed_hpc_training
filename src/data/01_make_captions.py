#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png"}

def caption_for(path: Path) -> str:
    # Espera: .../{resolution}/{phase}/{species}/file.jpg
    phase = path.parts[-3]
    species = path.parts[-2]

    base = "aerial drone photograph, top-down view, agricultural field, natural soil texture, realistic"
    if species == "sorghum":
        stage = "early growth stage" if phase == "early" else "late growth stage"
        return f"{base}, sorghum plant, {stage}"
    if species == "maize":
        return f"{base}, maize plant"
    if species == "atriplex":
        return f"{base}, atriplex weed"
    return base

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="Root procesado, ej: data/processed/256")
    args = ap.parse_args()

    imgs = [p for p in args.root.rglob("*") if p.suffix.lower() in EXTS and p.is_file()]
    print(f"Found {len(imgs)} images under {args.root}")

    n = 0
    for p in imgs:
        txt = p.with_suffix(".txt")
        txt.write_text(caption_for(p), encoding="utf-8")
        n += 1
        if n % 500 == 0:
            print(f"Wrote captions {n}/{len(imgs)}")

    print("DONE")

if __name__ == "__main__":
    main()
