#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, random
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png"}

def collect(proc_root: Path, phase: str, species: str):
    base = proc_root / phase / species
    if not base.exists():
        return []
    imgs = [p for p in base.rglob("*") if p.suffix.lower() in EXTS and p.is_file()]
    # solo las que tengan caption
    imgs = [p for p in imgs if p.with_suffix(".txt").exists()]
    return sorted(imgs)

def write_jsonl(paths, out_path: Path, phase: str, species: str):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for p in paths:
            cap = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
            rec = {"path": str(p), "caption": cap, "phase": phase, "species": species}
            f.write(json.dumps(rec) + "\n")

def split_list(items, val_frac: float, rng: random.Random):
    items = items[:]  # copy
    rng.shuffle(items)
    n_val = max(1, int(round(len(items) * val_frac)))
    return items[n_val:], items[:n_val]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc_root", type=Path, required=True, help="Ej: data/processed/256")
    ap.add_argument("--out_dir", type=Path, required=True, help="Ej: data/processed/manifests/256")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--val_frac_early", type=float, default=0.10)
    ap.add_argument("--val_late_sorghum", type=int, default=25)
    ap.add_argument("--max_maize_late", type=int, default=2000)
    ap.add_argument("--max_maize_early", type=int, default=800)
    ap.add_argument("--max_atriplex_total", type=int, default=2459)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # --- Sorghum: early/late con control de val late ---
    s_early = collect(args.proc_root, "early", "sorghum")
    s_late  = collect(args.proc_root, "late",  "sorghum")

    if len(s_early) == 0 and len(s_late) == 0:
        raise SystemExit("No sorghum images found")

    # split early por fracción
    s_early_train, s_early_val = split_list(s_early, args.val_frac_early, rng)

    # late: reservar val_late_sorghum (o menos si no alcanza)
    s_late_shuf = s_late[:]
    rng.shuffle(s_late_shuf)
    n_late_val = min(args.val_late_sorghum, len(s_late_shuf))
    s_late_val = s_late_shuf[:n_late_val]
    s_late_train = s_late_shuf[n_late_val:]

    sorghum_train = [("early","sorghum",p) for p in s_early_train] + [("late","sorghum",p) for p in s_late_train]
    sorghum_val   = [("early","sorghum",p) for p in s_early_val]   + [("late","sorghum",p) for p in s_late_val]

    # --- Regularización: submuestreo estricto ---
    m_early = collect(args.proc_root, "early", "maize")
    m_late  = collect(args.proc_root, "late",  "maize")
    a_early = collect(args.proc_root, "early", "atriplex")
    a_late  = collect(args.proc_root, "late",  "atriplex")

    rng.shuffle(m_early); rng.shuffle(m_late); rng.shuffle(a_early); rng.shuffle(a_late)

    m_early = m_early[:min(args.max_maize_early, len(m_early))]
    m_late  = m_late[:min(args.max_maize_late, len(m_late))]

    atriplex = a_early + a_late
    rng.shuffle(atriplex)
    atriplex = atriplex[:min(args.max_atriplex_total, len(atriplex))]

    reg = [("early","maize",p) for p in m_early] + [("late","maize",p) for p in m_late]
    # atriplex mezcla sin distinguir fase (igual la guardamos)
    reg += [("early" if "early" in p.parts else "late","atriplex",p) for p in atriplex]

    # --- Escritura manifests ---
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # sorghum train/val
    with (out / "sorghum_train.jsonl").open("w", encoding="utf-8") as f:
        for phase, species, p in sorghum_train:
            cap = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
            f.write(json.dumps({"path": str(p), "caption": cap, "phase": phase, "species": species}) + "\n")

    with (out / "sorghum_val.jsonl").open("w", encoding="utf-8") as f:
        for phase, species, p in sorghum_val:
            cap = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
            f.write(json.dumps({"path": str(p), "caption": cap, "phase": phase, "species": species}) + "\n")

    # regularización (solo train)
    with (out / "reg_train.jsonl").open("w", encoding="utf-8") as f:
        for phase, species, p in reg:
            cap = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
            f.write(json.dumps({"path": str(p), "caption": cap, "phase": phase, "species": species}) + "\n")

    print("=== SUMMARY ===")
    print(f"sorghum early: {len(s_early)} | late: {len(s_late)}")
    print(f"sorghum train: {len(sorghum_train)} | val: {len(sorghum_val)} (late in val={len(s_late_val)})")
    print(f"reg maize early: {len(m_early)} | maize late: {len(m_late)} | atriplex: {len(atriplex)}")
    print(f"reg total: {len(reg)}")
    print(f"manifests written to: {out}")

if __name__ == "__main__":
    main()