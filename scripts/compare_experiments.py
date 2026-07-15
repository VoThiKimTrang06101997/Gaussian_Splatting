#!/usr/bin/env python3
"""Compare two metrics.json reports produced by multiscene_pipeline.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    base = load(args.baseline)
    cand = load(args.candidate)
    b = {r["scene"]: r for r in base.get("scenes", [])}
    c = {r["scene"]: r for r in cand.get("scenes", [])}
    names = sorted(set(b) & set(c))
    if not names:
        raise RuntimeError("No common evaluated scenes")
    print("scene,delta_score,delta_psnr,delta_ssim,delta_lpips")
    wins = 0
    for name in names:
        dscore = c[name]["score"] - b[name]["score"]
        wins += dscore > 0
        print(f"{name},{dscore:.6f},{c[name]['psnr']-b[name]['psnr']:.6f},"
              f"{c[name]['ssim']-b[name]['ssim']:.6f},{c[name]['lpips']-b[name]['lpips']:.6f}")
    avg_b = sum(b[n]["score"] for n in names) / len(names)
    avg_c = sum(c[n]["score"] for n in names) / len(names)
    print(f"average_score: baseline={avg_b:.6f}, candidate={avg_c:.6f}, delta={avg_c-avg_b:.6f}")
    print(f"scene_wins: {wins}/{len(names)}")


if __name__ == "__main__":
    main()
