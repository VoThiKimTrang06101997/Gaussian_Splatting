#!/usr/bin/env python3
"""Inspect a public_test-style VAR 2026 dataset before GPU training."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Dict, List

from PIL import Image

from public_test_pipeline import (
    camera_intrinsics,
    discover_scenes,
    read_cameras_binary,
    read_images_binary,
    read_points3D_binary,
    resolve_dataset_root,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def image_files(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def distortion_summary(camera) -> Dict[str, object]:
    p = camera.params.tolist()
    if camera.model == "SIMPLE_RADIAL":
        return {"model": camera.model, "k1": float(p[3])}
    if camera.model == "RADIAL":
        return {"model": camera.model, "k1": float(p[3]), "k2": float(p[4])}
    if camera.model in {"OPENCV", "OPENCV_FISHEYE"}:
        return {"model": camera.model, "distortion": [float(v) for v in p[4:]]}
    return {"model": camera.model, "distortion": [float(v) for v in p[4:]]}


def inspect_scene(scene: Path) -> dict:
    train_files = image_files(scene / "train" / "images")
    test_csv = scene / "test" / "test_poses.csv"
    rows = list(csv.DictReader(test_csv.open(newline="", encoding="utf-8-sig")))
    cameras = read_cameras_binary(scene / "train" / "sparse" / "0" / "cameras.bin")
    registered = read_images_binary(scene / "train" / "sparse" / "0" / "images.bin")
    points = read_points3D_binary(scene / "train" / "sparse" / "0" / "points3D.bin")

    train_sizes = []
    for path in train_files[: min(len(train_files), 40)]:
        with Image.open(path) as im:
            train_sizes.append(im.size)
    size_counts = Counter(train_sizes)
    dominant_train_size = size_counts.most_common(1)[0][0] if size_counts else None

    test_sizes = [(int(float(r["width"])), int(float(r["height"]))) for r in rows]
    test_size_counts = Counter(test_sizes)
    test_scale_ratios = []
    if dominant_train_size:
        tw, th = dominant_train_size
        for w, h in test_sizes:
            test_scale_ratios.append(((w * h) / max(tw * th, 1)) ** 0.5)

    normalized_train_focals = []
    camera_records = []
    for cam in cameras.values():
        fx, fy, cx, cy = camera_intrinsics(cam)
        normalized_train_focals.append((fx / cam.width, fy / cam.height))
        camera_records.append({
            "id": cam.id,
            "model": cam.model,
            "width": cam.width,
            "height": cam.height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            **distortion_summary(cam),
        })

    focal_deviation = []
    if normalized_train_focals:
        base_fx = median(v[0] for v in normalized_train_focals)
        base_fy = median(v[1] for v in normalized_train_focals)
        for r in rows:
            nfx = float(r["fx"]) / max(float(r["width"]), 1.0)
            nfy = float(r["fy"]) / max(float(r["height"]), 1.0)
            focal_deviation.append(max(abs(nfx - base_fx) / max(abs(base_fx), 1e-9),
                                       abs(nfy - base_fy) / max(abs(base_fy), 1e-9)))

    max_scale_mismatch = max((abs(v - 1.0) for v in test_scale_ratios), default=0.0)
    max_focal_mismatch = max(focal_deviation, default=0.0)
    has_gt = (scene / "test" / "images").is_dir()
    # MSA full is most useful when there is a real scale/sampling mismatch.
    if max_scale_mismatch >= 0.15 or max_focal_mismatch >= 0.10:
        msa_recommendation = "msa_full"
        reason = "test sampling scale/focal differs materially from train"
    else:
        msa_recommendation = "compare baseline vs msa_density first"
        reason = "train/test scale is similar; density control may help fine BTS structures, weighted sampling may be modest"

    return {
        "scene": scene.name,
        "train_images": len(train_files),
        "target_poses": len(rows),
        "has_test_ground_truth": has_gt,
        "dominant_train_size": dominant_train_size,
        "test_sizes": {f"{w}x{h}": c for (w, h), c in test_size_counts.items()},
        "registered_image_records": len(registered),
        "sparse_points": len(points),
        "camera_count": len(cameras),
        "cameras": camera_records,
        "max_resolution_scale_mismatch": float(max_scale_mismatch),
        "max_normalized_focal_mismatch": float(max_focal_mismatch),
        "msa_recommendation": msa_recommendation,
        "recommendation_reason": reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("dataset_report.json"))
    parser.add_argument("--scene-names", nargs="*", default=None)
    args = parser.parse_args()

    root = resolve_dataset_root(args.dataset_root)
    scenes = discover_scenes(root, args.scene_names)
    records = []
    for scene in scenes:
        print(f"[inspect] {scene.name}")
        records.append(inspect_scene(scene))
    report = {
        "dataset_root": str(root),
        "scene_count": len(records),
        "scene_names": [r["scene"] for r in records],
        "scenes": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
