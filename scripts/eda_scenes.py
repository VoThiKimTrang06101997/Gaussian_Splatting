"""EDA over all VAR 2026 Digital Twin BTS scenes (public_set + private_set1).

For each scene: registration rate, camera trajectory shape, point-cloud bbox/scale,
train-vs-test pose distribution (interpolation vs extrapolation), intrinsics
consistency, and a heuristic check of the qvec/tvec convention used in test_poses.csv.

Outputs:
  eda_output/eda_summary.json   -- machine-readable per-scene stats
  eda_output/<scene>_topdown.png -- top-down scatter of train (blue) vs test (red) camera centers
"""
import json
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).parent))
from colmap_read import read_cameras_binary, read_images_binary, read_points3D_binary, qvec2rotmat

ROOT = Path(r"I:\VAR 2026 Digital Twin\data\phase1")
OUT = Path(r"I:\VAR 2026 Digital Twin\eda_output")
OUT.mkdir(exist_ok=True)

SETS = {
    "public_set": ROOT / "public_set",
    "private_set1": ROOT / "private_set1",
}


def w2c_camera_center(qvec, tvec):
    R = qvec2rotmat(qvec)
    return -R.T @ np.array(tvec)


def load_test_poses(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def bbox_of(points):
    points = np.array(points)
    return points.min(axis=0), points.max(axis=0)


def point_in_bbox(p, mn, mx, margin=0.0):
    span = mx - mn
    mn2 = mn - margin * span
    mx2 = mx + margin * span
    return np.all(p >= mn2) and np.all(p <= mx2)


def analyze_scene(set_name, scene_dir):
    scene = scene_dir.name
    sparse_dir = scene_dir / "train" / "sparse" / "0"
    train_images_dir = scene_dir / "train" / "images"
    test_csv = scene_dir / "test" / "test_poses.csv"

    result = {"set": set_name, "scene": scene}

    n_train_files = len([p for p in train_images_dir.glob("*") if p.is_file()])
    result["n_train_files"] = n_train_files

    cameras = read_cameras_binary(sparse_dir / "cameras.bin")
    images = read_images_binary(sparse_dir / "images.bin")
    points3D = read_points3D_binary(sparse_dir / "points3D.bin")

    n_registered = len(images)
    result["n_registered"] = n_registered
    result["registration_rate"] = round(n_registered / n_train_files, 4) if n_train_files else None

    # train intrinsics (may be one camera or per-image cameras)
    train_intrinsics = set()
    for cam in cameras.values():
        train_intrinsics.add((cam.model, cam.width, cam.height, tuple(np.round(cam.params, 2))))
    result["n_distinct_train_cameras"] = len(cameras)
    result["train_intrinsics_sample"] = [
        {"model": m, "width": w, "height": h, "params": list(p)}
        for (m, w, h, p) in list(train_intrinsics)[:3]
    ]

    # train camera centers (w2c convention, per COLMAP spec)
    train_centers = np.array([w2c_camera_center(im.qvec, im.tvec) for im in images.values()])
    train_bbox = bbox_of(train_centers)
    result["train_center_bbox_min"] = train_bbox[0].round(3).tolist()
    result["train_center_bbox_max"] = train_bbox[1].round(3).tolist()

    # points3D stats
    if points3D:
        xyz = np.array([p.xyz for p in points3D.values()])
        pc_bbox = bbox_of(xyz)
        result["n_points3D"] = len(points3D)
        result["points3D_bbox_min"] = pc_bbox[0].round(3).tolist()
        result["points3D_bbox_max"] = pc_bbox[1].round(3).tolist()
        result["points3D_centroid"] = xyz.mean(axis=0).round(3).tolist()
        scene_diag = float(np.linalg.norm(pc_bbox[1] - pc_bbox[0]))
        result["scene_bbox_diag"] = round(scene_diag, 3)
    else:
        result["n_points3D"] = 0
        scene_diag = float(np.linalg.norm(train_bbox[1] - train_bbox[0]))
        result["scene_bbox_diag"] = round(scene_diag, 3)

    # test poses
    test_rows = load_test_poses(test_csv)
    result["n_test_poses"] = len(test_rows)

    test_centers_w2c = []
    test_centers_asis = []
    test_intrinsics = set()
    for r in test_rows:
        q = np.array([float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"])])
        t = np.array([float(r["tx"]), float(r["ty"]), float(r["tz"])])
        test_centers_w2c.append(w2c_camera_center(q, t))
        test_centers_asis.append(t)  # interpretation B: tvec already = world position
        test_intrinsics.add((
            round(float(r["fx"]), 2), round(float(r["fy"]), 2),
            round(float(r["cx"]), 2), round(float(r["cy"]), 2),
            int(float(r["width"])), int(float(r["height"])),
        ))
    test_centers_w2c = np.array(test_centers_w2c)
    test_centers_asis = np.array(test_centers_asis)
    result["test_intrinsics_sample"] = [
        {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": w, "height": h}
        for (fx, fy, cx, cy, w, h) in list(test_intrinsics)[:3]
    ]
    result["n_distinct_test_intrinsics"] = len(test_intrinsics)

    # convention heuristic: compare median distance-to-centroid for both interpretations
    # against train cameras' median distance-to-centroid. Whichever interpretation
    # matches train's scale/location is more likely correct.
    centroid = train_centers.mean(axis=0)
    train_dist = np.linalg.norm(train_centers - centroid, axis=1)
    dist_w2c = np.linalg.norm(test_centers_w2c - centroid, axis=1)
    dist_asis = np.linalg.norm(test_centers_asis - centroid, axis=1)

    result["train_dist_to_centroid_median"] = round(float(np.median(train_dist)), 3)
    result["test_w2c_dist_to_centroid_median"] = round(float(np.median(dist_w2c)), 3)
    result["test_asis_dist_to_centroid_median"] = round(float(np.median(dist_asis)), 3)

    err_w2c = abs(np.median(dist_w2c) - np.median(train_dist))
    err_asis = abs(np.median(dist_asis) - np.median(train_dist))
    result["convention_guess"] = "w2c (COLMAP standard)" if err_w2c < err_asis else "as-is (tvec = world pos, unusual)"
    result["convention_confidence_ratio"] = round(float(max(err_w2c, err_asis) / (min(err_w2c, err_asis) + 1e-9)), 2)

    # extrapolation check using w2c interpretation (the presumed-correct one)
    margin = 0.05
    n_outside = sum(0 if point_in_bbox(c, *train_bbox, margin=margin) else 1 for c in test_centers_w2c)
    result["n_test_outside_train_bbox_5pct_margin"] = int(n_outside)
    result["pct_test_outside_train_bbox"] = round(100.0 * n_outside / len(test_centers_w2c), 1) if len(test_centers_w2c) else None

    # image resolution sanity: sample one train image actual size vs cameras.bin size
    sample_train_img = next(iter(train_images_dir.glob("*")), None)
    if sample_train_img is not None:
        with PILImage.open(sample_train_img) as im:
            result["sample_train_image_actual_size"] = list(im.size)  # (W,H)
    cam0 = next(iter(cameras.values()), None)
    if cam0 is not None:
        result["cameras_bin_size"] = [cam0.width, cam0.height]

    # plot top-down (X-Y) of train vs test camera centers
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(train_centers[:, 0], train_centers[:, 1], c="tab:blue", s=12, label="train", alpha=0.7)
    ax.scatter(test_centers_w2c[:, 0], test_centers_w2c[:, 1], c="tab:red", s=14, label="test (w2c)", alpha=0.8, marker="x")
    ax.set_title(f"{scene} ({set_name}) top-down camera centers")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(OUT / f"{scene}_topdown.png", dpi=110)
    plt.close(fig)

    return result


def main():
    all_results = []
    for set_name, set_dir in SETS.items():
        for scene_dir in sorted(set_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            if not (scene_dir / "train" / "sparse" / "0" / "cameras.bin").exists():
                continue
            print(f"Processing {set_name}/{scene_dir.name} ...")
            try:
                res = analyze_scene(set_name, scene_dir)
                all_results.append(res)
            except Exception as e:
                all_results.append({"set": set_name, "scene": scene_dir.name, "error": str(e)})
                print(f"  ERROR: {e}")

    with open(OUT / "eda_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {OUT / 'eda_summary.json'}")


if __name__ == "__main__":
    main()
