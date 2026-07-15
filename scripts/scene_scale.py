"""Filtered scene-scale computation from COLMAP sparse point clouds.

EDA_FINDINGS.md SS6 found that raw min/max of points3D.bin overestimates true
scene extent by 10-15x, because SfM produces a heavy-tailed distribution of
outlier points (false matches on sky / repetitive metal BTS-tower surfaces).
Using that raw bbox to set 3DGS Gaussian init bounds or NeRF near/far planes
would badly corrupt initialization.

Percentile-only filtering (track_length + 1-99 pct, SS6's original suggestion)
was tested here and only gets to ~2.6-6x over the camera-cluster reference
across 13 scenes -- not good enough. Filtering by distance from the
camera-cluster centroid (using camera-cluster radius as the reference scale)
does much better: ~1.3-2x, verified empirically below rather than assumed.
That is the method compute_scene_scale() uses by default.
"""
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from colmap_read import read_points3D_binary
from pose_loader import load_train_poses

ROOT = Path(r"I:\VAR 2026 Digital Twin\data\phase1")
OUT = Path(r"I:\VAR 2026 Digital Twin\eda_output")


class SceneScale(NamedTuple):
    center: np.ndarray    # (3,) scene center = camera-cluster centroid
    radius: float          # scalar scene radius = half of filtered bbox diagonal
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    num_points_total: int
    num_points_kept: int


def _bbox_diag(xyz: np.ndarray) -> float:
    return float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))


def filter_points_by_percentile(points3D: dict, track_length_min: int = 3,
                                 percentile: tuple[float, float] = (1.0, 99.0)) -> np.ndarray:
    """Legacy/baseline filter (EDA_FINDINGS.md SS6's original suggestion).

    Kept for comparison only -- validated in __main__ below to leave the bbox
    still ~2.6-6x larger than the camera-cluster reference across 13 scenes.
    Prefer filter_points_by_camera_distance for actual scene-scale use.
    """
    xyz = np.array([p.xyz for p in points3D.values() if len(p.image_ids) >= track_length_min])
    if len(xyz) == 0:
        raise ValueError(f"No points survive track_length >= {track_length_min}")
    lo = np.percentile(xyz, percentile[0], axis=0)
    hi = np.percentile(xyz, percentile[1], axis=0)
    mask = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    return xyz[mask]


def filter_points_by_camera_distance(points3D: dict, cam_centers: np.ndarray,
                                      track_length_min: int = 3,
                                      radius_multiplier: float = 1.5) -> np.ndarray:
    """Filter by track_length + distance from the camera-cluster centroid.

    cam_centers are train camera world positions (pose_loader.CameraPose.C).
    The camera cluster is the one part of the scene we know is geometrically
    trustworthy (it's where the drone actually flew, per EDA_FINDINGS.md SS6),
    so points farther than radius_multiplier x camera-cluster-radius from its
    centroid are dropped as SfM outliers (sky / false matches).
    """
    cam_center = cam_centers.mean(axis=0)
    cam_radius = float(np.linalg.norm(cam_centers - cam_center, axis=1).max())

    xyz = np.array([p.xyz for p in points3D.values() if len(p.image_ids) >= track_length_min])
    if len(xyz) == 0:
        raise ValueError(f"No points survive track_length >= {track_length_min}")
    dist = np.linalg.norm(xyz - cam_center, axis=1)
    mask = dist <= radius_multiplier * cam_radius
    return xyz[mask]


def compute_scene_scale(scene_dir: Path, track_length_min: int = 3,
                         radius_multiplier: float = 1.5) -> SceneScale:
    """Compute 3DGS/NeRF-ready scene bounds from a filtered point cloud."""
    points3D = read_points3D_binary(scene_dir / "train" / "sparse" / "0" / "points3D.bin")
    train_poses = load_train_poses(scene_dir)
    cam_centers = np.array([p.C for p in train_poses.values()])

    filtered_xyz = filter_points_by_camera_distance(
        points3D, cam_centers, track_length_min, radius_multiplier
    )
    bbox_min = filtered_xyz.min(axis=0)
    bbox_max = filtered_xyz.max(axis=0)
    return SceneScale(
        center=cam_centers.mean(axis=0),
        radius=_bbox_diag(filtered_xyz) / 2,
        bbox_min=bbox_min, bbox_max=bbox_max,
        num_points_total=len(points3D), num_points_kept=len(filtered_xyz),
    )


def _all_scene_dirs() -> list[Path]:
    scenes = []
    for set_dir in ("public_set", "private_set1"):
        base = ROOT / set_dir
        if base.exists():
            scenes.extend(sorted(p for p in base.iterdir() if p.is_dir()))
    return scenes


if __name__ == "__main__":
    # Validate both filters against camera-cluster bbox (the reference "ground
    # truth" scale, per EDA_FINDINGS.md SS6) across all 13 scenes, not just the
    # 3 originally sampled -- confirms which fix actually generalizes before
    # wiring it into a training pipeline.
    results = {}
    print(f"{'scene':<10} {'full':>8} {'pct-only':>9} {'cam-dist':>9} {'cam-cluster':>12} {'camdist/cam':>12}")
    for scene_dir in _all_scene_dirs():
        name = scene_dir.name
        points3D = read_points3D_binary(scene_dir / "train" / "sparse" / "0" / "points3D.bin")
        full_xyz = np.array([p.xyz for p in points3D.values()])
        pct_only_xyz = filter_points_by_percentile(points3D, track_length_min=1, percentile=(1.0, 99.0))
        scale = compute_scene_scale(scene_dir)
        train_poses = load_train_poses(scene_dir)
        cam_xyz = np.array([p.C for p in train_poses.values()])

        full_diag = _bbox_diag(full_xyz)
        pct_only_diag = _bbox_diag(pct_only_xyz)
        camdist_diag = scale.radius * 2
        cam_diag = _bbox_diag(cam_xyz)

        print(f"{name:<10} {full_diag:8.1f} {pct_only_diag:9.1f} {camdist_diag:9.1f} "
              f"{cam_diag:12.1f} {camdist_diag / cam_diag:11.2f}x")

        results[name] = {
            "full_bbox_diag": full_diag,
            "percentile_only_diag": pct_only_diag,
            "camera_distance_filtered_diag": camdist_diag,
            "camera_cluster_diag": cam_diag,
            "camdist_over_camera_ratio": camdist_diag / cam_diag,
            "percentile_over_camera_ratio": pct_only_diag / cam_diag,
            "num_points_total": scale.num_points_total,
            "num_points_kept": scale.num_points_kept,
        }

    OUT.mkdir(exist_ok=True)
    out_path = OUT / "scene_scale.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}")
