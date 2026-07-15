"""Unified pose loader for train (COLMAP sparse/0) and test (test_poses.csv) cameras.

Both loaders return the same CameraPose type keyed by image filename, so downstream
code (3DGS/NeRF training, benchmarking) treats train and test poses identically --
no special-casing needed at the training-loop level.

Convention (verified against real data, EDA_FINDINGS.md SS3): qvec/tvec in both
images.bin and test_poses.csv are COLMAP world-to-camera. Camera center in world
space = -R^T @ tvec. This file assumes that convention; it does not re-derive it.
"""
import csv
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from colmap_read import read_cameras_binary, read_images_binary, qvec2rotmat


class CameraPose(NamedTuple):
    name: str
    qvec: np.ndarray   # (4,) w,x,y,z -- world-to-camera rotation
    tvec: np.ndarray   # (3,) world-to-camera translation
    R: np.ndarray       # (3,3) world-to-camera rotation matrix, R = qvec2rotmat(qvec)
    C: np.ndarray       # (3,) camera center in world space, C = -R^T @ tvec
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


def w2c_matrix(pose: CameraPose) -> np.ndarray:
    """4x4 world-to-camera transform: x_cam = R @ x_world + t."""
    M = np.eye(4)
    M[:3, :3] = pose.R
    M[:3, 3] = pose.tvec
    return M


def c2w_matrix(pose: CameraPose) -> np.ndarray:
    """4x4 camera-to-world transform: x_world = R^T @ x_cam + C."""
    M = np.eye(4)
    M[:3, :3] = pose.R.T
    M[:3, 3] = pose.C
    return M


def _camera_intrinsics(cam) -> tuple[float, float, float, float]:
    """Return (fx, fy, cx, cy). Dataset is SIMPLE_RADIAL-only (EDA_FINDINGS.md SS4):
    params = [f, cx, cy, k] -- a single shared focal length, not separate fx/fy.
    Unpacking positionally without this check would silently read k as cy for any
    other camera model."""
    if cam.model != "SIMPLE_RADIAL":
        raise ValueError(
            f"Unexpected camera model {cam.model!r} for camera {cam.id} "
            f"(dataset is SIMPLE_RADIAL-only, EDA_FINDINGS.md SS4)"
        )
    f, cx, cy, _k = cam.params
    return float(f), float(f), float(cx), float(cy)


def load_train_poses(scene_dir: Path) -> dict[str, CameraPose]:
    """Load train camera poses from <scene_dir>/train/sparse/0/{cameras,images}.bin.

    images.bin also contains test-image entries (EDA_FINDINGS.md SS3) -- this
    filters to only the images actually present in <scene_dir>/train/images/.
    """
    sparse_dir = scene_dir / "train" / "sparse" / "0"
    cameras = read_cameras_binary(sparse_dir / "cameras.bin")
    images = read_images_binary(sparse_dir / "images.bin")
    train_names = {p.name for p in (scene_dir / "train" / "images").glob("*.JPG")}

    poses: dict[str, CameraPose] = {}
    for img in images.values():
        if img.name not in train_names:
            continue
        cam = cameras[img.camera_id]
        fx, fy, cx, cy = _camera_intrinsics(cam)
        R = qvec2rotmat(img.qvec)
        C = -R.T @ img.tvec
        poses[img.name] = CameraPose(
            name=img.name, qvec=img.qvec, tvec=img.tvec, R=R, C=C,
            fx=fx, fy=fy, cx=cx, cy=cy, width=cam.width, height=cam.height,
        )
    return poses


def load_test_poses(csv_path: Path) -> dict[str, CameraPose]:
    """Load test camera poses directly from test_poses.csv.

    Already world-to-camera COLMAP convention (EDA_FINDINGS.md SS3) -- no transform
    needed, unlike a naive implementation might assume.
    """
    poses: dict[str, CameraPose] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            qvec = np.array([float(row["qw"]), float(row["qx"]), float(row["qy"]), float(row["qz"])])
            tvec = np.array([float(row["tx"]), float(row["ty"]), float(row["tz"])])
            R = qvec2rotmat(qvec)
            C = -R.T @ tvec
            poses[row["image_name"]] = CameraPose(
                name=row["image_name"], qvec=qvec, tvec=tvec, R=R, C=C,
                fx=float(row["fx"]), fy=float(row["fy"]),
                cx=float(row["cx"]), cy=float(row["cy"]),
                width=int(row["width"]), height=int(row["height"]),
            )
    return poses


if __name__ == "__main__":
    # Self-check: load one scene, cross-verify a test pose against the raw images.bin
    # entry for the same filename (EDA_FINDINGS.md SS3 established these match exactly).
    scene_dir = Path(r"I:\VAR 2026 Digital Twin\data\phase1\public_set\hcm0031")
    test_csv = scene_dir / "test" / "test_poses.csv"

    train_poses = load_train_poses(scene_dir)
    test_poses = load_test_poses(test_csv)
    print(f"train poses: {len(train_poses)}  test poses: {len(test_poses)}")

    raw_images = read_images_binary(scene_dir / "train" / "sparse" / "0" / "images.bin")
    raw_by_name = {img.name: img for img in raw_images.values()}

    max_qdiff = 0.0
    max_tdiff = 0.0
    for name, pose in test_poses.items():
        raw = raw_by_name[name]
        max_qdiff = max(max_qdiff, float(np.abs(pose.qvec - raw.qvec).max()))
        max_tdiff = max(max_tdiff, float(np.abs(pose.tvec - raw.tvec).max()))
    print(f"test vs images.bin: max_qdiff={max_qdiff:.2e}  max_tdiff={max_tdiff:.2e}")
    assert max_qdiff == 0.0 and max_tdiff == 0.0, "test_poses.csv no longer matches images.bin exactly"
    print("OK -- pose loader matches EDA_FINDINGS.md SS3 exactly.")
