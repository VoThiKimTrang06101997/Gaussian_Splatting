#!/usr/bin/env python3
"""Dataset-aware VAR 2026 public_test multi-scene pipeline for Google Colab CUDA GPU.

Main fixes relative to the submitted 48.32120 pipeline:
  1. render in the exact undistorted COLMAP camera and redistort to the original
     SIMPLE_RADIAL/RADIAL image geometry before submission;
  2. use full per-camera intrinsics instead of mixing undistorted FoV with the
     original output resolution;
  3. lossless/high-quality output encoding;
  4. Msa-Splatting-style multi-fold density control (patched into GraphDeco);
  5. six-point circular weighted sub-pixel rendering at inference;
  6. official GraphDeco anti-aliasing and lambda_DSSIM=0.3;
  7. optional conservative sparse-point filtering and resumable jobs.

The weighted sampling is implemented as six sub-pixel camera renders because the
paper's CUDA implementation was not published with the uploaded article. This is
an inference-equivalent supersampling realization that does not require an
incorrect backward kernel.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


# ---------------------------- COLMAP binary I/O ----------------------------

class CameraModel(NamedTuple):
    model_id: int
    model_name: str
    num_params: int


class ColmapCamera(NamedTuple):
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray


class ColmapImage(NamedTuple):
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray
    point3D_ids: np.ndarray


class Point3D(NamedTuple):
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray


CAMERA_MODELS = {
    0: CameraModel(0, "SIMPLE_PINHOLE", 3),
    1: CameraModel(1, "PINHOLE", 4),
    2: CameraModel(2, "SIMPLE_RADIAL", 4),
    3: CameraModel(3, "RADIAL", 5),
    4: CameraModel(4, "OPENCV", 8),
    5: CameraModel(5, "OPENCV_FISHEYE", 8),
    6: CameraModel(6, "FULL_OPENCV", 12),
    7: CameraModel(7, "FOV", 5),
    8: CameraModel(8, "SIMPLE_RADIAL_FISHEYE", 4),
    9: CameraModel(9, "RADIAL_FISHEYE", 5),
    10: CameraModel(10, "THIN_PRISM_FISHEYE", 12),
}


def _read(fid, n: int, fmt: str):
    data = fid.read(n)
    if len(data) != n:
        raise EOFError(f"Expected {n} bytes, received {len(data)}")
    return struct.unpack("<" + fmt, data)


def read_cameras_binary(path: Path) -> Dict[int, ColmapCamera]:
    cameras: Dict[int, ColmapCamera] = {}
    with path.open("rb") as fid:
        n = _read(fid, 8, "Q")[0]
        for _ in range(n):
            camera_id, model_id, width, height = _read(fid, 24, "iiQQ")
            model = CAMERA_MODELS[model_id]
            params = np.array(_read(fid, 8 * model.num_params, "d" * model.num_params), dtype=np.float64)
            cameras[camera_id] = ColmapCamera(camera_id, model.model_name, int(width), int(height), params)
    return cameras


def write_cameras_binary(cameras: Iterable[ColmapCamera], path: Path) -> None:
    """Write COLMAP cameras.bin with the original camera IDs/models."""
    cameras = list(cameras)
    path.parent.mkdir(parents=True, exist_ok=True)
    model_name_to_id = {m.model_name: m.model_id for m in CAMERA_MODELS.values()}
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(cameras)))
        for cam in cameras:
            model_id = model_name_to_id[cam.model]
            fid.write(struct.pack("<iiQQ", cam.id, model_id, cam.width, cam.height))
            fid.write(struct.pack("<" + "d" * len(cam.params), *cam.params.tolist()))


def read_images_binary(path: Path) -> Dict[int, ColmapImage]:
    images: Dict[int, ColmapImage] = {}
    with path.open("rb") as fid:
        n = _read(fid, 8, "Q")[0]
        for _ in range(n):
            props = _read(fid, 64, "idddddddi")
            image_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = int(props[8])
            name_bytes = bytearray()
            while True:
                b = fid.read(1)
                if b == b"\x00":
                    break
                if not b:
                    raise EOFError("Unexpected EOF while reading image name")
                name_bytes.extend(b)
            name = name_bytes.decode("utf-8")
            npts = _read(fid, 8, "Q")[0]
            vals = _read(fid, 24 * npts, "ddq" * npts) if npts else ()
            xys = np.column_stack((vals[0::3], vals[1::3])).astype(np.float64) if npts else np.empty((0, 2))
            pids = np.array(vals[2::3], dtype=np.int64) if npts else np.empty((0,), dtype=np.int64)
            images[image_id] = ColmapImage(image_id, qvec, tvec, camera_id, name, xys, pids)
    return images


def write_images_binary(images: Iterable[ColmapImage], path: Path) -> None:
    images = list(images)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(images)))
        for im in images:
            fid.write(struct.pack("<idddddddi", im.id, *im.qvec.tolist(), *im.tvec.tolist(), im.camera_id))
            fid.write(im.name.encode("utf-8") + b"\x00")
            fid.write(struct.pack("<Q", len(im.xys)))
            for xy, pid in zip(im.xys, im.point3D_ids):
                fid.write(struct.pack("<ddq", float(xy[0]), float(xy[1]), int(pid)))


def read_points3D_binary(path: Path) -> Dict[int, Point3D]:
    points: Dict[int, Point3D] = {}
    with path.open("rb") as fid:
        n = _read(fid, 8, "Q")[0]
        for _ in range(n):
            props = _read(fid, 43, "QdddBBBd")
            pid = int(props[0])
            xyz = np.array(props[1:4], dtype=np.float64)
            rgb = np.array(props[4:7], dtype=np.uint8)
            error = float(props[7])
            track_len = _read(fid, 8, "Q")[0]
            track = _read(fid, 8 * track_len, "ii" * track_len) if track_len else ()
            image_ids = np.array(track[0::2], dtype=np.int32)
            point2D_idxs = np.array(track[1::2], dtype=np.int32)
            points[pid] = Point3D(pid, xyz, rgb, error, image_ids, point2D_idxs)
    return points


def write_points3D_binary(points: Iterable[Point3D], path: Path) -> None:
    """Write a consistent COLMAP points3D.bin model."""
    points = list(points)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(points)))
        for pt in points:
            rgb = np.asarray(pt.rgb, dtype=np.uint8)
            fid.write(struct.pack(
                "<QdddBBBd", int(pt.id), float(pt.xyz[0]), float(pt.xyz[1]),
                float(pt.xyz[2]), int(rgb[0]), int(rgb[1]), int(rgb[2]), float(pt.error)
            ))
            track_len = len(pt.image_ids)
            fid.write(struct.pack("<Q", track_len))
            for image_id, point2D_idx in zip(pt.image_ids, pt.point2D_idxs):
                fid.write(struct.pack("<ii", int(image_id), int(point2D_idx)))


def subset_sparse_model(original_sparse: Path, output_sparse: Path, available_names: set) -> dict:
    """Create a fully consistent COLMAP model containing training images only.

    The supplied HCM0181 images.bin has 371 registered cameras although only
    240 training files are present.  Merely removing image records leaves
    points3D tracks that reference missing image IDs and can make COLMAP's
    image_undistorter fail or create an inconsistent reconstruction.
    """
    cameras = read_cameras_binary(original_sparse / "cameras.bin")
    images = read_images_binary(original_sparse / "images.bin")
    points = read_points3D_binary(original_sparse / "points3D.bin")

    kept_images = {iid: im for iid, im in images.items() if im.name in available_names}
    found_names = {im.name for im in kept_images.values()}
    missing = available_names - found_names
    if missing:
        raise RuntimeError(
            f"{len(missing)} training files are absent from images.bin; "
            f"sample={sorted(missing)[:5]}"
        )
    kept_ids = set(kept_images)

    filtered_points: Dict[int, Point3D] = {}
    for pid, pt in points.items():
        mask = np.array([int(i) in kept_ids for i in pt.image_ids], dtype=bool)
        image_ids = pt.image_ids[mask]
        point2D_idxs = pt.point2D_idxs[mask]
        # A triangulated point needs at least two retained observations.
        if len(image_ids) < 2:
            continue
        filtered_points[pid] = Point3D(
            pt.id, pt.xyz, pt.rgb, pt.error, image_ids, point2D_idxs
        )

    valid_pids = set(filtered_points)
    cleaned_images = []
    for im in kept_images.values():
        pids = im.point3D_ids.copy()
        if len(pids):
            invalid = np.array([(int(pid) != -1 and int(pid) not in valid_pids) for pid in pids])
            pids[invalid] = -1
        cleaned_images.append(ColmapImage(
            im.id, im.qvec, im.tvec, im.camera_id, im.name, im.xys, pids
        ))

    output_sparse.mkdir(parents=True, exist_ok=True)
    write_cameras_binary(cameras.values(), output_sparse / "cameras.bin")
    write_images_binary(cleaned_images, output_sparse / "images.bin")
    write_points3D_binary(filtered_points.values(), output_sparse / "points3D.bin")
    stats = {
        "source_registered_images": len(images),
        "retained_training_images": len(cleaned_images),
        "source_points": len(points),
        "consistent_train_points": len(filtered_points),
    }
    print("[sparse-subset]", stats)
    return stats


def qvec2rotmat(qvec: Sequence[float]) -> np.ndarray:
    w, x, y, z = qvec
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)


def camera_center(qvec: Sequence[float], tvec: Sequence[float]) -> np.ndarray:
    R = qvec2rotmat(qvec)
    return -R.T @ np.asarray(tvec, dtype=np.float64)


# ---------------------------- Camera calibration ---------------------------

def camera_intrinsics(camera: ColmapCamera) -> Tuple[float, float, float, float]:
    p = camera.params
    if camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = p[:3]
        return float(f), float(f), float(cx), float(cy)
    if camera.model == "PINHOLE":
        fx, fy, cx, cy = p[:4]
        return float(fx), float(fy), float(cx), float(cy)
    if camera.model in {"SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}:
        f, cx, cy = p[:3]
        return float(f), float(f), float(cx), float(cy)
    if camera.model in {"OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"}:
        fx, fy, cx, cy = p[:4]
        return float(fx), float(fy), float(cx), float(cy)
    raise NotImplementedError(f"Unsupported camera model: {camera.model}")


def opencv_distortion(camera: ColmapCamera) -> Tuple[np.ndarray, bool]:
    p = camera.params
    if camera.model == "SIMPLE_RADIAL":
        return np.array([p[3], 0.0, 0.0, 0.0, 0.0], dtype=np.float64), False
    if camera.model == "RADIAL":
        return np.array([p[3], p[4], 0.0, 0.0, 0.0], dtype=np.float64), False
    if camera.model == "OPENCV":
        return np.array([p[4], p[5], p[6], p[7], 0.0], dtype=np.float64), False
    if camera.model == "FULL_OPENCV":
        return np.array(p[4:12], dtype=np.float64), False
    if camera.model == "SIMPLE_RADIAL_FISHEYE":
        return np.array([p[3], 0.0, 0.0, 0.0], dtype=np.float64), True
    if camera.model == "RADIAL_FISHEYE":
        return np.array([p[3], p[4], 0.0, 0.0], dtype=np.float64), True
    if camera.model == "OPENCV_FISHEYE":
        return np.array(p[4:8], dtype=np.float64), True
    if camera.model in {"PINHOLE", "SIMPLE_PINHOLE"}:
        return np.zeros(5, dtype=np.float64), False
    raise NotImplementedError(f"Distortion conversion not implemented for {camera.model}")


def K_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


class RedistortMapCache:
    def __init__(self):
        self._cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}

    def get(
        self,
        original_camera: ColmapCamera,
        undistorted_camera: ColmapCamera,
        out_fx: float,
        out_fy: float,
        out_cx: float,
        out_cy: float,
        out_w: int,
        out_h: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ufx, ufy, ucx, ucy = camera_intrinsics(undistorted_camera)
        key = (
            original_camera.model, tuple(np.round(original_camera.params, 12)),
            tuple(np.round([ufx, ufy, ucx, ucy], 12)), undistorted_camera.width,
            undistorted_camera.height, round(out_fx, 12), round(out_fy, 12),
            round(out_cx, 12), round(out_cy, 12), out_w, out_h,
        )
        if key in self._cache:
            return self._cache[key]

        Kd = K_matrix(out_fx, out_fy, out_cx, out_cy)
        Ku = K_matrix(ufx, ufy, ucx, ucy)
        dist, fisheye = opencv_distortion(original_camera)
        yy, xx = np.indices((out_h, out_w), dtype=np.float32)
        pts = np.stack((xx, yy), axis=-1).reshape(-1, 1, 2)
        if fisheye:
            mapped = cv2.fisheye.undistortPoints(pts, Kd, dist[:4], R=np.eye(3), P=Ku)
        else:
            mapped = cv2.undistortPoints(pts, Kd, dist, R=None, P=Ku)
        map_x = mapped[:, 0, 0].reshape(out_h, out_w).astype(np.float32)
        map_y = mapped[:, 0, 1].reshape(out_h, out_w).astype(np.float32)
        self._cache[key] = (map_x, map_y)
        return map_x, map_y


def redistort_render(
    undistorted_rgb: np.ndarray,
    original_camera: ColmapCamera,
    undistorted_camera: ColmapCamera,
    row: dict,
    cache: RedistortMapCache,
) -> np.ndarray:
    out_w, out_h = int(float(row["width"])), int(float(row["height"]))
    out_fx, out_fy = float(row["fx"]), float(row["fy"])
    out_cx, out_cy = float(row["cx"]), float(row["cy"])
    map_x, map_y = cache.get(
        original_camera, undistorted_camera,
        out_fx, out_fy, out_cx, out_cy, out_w, out_h,
    )
    return cv2.remap(
        undistorted_rgb, map_x, map_y,
        interpolation=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


# ---------------------------- Dataset preparation --------------------------

class CommandFailed(RuntimeError):
    def __init__(self, cmd: Sequence[str], returncode: int, tail: str):
        self.cmd = list(map(str, cmd))
        self.returncode = int(returncode)
        self.tail = tail
        super().__init__(
            f"Command failed with exit code {returncode}: {' '.join(self.cmd)}\n"
            f"Last output lines:\n{tail}"
        )


def run_command(
    cmd: Sequence[str], cwd: Optional[Path] = None, env: Optional[dict] = None,
    log_path: Optional[Path] = None,
) -> None:
    """Stream a command to the notebook and retain a diagnostic tail/log."""
    cmd = list(map(str, cmd))
    print("$", " ".join(cmd), flush=True)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd, cwd=str(cwd) if cwd else None, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, errors="replace",
    )
    tail_lines: List[str] = []
    log_file = log_path.open("a", encoding="utf-8") if log_path else None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if log_file:
                log_file.write(line)
                log_file.flush()
            tail_lines.append(line.rstrip("\n"))
            if len(tail_lines) > 200:
                tail_lines.pop(0)
    finally:
        if log_file:
            log_file.close()
    returncode = proc.wait()
    if returncode != 0:
        raise CommandFailed(cmd, returncode, "\n".join(tail_lines))


def write_filtered_ply(
    train_sparse: Path,
    filtered_ply: Path,
    track_length_min: int,
    radius_multiplier: float,
    point_error_max: float,
    min_points: int = 40_000,
) -> dict:
    from plyfile import PlyData, PlyElement

    points = read_points3D_binary(train_sparse / "points3D.bin")
    images = read_images_binary(train_sparse / "images.bin")
    centers = np.array([camera_center(im.qvec, im.tvec) for im in images.values()], dtype=np.float64)
    center = centers.mean(axis=0)
    cam_radius = np.linalg.norm(centers - center, axis=1).max()

    candidates = [
        p for p in points.values()
        if len(p.image_ids) >= track_length_min and p.error <= point_error_max
    ]
    xyz = np.array([p.xyz for p in candidates], dtype=np.float64)
    dist = np.linalg.norm(xyz - center, axis=1)
    keep = dist <= radius_multiplier * cam_radius
    selected = [p for p, flag in zip(candidates, keep) if flag]
    if len(selected) < min_points:
        print(f"[warn] point filter retained only {len(selected)} points; using all track-filtered points")
        selected = candidates

    xyz = np.asarray([p.xyz for p in selected], dtype=np.float32)
    rgb = np.asarray([p.rgb for p in selected], dtype=np.uint8)
    normals = np.zeros_like(xyz, dtype=np.float32)
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"),
             ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(len(xyz), dtype=dtype)
    packed = np.concatenate((xyz, normals, rgb.astype(np.float32)), axis=1)
    arr[:] = [tuple(v) for v in packed]
    filtered_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(filtered_ply))
    stats = {
        "total_points": len(points),
        "track_filtered": len(candidates),
        "retained": len(selected),
        "camera_radius": float(cam_radius),
        "radius_multiplier": float(radius_multiplier),
        "track_length_min": int(track_length_min),
        "point_error_max": float(point_error_max),
    }
    print("[point-filter]", stats)
    return stats


def prepare_scene(
    raw_scene: Path,
    prepared_scene: Path,
    gs_repo: Path,
    filter_points: bool,
    track_length_min: int,
    radius_multiplier: float,
    point_error_max: float,
) -> Path:
    done = prepared_scene / ".var_prepare_complete"
    prep_meta_path = prepared_scene / "var_prepare_meta.json"
    requested_meta = {
        "raw_scene": str(raw_scene.resolve()),
        "filter_points": bool(filter_points),
        "track_length_min": int(track_length_min),
        "radius_multiplier": float(radius_multiplier),
        "point_error_max": float(point_error_max),
    }
    if (done.exists() and prep_meta_path.exists()
            and (prepared_scene / "sparse" / "0" / "cameras.bin").exists()):
        previous_meta = json.loads(prep_meta_path.read_text())
        if previous_meta == requested_meta:
            print(f"[{raw_scene.name}] preparation already complete with matching config")
            return prepared_scene
        print(f"[{raw_scene.name}] preparation config changed; rebuilding")

    train_dir = raw_scene / "train"
    input_images = train_dir / "images"
    original_sparse = train_dir / "sparse" / "0"
    if not input_images.is_dir() or not original_sparse.is_dir():
        raise FileNotFoundError(f"Invalid scene structure: {raw_scene}")

    if prepared_scene.exists():
        shutil.rmtree(prepared_scene)
    (prepared_scene / "distorted" / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    shutil.copytree(input_images, prepared_scene / "input")

    # Some VAR scenes contain train, test, and additional registered poses in
    # images.bin. Build a consistent training-only sparse model before COLMAP
    # undistortion; points3D tracks are filtered as well.
    available = {p.name for p in (prepared_scene / "input").iterdir() if p.is_file()}
    subset_stats = subset_sparse_model(
        original_sparse, prepared_scene / "distorted" / "sparse" / "0", available
    )
    (prepared_scene / "sparse_subset_stats.json").write_text(json.dumps(subset_stats, indent=2))

    run_command([sys.executable, "convert.py", "-s", prepared_scene, "--skip_matching"], cwd=gs_repo)

    if filter_points:
        stats = write_filtered_ply(
            prepared_scene / "distorted" / "sparse" / "0",
            prepared_scene / "sparse" / "0" / "points3D.ply",
            track_length_min,
            radius_multiplier,
            point_error_max,
        )
        (prepared_scene / "point_filter_stats.json").write_text(json.dumps(stats, indent=2))

    prep_meta_path.write_text(json.dumps(requested_meta, indent=2))
    done.write_text("ok\n")
    print(f"[{raw_scene.name}] prepared with {len(available)} training images")
    return prepared_scene


# ---------------------------- Training -------------------------------------

@dataclass
class TrainConfig:
    iterations: int = 30_000
    data_device: str = "cpu"
    lambda_dssim: float = 0.3
    densification_interval: int = 200
    densify_grad_threshold: float = 0.0002
    msa_enabled: bool = True
    msa_max_fold: int = 5
    msa_split_phi: float = 1.6
    msa_clone_offset: float = 0.25
    msa_max_points: int = 1_100_000
    antialiasing: bool = True
    resolution: int = 1
    allow_half_resolution_fallback: bool = True
    checkpoint_every: int = 1000
    save_every: int = 5000


def checkpoint_iteration(path: Path) -> Optional[int]:
    """Return the integer in chkpnt<iteration>.pth, or None for unrelated files."""
    match = re.fullmatch(r"chkpnt(\d+)\.pth", path.name)
    return int(match.group(1)) if match else None


def latest_checkpoint(model_dir: Path, before_iteration: Optional[int] = None) -> Optional[Path]:
    """Find the newest valid persistent GraphDeco checkpoint."""
    checkpoints = []
    for p in model_dir.glob("chkpnt*.pth"):
        iteration = checkpoint_iteration(p)
        if iteration is None:
            continue
        if before_iteration is None or iteration < before_iteration:
            checkpoints.append((iteration, p))
    if not checkpoints:
        return None
    iteration, path = max(checkpoints, key=lambda item: item[0])
    print(f"[resume] newest checkpoint: iteration={iteration}, path={path}")
    return path


def scheduled_iterations(final_iteration: int, every: int, mandatory: Sequence[int] = ()) -> List[int]:
    """Create an ordered checkpoint/save schedule ending at final_iteration."""
    if final_iteration <= 0:
        raise ValueError("final_iteration must be positive")
    if every <= 0:
        raise ValueError("checkpoint/save interval must be positive")
    values = set(range(every, final_iteration + 1, every))
    values.update(int(x) for x in mandatory if 0 < int(x) <= final_iteration)
    values.add(final_iteration)
    return sorted(values)


def train_scene(gs_repo: Path, prepared_scene: Path, model_dir: Path, cfg: TrainConfig) -> dict:
    """Train one scene with Drive-persistent checkpoints and automatic resume.

    The model_dir should point to Google Drive. GraphDeco writes chkpnt*.pth
    directly there, so a Colab disconnect does not erase the newest completed
    checkpoint. On the next run, --start_checkpoint is populated automatically.
    """
    final_ply = model_dir / "point_cloud" / f"iteration_{cfg.iterations}" / "point_cloud.ply"
    meta_path = model_dir / "var_training_meta.json"
    state_path = model_dir / "var_training_state.json"

    desired = asdict(cfg)
    if final_ply.exists():
        if not meta_path.exists():
            raise RuntimeError(
                f"{model_dir} contains a final model without var_training_meta.json. "
                "Use a new --experiment-name or --clean-experiment."
            )
        previous = json.loads(meta_path.read_text())
        mismatched = {k: (previous.get(k), v) for k, v in desired.items() if previous.get(k) != v}
        if mismatched:
            raise RuntimeError(
                f"Existing model config differs from requested config: {mismatched}. "
                "Use a new --experiment-name or --clean-experiment."
            )
        print(f"[{prepared_scene.name}] model already trained with matching config")
        return previous

    model_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Persist the selected resolution. This is important after an OOM fallback:
    # a later Colab session must continue with the same resolution.
    resolution_used = cfg.resolution
    if state_path.exists():
        previous_state = json.loads(state_path.read_text())
        previous_cfg = previous_state.get("config", {})
        mismatched = {
            k: (previous_cfg.get(k), v)
            for k, v in desired.items()
            if previous_cfg.get(k) != v
        }
        if mismatched:
            raise RuntimeError(
                f"Existing resumable checkpoint config differs: {mismatched}. "
                "Use a new --experiment-name or --clean-experiment."
            )
        resolution_used = int(previous_state.get("resolution_used", cfg.resolution))

    checkpoint_iterations = scheduled_iterations(
        cfg.iterations, cfg.checkpoint_every, mandatory=(15000,)
    )
    save_iterations = scheduled_iterations(
        cfg.iterations, cfg.save_every, mandatory=(15000,)
    )

    def write_state(status: str, **extra) -> None:
        payload = {
            "status": status,
            "config": desired,
            "resolution_used": int(resolution_used),
            "latest_checkpoint": (
                str(latest_checkpoint(model_dir, before_iteration=cfg.iterations))
                if model_dir.exists() else None
            ),
            "updated_at_unix": time.time(),
            **extra,
        }
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(state_path)

    def command(resolution: int, resume: bool) -> List[str]:
        cmd = [
            sys.executable, "train.py",
            "-s", str(prepared_scene),
            "-m", str(model_dir),
            "--iterations", str(cfg.iterations),
            "--data_device", cfg.data_device,
            "--resolution", str(resolution),
            "--lambda_dssim", str(cfg.lambda_dssim),
            "--densification_interval", str(cfg.densification_interval),
            "--densify_grad_threshold", str(cfg.densify_grad_threshold),
            "--msa_max_fold", str(cfg.msa_max_fold),
            "--msa_split_phi", str(cfg.msa_split_phi),
            "--msa_clone_offset", str(cfg.msa_clone_offset),
            "--msa_max_points", str(cfg.msa_max_points),
            "--save_iterations", *[str(x) for x in save_iterations],
            "--checkpoint_iterations", *[str(x) for x in checkpoint_iterations],
            "--disable_viewer",
        ]
        if cfg.msa_enabled:
            cmd.append("--msa_enabled")
        if cfg.antialiasing:
            cmd.append("--antialiasing")

        ckpt = latest_checkpoint(model_dir, before_iteration=cfg.iterations) if resume else None
        if ckpt is not None:
            cmd += ["--start_checkpoint", str(ckpt)]
            print(f"[resume] continuing {prepared_scene.name} from {ckpt.name}")
        else:
            print(f"[resume] no checkpoint found for {prepared_scene.name}; starting from iteration 0")
        return cmd

    t0 = time.time()
    write_state("running")
    try:
        run_command(
            command(resolution_used, resume=True),
            cwd=gs_repo,
            env=env,
            log_path=model_dir / "train.log",
        )
    except CommandFailed as exc:
        # Preserve every existing checkpoint. Never delete the persistent Drive
        # directory on a normal crash/disconnect.
        write_state(
            "interrupted",
            returncode=exc.returncode,
            error_tail=exc.tail[-12000:],
        )
        is_oom = "out of memory" in exc.tail.lower() or "cuda out of memory" in exc.tail.lower()
        if not is_oom or not cfg.allow_half_resolution_fallback or resolution_used != 1:
            raise

        # Full-resolution checkpoints are preserved in an archive folder.
        # Half-resolution training then gets a clean active directory and its
        # own resumable state.
        stamp = time.strftime("%Y%m%d_%H%M%S")
        archive = model_dir.parent / f"{model_dir.name}_fullres_oom_{stamp}"
        print(f"[CUDA OOM] preserving full-resolution attempt at: {archive}")
        if archive.exists():
            shutil.rmtree(archive)
        model_dir.rename(archive)
        model_dir.mkdir(parents=True, exist_ok=True)
        meta_path = model_dir / "var_training_meta.json"
        state_path = model_dir / "var_training_state.json"
        resolution_used = 2
        write_state("running_after_oom_fallback", archived_fullres=str(archive))

        run_command(
            command(resolution_used, resume=True),
            cwd=gs_repo,
            env=env,
            log_path=model_dir / "train.log",
        )

    if not final_ply.exists():
        write_state("interrupted_after_command", reason=f"missing {final_ply}")
        raise FileNotFoundError(f"Training ended without {final_ply}")

    meta = {
        **desired,
        "resolution_used": resolution_used,
        "elapsed_minutes": (time.time() - t0) / 60.0,
        "final_ply": str(final_ply),
        "checkpoint_schedule": checkpoint_iterations,
        "save_schedule": save_iterations,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_state("complete", final_ply=str(final_ply))
    return meta


# ---------------------------- Rendering ------------------------------------

def install_gs_imports(gs_repo: Path):
    if str(gs_repo) not in sys.path:
        sys.path.insert(0, str(gs_repo))
    import torch
    from argparse import ArgumentParser
    from arguments import PipelineParams
    from gaussian_renderer import render
    from scene import GaussianModel
    from scene.cameras import Camera
    from utils.graphics_utils import focal2fov
    return torch, ArgumentParser, PipelineParams, render, GaussianModel, Camera, focal2fov


def custom_projection_matrix(
    torch_module,
    znear: float, zfar: float,
    fx: float, fy: float, cx: float, cy: float,
    width: int, height: int,
):
    # Same convention as GraphDeco getProjectionMatrix, generalized to an
    # off-centre principal point.
    # GraphDeco maps NDC to pixels with ((ndc + 1) * size - 1) / 2.
    # These terms preserve its half-pixel convention while adding the exact
    # off-centre principal point supplied by COLMAP.
    P = torch_module.zeros((4, 4), dtype=torch_module.float32)
    P[0, 0] = 2.0 * fx / float(width)
    P[1, 1] = 2.0 * fy / float(height)
    P[0, 2] = 2.0 * cx / float(width) - 1.0
    P[1, 2] = 2.0 * cy / float(height) - 1.0
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def build_render_camera(
    deps,
    qvec: np.ndarray,
    tvec: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    width: int, height: int,
    image_name: str,
    uid: int,
):
    torch, _, _, _, _, Camera, focal2fov = deps
    R_for_graphdeco = qvec2rotmat(qvec).T
    blank = Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8), mode="RGB")
    cam = Camera(
        resolution=(width, height), colmap_id=uid,
        R=R_for_graphdeco, T=tvec,
        FoVx=focal2fov(fx, width), FoVy=focal2fov(fy, height),
        depth_params=None, image=blank, invdepthmap=None,
        image_name=image_name, uid=uid, data_device="cpu",
    )
    P = custom_projection_matrix(torch, cam.znear, cam.zfar, fx, fy, cx, cy, width, height)
    cam.projection_matrix = P.transpose(0, 1).cuda()
    cam.full_proj_transform = (
        cam.world_view_transform.unsqueeze(0)
        .bmm(cam.projection_matrix.unsqueeze(0))
        .squeeze(0)
    )
    return cam


def circular_samples(M: int = 6, radius: float = 0.38, peripheral_weight: float = 1.10):
    if M <= 1:
        return [(0.0, 0.0, 1.0)]
    samples = [(0.0, 0.0, 1.0)]
    for i in range(M - 1):
        angle = 2.0 * math.pi * i / (M - 1)
        samples.append((radius * math.cos(angle), radius * math.sin(angle), peripheral_weight))
    total = sum(s[2] for s in samples)
    return [(dx, dy, w / total) for dx, dy, w in samples]


def render_weighted(
    deps,
    gaussians,
    pipe,
    background,
    row: dict,
    undist_cam: ColmapCamera,
    samples: int,
    radius: float,
):
    torch, _, _, render, _, _, _ = deps
    fx, fy, cx, cy = camera_intrinsics(undist_cam)
    width, height = undist_cam.width, undist_cam.height
    qvec = np.array([float(row[k]) for k in ("qw", "qx", "qy", "qz")], dtype=np.float64)
    tvec = np.array([float(row[k]) for k in ("tx", "ty", "tz")], dtype=np.float64)

    accum = torch.zeros((3, height, width), dtype=torch.float32, device="cuda")
    for sample_id, (dx, dy, weight) in enumerate(circular_samples(samples, radius)):
        # Sampling G(p + delta) is equivalent to shifting the projected mean
        # by -delta, hence the principal point is shifted by -delta.
        cam = build_render_camera(
            deps, qvec, tvec, fx, fy, cx - dx, cy - dy,
            width, height, row["image_name"], sample_id,
        )
        rendered = render(cam, gaussians, pipe, background)["render"]
        accum.add_(rendered, alpha=float(weight))
    return accum.clamp(0, 1)


def save_submission_image(rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        # torchvision.save_image uses Pillow defaults (often quality=75), which
        # needlessly lowers PSNR/SSIM. Use maximum-quality 4:4:4 JPEG.
        image.save(path, format="JPEG", quality=100, subsampling=0, optimize=False)
    elif suffix == ".png":
        image.save(path, format="PNG", compress_level=1)
    else:
        # Preserve the exact filename while using lossless PNG bytes. PIL/OpenCV
        # decoders identify the format from the file header.
        image.save(path, format="PNG", compress_level=1)



def _intrinsic_distance(camera: ColmapCamera, row: dict) -> float:
    """Match a test row to the closest original COLMAP camera calibration."""
    fx, fy, cx, cy = camera_intrinsics(camera)
    rw, rh = float(row["width"]), float(row["height"])
    rfx, rfy = float(row["fx"]), float(row["fy"])
    rcx, rcy = float(row["cx"]), float(row["cy"])
    terms = [
        abs(camera.width - rw) / max(rw, 1.0),
        abs(camera.height - rh) / max(rh, 1.0),
        abs(fx - rfx) / max(abs(rfx), 1.0),
        abs(fy - rfy) / max(abs(rfy), 1.0),
        abs(cx - rcx) / max(rw, 1.0),
        abs(cy - rcy) / max(rh, 1.0),
    ]
    return float(sum(terms))


def map_original_to_undistorted_cameras(
    raw_scene: Path,
    prepared_scene: Path,
) -> Dict[int, int]:
    """Map original camera IDs to COLMAP-undistorted camera IDs by image names.

    Most VAR scenes use one camera, but this also handles scenes with multiple
    intrinsics by following the camera IDs attached to the same training image
    before and after COLMAP image_undistorter.
    """
    original_images = read_images_binary(raw_scene / "train" / "sparse" / "0" / "images.bin")
    undist_images = read_images_binary(prepared_scene / "sparse" / "0" / "images.bin")
    orig_by_name = {im.name: im for im in original_images.values()}
    votes: Dict[int, Dict[int, int]] = {}
    for uim in undist_images.values():
        oim = orig_by_name.get(uim.name)
        if oim is None:
            continue
        votes.setdefault(oim.camera_id, {})[uim.camera_id] = (
            votes.setdefault(oim.camera_id, {}).get(uim.camera_id, 0) + 1
        )
    mapping: Dict[int, int] = {}
    for original_id, counts in votes.items():
        mapping[original_id] = max(counts.items(), key=lambda kv: kv[1])[0]
    return mapping


def select_camera_pair(
    row: dict,
    original_cameras: Dict[int, ColmapCamera],
    undistorted_cameras: Dict[int, ColmapCamera],
    camera_mapping: Dict[int, int],
) -> Tuple[ColmapCamera, ColmapCamera]:
    original = min(original_cameras.values(), key=lambda c: _intrinsic_distance(c, row))
    mapped_id = camera_mapping.get(original.id)
    if mapped_id is not None and mapped_id in undistorted_cameras:
        return original, undistorted_cameras[mapped_id]
    # Safe fallback for unusual COLMAP outputs: choose the undistorted camera
    # with closest normalized focal length and aspect ratio.
    ofx, ofy, _, _ = camera_intrinsics(original)
    target = np.array([
        ofx / max(original.width, 1),
        ofy / max(original.height, 1),
        original.width / max(original.height, 1),
    ])
    def score(cam: ColmapCamera) -> float:
        fx, fy, _, _ = camera_intrinsics(cam)
        vec = np.array([
            fx / max(cam.width, 1), fy / max(cam.height, 1),
            cam.width / max(cam.height, 1),
        ])
        return float(np.linalg.norm(vec - target))
    return original, min(undistorted_cameras.values(), key=score)


def render_scene(
    gs_repo: Path,
    raw_scene: Path,
    prepared_scene: Path,
    model_dir: Path,
    submission_dir: Path,
    iteration: int,
    weighted_samples: int,
    sample_radius: float,
    redistort_output: bool,
) -> None:
    deps = install_gs_imports(gs_repo)
    torch, ArgumentParser, PipelineParams, _, GaussianModel, _, _ = deps

    test_csv = raw_scene / "test" / "test_poses.csv"
    rows = list(csv.DictReader(test_csv.open(newline="", encoding="utf-8-sig")))
    if not rows:
        raise RuntimeError(f"{test_csv} has no target poses")
    expected = {row["image_name"] for row in rows}
    submission_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in submission_dir.iterdir() if p.is_file()}
    if expected == existing:
        print(f"[{raw_scene.name}] all {len(rows)} images already rendered")
        return

    original_cameras = read_cameras_binary(raw_scene / "train" / "sparse" / "0" / "cameras.bin")
    undistorted_cameras = read_cameras_binary(prepared_scene / "sparse" / "0" / "cameras.bin")
    camera_mapping = map_original_to_undistorted_cameras(raw_scene, prepared_scene)

    ply = model_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    if not ply.exists():
        raise FileNotFoundError(ply)
    gaussians = GaussianModel(3)
    gaussians.load_ply(str(ply))
    parser = ArgumentParser(add_help=False)
    pipe = PipelineParams(parser)
    pipe.antialiasing = True
    background = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    warp_cache = RedistortMapCache()

    with torch.no_grad():
        for idx, row in enumerate(rows):
            out_path = submission_dir / row["image_name"]
            if out_path.exists():
                continue
            original_camera, undistorted_camera = select_camera_pair(
                row, original_cameras, undistorted_cameras, camera_mapping
            )
            tensor = render_weighted(
                deps, gaussians, pipe, background, row, undistorted_camera,
                samples=weighted_samples, radius=sample_radius,
            )
            undist_rgb = (
                tensor.mul(255.0).add(0.5).clamp(0, 255)
                .byte().permute(1, 2, 0).cpu().numpy()
            )
            if redistort_output:
                final_rgb = redistort_render(
                    undist_rgb, original_camera, undistorted_camera, row, warp_cache
                )
            else:
                out_w, out_h = int(float(row["width"])), int(float(row["height"]))
                final_rgb = cv2.resize(
                    undist_rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4
                )
            save_submission_image(final_rgb, out_path)
            if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
                print(f"[{raw_scene.name}] rendered {idx + 1}/{len(rows)}")

    actual = {p.name for p in submission_dir.iterdir() if p.is_file()}
    if actual != expected:
        raise RuntimeError(
            f"[{raw_scene.name}] output mismatch: missing={sorted(expected-actual)[:5]}, "
            f"extra={sorted(actual-expected)[:5]}"
        )


# ---------------------------- Evaluation and ZIP ---------------------------

def is_scene_directory(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "train" / "images").is_dir()
        and (path / "train" / "sparse" / "0" / "cameras.bin").is_file()
        and (path / "train" / "sparse" / "0" / "images.bin").is_file()
        and (path / "train" / "sparse" / "0" / "points3D.bin").is_file()
        and (path / "test" / "test_poses.csv").is_file()
    )


def resolve_dataset_root(path: Path) -> Path:
    """Accept either public_test itself or its parent wrapper directory."""
    path = path.resolve()
    if any(is_scene_directory(p) for p in path.iterdir() if p.is_dir()):
        return path
    candidates = [
        p for p in path.iterdir()
        if p.is_dir() and any(is_scene_directory(c) for c in p.iterdir() if c.is_dir())
    ]
    preferred = [p for p in candidates if p.name.lower() in {"public_test", "public_set", "private_test", "private_set1"}]
    if len(preferred) == 1:
        return preferred[0]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        f"Cannot identify scene root under {path}. Expected scene folders containing "
        "train/images, train/sparse/0 and test/test_poses.csv."
    )


def discover_scenes(dataset_root: Path, scene_names: Optional[Sequence[str]] = None) -> List[Path]:
    root = resolve_dataset_root(dataset_root)
    allowed = set(scene_names or [])
    scenes = []
    for path in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if path.name.startswith(".") or path.name == "__MACOSX":
            continue
        if not is_scene_directory(path):
            if path.is_dir():
                print(f"[skip] not a valid VAR scene: {path}")
            continue
        if allowed and path.name not in allowed:
            continue
        scenes.append(path)
    missing = allowed - {p.name for p in scenes}
    if missing:
        raise RuntimeError(f"Requested scene names not found: {sorted(missing)}")
    return scenes


def validate_scene_outputs(raw_scene: Path, out_dir: Path) -> None:
    rows = list(csv.DictReader((raw_scene / "test" / "test_poses.csv").open(newline="", encoding="utf-8-sig")))
    expected = {r["image_name"]: (int(float(r["width"])), int(float(r["height"]))) for r in rows}
    actual = {p.name for p in out_dir.iterdir() if p.is_file()} if out_dir.is_dir() else set()
    if set(expected) != actual:
        raise RuntimeError(
            f"{raw_scene.name}: expected {len(expected)} files, got {len(actual)}; "
            f"missing={sorted(set(expected)-actual)[:5]}, extra={sorted(actual-set(expected))[:5]}"
        )
    for name, size in expected.items():
        with Image.open(out_dir / name) as im:
            if im.size != size:
                raise RuntimeError(f"{raw_scene.name}/{name}: size {im.size}, expected {size}")
            if im.mode not in {"RGB", "RGBA"}:
                raise RuntimeError(f"{raw_scene.name}/{name}: unexpected image mode {im.mode}")


def build_submission_zip(scenes: Sequence[Path], submission_root: Path, out_zip: Path) -> None:
    if not scenes:
        raise RuntimeError("No scenes to archive")
    for scene in scenes:
        validate_scene_outputs(scene, submission_root / scene.name)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for scene in scenes:
            for image_path in sorted((submission_root / scene.name).iterdir()):
                if image_path.is_file():
                    zf.write(image_path, arcname=f"{scene.name}/{image_path.name}")
    print(f"[zip] {out_zip} ({out_zip.stat().st_size / 1024**2:.1f} MB), scenes={len(scenes)}")


def evaluate_scenes(
    scenes: Sequence[Path],
    submission_root: Path,
    report_path: Path,
    psnr_max: float = 50.0,
) -> dict:
    try:
        import torch
        import lpips
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    except ImportError as exc:
        raise RuntimeError(f"Install evaluation dependencies first: {exc}") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    records = []
    for scene in scenes:
        gt_dir = scene / "test" / "images"
        pred_dir = submission_root / scene.name
        if not gt_dir.is_dir():
            print(f"[eval-skip] no ground truth: {scene.name}")
            continue
        vals = {"lpips": [], "ssim": [], "psnr": []}
        rows = list(csv.DictReader((scene / "test" / "test_poses.csv").open(newline="", encoding="utf-8-sig")))
        for row in rows:
            name = row["image_name"]
            gt_path = gt_dir / name
            pred_path = pred_dir / name
            if not gt_path.exists() or not pred_path.exists():
                continue
            gt = np.array(Image.open(gt_path).convert("RGB"), dtype=np.uint8)
            pred = np.array(Image.open(pred_path).convert("RGB"), dtype=np.uint8)
            if pred.shape != gt.shape:
                raise RuntimeError(f"Shape mismatch {scene.name}/{name}: {pred.shape} vs {gt.shape}")
            vals["ssim"].append(structural_similarity(gt, pred, channel_axis=2, data_range=255))
            vals["psnr"].append(peak_signal_noise_ratio(gt, pred, data_range=255))
            gt_t = torch.from_numpy(gt).permute(2, 0, 1).float().to(device) / 127.5 - 1.0
            pr_t = torch.from_numpy(pred).permute(2, 0, 1).float().to(device) / 127.5 - 1.0
            vals["lpips"].append(float(lpips_model(gt_t[None], pr_t[None]).item()))
        if vals["lpips"]:
            rec = {"scene": scene.name, "num_images": len(vals["lpips"])}
            rec.update({k: float(np.mean(v)) for k, v in vals.items()})
            rec["score"] = 100.0 * (
                0.4 * (1.0 - rec["lpips"])
                + 0.3 * rec["ssim"]
                + 0.3 * min(rec["psnr"] / psnr_max, 1.0)
            )
            records.append(rec)
            print("[eval]", rec)
    summary = {"scenes": records, "psnr_max": psnr_max}
    if records:
        summary["average"] = {
            k: float(np.mean([r[k] for r in records]))
            for k in ("lpips", "ssim", "psnr", "score")
        }
        print("[eval-average]", summary["average"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_run_manifest(
    path: Path,
    dataset_root: Path,
    scenes: Sequence[Path],
    cfg: TrainConfig,
    args: argparse.Namespace,
) -> None:
    payload = {
        "dataset_root": str(dataset_root),
        "scenes": [p.name for p in scenes],
        "training": asdict(cfg),
        "weighted_samples": args.weighted_samples,
        "sample_radius": args.sample_radius,
        "redistort_output": not args.no_redistort,
        "point_filter": args.point_filter,
        "mode": args.mode,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------- Orchestration --------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train/render every VAR scene directly under a public_test-style folder."
    )
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="Folder containing scene folders directly, e.g. public_test/")
    p.add_argument("--gs-repo", type=Path, required=True)
    p.add_argument("--work-root", type=Path, default=Path("/content/var_public_work"),
                   help="Local scratch/prepared-data root; safe to rebuild after Colab restart")
    p.add_argument("--checkpoint-root", type=Path, default=None,
                   help="Persistent root for model checkpoints, preferably Google Drive")
    p.add_argument("--results-root", type=Path, default=None,
                   help="Persistent root for submission images, metrics, manifests and ZIP results")
    p.add_argument("--experiment-name", default="msa_full")
    p.add_argument("--clean-experiment", action="store_true")
    p.add_argument("--scene-names", nargs="*", default=None,
                   help="Optional exact scene names; omitted means all valid folders")
    p.add_argument("--mode", choices=["baseline", "msa_density", "msa_full"], default="msa_full")
    p.add_argument("--iterations", type=int, default=30000)
    p.add_argument("--checkpoint-every", type=int, default=1000,
                   help="Write resumable chkpnt*.pth every N iterations")
    p.add_argument("--save-every", type=int, default=5000,
                   help="Write point_cloud/iteration_* every N iterations")
    p.add_argument("--lambda-dssim", type=float, default=None,
                   help="Default: 0.2 baseline, 0.3 MSA modes")
    p.add_argument("--msa-max-fold", type=int, default=5)
    p.add_argument("--msa-max-points", type=int, default=1100000)
    p.add_argument("--weighted-samples", type=int, default=None,
                   help="Default: 1 baseline/density, 6 msa_full")
    p.add_argument("--sample-radius", type=float, default=0.38)
    p.add_argument("--point-filter", action="store_true",
                   help="Conservative initialization filter; keep off for the first baseline")
    p.add_argument("--track-length-min", type=int, default=3)
    p.add_argument("--radius-multiplier", type=float, default=4.0)
    p.add_argument("--point-error-max", type=float, default=3.0)
    p.add_argument("--no-redistort", action="store_true",
                   help="Debug only: do not warp PINHOLE render back to original camera geometry")
    p.add_argument("--no-half-res-fallback", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--psnr-max", type=float, default=50.0)
    p.add_argument("--zip", type=Path, default=None)
    p.add_argument("--continue-on-error", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_dataset_root(args.dataset_root)
    gs_repo = args.gs_repo.resolve()
    work_root = args.work_root.resolve()
    experiment_name = args.experiment_name.strip().replace("/", "_").replace("\\", "_")
    if not experiment_name:
        raise ValueError("--experiment-name must not be empty")

    mode_msa = args.mode in {"msa_density", "msa_full"}
    default_samples = 6 if args.mode == "msa_full" else 1
    args.weighted_samples = default_samples if args.weighted_samples is None else args.weighted_samples
    lambda_dssim = (0.3 if mode_msa else 0.2) if args.lambda_dssim is None else args.lambda_dssim

    prepared_root = work_root / "prepared"

    # Checkpoints and results are deliberately separated. prepared_root may be
    # local /content scratch, while checkpoint_root/results_root should be Drive.
    checkpoint_base = (
        args.checkpoint_root.resolve()
        if args.checkpoint_root is not None
        else (work_root / "experiments").resolve()
    )
    results_base = (
        args.results_root.resolve()
        if args.results_root is not None
        else (work_root / "experiments").resolve()
    )
    checkpoint_experiment_root = checkpoint_base / experiment_name
    results_experiment_root = results_base / experiment_name
    model_root = checkpoint_experiment_root / "models"
    submission_root = results_experiment_root / "submission"

    if args.clean_experiment:
        for target in {checkpoint_experiment_root, results_experiment_root}:
            if target.exists():
                print(f"[clean] removing {target}")
                shutil.rmtree(target)

    for pth in (
        prepared_root, model_root, submission_root,
        checkpoint_experiment_root, results_experiment_root,
    ):
        pth.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(
        iterations=args.iterations,
        lambda_dssim=lambda_dssim,
        msa_enabled=mode_msa,
        msa_max_fold=args.msa_max_fold,
        msa_max_points=args.msa_max_points,
        allow_half_resolution_fallback=not args.no_half_res_fallback,
        checkpoint_every=args.checkpoint_every,
        save_every=args.save_every,
    )
    scenes = discover_scenes(dataset_root, args.scene_names)
    if not scenes:
        raise RuntimeError(f"No valid scenes discovered under {dataset_root}")
    print("[dataset]", dataset_root)
    print("[scenes]", [p.name for p in scenes])
    write_run_manifest(results_experiment_root / "run_manifest.json", dataset_root, scenes, cfg, args)

    failures = []
    for raw_scene in scenes:
        scene = raw_scene.name
        t0 = time.time()
        try:
            prepared = prepare_scene(
                raw_scene, prepared_root / scene, gs_repo,
                filter_points=args.point_filter,
                track_length_min=args.track_length_min,
                radius_multiplier=args.radius_multiplier,
                point_error_max=args.point_error_max,
            )
            model_dir = model_root / scene
            train_scene(gs_repo, prepared, model_dir, cfg)
            render_scene(
                gs_repo, raw_scene, prepared, model_dir,
                submission_root / scene,
                iteration=args.iterations,
                weighted_samples=args.weighted_samples,
                sample_radius=args.sample_radius,
                redistort_output=not args.no_redistort,
            )
            print(f"[{scene}] COMPLETE in {(time.time()-t0)/60:.1f} min")
        except Exception as exc:
            failures.append((scene, repr(exc)))
            print(f"[{scene}] FAILED: {exc}")
            if not args.continue_on_error:
                break

    if failures:
        (results_experiment_root / "failures.json").write_text(json.dumps(failures, indent=2))
        print("Failures:")
        for scene, error in failures:
            print(" -", scene, error)
        if not args.continue_on_error:
            raise SystemExit(2)

    successful = [s for s in scenes if (submission_root / s.name).is_dir()]
    for scene in successful:
        validate_scene_outputs(scene, submission_root / scene.name)
    if args.evaluate:
        evaluate_scenes(
            successful, submission_root,
            results_experiment_root / "metrics.json", psnr_max=args.psnr_max,
        )
    if args.zip:
        if len(successful) != len(scenes):
            raise RuntimeError("Refusing to create ZIP because some scenes failed")
        build_submission_zip(scenes, submission_root, args.zip.resolve())


if __name__ == "__main__":
    main()
