"""View-direction (orientation) OOD analysis: train vs test cameras, all 13 scenes.

Companion to the position-based interpolation/extrapolation check (EDA_FINDINGS §5).
That check found 0% of test cameras fall outside the train camera bbox (position =
interpolation). This script asks the *orientation* question: does a test camera look
along a viewing angle the train set never covered (e.g. straight-down while train only
looks oblique)? In-distribution position does not guarantee in-distribution orientation.

Convention (verified in EDA_FINDINGS §3): images.bin and test_poses.csv both store
COLMAP world-to-camera (R,t). x_cam = R @ x_world + t.
  - Camera center in world:      C = -R^T @ t
  - Optical axis (world), +Z cam: d = R^T @ [0,0,1] = R[2,:]   (3rd row of R)
  - Camera "up" (world), -Y cam:  u = R^T @ [0,-1,0] = -R[1,:]  (image y points down)

Metrics per scene:
  * pitch: angle of optical axis vs horizontal plane using a scene "up" axis derived
    from the mean of train camera up-vectors. pitch<0 => looking down; -90 = straight down.
  * NN angular gap: for each test optical axis, the smallest angle to any train optical
    axis (acos of dot product). This is the direct analog of the position-bbox test:
    a large NN gap = a viewing angle the train set never sampled = orientation extrapolation.
  * threshold: derived empirically from train-to-train NN gaps (coverage granularity),
    mirroring how the position check derived a 5% margin from the train bbox itself.

Outputs:
  eda_output/view_direction_ood.json  -- per-scene + aggregate machine-readable stats
  (also prints a readable report to stdout)
"""
import json
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colmap_read import read_images_binary, read_points3D_binary, qvec2rotmat

ROOT = Path(r"I:\VAR 2026 Digital Twin\data\phase1")
OUT = Path(r"I:\VAR 2026 Digital Twin\eda_output")
OUT.mkdir(exist_ok=True)

SETS = {
    "public_set": ROOT / "public_set",
    "private_set1": ROOT / "private_set1",
}


def optical_axis_world(qvec: np.ndarray) -> np.ndarray:
    """World-space optical axis (+Z of camera) for a COLMAP world-to-camera rotation."""
    R = qvec2rotmat(qvec)
    return R[2, :]  # R^T @ [0,0,1]


def up_world(qvec: np.ndarray) -> np.ndarray:
    """World-space camera up (-Y of camera, since image y points down)."""
    R = qvec2rotmat(qvec)
    return -R[1, :]  # R^T @ [0,-1,0]


def camera_center_world(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R = qvec2rotmat(qvec)
    return -R.T @ tvec


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-12, None)


def angles_deg_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise angle (deg) matrix between rows of a (M,3) and rows of b (N,3), all unit."""
    dots = np.clip(a @ b.T, -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def load_test_poses(csv_path: Path):
    qs, cs = [], []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            q = np.array([float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"])])
            t = np.array([float(r["tx"]), float(r["ty"]), float(r["tz"])])
            qs.append(q)
            cs.append(t)
    return qs, cs


def sanity_check_optical_axis(images, points3D) -> float:
    """Optical axis should point from the camera toward the 3D points it observes.
    Returns median cos(angle) between optical axis and (mean observed point - center).
    Should be strongly positive (~1) if the formula/convention is right."""
    cosines = []
    for im in images.values():
        pids = [p for p in im.point3D_ids if p != -1 and p in points3D]
        if len(pids) < 5:
            continue
        pts = np.array([points3D[p].xyz for p in pids])
        C = camera_center_world(im.qvec, im.tvec)
        d = optical_axis_world(im.qvec)
        to_pts = unit(pts.mean(axis=0) - C)
        cosines.append(float(np.dot(d, to_pts)))
    return float(np.median(cosines)) if cosines else float("nan")


def analyze_scene(set_name: str, scene_dir: Path) -> dict:
    scene = scene_dir.name
    sparse = scene_dir / "train" / "sparse" / "0"
    images = read_images_binary(sparse / "images.bin")
    points3D = read_points3D_binary(sparse / "points3D.bin")

    # ---- train images.bin includes test-image entries (EDA_FINDINGS §3).
    # Restrict "train" optical axes to actual train image files so the comparison is
    # train-set vs test-set, not (train+test) vs test.
    train_files = {p.name for p in (scene_dir / "train" / "images").glob("*") if p.is_file()}
    train_ims = [im for im in images.values() if im.name in train_files]

    train_axes = unit(np.array([optical_axis_world(im.qvec) for im in train_ims]))
    train_ups = unit(np.array([up_world(im.qvec) for im in train_ims]))
    train_centers = np.array([camera_center_world(im.qvec, im.tvec) for im in train_ims])

    test_qs, _ = load_test_poses(scene_dir / "test" / "test_poses.csv")
    test_axes = unit(np.array([optical_axis_world(q) for q in test_qs]))

    # ---- scene "up" axis = mean train up vector (drone footage: world Z is not up).
    up_axis = unit(train_ups.mean(axis=0))

    def pitch(axes: np.ndarray) -> np.ndarray:
        # sin(pitch) = axis . up ; negative => looking downward, -90 = straight down.
        return np.degrees(np.arcsin(np.clip(axes @ up_axis, -1.0, 1.0)))

    train_pitch = pitch(train_axes)
    test_pitch = pitch(test_axes)

    # ---- NN angular gap (the core OOD metric), analog of position bbox+margin.
    tt = angles_deg_between(train_axes, train_axes)
    np.fill_diagonal(tt, np.inf)
    train_nn = tt.min(axis=1)  # each train cam's nearest other train cam (coverage granularity)

    xt = angles_deg_between(test_axes, train_axes)
    test_nn = xt.min(axis=1)  # each test cam's nearest train cam view-direction

    # Threshold from train coverage granularity (like deriving the 5% margin from train bbox).
    thr_p95 = float(np.percentile(train_nn, 95))
    thr_p99 = float(np.percentile(train_nn, 99))
    thr_max = float(train_nn.max())

    def pct_over(thr):
        return round(100.0 * float((test_nn > thr).sum()) / len(test_nn), 1)

    # spread of the optical-axis cone (how wide the whole camera rig looks around)
    mean_axis = unit(train_axes.mean(axis=0))
    train_cone = float(np.degrees(np.arccos(np.clip(train_axes @ mean_axis, -1, 1))).max())

    sanity = sanity_check_optical_axis({im.id: im for im in train_ims}, points3D)

    return {
        "set": set_name,
        "scene": scene,
        "n_train": len(train_ims),
        "n_test": len(test_axes),
        "optical_axis_sanity_median_cos": round(sanity, 4),
        "scene_up_axis": up_axis.round(4).tolist(),
        "train_axis_cone_halfangle_deg": round(train_cone, 1),
        # pitch (deg; negative = looking down, -90 = straight down)
        "train_pitch_min": round(float(train_pitch.min()), 1),
        "train_pitch_median": round(float(np.median(train_pitch)), 1),
        "train_pitch_max": round(float(train_pitch.max()), 1),
        "test_pitch_min": round(float(test_pitch.min()), 1),
        "test_pitch_median": round(float(np.median(test_pitch)), 1),
        "test_pitch_max": round(float(test_pitch.max()), 1),
        # how far below the train pitch floor does the most-downward test look?
        "test_pitch_below_train_floor_deg": round(float(max(0.0, train_pitch.min() - test_pitch.min())), 1),
        # train coverage granularity
        "train_nn_gap_median_deg": round(float(np.median(train_nn)), 2),
        "train_nn_gap_p95_deg": round(thr_p95, 2),
        "train_nn_gap_max_deg": round(thr_max, 2),
        # test view-direction OOD
        "test_nn_gap_median_deg": round(float(np.median(test_nn)), 2),
        "test_nn_gap_p95_deg": round(float(np.percentile(test_nn, 95)), 2),
        "test_nn_gap_max_deg": round(float(test_nn.max()), 2),
        "pct_test_over_train_nn_p95": pct_over(thr_p95),
        "pct_test_over_train_nn_p99": pct_over(thr_p99),
        "pct_test_over_train_nn_max": pct_over(thr_max),
        "pct_test_over_5deg": round(100.0 * float((test_nn > 5.0).sum()) / len(test_nn), 1),
    }


def main():
    results = []
    for set_name, set_dir in SETS.items():
        for scene_dir in sorted(set_dir.iterdir()):
            if not (scene_dir / "train" / "sparse" / "0" / "images.bin").exists():
                continue
            print(f"Processing {set_name}/{scene_dir.name} ...")
            results.append(analyze_scene(set_name, scene_dir))

    with open(OUT / "view_direction_ood.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- readable report
    print("\n" + "=" * 118)
    print("VIEW-DIRECTION (ORIENTATION) OOD  |  train coverage vs test optical axes")
    print("=" * 118)
    print("sanity = median cos(optical axis, dir-to-observed-points); ~1.0 confirms convention/formula")
    hdr = f"{'scene':16} {'sane':5} {'trainNNp95':10} {'testNN_med':10} {'testNN_max':10} " \
          f"{'%>p95':6} {'%>max':6} {'trPitch[min,med,max]':22} {'tePitchMin':10} {'belowFloor':10}"
    print(hdr)
    print("-" * 118)
    for r in results:
        trp = f"[{r['train_pitch_min']:.0f},{r['train_pitch_median']:.0f},{r['train_pitch_max']:.0f}]"
        print(f"{r['scene']:16} {r['optical_axis_sanity_median_cos']:<5.2f} "
              f"{r['train_nn_gap_p95_deg']:<10.2f} {r['test_nn_gap_median_deg']:<10.2f} "
              f"{r['test_nn_gap_max_deg']:<10.2f} {r['pct_test_over_train_nn_p95']:<6.1f} "
              f"{r['pct_test_over_train_nn_max']:<6.1f} {trp:22} {r['test_pitch_min']:<10.1f} "
              f"{r['test_pitch_below_train_floor_deg']:<10.1f}")

    # aggregate
    tot_test = sum(r["n_test"] for r in results)
    tot_over_p95 = sum(round(r["pct_test_over_train_nn_p95"] / 100 * r["n_test"]) for r in results)
    tot_over_max = sum(round(r["pct_test_over_train_nn_max"] / 100 * r["n_test"]) for r in results)
    print("-" * 118)
    print(f"AGGREGATE  test cams={tot_test}  "
          f"%>train_NN_p95={100*tot_over_p95/tot_test:.1f}  "
          f"%>train_NN_max={100*tot_over_max/tot_test:.1f}")
    print(f"\nWrote {OUT / 'view_direction_ood.json'}")


if __name__ == "__main__":
    main()
