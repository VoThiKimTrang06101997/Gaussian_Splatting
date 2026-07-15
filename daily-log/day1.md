# Daily Log — Day 1 (2026-07-06)

**Project:** VAR 2026 Digital Twin BTS (Novel View Synthesis, 3DGS/NeRF from COLMAP scenes)
**Repo state:** single commit so far (`f763119` "chore: first EDA Findings"), committed directly to `main`, no feature branches in use yet.

---

## Tasks

| #   | Task                                                                                                                                          | Status                                                               | Branch | Commit message                                              |
| -----| -----------------------------------------------------------------------------------------------------------------------------------------------| ----------------------------------------------------------------------| --------| -------------------------------------------------------------|
| 1   | EDA: verify COLMAP pose convention (world-to-camera), registration rate, intrinsics consistency                                               | ✅ Done                                                               | main   | `chore: first EDA Findings`                                 |
| 2   | EDA: train vs test pose distribution — position (bbox) and view direction (optical axis) interpolation/extrapolation, 13/13 scenes            | ✅ Done                                                               | main   | `chore: first EDA Findings`                                 |
| 3   | Implement unified pose loader (`load_train_poses` / `load_test_poses`) using verified world-to-camera convention (EDA_FINDINGS §3)            | ✅ **Done**                                                           | main   | `feat: add unified pose loader for train/test COLMAP poses` |
| 4   | Point cloud outlier filtering for scene-scale computation (3DGS init), per EDA_FINDINGS §6                                                    | ✅ **Done**                                                           | main   | `feat: filter sparse point cloud outliers for scene scale`  |
| 5   | Floater regularization plan (depth/opacity/scale reg or Mip-Splatting/2DGS) for baseline pipeline, per EDA_FINDINGS §5.2 (HCM1439 nadir case) | ✅ **Done**                                                           | main   | `docs: baseline floater regularization plan`                |
| 6   | Benchmark HCM1439 scene separately (fewest train images + 1 nadir OOD test view)                                                              | ✅ **Done** (data-readiness report; full training benchmark deferred) | main   | `docs: HCM1439 data readiness report`                       |

---

## Task 3 detail — `load_pose` (done)

- **File:** `scripts/pose_loader.py`
- **What it does:** `CameraPose` NamedTuple + `load_train_poses(scene_dir)` (reads `train/sparse/0/{cameras,images}.bin`, filters out test-image entries) + `load_test_poses(csv_path)` (reads `test_poses.csv` directly, no transform — already world-to-camera per EDA_FINDINGS §3) + `w2c_matrix`/`c2w_matrix` helpers.
- **Verified:** self-check (`python scripts/pose_loader.py`) loads `hcm0031` — 200 train / 50 test poses, `max_qdiff=0.00e+00`, `max_tdiff=0.00e+00` against raw `images.bin`. Matches EDA_FINDINGS §3 exact-match finding.

---

## Task 4 detail — point cloud outlier filtering for scene scale (done)

- **File:** `scripts/scene_scale.py`
- **What it does:** `compute_scene_scale(scene_dir)` filters `points3D.bin` by `track_length ≥ 3` + distance from the train camera-cluster centroid (`≤ 1.5 × camera-cluster radius`), returning a `SceneScale` (center, radius, bbox) ready for 3DGS Gaussian init / NeRF near-far planes.
- **Important finding — the originally proposed filter (track_length + position percentile) was NOT enough:** implemented and validated both methods across all 13/13 scenes (not just the 3 originally sampled in EDA_FINDINGS §6). Percentile-only left the bbox **2.6–6× larger** than the camera-cluster reference. Switching to a camera-distance-based filter gets **1.29×–1.98× (avg ~1.5×)** across all 13 scenes — validated with real data, not assumed. EDA_FINDINGS.md §6.1 updated with the full comparison table and revised recommendation.
- **Verified:** `python scripts/scene_scale.py` runs on all 13 scenes, prints the comparison table, writes `eda_output/scene_scale.json`.

---

## Task 5 detail — floater regularization plan (done)

- **File:** `FLOATER_REGULARIZATION_PLAN.md` (planning doc, not code — no baseline repo cloned into the project yet, so nothing to hook regularization code into today).
- **What it covers:** why floaters matter for the score (§8.4 formula, LPIPS weight 0.4), the two evidence-backed floater risk sources (EDA §6 short track length, EDA §5.2 HCM1439 nadir OOD), 4 prioritized techniques (scale reg → opacity reg/pruning → sparse-point depth reg → Mip-Splatting/2DGS), a compliance check against assignment.md §10.1/§10.2/§10.4, and an explicit rule: no manual per-scene tuning for HCM1439 — regularization must apply uniformly across all 13 scenes.
- **Open dependencies flagged (not resolved today):** baseline repo (`graphdeco-inria/gaussian-splatting`) not yet cloned; pretrained-weights permission still unconfirmed by BTC (EDA_FINDINGS §7); GPU/time budget for the 4-step benchmark plan not yet estimated.
- **Not yet committed** — same as tasks 3 and 4.

---

## Task 6 detail — HCM1439 benchmark (done, scoped to data-readiness report)

- **Scope decision:** a full training benchmark needs CUDA-enabled PyTorch (environment only has CPU-only `torch 2.8.0+cpu`, despite an NVIDIA GPU with CUDA 11.6 driver present) and the baseline repo (`graphdeco-inria/gaussian-splatting`) isn't cloned yet — both are substantial setup + long-running training (30-60+ min), so scoped down to a data-readiness report today (confirmed with you before proceeding).
- **File:** `HCM1439_READINESS_REPORT.md`
- **What it covers:** aggregates every HCM1439-specific number already computed across tasks 1-5 (103 train/26 test smallest scene, 0% position OOD, view-direction stats — worst-in-13 on test NN max 28.5°, % vượt ngưỡng 3.8%, pitch min −86°) plus two new direct measurements on `points3D.bin` for this scene specifically: reprojection error (mean 1.07px/median 1.01px — actually fine) and track length (median 3.0 — below the 4-5 general average, the real coverage risk).
- **Key conclusion:** HCM1439's risk is concentrated in 2 specific points (low track length from fewer images, + the 1 nadir OOD test view) rather than a scene-wide problem — general regularization (FLOATER_REGULARIZATION_PLAN.md §3.1-3.3) likely suffices, no scene-specific hack needed (and none allowed per assignment.md §10.4 anyway).
- **Deferred to a future session:** actual training/render/metric benchmark, once CUDA PyTorch + baseline repo are set up.
- **Not yet committed** — same as tasks 3-5.

---

## Open questions (blocked on BTC — carried from EDA_FINDINGS §7, not actionable today)

- Value of `psnr_max` used for PSNR normalization — unknown.
- Whether pretrained weights (depth models, ImageNet backbones, etc.) are allowed.
- Whether `private_set1` (8 scenes downloaded) is the complete private test #1 set or partial.
