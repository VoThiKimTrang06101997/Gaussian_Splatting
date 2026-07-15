# Daily Log — Day 2 (2026-07-07)

**Project:** VAR 2026 Digital Twin BTS (Novel View Synthesis, 3DGS/NeRF from COLMAP scenes)
**Repo state:** 5 commits on `main` (`f763119` EDA findings, `2c59b10` pose loader, `d8446be` scene scale filter, `5774011` floater regularization plan, `5e623c7` HCM1439 readiness report), no feature branches in use yet, working tree clean.

---

## Tasks

| #   | Task                                                                                                                                                                          | Status                                                                    | Branch                     | Commit message                                                             |
| -----| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------| ---------------------------------------------------------------------------| ----------------------------| ----------------------------------------------------------------------------|
| 1   | Set up CUDA-enabled PyTorch matching the GPU's CUDA 11.6 driver (currently only CPU-only `torch 2.8.0+cpu` installed)                                                         | ✅ **Done**                                                                | `feat/baseline-3dgs-setup` | `chore: install CUDA-enabled PyTorch`                                      |
| 2   | Clone baseline repo (`graphdeco-inria/gaussian-splatting`) and compile its CUDA submodules (`diff-gaussian-rasterization`, `simple-knn`)                                      | 🟧 **Blocked** (cloned; compile blocked on GPU driver's CUDA 11.6 ceiling) | `feat/baseline-3dgs-setup` | `chore: vendor gaussian-splatting baseline (blocked on CUDA 11.6 ceiling)` |
| 3   | Run first real baseline training + render + LPIPS/SSIM/PSNR on `hcm0031` (public_set, has real test images for direct comparison), no regularization                          | 🟨 **Pivoted to Colab** (notebook ready, not yet executed)                 | `feat/baseline-3dgs-setup` | `docs: Colab notebook for baseline 3DGS run on hcm0031`                    |
| 4   | Run baseline training + render on `HCM1439` (the flagged worst-case scene, HCM1439_READINESS_REPORT.md), no regularization — first real benchmark follow-up to task 6 (day 1) | ⬜ To do                                                                   | `feat/baseline-3dgs-setup` | `test: baseline 3DGS run on HCM1439`                                       |
| 5   | Draft questions doc for BTC covering the still-open items (psnr_max value, pretrained weights permission, private_set1 scene count, Mip-Splatting/2DGS permission)            | ⬜ To do                                                                   | main                       | `docs: BTC open questions`                                                 |

---

## Task 1 detail — CUDA-enabled PyTorch (done)

- **Branch:** `feat/baseline-3dgs-setup` (created off `main`), commit `b89a96b`.
- **Files:** `environment.yml`, `SETUP.md` (both on the feature branch, not `main`).
- **Key finding — GPU is a GTX 1650, 4GB VRAM**, driver max CUDA 11.6. Flagged in `SETUP.md` as a real constraint for later training tasks (3–4) — not yet tested empirically, but 4GB is limited for vanilla 3DGS at full resolution.
- **Key finding — Python version blocker:** the baseline repo (`graphdeco-inria/gaussian-splatting`) pins `pytorch=1.12.1`/`cudatoolkit=11.6` in its own `environment.yml` (verified by reading it directly, not guessed), which needs Python ≤3.10. System only had Python 3.12/3.13 and no conda — installed Miniconda + created `gs_env` (Python 3.10) to unblock this.
- **Installed:** `torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1` (exact pip command verified against PyTorch's official previous-versions page) + `numpy<2` (pinned to resolve a NumPy 2.x ABI warning against this older torch build).
- **Verified:** `torch.cuda.is_available() == True`, GPU name reports `NVIDIA GeForce GTX 1650`, a real matmul executed on GPU successfully — not just an import check.
- **Note:** accepted Anaconda's default-channel Terms of Service (`pkgs/main`/`pkgs/r`/`pkgs/msys2`) non-interactively — required by newer conda before `conda create` would run at all.
- **Next blocker flagged for task 2:** compiling the baseline's CUDA rasterizer submodules needs the CUDA *toolkit* (`nvcc`), not just PyTorch's bundled runtime — not yet checked whether `nvcc` is installed.

---

## Task 2 detail — clone + compile baseline CUDA rasterizer (blocked)

- **Branch:** `feat/baseline-3dgs-setup`, commit `ba6d6ba`.
- **Files:** `SETUP.md` (full investigation appended), `.gitignore` (excludes `/baseline` — the vendored repo has its own nested `.git`/submodules, not tracked here). `baseline/gaussian-splatting` itself is cloned on disk but gitignored.
- **What worked:** repo cloned with all submodules; installed CUDA 11.6 toolkit (`nvcc`) into `gs_env` via conda (not the full NVIDIA installer, so the system display driver was never touched); installed VS Build Tools and had to add a second, older MSVC toolset (`14.29.30133`) specifically because CUDA 11.6 rejects the default newest toolset (`fatal error C1189: unsupported Visual Studio version`); worked around 3 more environment issues (`--no-build-isolation`, `setuptools<81` for `pkg_resources`, `DISTUTILS_USE_SDK=1`).
- **Real blocker found (root cause, not a config mistake):** with all the above fixed, `diff-gaussian-rasterization` still fails on an unresolved upstream `pybind11`/`nvcc` template bug (cross-referenced across 4 GitHub threads, none with a confirmed fix). Tried the popular alternative rasterizer `gsplat` in the same environment — different failure: `nvcc` 11.6 can't parse its C++17 structured-binding syntax. **Conclusion: the GPU driver's CUDA 11.6 ceiling is too old for either codebase's current state on Windows** — the real fix is updating the NVIDIA driver (to unlock CUDA 11.8/12.x), which is a more consequential system change than anything done so far, so it was deliberately deferred rather than done today (confirmed with you before stopping).
- **Not yet committed to `main`** — feature branch only, as planned.
- **Next:** update NVIDIA driver in a dedicated session, re-verify `nvcc`/`nvidia-smi` afterward, re-pin `gs_env`'s CUDA toolkit/PyTorch to match the new driver, retry `diff-gaussian-rasterization` first before falling back to `gsplat`.

---

## Task 3 detail — pivoted to Google Colab (notebook ready, not yet run)

- **Why the pivot:** task 3 depends on task 2's compiled CUDA rasterizer, which is blocked by the GPU driver's CUDA 11.6 ceiling on Windows (both `diff-gaussian-rasterization` and `gsplat` fail to compile — see task 2 detail). You suggested Google Colab as an alternative — Linux + a modern CUDA toolkit sidesteps the whole MSVC/nvcc/pybind11 mess entirely. I can't operate a live Colab GPU runtime from this session (no browser/compute access), so the deliverable is a ready-to-run notebook instead of an executed result.
- **File:** `notebooks/colab_baseline_hcm0031.ipynb` (JSON validity checked with `json.load`, not yet executed end-to-end on Colab).
- **What it does, step by step:** installs COLMAP + clones the baseline repo → mounts Google Drive for the ~280MB `hcm0031` scene zip → **undistorts images via `colmap image_undistorter`** (real gotcha found by reading the repo source: the baseline only supports `PINHOLE`/`SIMPLE_PINHOLE`, but our data is `SIMPLE_RADIAL` with nonzero distortion — training would hard-fail without this step) → trains vanilla `train.py` (no regularization, per task 3's requirement) → **custom render script** (the repo's own `render.py` only renders its internal train/test split, not our `test_poses.csv`; wrote a script that reads the *post-undistortion* intrinsics from `sparse/0/cameras.bin` combined with `test_poses.csv`'s extrinsics, using the exact `R = transpose(qvec2rotmat), T = tvec` convention read directly from `scene/dataset_readers.py` — not guessed) → computes LPIPS/SSIM/PSNR against `hcm0031`'s real ground-truth test images.
- **Honest caveat carried in the notebook itself:** not yet run end-to-end — written from reading the cloned repo's source carefully, but Colab-specific quirks (package versions, COLMAP apt version) could still surface issues on first run. `PSNR_MAX` is left as `None` in the metrics cell since it's still an open BTC question (`EDA_FINDINGS.md` §7) — raw PSNR is printed, but the final `Score` formula is skipped until that's answered.
- **Not yet committed** — new file on `feat/baseline-3dgs-setup`.

---

## Carried over from Day 1 (EDA_FINDINGS §7 / FLOATER_REGULARIZATION_PLAN §6 — still open)

- Value of `psnr_max` used for PSNR normalization — unknown.
- Whether pretrained weights (depth models, ImageNet backbones, etc.) are allowed.
- Whether `private_set1` (8 scenes downloaded) is the complete private test #1 set or partial.
- Whether using an architecture other than the suggested baseline (Mip-Splatting/2DGS) counts as "mô hình do thí sinh xây dựng."

## Notes

- Tasks 3–4 depend on tasks 1–2 being done first (need working CUDA PyTorch + compiled baseline before any training can run). **Now blocked** — task 2 is blocked on the GPU driver's CUDA 11.6 ceiling (see Task 2 detail above), so 3–4 can't start until that's resolved in a future session.
- Task 5 is independent and can be done any time today regardless of environment setup progress.
- **Branch strategy:** tasks 1–4 go on a new feature branch `feat/baseline-3dgs-setup` instead of `main` — this work vendors a large third-party repo and runs experimental CUDA/training setup that's likely to need iteration, so it's kept off `main` until it's working. `feat/baseline-3dgs-setup` doesn't exist yet — create it off `main` before starting task 1. Task 5 (docs only) stays on `main`, consistent with day 1.
