# Kiến trúc pipeline baseline — `graphdeco-inria/gaussian-splatting`

> Vẽ trực tiếp từ source code đã clone tại `baseline/gaussian-splatting/` (không suy đoán/lấy từ paper) — mọi tên module, hàm, tham số dưới đây đọc thẳng từ file thật. Cập nhật lần cuối: 2026-07-08.
> Đây là kiến trúc **vanilla baseline** (chưa tính các patch scale-reg/floater-prune của dự án này) — xem mục 9 để biết các patch đó gắn vào đâu.

---

## 0. Sơ đồ tổng thể — từ dữ liệu thô đến ảnh submission

```
 COLMAP sparse model                                                        test_poses.csv
 (SIMPLE_RADIAL, có distortion)                                             (world-to-camera,
        │                                                                    cung format COLMAP)
        ▼
 ┌────────────────┐
 │  convert.py     │  --skip_matching  (chi dung khi da co sparse model san)
 │  (COLMAP CLI    │  colmap image_undistorter
 │  wrapper)       │  SIMPLE_RADIAL ──► PINHOLE/SIMPLE_PINHOLE (bat buoc, xem muc 2)
 └────────┬────────┘
          ▼
 <source>/images/ (da undistort) + <source>/sparse/0/{cameras,images,points3D}.bin
          │
          ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │                              train.py  (orchestrator)                    │
 │                                                                           │
 │   arguments/  ──►  scene/  ──►  GaussianModel  ──►  [training loop]      │
 │   (CLI/config)     (data)       (3D scene state)     (muc 4)             │
 │                                       │                                  │
 │                                       ▼                                  │
 │                              gaussian_renderer/  (rasterize, muc 5)      │
 │                                       │                                  │
 │                                       ▼                                  │
 │                              utils/loss_utils.py  (L1+D-SSIM+depth)      │
 └───────────────────────────────────────┬─────────────────────────────────┘
                                          ▼
                     output/<run>/point_cloud/iteration_N/point_cloud.ply
                     output/<run>/exposure.json, cameras.json, cfg_args
                                          │
                                          ▼
                          ┌───────────────────────────────┐
                          │  render.py (repo goc)          │  chi render dung train/test split
                          │  HOẶC custom render script      │  noi bo cua repo, KHONG doc
                          │  cua du an (doc test_poses.csv) │  test_poses.csv truc tiep
                          └───────────────┬────────────────┘
                                          ▼
                          ảnh RGB test poses + metrics.py (LPIPS/SSIM/PSNR)
```

---

## 1. Sơ đồ phụ thuộc module (module dependency graph)

```
train.py
 ├── arguments/__init__.py ........ ModelParams, OptimizationParams, PipelineParams, ParamGroup
 ├── scene/__init__.py ............ class Scene  (nap data + so huu GaussianModel)
 │    ├── scene/dataset_readers.py  readColmapSceneInfo() -> SceneInfo(point_cloud, cameras, ...)
 │    │    └── scene/colmap_loader.py   doc nhi phan cameras.bin/images.bin/points3D.bin
 │    ├── scene/gaussian_model.py .. class GaussianModel (tham so 3D Gaussian, muc 3)
 │    │    ├── utils/general_utils.py  inverse_sigmoid, build_scaling_rotation, get_expon_lr_func
 │    │    ├── utils/sh_utils.py ..... RGB2SH / SH2RGB / eval_sh (Spherical Harmonics)
 │    │    ├── utils/graphics_utils.py BasicPointCloud, getWorld2View2, getProjectionMatrix
 │    │    └── submodules/simple-knn (CUDA) .... distCUDA2() -> scale init tu khoang cach k-NN
 │    └── utils/camera_utils.py .... cameraList_from_camInfos() -> list[Camera]
 │         └── scene/cameras.py ........ class Camera (world_view_transform, full_proj_transform)
 ├── gaussian_renderer/__init__.py . render()  (muc 5)
 │    └── submodules/diff-gaussian-rasterization (CUDA) .... GaussianRasterizer (forward+backward)
 ├── utils/loss_utils.py ........... l1_loss, ssim/fast_ssim (muc 7)
 ├── utils/image_utils.py .......... psnr() (chi dung de log, khong dung lam GT metric chinh thuc)
 └── utils/general_utils.py ........ safe_state() (seed RNG), get_expon_lr_func() (LR schedule)

gaussian_renderer/network_gui.py .. optional live-viewer socket (SIBR), khong dung khi train qua CLI/Colab
render.py / metrics.py / full_eval.py .. entrypoint doc lap, khong nam trong training loop
```

---

## 2. Nạp dữ liệu: COLMAP → `SceneInfo` → `GaussianModel` init

**File: `scene/dataset_readers.py::readColmapSceneInfo()`**

```
sparse/0/{cameras,images,points3D}.bin
        │
        ▼
read_extrinsics_binary() / read_intrinsics_binary()   (scene/colmap_loader.py)
        │
        ▼
readColmapCameras()  ─── voi moi anh:
        │                 R = transpose(qvec2rotmat(qvec))   [luu R DANG TRANSPOSED — quy uoc glm/CUDA]
        │                 T = tvec
        │                 CHI chap nhan intr.model in {SIMPLE_PINHOLE, PINHOLE}
        │                 (khac -> assert False: "only undistorted datasets supported")
        ▼
list[CameraInfo(uid, R, T, FovX, FovY, image_path, ...)]
        │
        ├──► getNerfppNorm() ──► nerf_normalization["radius"]  =  scene.cameras_extent
        │      (tam + duong kinh cum camera train, nhan he so 1.1 — DAY LA "extent" dung
        │       xuyen suot lam moc ty le cho scale-reg/prune, khong phai tu points3D.bin)
        │
        └──► points3D.bin ──► storePly() ──► points3D.ply ──► fetchPly() ──► BasicPointCloud
                                                                                      │
                                                                                      ▼
SceneInfo(point_cloud, train_cameras, test_cameras, nerf_normalization, ply_path)
        │
        ▼
Scene.__init__()  (scene/__init__.py)
        │  - shuffle train/test camera list (random.shuffle, seed theo safe_state)
        │  - cameraList_from_camInfos() -> list[Camera] (scene/cameras.py, muc "Camera object")
        ▼
gaussians.create_from_pcd(scene_info.point_cloud, cam_infos, cameras_extent)
        │  (scene/gaussian_model.py — khoi tao THAM SO CO THE HOC DUOC, xem muc 3)
        ▼
GaussianModel da san sang cho training loop
```

**Điểm quan trọng đã verify bằng dữ liệu thật (khớp `EDA_FINDINGS.md` §3):** baseline chỉ nhận camera model `PINHOLE`/`SIMPLE_PINHOLE` — đây là lý do bắt buộc bước `convert.py` (undistort `SIMPLE_RADIAL` → `PINHOLE`) trước khi chạy `train.py`, đã note trong mọi notebook Colab của dự án.

---

## 3. `GaussianModel` — trạng thái & tham số học được (`scene/gaussian_model.py`)

Mỗi Gaussian là 1 "hạt" 3D với 6 nhóm tham số học được (`nn.Parameter`), khởi tạo trong `create_from_pcd()`:

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Tham số            Shape           Khởi tạo từ                Activation │
├─────────────────────────────────────────────────────────────────────────┤
│ _xyz               (P, 3)          points3D.bin (vi tri thuc)  identity  │
│ _features_dc       (P, 1, 3)       RGB2SH(mau diem)            identity  │
│ _features_rest     (P, N-1, 3)     zero-init                   identity  │
│                       N = (max_sh_degree+1)^2, mac dinh sh_degree=3->N=16│
│ _scaling           (P, 3)          log(sqrt(distCUDA2(xyz)))   exp       │
│                       (simple-knn CUDA: k-NN distance -> scale khoi tao) │
│ _rotation          (P, 4)          quaternion identity (1,0,0,0) normalize│
│ _opacity           (P, 1)          inverse_sigmoid(0.1) hang so sigmoid  │
│ _exposure          (num_images,3,4)  identity affine [I|0] moi anh       │
└─────────────────────────────────────────────────────────────────────────┘

get_covariance(scaling_modifier) = build_covariance_from_scaling_rotation(scale, mod, rot)
                                  = L·Lᵀ  voi L = build_scaling_rotation(scale·mod, rot)
                                    (ma tran hiep phuong sai 3D tu scale+rotation, khong luu truc tiep)

active_sh_degree: bat dau = 0, moi 1000 iteration += 1 (oneupSHdegree(), train.py:94-95)
                  cho toi max_sh_degree=3 -- "coarse-to-fine" ve do phuc tap mau view-dependent
```

`training_setup()` gắn **2 optimizer riêng biệt**:
- `self.optimizer` (Adam, mặc định) — cho `xyz, f_dc, f_rest, opacity, scaling, rotation`, mỗi nhóm 1 learning rate khác nhau (`position_lr_init=1.6e-4` … `rotation_lr=1e-3`).
- `self.exposure_optimizer` (Adam riêng) — chỉ cho `_exposure`, bù phơi sáng/màu theo từng ảnh (áp dụng ở `gaussian_renderer/__init__.py` khi `use_trained_exp=True`, xem muc 5).

---

## 4. Vòng lặp training chi tiết (`train.py::training()`, mỗi iteration)

```
for iteration in 1..opt.iterations (mac dinh 30_000):
  │
  ├─ 1. gaussians.update_learning_rate(iteration)      # LR decay expon cho xyz + exposure
  ├─ 2. if iter % 1000 == 0: gaussians.oneupSHdegree()  # tang do phuc tap SH dan dan
  ├─ 3. Chon random 1 Camera tu viewpoint_stack (khong lap lai trong 1 epoch)
  │
  ├─ 4. RENDER  (muc 5)
  │     render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
  │     -> image, viewspace_points, visibility_filter, radii, depth
  │
  ├─ 5. LOSS  (muc 7)
  │     Ll1        = l1_loss(image, gt_image)
  │     ssim_value = fast_ssim(...) hoac ssim(...)
  │     loss       = (1-λ_dssim)·Ll1 + λ_dssim·(1-ssim_value)     λ_dssim=0.2
  │     [+ Ll1depth neu co monocular depth prior — KHONG dung trong du an nay,
  │        vi khong co pretrained depth model, xem EDA_FINDINGS.md §7]
  │
  ├─ 6. loss.backward()          # gradient chay qua CUDA rasterizer nguoc (custom autograd)
  │
  ├─ 7. DENSIFICATION (chi khi iteration < densify_until_iter=15_000)     (muc 6)
  │     a. gaussians.add_densification_stats()      # tich luy gradient 2D moi Gaussian
  │     b. moi densification_interval=100 iter, sau densify_from_iter=500:
  │          gaussians.densify_and_prune(grad_thresh=2e-4, min_opacity=0.005,
  │                                      extent=scene.cameras_extent, size_threshold, radii)
  │     c. moi opacity_reset_interval=3000 iter: gaussians.reset_opacity()
  │
  └─ 8. OPTIMIZER STEP
        gaussians.exposure_optimizer.step() + zero_grad()
        gaussians.optimizer.step() + zero_grad()      # (hoac SparseGaussianAdam neu co)
```

**Quan sát quan trọng:** densification (bước 7) chỉ chạy trong 15.000/30.000 iteration đầu — nửa sau chỉ còn tối ưu tham số tại số lượng Gaussian đã "chốt". Đây là lý do các patch floater-prune của dự án này (mục 9) chỉ có tác dụng thực sự trong cửa sổ 500–15.000 iteration, không phải toàn bộ quá trình train.

---

## 5. Render — rasterization pipeline (`gaussian_renderer/__init__.py::render()`)

```
Input: 1 Camera (pose+intrinsics) + GaussianModel (toan bo scene)

means3D  = gaussians.get_xyz                          (P,3)
means2D  = screenspace_points (zero tensor, giu grad)  (P,3) — noi CUDA ghi lai gradient 2D
opacity  = gaussians.get_opacity                       (P,1) sigmoid(_opacity)
scales   = gaussians.get_scaling                       (P,3) exp(_scaling)     [neu khong precompute cov3D]
rotations= gaussians.get_rotation                       (P,4) normalize(_rotation)
shs      = gaussians.get_features                      (P,16,3) SH coeffs (dc + rest)

        │
        ▼
GaussianRasterizationSettings(image_h, image_w, tanfovx, tanfovy, bg_color,
                               viewmatrix=world_view_transform, projmatrix=full_proj_transform,
                               sh_degree=active_sh_degree, campos=camera_center,
                               antialiasing=pipe.antialiasing)
        │
        ▼
GaussianRasterizer(...)  ── CUDA forward: submodules/diff-gaussian-rasterization
        │   voi moi Gaussian: chieu 3D->2D (EWA splatting), tinh covariance 2D man hinh,
        │   sap xep theo do sau, alpha-composite tuan tu (front-to-back) theo opacity
        ▼
rendered_image (3,H,W), radii (P,) [ban kinh man hinh, dung cho prune], depth_image (1,H,W)

if use_trained_exp:   # CHI khi train_test_exp=True (KHONG bat trong cac notebook cua du an)
    rendered_image = rendered_image @ exposure[:3,:3] + exposure[:3,3]   # bu mau/sang theo anh

out = {"render": rendered_image, "viewspace_points": means2D,
       "visibility_filter": radii>0, "radii": radii, "depth": depth_image}
```

Đây là **module duy nhất chứa code CUDA phải compile** (`diff-gaussian-rasterization`) — chính là điểm bị chặn trên Windows/CUDA 11.6 (`SETUP.md`, `daily-log/day2.md` task 2), lý do toàn bộ training của dự án chuyển sang chạy trên Colab.

---

## 6. Densify / Prune / Reset opacity — state machine (`scene/gaussian_model.py`)

```
                         ┌────────────────────────────┐
                         │  moi Gaussian tich luy       │
                         │  xyz_gradient_accum (2D grad)│
                         │  qua add_densification_stats │
                         └──────────────┬───────────────┘
                                        │ moi 100 iter (densification_interval)
                                        ▼
                         grads = xyz_gradient_accum / denom
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                        ▼
         densify_and_clone()                        densify_and_split()
         dieu kien: grad>=thresh                     dieu kien: grad>=thresh
              VA scale <= percent_dense*extent            VA scale >  percent_dense*extent
         -> Gaussian NHO, gradient cao               -> Gaussian TO, gradient cao
         -> CLONE nguyen tham so (giu nguyen scale)   -> SPLIT thanh N=2 Gaussian con
                                                          (scale moi = scale_cu/(0.8*N),
                                                           vi tri lay mau tu phan phoi
                                                           N(0, scale_cu) roi xoay theo rotation)
                    │                                        │
                    └───────────────────┬────────────────────┘
                                        ▼
                              PRUNE (vanilla, OR doc lap):
                    prune_mask = (opacity < 0.005)
                                 OR (max_radii2D > size_threshold)      [size_threshold=20,
                                                                          chi bat sau iter 3000]
                                 OR (scale.max() > 0.1 * cameras_extent)
                                        │
                                        ▼
                              prune_points(mask) -> xoa khoi optimizer + moi buffer

         Rieng biet, moi opacity_reset_interval=3000 iter:
                              reset_opacity(): opacity = min(opacity, 0.01)
                              (buoc dinh ky "lam moi" — ngan Gaussian tich luy opacity
                               cao gia tao ma khong bi prune, ep phai chung minh lai qua
                               gradient trong chu ky tiep theo)
```

---

## 7. Hàm loss (`utils/loss_utils.py`)

```
loss_total = (1 - λ_dssim)·L1(render, gt) + λ_dssim·(1 - SSIM(render, gt))     λ_dssim = 0.2

L1(a,b)   = mean(|a-b|)                                          # pixel-wise, khong co spatial weighting
SSIM(a,b) = tinh qua Gaussian window 11x11 (sigma=1.5), conv2d
            depthwise -> mu, sigma, covariance -> cong thuc SSIM chuan (Wang et al. 2004,
            DUNG DUNG paper duoc assignment.md §8.2 tham chieu)
            -> co ban CUDA-fused version (fast_ssim/FusedSSIMMap) neu submodule fused-ssim
               compile duoc, fallback ve ssim() thuan PyTorch neu khong

[optional] depth loss: Ll1depth = depth_l1_weight(iter) * mean(|invDepth - mono_invdepth| * depth_mask)
           CHI kich hoat khi co monocular depth prior (depth_params.json) — pipeline vanilla
           cua du an nay KHONG dung nhanh nay (khong co pretrained depth model ngoai,
           xem EDA_FINDINGS.md §7). Day KHAC voi depth-reg (muc 3.3) cua du an — depth-reg
           tu code rieng dua tren sparse points3D.bin, khong dung nhanh co san nay cua baseline.
```

---

## 8. CUDA submodules (compiled dependencies)

```
submodules/diff-gaussian-rasterization/   forward+backward rasterizer (muc 5) — bat buoc, khong co
                                           thay the thuan Python (qua cham). Day la thu phap bien
                                           dich bi chan tren Windows+CUDA 11.6 (SETUP.md).
submodules/simple-knn/                    distCUDA2() — k-nearest-neighbor distance, chi dung 1 lan
                                           luc create_from_pcd() de khoi tao _scaling ban dau.
submodules/fused-ssim/                    ban toi uu CUDA cua ham SSIM (muc 7) — optional,
                                           fallback ve ssim() thuan PyTorch neu import that bai
                                           (try/except FUSED_SSIM_AVAILABLE trong train.py).
```

---

## 9. Các patch của dự án này gắn vào đâu (đối chiếu `FLOATER_REGULARIZATION_PLAN.md`)

| Kỹ thuật | File gốc bị patch | Điểm neo (marker) | Cơ chế |
|---|---|---|---|
| Scale-reg (§3.1) | `train.py` | ngay sau dòng tính `loss = (1-λ_dssim)·Ll1 + ...` (mục 7) | Thêm loss liên tục phạt `scale.max() > scale_threshold_ratio·extent` — sớm hơn nhiều so với ngưỡng prune cứng `0.1·extent` ở mục 6 |
| Opacity+scale joint pruning (§3.2) | `scene/gaussian_model.py` | `densify_and_prune()` — thêm nhánh sau 3 nhánh OR vanilla (mục 6) | Thêm 1 nhánh **AND** (`torch.logical_and`) mới: prune nếu VỪA to VỪA opacity thấp — bắt các Gaussian sống sót cả 3 nhánh OR vanilla |
| | `train.py` | dòng gọi `gaussians.densify_and_prune(...)` (bước 7b, mục 4) | Truyền thêm `opt.floater_scale_ratio, opt.floater_min_opacity` vào lời gọi |
| Cả hai | `arguments/__init__.py` | `OptimizationParams.__init__`, ngay sau `self.lambda_dssim = 0.2` | Thêm field mới → tự động sinh CLI flag (cơ chế `ParamGroup.__init__` đọc `vars(self)`, mục "arguments") |

Đã verify: patch áp dụng sạch (khớp marker 100%) trên bản repo thật đã clone tại `baseline/gaussian-splatting/`, compile được (`py_compile`), và idempotent khi chạy lại — xem `notebooks/colab_floaterprune_hcm0031.ipynb` cell 13.

---

## 10. Output artifacts (mỗi lần train/save)

```
output/<model_path>/
├── cfg_args                              # Namespace(**vars(args)) dang text — repro config
├── cameras.json                          # toan bo train+test camera (id, R, T, FoV, ...)
├── input.ply                             # copy nguyen ban points3D.ply luc khoi tao
├── exposure.json                         # affine 3x4 hoc duoc, 1 entry/anh train (muc 3)
├── point_cloud/iteration_<N>/
│   └── point_cloud.ply                   # snapshot toan bo Gaussian (muc "construct_list_of_attributes":
│                                          #   x,y,z, nx,ny,nz(=0), f_dc_*, f_rest_*, opacity, scale_*, rot_*)
└── chkpnt<N>.pth                         # FULL optimizer state (khac point_cloud.ply, dung de --start_checkpoint resume)
```

`GaussianModel.load_ply()` là điểm nạp lại model để render test poses — đây chính xác là hàm được gọi trong cell render của các notebook Colab (`gaussians.load_ply(.../point_cloud.ply)`), không đi qua `Scene` vì không cần load lại dữ liệu train.
