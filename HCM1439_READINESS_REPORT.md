# HCM1439 — Data Readiness & Risk Report

> Scope: data-readiness report, không phải benchmark huấn luyện thật. Môi trường hiện tại chưa có CUDA-enabled PyTorch (chỉ có `torch 2.8.0+cpu`, dù máy có GPU NVIDIA với driver CUDA 11.6) và chưa clone baseline repo (`graphdeco-inria/gaussian-splatting`) — training/render/metric thật cần làm ở phiên sau khi đã setup môi trường.
> Nguồn số liệu: `eda_output/eda_summary.json`, `eda_output/scene_scale.json`, `eda_output/view_direction_ood.json`, và số đo trực tiếp thêm trên `points3D.bin` cho riêng scene này.
> Cập nhật lần cuối: 2026-07-06.

---

## 1. Vì sao chọn HCM1439 làm scene benchmark

HCM1439 là scene **duy nhất** trong 13 scene có **cả hai** rủi ro cùng lúc:
1. Ít ảnh train nhất (`EDA_FINDINGS.md` §1)
2. Chứa test view duy nhất bị xác định là extrapolation về góc nhìn (`EDA_FINDINGS.md` §5.2)

Không scene nào khác trong 13 scene có cả 2 đặc điểm này cùng lúc — đây là "worst case" tự nhiên của bộ dữ liệu vòng 1, nên là tín hiệu rõ nhất để biết pipeline/regularization có thực sự robust hay không.

## 2. Số liệu tổng hợp

| Khía cạnh | Số liệu HCM1439 | So với 13 scene | Nguồn |
|---|---|---|---|
| Số ảnh train | 103 | Thấp nhất (ngưỡng công bố 150–300) | `eda_summary.json` §1 |
| Số test pose | 26 | Thấp nhất | `eda_summary.json` §1 |
| Registration rate (đã sửa lỗi) | 100% | Bằng 13/13 scene | `EDA_FINDINGS.md` §2 |
| Số điểm sparse (`points3D.bin`) | 48,347 | — | đo trực tiếp |
| Reprojection error (mean / median) | 1.07 / 1.01 px | Tốt hơn nhẹ so với mức 1.2–1.4px đo trên 3 scene mẫu gốc ở §6 — không phải điểm yếu | đo trực tiếp trên `points3D.bin` |
| Track length (median / mean) | **3.0** / 4.83 | Thấp hơn median chung (4–5 ảnh/điểm, §6) → constraint tam giác hóa yếu hơn mức trung bình | đo trực tiếp trên `points3D.bin` |
| Test camera ngoài bbox train (vị trí, margin 5%) | 0/26 (0%) | Bằng 13/13 scene — interpolation vị trí | `eda_summary.json` |
| View direction — test NN median | 2.13° | Cao thứ 2 trong 13 scene (mức chung ~1–1.5°) | `eda_output/view_direction_ood.json`, `EDA_FINDINGS.md` §5.2 |
| View direction — test NN max | **28.5°** | **Cao nhất trong 13 scene** | như trên |
| View direction — % test vượt ngưỡng train | **3.8%** | **Cao nhất trong 13 scene** (hầu hết scene khác = 0%) | như trên |
| Test pitch min (nhìn xuống nhiều nhất) | **−86.0°** | **Sâu nhất trong 13 scene** (train chỉ tới −65°, lệch 21° dưới sàn train) | như trên |
| Scene scale: full bbox diag | 195.9 | Trong khoảng chung (168–366) | `eda_output/scene_scale.json` |
| Scene scale: camera-distance filter diag | 34.2 | Trong khoảng chung (26–43) | như trên |
| Scene scale: camdist/camera-cluster ratio | 1.50× | Đúng mức trung bình 13 scene (~1.5×) — **không có bất thường riêng ở khía cạnh scale** | như trên |

## 3. Diễn giải rủi ro

- **Track length thấp hơn trung bình (median 3.0 vs 4–5 chung)** — kết hợp với **ít ảnh train nhất (103)**, dễ hiểu vì ít ảnh hơn → ít overlap hơn → mỗi điểm 3D được ít ảnh nhìn thấy hơn → constraint tam giác hóa yếu hơn → rủi ro floater cao hơn mức trung bình khi train 3DGS/NeRF (đúng cơ chế đã mô tả ở `FLOATER_REGULARIZATION_PLAN.md` §1).
- **Reprojection error KHÔNG phải vấn đề** — thực ra tốt hơn nhẹ so với các scene khác, xác nhận chất lượng SfM/bundle-adjustment gốc vẫn ổn dù ít ảnh hơn. Rủi ro của scene này nằm ở **độ phủ (coverage)**, không phải **độ chính xác (accuracy)** của sparse model.
- **1 test view nadir OOD (pitch −86°)** là rủi ro độc lập, không liên quan đến track length/scale — đây là rủi ro về **phân bố pose**, đã phân tích chi tiết ở `EDA_FINDINGS.md` §5.2.
- **Scene scale không có gì bất thường** — tỷ lệ camdist/camera-cluster (1.50×) đúng bằng mức trung bình 13 scene, nghĩa là filter ở `scripts/scene_scale.py` hoạt động ổn định cho scene này, không cần xử lý riêng.

**Kết luận:** HCM1439 rủi ro thực sự tập trung ở **2 điểm cụ thể** — (a) track length thấp do ít ảnh, và (b) 1 khung nadir OOD — không phải một vấn đề lan tỏa toàn scene. Điều này gợi ý regularization tổng quát (mục 3.1–3.3 trong `FLOATER_REGULARIZATION_PLAN.md`) nhiều khả năng đủ xử lý, không cần biện pháp đặc thù cho scene này (và cũng không được phép hardcode riêng theo luật thi, đã nêu ở plan đó).

## 4. Việc còn thiếu để chạy benchmark thật (huấn luyện + render + metric)

- **Môi trường:** cần cài CUDA-enabled PyTorch khớp driver CUDA 11.6 hiện có (hiện tại là bản CPU-only `2.8.0+cpu`).
- **Baseline code:** chưa clone `graphdeco-inria/gaussian-splatting` — cần clone + compile 2 submodule CUDA (`diff-gaussian-rasterization`, `simple-knn`).
- **Thời gian ước tính:** train + render + tính LPIPS/SSIM/PSNR cho 1 scene thường mất 30–60+ phút tùy GPU thực tế — cần dành budget phiên riêng, không làm trong phiên phân tích dữ liệu hôm nay.
- **Đề xuất thứ tự khi bắt đầu train thật** (nối `FLOATER_REGULARIZATION_PLAN.md` §5): train HCM1439 trước tiên (rủi ro cao nhất) song song với 1 scene "dễ" trong `public_set` (có ảnh test thật để đối chiếu trực tiếp, ví dụ `hcm0031`) làm mốc so sánh.
