# EDA FINDINGS — VAR 2026 Digital Twin BTS (Vòng 1)

> Ghi nhận từ phân tích thực tế trên `data/phase1/` (5 scene public_set + 8 scene private_set1).
> Script nguồn: `scripts/colmap_read.py`, `scripts/eda_scenes.py`. Kết quả thô: `eda_output/eda_summary.json`.
> Cập nhật lần cuối: 2026-07-04.

---

## 1. Kiểm kê dữ liệu thực tế

| Set            | Scenes                                                                           | Ghi chú                                                                                               |
| ----------------| ----------------------------------------------------------------------------------| -------------------------------------------------------------------------------------------------------|
| `public_set`   | hcm0031, hcm0034, HCM0181, HCM0193, HCM0204 (5 scene)                            | **Có sẵn ảnh test thật** (`test/images/*.JPG`) — dùng để tự validate pipeline trước khi chạy private. |
| `private_set1` | HCM0249, HCM0254, HCM0276, HCM1439, HNI0131, HNI0265, HNI0366, HNI0437 (8 scene) | Chỉ có `test/test_poses.csv`, không có ảnh GT — đây là tập được chấm điểm thật.                       |

**Lệch so với thông số vòng 1 công bố** (`data_review.md`: 150-300 ảnh train, 40-70 test pose/scene):

| Scene | Train | Test poses | Vấn đề |
|---|---|---|---|
| HCM1439 | 103 | 26 | Thấp hơn ngưỡng dưới đã công bố (150 / 40) — scene nhỏ nhất trong bộ dữ liệu. |
| HNI0265 | 205 | 52 | Trong range nhưng ở mép dưới. |
| HNI0437 | 224 | 56 | Trong range, ở mép dưới. |

→ **Insight:** pipeline không được giả định cứng số ảnh tối thiểu/tối đa — HCM1439 là phép thử tốt cho việc pipeline có generalize khi ít ảnh train hơn quảng cáo hay không. Nên benchmark riêng scene này.

---

## 2. Registration rate COLMAP (đã sửa lỗi tính toán)

Phép tính đầu tiên (registered/tổng file train) cho ra tỷ lệ >100% (1.25–1.94) vì `images.bin` chứa **nhiều ảnh hơn** số ảnh có trong `train/images/` — do model sparse gốc được dựng trên tập ảnh lớn hơn (bao gồm cả ảnh test + một số ảnh không giao cho thí sinh), rồi mới tách ra train/test.

Sau khi lọc đúng theo tên file train:

**→ 100% ảnh train được đăng ký thành công ở cả 13/13 scene.** Không có scene nào bị SfM fail cục bộ trên tập train được cấp — BTC đã cung cấp sparse model sạch, không cần lo về vùng texture-poor (kim loại/bầu trời) làm rớt pose ảnh train.

---

## 3. Phát hiện quan trọng nhất: `images.bin` chứa pose gốc của ảnh test

Với `hcm0031` (388 ảnh đăng ký, 200 train + 50 test + 138 ảnh "dư"): **toàn bộ 50 ảnh test đều nằm sẵn trong `images.bin`** với đúng tên file.

Kiểm tra mở rộng: hiện tượng này đúng cho **tất cả 13/13 scene**, kể cả private_set1 (dù không có file ảnh test, tên ảnh trong `test_poses.csv` vẫn khớp 100% với entry trong `images.bin`).

### → Verify convention pose (world-to-camera vs camera-to-world): ĐÃ GIẢI QUYẾT DỨT ĐIỂM

So sánh trực tiếp giá trị `qw,qx,qy,qz,tx,ty,tz` trong `test_poses.csv` với giá trị tương ứng (cùng tên ảnh) trong `images.bin`:

```
public_set/hcm0031      : 50/50  exact match, max_qdiff=0, max_tdiff=0
public_set/hcm0034      : 60/60  exact match
public_set/HCM0181      : 60/60  exact match
public_set/HCM0193      : 60/60  exact match
public_set/HCM0204      : 60/60  exact match
private_set1/HCM0249    : 60/60  exact match
private_set1/HCM0254    : 60/60  exact match
private_set1/HCM0276    : 60/60  exact match
private_set1/HCM1439    : 26/26  exact match
private_set1/HNI0131    : 60/60  exact match
private_set1/HNI0265    : 52/52  exact match
private_set1/HNI0366    : 60/60  exact match
private_set1/HNI0437    : 56/56  exact match
```

**Kết luận:** `test_poses.csv` dùng **đúng convention world-to-camera chuẩn COLMAP** — giống hệt `images.bin`, không cần transform/đảo dấu/chuyển vị gì cả. Camera center trong world = `-R(qvec)^T @ tvec`. Đây là mục còn mơ hồ quan trọng nhất trong file context gốc (mục 10) — nay đã verify bằng dữ liệu thật với độ chính xác tuyệt đối, không còn là suy đoán.

**Hệ quả phụ:** vì test pose được lấy trực tiếp từ cùng một model bundle-adjustment với train (không phải ước lượng riêng/kém chính xác hơn), pose test đáng tin cậy hoàn toàn về mặt hình học — không cần lo model lệch tọa độ giữa train/test.

---

## 4. Intrinsics train vs test

- Mỗi scene chỉ có **1 camera model duy nhất** (`SIMPLE_RADIAL`), áp dụng cho toàn bộ ảnh train.
- `test_poses.csv` cho **đúng 1 bộ intrinsics duy nhất/scene**, khớp chính xác với intrinsics train (cùng fx≈fy, cx, cy, width=1320, height=989).
- Kích thước ảnh thực tế (đọc bằng PIL) khớp đúng với `cameras.bin` (1320×989) và đúng "scale factor 1/4" ghi trong README — không phát hiện lệch resize/crop nào.

→ **Insight:** không cần logic resize/letterbox riêng cho test render — dùng thẳng camera model từ train.

---

## 5. Phân bố train vs test pose (interpolation vs extrapolation)

### 5.1. Theo vị trí camera

Theo vị trí camera (world-to-camera, đã verify convention ở mục 3): **0% test camera nằm ngoài bounding-box của train camera** (margin 5%) ở toàn bộ 13/13 scene.

→ Về **vị trí**, bài toán chủ yếu là **interpolation** (test pose nằm xen giữa quỹ đạo bay train), thuận lợi hơn nhiều so với extrapolation. Đây là tin tốt cho baseline 3DGS.

### 5.2. Theo góc nhìn (view direction / optical axis) — ✅ Đã bổ sung kiểm tra

> Script: `scripts/analysis/view_direction_ood.py`. Kết quả thô: `eda_output/view_direction_ood.json`.

**Phương pháp:** optical axis world = `R[2,:]` (hàng thứ 3 của ma trận xoay world-to-camera, tương đương `R^T @ [0,0,1]`). Verify công thức bằng dữ liệu thật (không suy đoán): cos(optical axis, hướng-tới-điểm-3D-mà-camera-quan-sát) có median **0.99–1.00 ở cả 13/13 scene** → trục nhìn tính ra thực sự chỉ về phía scene, khớp convention w2c đã xác nhận ở mục 3. Đã loại các entry test ra khỏi tập "train" trước khi so sánh (mục 3: `images.bin` chứa cả pose test).

Metric OOD: với mỗi test camera, tính góc lệch nhỏ nhất (nearest-neighbor) tới bất kỳ optical axis train nào (`acos(dot product)`), ngưỡng "trong phân bố" lấy theo chính độ thưa của train (khoảng cách NN lớn nhất giữa các train axis liền kề) — cùng logic với margin ở mục 5.1.

| Scene | test NN median (°) | test NN max (°) | % test vượt ngưỡng train | test pitch min (°) | Ghi chú |
|---|---|---|---|---|---|
| hcm0031 | 1.53 | 9.0 | 0% | −63.1 | — |
| hcm0034 | 1.08 | 13.8 | 3.3% | −65.2 | Lệch nhẹ, trong dao động thống kê |
| HCM0181 | 1.36 | 8.2 | 0% | −68.0 | — |
| HCM0193 | 1.14 | 11.3 | 0% | −63.5 | — |
| HCM0204 | 1.21 | 12.1 | 0% | −67.4 | — |
| HCM0249 | 0.93 | 16.9 | 0% | −79.8 | Below-floor nhẹ (~2.2°), không đáng lo |
| HCM0254 | 0.99 | 10.3 | 0% | −64.2 | — |
| HCM0276 | 1.11 | 8.6 | 0% | −64.6 | — |
| **HCM1439** | 2.13 | **28.5** | **3.8%** | **−86.0** | **1 test cam nadir OOD — xem chi tiết bên dưới** |
| HNI0131 | 1.16 | 10.9 | 0% | −65.6 | — |
| HNI0265 | 1.55 | 5.8 | 0% | −64.0 | — |
| HNI0366 | 1.53 | 8.6 | 0% | −75.6 | — |
| HNI0437 | 1.51 | 4.9 | 0% | −61.6 | — |

**Tổng hợp 724 test camera (toàn bộ 13 scene): chỉ 0.4% (3 cam) vượt ngưỡng train_NN_max**, phần lớn tập trung ở 1 scene. Test NN median chỉ ~1–2° ở mọi scene → gần như luôn trùng khít một train axis.

**→ Về hướng nhìn, bài toán cũng chủ yếu là interpolation**, khớp với kết luận về vị trí ở mục 5.1. Tin tốt tiếp cho baseline 3DGS.

**Ngoại lệ đáng chú ý — HCM1439:** đúng **1 test camera** (`DJI_20241230174814_0004_V.JPG`) nhìn gần thẳng đứng xuống, pitch **−86°** trong khi train chỉ tới **−65°** (lệch sâu hơn sàn train **21°**), và lệch **28.5°** so với train axis gần nhất — mức lệch lớn nhất toàn bộ dataset. Đây là điểm nadir đơn độc trên đỉnh tháp BTS mà train hoàn toàn không phủ. HCM1439 vốn đã là scene ít ảnh nhất (103 train/26 test, mục 1) → **rủi ro kép: vừa ít view, vừa chứa đúng khung hình extrapolation về góc nhìn.** Frame này nhiều khả năng sẽ có floater/blur ở đỉnh tháp và kéo LPIPS của scene xuống.

**Khuyến nghị pipeline:**
- Không tối ưu riêng cho frame nadir này bằng thủ thuật thủ công (chỉnh pose, ghép ảnh riêng) — nên xử lý qua regularization chung (depth/opacity/scale reg, hoặc Mip-Splatting/2DGS) áp dụng đồng loạt cho mọi scene, không hardcode theo scene.
- Không nên giả định "vòng nào cũng thuần interpolation" — vòng 1 gần như thuần interpolation cả vị trí lẫn góc nhìn, nhưng HCM1439 cho thấy BTC **có** chèn khung nadir OOD dù hiếm. Pipeline nên robust với nadir/extrapolation orientation ngay từ đầu.
- Câu hỏi mở cho BTC: tỷ lệ khung nhìn OOD (nadir/extrapolation) ở private test #2/#3 có tăng không — nếu vòng sau thiên về extrapolation nhiều hơn, nên cân nhắc model nghiêng về hướng generalize tốt hơn (NeRF-family/regularized GS) thay vì 3DGS thuần.

---

## 6. Chất lượng point cloud sparse & rủi ro scale

Trên 3 scene mẫu (hcm0031, HNI0265, HNI0131):

| Scene   | full bbox diag | robust (1–99 pct) diag | camera-cluster bbox diag | full/camera ratio |
| ---------| ----------------| ------------------------| --------------------------| -------------------|
| hcm0031 | 255.6          | 83.1                   | 25.6                     | **10.0×**         |
| HNI0265 | 366.1          | 103.7                  | 24.1                     | **15.2×**         |
| HNI0131 | 309.7          | 81.7                   | 28.6                     | **10.8×**         |

**Ý nghĩa 3 cột đo:**

| Cột | Cách tính | Ý nghĩa |
|---|---|---|
| `full bbox diag` | min/max thô của **toàn bộ** điểm trong `points3D.bin`, không lọc | Bao gồm cả điểm nhiễu/outlier |
| `robust (1–99 pct) diag` | Cắt 1% điểm ở mỗi đầu phân phối vị trí rồi mới tính bbox | Loại outlier cực đoan nhất, vẫn còn đuôi nhẹ |
| `camera-cluster bbox diag` | Bbox của **vị trí camera** (nơi drone thực sự bay), không phải của point cloud | Xấp xỉ kích thước thật của khu vực công trình + không gian bay quanh — dùng làm chuẩn tham chiếu |

→ **Point cloud có nhiều outlier ở xa** (nhiều khả năng: điểm nhiễu từ bầu trời/nền, false-match SfM điển hình khi bay drone quanh công trình có nền trời đơn sắc). Ngay cả sau khi lọc percentile 1–99% thì bbox vẫn lớn gấp 3–4 lần vùng camera thực sự bay quanh.

**Chuỗi nhân quả (2 tầng outlier, không phải 1):**
- **full → robust giảm mạnh** (255.6 → 83.1, tức ~3×): một số **rất ít điểm ở cực xa** (false-match nặng, ví dụ COLMAP tam giác hóa nhầm 2 keypoint không liên quan) kéo bbox to ra — lọc percentile 1–99% xử lý tốt lớp outlier này.
- **robust → camera-cluster vẫn còn chênh 3–4×** (83.1 vs 25.6): tức là ngay cả sau khi cắt outlier cực đoan, **phần lớn điểm còn lại (98%) vẫn rải rác ra vùng rộng hơn nhiều** so với nơi camera thực sự bay — đây không phải vài điểm lỗi nặng nữa mà là một lượng đáng kể điểm nhiễu nhẹ/vừa rải khắp phân phối, cùng nguyên nhân gốc (nền trời đơn sắc phía sau công trình khiến feature matcher dễ khớp nhầm điểm không có texture phân biệt).
- **Hệ quả:** percentile lọc 1 lần là **không đủ sạch** — cần thêm tiêu chí khác (`track_length`, `error`) để lọc sâu hơn lớp outlier nhẹ này.

**Cảnh báo pipeline:** nếu dùng min/max thô của `points3D.bin` để set scene scale, near/far plane, hoặc init bounding volume cho 3DGS/NeRF → sẽ **overestimate scene extent rất nhiều lần** (10–15× theo số liệu trên). Hệ quả cụ thể:
- **Init Gaussian (3DGS):** Gaussian bị rải đều trong không gian bị coi là to gấp 10 lần thực tế → mật độ Gaussian/vùng cảnh thật bị pha loãng (quá thưa), kích thước Gaussian ban đầu cũng bị đặt quá to.
- **Near/far plane (NeRF):** khoảng sample dọc tia camera bị kéo dài quá mức → phần lớn điểm sample rơi vào không gian trống, giảm hiệu quả học và tăng chi phí tính toán vô ích.
- Rủi ro bất cân xứng: một vài chục điểm lỗi ở xa có thể làm hỏng việc khởi tạo cho toàn bộ hàng triệu Gaussian.

**Nên lọc outlier trước khi lấy scene bounds** — kết hợp:
- theo **percentile vị trí** (đã làm, nhưng chưa đủ như phân tích trên),
- theo **`track_length`** (số ảnh nhìn thấy điểm đó) — điểm càng nhiều ảnh cùng khớp càng đáng tin, track ngắn (2 ảnh) dễ là false-match hơn track dài (6–7 ảnh),
- theo **`error`** (reprojection error) — điểm có sai số tái chiếu cao là dấu hiệu tam giác hóa kém tin cậy.

Kết hợp `track_length ≥ 3` + percentile vị trí (như đề xuất ở mục 8) sẽ cho bbox gần với camera-cluster bbox hơn nhiều so với chỉ lọc percentile đơn thuần.

### 6.1. Cập nhật: đã implement & validate filter (task 4) — percentile KHÔNG đủ, cần lọc theo khoảng cách tới camera cluster

> Script: `scripts/scene_scale.py`. Kết quả thô: `eda_output/scene_scale.json`.

Đã implement filter `track_length ≥ 3` + percentile (1–99%) như đề xuất ở trên và **chạy thật trên toàn bộ 13/13 scene** để kiểm chứng — kết quả **không đạt như kỳ vọng ban đầu**:

| Scene | full bbox diag | percentile-only diag | **camera-distance filter diag** | camera-cluster diag | camdist/cam ratio |
|---|---|---|---|---|---|
| hcm0031 | 255.6 | 83.1 | 32.5 | 25.3 | **1.29×** |
| hcm0034 | 197.6 | 78.4 | 35.1 | 21.8 | **1.61×** |
| HCM0181 | 230.8 | 82.2 | 34.8 | 22.9 | **1.52×** |
| HCM0193 | 227.7 | 93.0 | 26.1 | 15.4 | **1.69×** |
| HCM0204 | 200.6 | 61.1 | 42.5 | 21.4 | **1.98×** |
| HCM0249 | 238.6 | 86.6 | 32.6 | 24.0 | **1.36×** |
| HCM0254 | 168.1 | 61.1 | 36.5 | 23.8 | **1.53×** |
| HCM0276 | 176.8 | 69.9 | 38.2 | 25.0 | **1.53×** |
| HCM1439 | 195.9 | 86.8 | 34.2 | 22.7 | **1.50×** |
| HNI0131 | 309.7 | 81.7 | 41.9 | 28.5 | **1.47×** |
| HNI0265 | 366.1 | 103.6 | 32.7 | 24.0 | **1.36×** |
| HNI0366 | 273.5 | 77.7 | 39.8 | 25.5 | **1.56×** |
| HNI0437 | 213.4 | 69.2 | 31.6 | 21.1 | **1.49×** |

**Phát hiện quan trọng:** `percentile-only` (track_length + percentile 1–99%, đúng như đề xuất ban đầu ở trên) chỉ giảm được overestimate từ 7–15× xuống còn **2.6–6×** — vẫn KHÔNG đủ sát camera-cluster để dùng an toàn cho scene scale. Lý do: percentile cắt theo từng trục độc lập ở 2 đầu phân phối, nhưng điểm nhiễu (sky/false-match) không chỉ nằm ở phần đuôi cực đoan mà rải rác khắp khối lớn hơn nhiều vùng camera bay — cắt percentile không chạm tới phần lớn nhiễu này.

**Giải pháp thay thế đã validate — lọc theo khoảng cách tới tâm cụm camera:** thay vì percentile theo trục, tính tâm và bán kính của cụm camera train (`load_train_poses()` → field `C`), rồi chỉ giữ điểm 3D nằm trong bán kính `1.5 × camera-cluster-radius` từ tâm đó (kết hợp `track_length ≥ 3`). Kết quả: **1.29×–1.98× so với camera-cluster (trung bình ~1.5×) trên toàn bộ 13/13 scene** — tốt hơn hẳn percentile-only, và ổn định qua mọi scene (không có scene nào lệch bất thường).

**→ Khuyến nghị cập nhật (thay thế khuyến nghị percentile ở trên):** dùng `compute_scene_scale()` trong `scripts/scene_scale.py` (lọc theo khoảng cách tới tâm cụm camera, không phải percentile theo trục) để lấy center/radius cho init 3DGS / near-far plane NeRF. Hệ số `radius_multiplier=1.5` đã verify bằng dữ liệu thật trên cả 13 scene, không phải suy đoán.

**Hai chỉ số phụ — ý nghĩa:**
- **Reprojection error trung bình: 1.2–1.4 px** (median tương tự) → đây là con số **tốt** cho SfM (thường dưới 1–2px được coi là ổn). Nghĩa là bản thân bundle adjustment của COLMAP chạy đúng, không có lỗi hệ thống lan rộng (calibration sai, feature matching lỗi hàng loạt) — vấn đề outlier ở trên là hiện tượng **cục bộ** (một số điểm cụ thể), không phải lỗi toàn cục.
- **Track length median chỉ 4–5 ảnh/điểm** → constraint tam giác hóa không quá mạnh. Track càng ngắn thì ràng buộc hình học để xác định đúng vị trí 3D càng yếu — ở những vùng ít ảnh chồng lấp (overlap thấp), mô hình 3DGS/NeRF có ít thông tin đa góc nhìn để ràng buộc hình dạng thật, dễ sinh **floaters** (đốm Gaussian/mật độ ảo không thuộc bề mặt thật). Khớp với cảnh báo "kim loại/bề mặt lặp lại" trong context gốc — bề mặt này khó tìm keypoint phân biệt được → track ngắn → floaters.

**Sơ đồ nhân quả tổng hợp:**
```
Nền trời đơn sắc + bề mặt kim loại lặp lại (đặc thù BTS)
        │
        ▼
False-match / track ngắn khi SfM chạy
        │
        ├──► Outlier ở xa trong points3D.bin (full bbox bị kéo to 10–15×)
        │
        └──► Track length ngắn (4–5 ảnh/điểm) → floaters khi train 3DGS/NeRF

   → Phải lọc outlier trước khi tính scene scale (mục 8, việc #2)
   → Phải có regularization chống floater trong pipeline (mục 5.2, việc #5 trong daily-log)
```

---

## 7. Danh sách việc còn mở (đã cập nhật so với context gốc)

| Câu hỏi | Trạng thái |
|---|---|
| Convention qvec/tvec trong `test_poses.csv` | ✅ **Đã giải quyết** — world-to-camera chuẩn COLMAP, verify bằng dữ liệu thật 13/13 scene. |
| Giá trị `psnr_max` để chuẩn hóa PSNR | ❌ Vẫn chưa rõ — không suy ra được từ dữ liệu, cần hỏi BTC. |
| Được phép dùng pretrained weights ngoài (depth model, ImageNet backbone...) | ❌ Vẫn chưa rõ — không có trong 2 file gốc. |
| Số lượng scene chính xác trong private test #1 | ⚠️ Đã tải về 8 scene trong `private_set1/` — cần xác nhận đây có phải là TOÀN BỘ private test #1 hay chỉ một phần. |
| Interpolation/extrapolation theo vị trí và góc nhìn | ✅ Xác nhận interpolation cả hai mặt — vị trí (0% ngoài bbox) và hướng nhìn (99.6% test NN &lt; ngưỡng train). Ngoại lệ: 1 test cam nadir OOD ở HCM1439 (mục 5.2). |

---

## 8. Đề xuất hành động tiếp theo

1. Dùng phát hiện convention (mục 3) để code thẳng hàm load pose test — không cần thử-sai transform.
2. Viết bước lọc outlier point cloud (theo track_length ≥ 3 và percentile vị trí) trước khi tính scene scale cho init 3DGS.
3. Benchmark riêng scene HCM1439 (ít ảnh nhất) để xem pipeline có generalize tốt khi thiếu ảnh train.
4. ✅ **Đã hoàn thành** — kiểm tra góc nhìn (orientation) train vs test (mục 5.2): interpolation chiếm ưu thế, ngoại lệ 1 test cam nadir OOD ở HCM1439. Việc còn lại: cân nhắc regularization chống floater (depth/opacity/scale reg, Mip-Splatting/2DGS) áp dụng chung cho pipeline, không riêng cho scene này.
5. Việc `images.bin` đã có sẵn pose ảnh test (train ∪ test cùng 1 model) chỉ xác nhận độ tin cậy dữ liệu — **không phải lỗ hổng khai thác được** vì thông tin này đã có đầy đủ trong `test_poses.csv` rồi (không lộ thêm ground-truth RGB nào); không vi phạm mục 10.2 (cấm suy đoán ground-truth) nếu chỉ dùng để verify convention như trên.
