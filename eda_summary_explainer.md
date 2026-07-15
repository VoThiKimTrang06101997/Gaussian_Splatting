# Giải thích chi tiết file `eda_output/eda_summary.json`

> File này giải thích **từng con số, từng trường (field)** có trong `eda_summary.json` bằng ngôn ngữ đơn giản nhất có thể — hạn chế thuật ngữ chuyên ngành, chỗ nào bắt buộc phải dùng thì sẽ giải thích ngay bên cạnh. Mục tiêu: đọc xong file này, bạn hiểu được **mọi con số trong `eda_summary.json` đang nói lên điều gì**, không cần đọc code.
>
> Nguồn sinh ra file: `scripts/eda_scenes.py`. Các ví dụ số liệu dưới đây lấy trực tiếp từ dữ liệu thật (13 scene) trong `eda_output/eda_summary.json`.

---

## 0. File này là gì, cấu trúc ra sao?

`eda_summary.json` là một **danh sách (list)** gồm **13 phần tử** — mỗi phần tử là một cái "hồ sơ tóm tắt" cho **1 scene** (1 trạm BTS được chụp ảnh). Mỗi hồ sơ có khoảng 24 con số/thông tin, mô tả:

- Scene đó có bao nhiêu ảnh, bao nhiêu camera đã "dựng" được vị trí.
- Ống kính camera (intrinsics) thông số ra sao.
- Đám mây điểm 3D (point cloud) — kết quả dựng hình sơ bộ từ ảnh — to cỡ nào.
- Có bằng chứng gì cho biết cách đọc tọa độ camera (pose) là đúng hay không.
- Ảnh cần sinh ra (test) có nằm trong "vùng đã biết" hay là vùng hoàn toàn mới.

**Thuật ngữ sẽ gặp nhiều lần, giải thích trước 1 lần cho gọn:**

- **SfM (Structure-from-Motion)**: kỹ thuật dựng lại vị trí camera + một số điểm 3D sơ bộ của cảnh vật, chỉ từ nhiều tấm ảnh chụp từ các góc khác nhau — không cần thiết bị đo 3D nào khác. Công cụ dùng ở đây là **COLMAP**.
- **Pose (tư thế camera)**: thông tin đầy đủ về "camera đứng ở đâu và nhìn hướng nào" khi chụp 1 tấm ảnh. Gồm 2 phần: **vị trí** (ở đâu trong không gian) và **hướng nhìn** (xoay thế nào).
- **Intrinsics (thông số nội tại của ống kính)**: các con số mô tả bản thân cái camera/lens (không liên quan gì đến vị trí nó đứng) — ví dụ độ "zoom", điểm chính giữa của cảm biến.
- **Bounding box (hộp bao)**: hộp chữ nhật nhỏ nhất bao trọn hết một tập điểm. Ví dụ: bao hết vị trí của các camera, hoặc bao hết đám mây điểm 3D.
- **Centroid (trọng tâm)**: điểm "trung bình cộng" tọa độ của một tập điểm — hình dung như tâm khối lượng.
- **Outlier (điểm nhiễu/lệch bất thường)**: điểm dữ liệu nằm quá xa/lệch hẳn so với phần lớn dữ liệu còn lại, thường là do lỗi tính toán chứ không phản ánh đúng thực tế.

---

## 1. Nhóm A — Thông tin cơ bản của scene

### `set`
Scene này thuộc bộ nào: `"public_set"` (5 scene, có sẵn ảnh test thật để tự kiểm tra) hay `"private_set1"` (8 scene, chỉ có tọa độ camera test chứ không có ảnh thật — đây là bộ dùng để **chấm điểm thật**).

### `scene`
Tên scene (tên trạm BTS), ví dụ `"hcm0031"`, `"HCM1439"`. Dùng để đối chiếu với thư mục dữ liệu (`data/phase1/.../<scene>/`).

### `n_train_files`
Số lượng ảnh dùng để **train** (dùng để dựng scene 3D). Ví dụ: `hcm0031` có 200 ảnh, `HCM1439` chỉ có 103 ảnh (ít nhất trong 13 scene).

### `n_test_poses`
Số lượng "tư thế camera" (pose) mà mô hình cần **tự sinh ra ảnh RGB** tương ứng — đây chính là phần sẽ bị chấm điểm. Ví dụ: `hcm0031` cần sinh 50 ảnh, `HCM1439` chỉ cần 26 ảnh.

---

## 2. Nhóm B — Việc "đăng ký" ảnh trong COLMAP

Khi COLMAP xử lý một tập ảnh, nó sẽ cố gắng xác định vị trí/hướng chụp (pose) cho **từng ảnh**. Một ảnh được xác định thành công gọi là ảnh đã **"đăng ký" (registered)**. Có ảnh có thể *không* đăng ký được (COLMAP "bó tay") nếu ảnh quá mờ, quá ít điểm đặc trưng để nhận diện (ví dụ chụp toàn bầu trời).

### `n_registered`
Tổng số ảnh mà COLMAP đăng ký thành công, **tính trên toàn bộ file `images.bin`** (file này có thể chứa nhiều ảnh hơn — bao gồm cả ảnh test và một số ảnh không giao cho thí sinh, xem thêm ở mục "Lưu ý" bên dưới).

### `registration_rate`
= `n_registered / n_train_files`.

**Lưu ý quan trọng:** con số này có thể **lớn hơn 1 (tức trên 100%)** — ví dụ `hcm0031` là 1.94 (194%). Đây **không phải là lỗi tính toán** hay điềm xấu. Lý do: `images.bin` (nơi tính `n_registered`) chứa **nhiều ảnh hơn** số ảnh train được giao (`n_train_files`) — vì mô hình COLMAP gốc được BTC dựng trên một tập ảnh lớn hơn (gồm cả ảnh train + ảnh test + một số ảnh không giao cho thí sinh), rồi mới cắt ra phần train để giao cho thí sinh. Sau khi lọc đúng lại theo tên file ảnh train thật sự, tỷ lệ đăng ký thành công là **100% ở toàn bộ 13/13 scene** (xem `EDA_FINDINGS.md` mục 2) — nghĩa là không có ảnh train nào bị COLMAP "bỏ rơi".

### `n_distinct_train_cameras`
Số lượng **camera model khác nhau** dùng trong scene. Ở cả 13/13 scene, giá trị này luôn là `1` — nghĩa là toàn bộ ảnh train trong 1 scene đều được chụp bằng **cùng một loại ống kính/cảm biến** (dù có nhiều ảnh, mỗi ảnh 1 vị trí khác nhau, nhưng thông số ống kính giống hệt nhau).

---

## 3. Nhóm C — Thông số ống kính (camera intrinsics)

### `train_intrinsics_sample`
Một ví dụ mẫu của thông số ống kính dùng cho ảnh train. Có dạng:

```json
{
  "model": "SIMPLE_RADIAL",
  "width": 1320,
  "height": 989,
  "params": [925.68, 660.0, 494.5, 0.01]
}
```

- **`model`**: tên "công thức" mô tả ống kính. `SIMPLE_RADIAL` là công thức đơn giản: 1 tiêu cự dùng chung cho cả 2 chiều ngang/dọc, cộng thêm 1 hệ số méo ống kính (distortion).
- **`width`, `height`**: kích thước ảnh, tính bằng pixel (ở đây: 1320 × 989).
- **`params`**: 4 con số theo đúng thứ tự `[f, cx, cy, k]`:
  - `f` (925.68): **tiêu cự (focal length)**, tính bằng pixel — con số này quyết định độ "zoom"/góc nhìn rộng hay hẹp của ảnh. `f` càng lớn → ảnh càng "zoom gần" (góc nhìn hẹp); `f` càng nhỏ → ảnh càng "góc rộng".
  - `cx, cy` (660.0, 494.5): **tâm quang học (principal point)** — điểm trên ảnh mà trục ống kính chiếu thẳng xuống. Thường gần giữa ảnh (ở đây đúng bằng width/2, height/2) nhưng có thể lệch nhẹ do đặc tính lens thật.
  - `k` (0.01): hệ số **méo ảnh dạng tròn (radial distortion)** — mô tả việc ảnh có bị "phồng"/"lõm" nhẹ ở rìa so với ảnh chụp lý tưởng hay không. Số càng gần 0 thì ảnh càng ít bị méo.

### `test_intrinsics_sample`
Tương tự như trên nhưng dành cho **ảnh test** (ảnh cần sinh ra), lấy trực tiếp từ file `test_poses.csv`. Có dạng phẳng hơn (không gộp thành mảng `params`):

```json
{"fx": 925.68, "fy": 925.68, "cx": 660.0, "cy": 494.5, "width": 1320, "height": 989}
```

Ở đây `fx` và `fy` (tiêu cự theo chiều ngang và dọc) luôn **bằng nhau** — vì bản chất vẫn là công thức `SIMPLE_RADIAL` (1 tiêu cự dùng chung), chỉ là cách trình bày trong CSV tách thành 2 cột riêng cho tổng quát.

**Kiểm tra đã làm:** ở toàn bộ 13/13 scene, intrinsics của ảnh test **khớp chính xác** với intrinsics ảnh train (cùng `fx`, `cx`, `cy`, kích thước) — nghĩa là không cần lo phải resize/crop lại khi tạo ảnh output.

### `n_distinct_test_intrinsics`
Số bộ thông số ống kính khác nhau xuất hiện trong toàn bộ `test_poses.csv` của scene đó. Luôn bằng `1` ở mọi scene — mọi ảnh test trong 1 scene đều dùng chung 1 bộ thông số ống kính.

### `sample_train_image_actual_size` và `cameras_bin_size`
- `sample_train_image_actual_size`: kích thước **thật** của 1 ảnh train, đọc trực tiếp bằng cách mở file ảnh ra đo (không suy đoán).
- `cameras_bin_size`: kích thước ảnh mà COLMAP **ghi nhận** trong `cameras.bin`.

Hai con số này **khớp nhau tuyệt đối** ở mọi scene (`1320 × 989`) — xác nhận không có chuyện ảnh bị resize/cắt ngầm mà thông tin trong COLMAP không phản ánh đúng.

---

## 4. Nhóm D — Vị trí camera lúc chụp (train)

### `train_center_bbox_min` / `train_center_bbox_max`
Đây là **hộp bao (bounding box)** nhỏ nhất chứa trọn vị trí (3 tọa độ X, Y, Z) của **toàn bộ camera train** trong scene. `min` là góc nhỏ nhất (tọa độ X,Y,Z nhỏ nhất trong tất cả camera), `max` là góc lớn nhất.

Ví dụ `hcm0031`: `min = [-7.715, -9.986, -9.391]`, `max = [7.567, 4.343, 5.246]` — nghĩa là mọi camera train của scene này nằm gọn trong một hộp khoảng 15×14×15 đơn vị (đơn vị ở đây là đơn vị nội bộ do COLMAP tự đặt ra khi dựng scene, không phải mét thật — SfM không biết tỷ lệ thật ngoài đời trừ khi có thêm thông tin đo đạc).

*Mẹo hình dung: đây chính là "vùng không gian mà drone đã bay qua" khi chụp ảnh train.*

### `train_dist_to_centroid_median`
**Trung vị (median)** khoảng cách từ mỗi camera train đến **trọng tâm (centroid)** của cả cụm camera train. Con số này cho biết "bán kính điển hình" của quỹ đạo bay — ví dụ `hcm0031` = 3.1, nghĩa là một camera train điển hình cách tâm cụm khoảng 3.1 đơn vị.

*Vì sao dùng trung vị (median) chứ không phải trung bình (mean)? Trung vị ít bị ảnh hưởng bởi vài giá trị bất thường (outlier) hơn — ví dụ nếu có 1-2 camera bay lạc ra xa, trung bình sẽ bị kéo lệch nhưng trung vị thì không.*

Con số này còn được dùng làm "mốc so sánh" ở Nhóm F bên dưới, để kiểm tra xem tọa độ camera test có tuân theo cùng quy luật với camera train hay không.

---

## 5. Nhóm E — Đám mây điểm 3D (sparse point cloud)

Ngoài việc xác định vị trí camera, COLMAP còn tạo ra một **đám mây điểm 3D thưa (sparse point cloud)** — đây là những điểm đặc trưng (ví dụ góc cạnh, chi tiết dễ nhận diện) mà nó nhìn thấy được từ ít nhất 2 ảnh khác nhau và tính ra được tọa độ 3D gần đúng.

### `n_points3D`
Tổng số điểm 3D trong đám mây điểm của scene. Ví dụ `hcm0031` có 211,262 điểm, còn `HCM1439` (scene ít ảnh nhất) chỉ có 48,347 điểm.

*Lưu ý: nhiều điểm hơn KHÔNG hẳn là "tốt hơn". Con số này phụ thuộc texture (độ chi tiết bề mặt) và độ phủ góc nhìn của scene. Các bề mặt trơn/kim loại/bầu trời của trạm BTS thường sinh ít điểm thật (khó tìm chi tiết đặc trưng) nhưng đôi khi lại sinh ra điểm nhiễu (xem phần dưới).*

### `points3D_bbox_min` / `points3D_bbox_max`
Giống như hộp bao của camera ở Nhóm D, nhưng đây là hộp bao của **toàn bộ điểm 3D** (không phải camera). Ví dụ `hcm0031`: `min = [-106.8, -74.916, -44.1]`, `max = [65.993, 85.8, 54.125]`.

**Điều đáng chú ý:** so hộp bao điểm 3D (`points3D_bbox_min/max`) với hộp bao camera (`train_center_bbox_min/max`) ở cùng 1 scene, bạn sẽ thấy hộp bao điểm 3D **lớn hơn rất nhiều** — ví dụ ở `hcm0031`, camera chỉ trải trong khoảng ±10 đơn vị, nhưng điểm 3D trải tới ±100 đơn vị! Điều này có nghĩa là **có những điểm 3D nằm rất xa, lạc ra ngoài vùng camera bay thật sự** — đây là các điểm nhiễu (outlier) sinh ra do COLMAP "khớp nhầm" 2 điểm không thật sự liên quan (dễ xảy ra với nền trời đơn sắc hoặc bề mặt kim loại lặp lại của BTS). Đã có `scripts/scene_scale.py` để lọc bỏ các điểm này trước khi dùng số liệu để tính toán tỷ lệ (scale) cho việc train model 3D.

### `points3D_centroid`
Trọng tâm (tọa độ trung bình) của toàn bộ điểm 3D — tương tự khái niệm centroid đã giải thích ở phần đầu, nhưng áp dụng cho đám mây điểm thay vì camera.

### `scene_bbox_diag`
**Đường chéo** của hộp bao điểm 3D (`points3D_bbox_min/max`) — tức là khoảng cách xa nhất có thể giữa 2 điểm bất kỳ trong hộp đó. Đây là một cách nhanh để đo "kích thước scene trông có vẻ lớn cỡ nào" — nhưng như đã nói ở trên, con số này **bị thổi phồng** bởi các điểm nhiễu ở xa, nên **không nên dùng trực tiếp** con số này để quyết định tỷ lệ (scale) khi train model — ví dụ `hcm0031` có `scene_bbox_diag = 255.6`, trong khi vùng camera bay thực tế chỉ khoảng 25 đơn vị (gấp khoảng 10 lần!).

---

## 6. Nhóm F — Kiểm chứng "cách đọc" tọa độ camera (convention)

Đây là phần trả lời câu hỏi: khi đọc 7 con số `qw, qx, qy, qz, tx, ty, tz` trong `test_poses.csv`, ta nên hiểu chúng theo cách nào?

- `qw, qx, qy, qz` là 4 con số mô tả **hướng xoay** (gọi là "quaternion" — một cách toán học để mã hóa góc xoay trong không gian 3D, tránh được một số lỗi kỹ thuật mà cách mô tả góc xoay kiểu "yaw/pitch/roll" thông thường hay gặp).
- `tx, ty, tz` là 3 con số mô tả phần **tịnh tiến (translation)**.

**Vấn đề:** có 2 cách hiểu khả dĩ cho `tx,ty,tz`:
1. **"world-to-camera" (w2c, chuẩn COLMAP)**: `tx,ty,tz` KHÔNG phải là vị trí camera, mà là một phần của công thức chiếu điểm từ thế giới thực vào ảnh. Muốn ra vị trí camera thật, phải tính `C = -R^T × (tx,ty,tz)` (R là ma trận xoay suy ra từ quaternion).
2. **"as-is"**: giả sử đơn giản (nhưng khác thường) rằng `tx,ty,tz` chính là tọa độ camera trong thế giới thực, dùng thẳng không cần biến đổi gì.

Vì tài liệu gốc của cuộc thi không nói rõ dùng cách nào, nhóm phân tích đã thử **cả 2 cách** và xem cách nào cho ra kết quả hợp lý hơn.

### `test_w2c_dist_to_centroid_median`
Nếu dùng cách hiểu (1) — world-to-camera — để tính vị trí camera test, rồi đo khoảng cách trung vị từ các camera test này đến **cùng trọng tâm** của cụm camera train (đã tính ở Nhóm D) → ra con số này.

### `test_asis_dist_to_centroid_median`
Tương tự nhưng dùng cách hiểu (2) — as-is — để tính khoảng cách.

**Logic kiểm chứng:** camera test và camera train thuộc cùng 1 scene, cùng bay quanh 1 trạm BTS → về mặt vật lý, khoảng cách từ camera test đến trọng tâm chung phải **gần giống** khoảng cách từ camera train đến trọng tâm đó (`train_dist_to_centroid_median`, Nhóm D). Cách hiểu nào cho ra con số **gần với train hơn** thì cách đó nhiều khả năng đúng.

### `convention_guess`
Kết luận: `"w2c (COLMAP standard)"` nếu cách (1) khớp với train tốt hơn, hoặc `"as-is (tvec = world pos, unusual)"` nếu cách (2) khớp tốt hơn.

### `convention_confidence_ratio`
= (sai số của cách **kém khớp hơn**) ÷ (sai số của cách **khớp tốt hơn**). Con số này càng **lớn** thì càng chắc chắn cách được chọn (`convention_guess`) là đúng, vì cách còn lại sai lệch nhiều hơn hẳn. Nếu tỷ lệ gần 1, nghĩa là 2 cách hiểu cho kết quả gần giống nhau → kết luận sẽ kém chắc chắn hơn.

> **⚠️ Lưu ý rất quan trọng — đọc kỹ phần này:**
>
> Nếu bạn nhìn vào dữ liệu thật, sẽ thấy **3 trên 13 scene** (`HCM0254`, `HNI0131`, `HNI0265`) có `convention_guess = "as-is (tvec = world pos, unusual)"` — tức là theo cách đo "khoảng cách trung vị" này, kết quả lại nghiêng về hướng **khác thường**, trái với tiêu chuẩn COLMAP!
>
> Đây **KHÔNG phải là bằng chứng cho thấy 3 scene này dùng quy ước khác**. Cách đo bằng "khoảng cách trung vị đến trọng tâm" chỉ là một **phép thử gần đúng (heuristic)** — nó có thể bị đánh lừa bởi hình dạng cụ thể của quỹ đạo bay ở từng scene, đặc biệt khi 2 cách hiểu vô tình cho ra khoảng cách gần giống nhau.
>
> Sau đó, nhóm phân tích đã làm một phép kiểm tra **chắc chắn hơn nhiều**: so sánh **trực tiếp, từng con số một** giữa `test_poses.csv` và dữ liệu gốc trong `images.bin` (vì hóa ra `images.bin` đã chứa sẵn pose gốc của cả ảnh test, xem `EDA_FINDINGS.md` mục 3) — kết quả khớp **chính xác tuyệt đối (100%, sai số bằng 0)** ở **toàn bộ 13/13 scene**, bao gồm cả 3 scene "khả nghi" ở trên. Kết luận cuối cùng, đáng tin cậy: **tất cả 13 scene đều dùng quy ước world-to-camera chuẩn COLMAP**, không có ngoại lệ.
>
> → Bài học: `convention_guess`/`convention_confidence_ratio` trong file này là kết quả của bước kiểm tra **sơ bộ, mang tính thống kê gần đúng**, hữu ích để có manh mối ban đầu, nhưng **không nên coi là kết luận cuối cùng**. Kết luận cuối cùng nằm ở `EDA_FINDINGS.md` mục 3, dựa trên so sánh dữ liệu chính xác chứ không phải suy luận thống kê.
>
> Cũng vì lý do tương tự, đừng ngạc nhiên khi thấy `HNI0265` có `convention_confidence_ratio` cực lớn (15092.16) — con số này chỉ là kết quả của một phép chia (sai số cách kém hơn ÷ sai số cách tốt hơn), khi mẫu số (sai số của cách "thắng") tình cờ rất nhỏ thì thương số sẽ vọt lên rất cao. Đây không phải dấu hiệu bất thường cần lo lắng.

---

## 7. Nhóm G — Rủi ro "ngoại suy" (test pose có nằm ngoài vùng train không)

Đây là câu hỏi: các vị trí camera **test** (nơi cần sinh ảnh) có nằm **trong** vùng mà camera train đã "phủ sóng" hay không? Nếu có, việc sinh ảnh sẽ dễ hơn (gọi là **interpolation** — nội suy, "chèn vào giữa cái đã biết"). Nếu test pose nằm **ngoài** vùng đó, việc sinh ảnh sẽ khó hơn nhiều (gọi là **extrapolation** — ngoại suy, "đoán ra ngoài vùng chưa từng thấy").

### `n_test_outside_train_bbox_5pct_margin`
Đếm số lượng camera test có vị trí nằm **ngoài** hộp bao vị trí camera train (`train_center_bbox_min/max`, Nhóm D), sau khi đã **nới rộng hộp đó thêm 5%** mỗi chiều (gọi là "margin" — biên độ dung sai, tránh việc một điểm chỉ lệch một chút xíu ở rìa cũng bị tính là "ngoài vùng"). Tính bằng cách dùng cách hiểu world-to-camera (đã xác nhận là đúng ở Nhóm F) cho tọa độ camera test.

### `pct_test_outside_train_bbox`
= `n_test_outside_train_bbox_5pct_margin` ÷ tổng số test pose, đổi ra phần trăm.

**Kết quả trên toàn bộ dữ liệu thật:** cả hai con số này đều bằng **0** ở **13/13 scene** — nghĩa là **không có bất kỳ camera test nào** nằm ngoài vùng camera train đã bay qua. Đây là tin rất tốt: bài toán ở vòng 1 (xét theo vị trí camera) chủ yếu là **interpolation** (dễ hơn), không phải extrapolation (khó hơn) — thuận lợi cho các phương pháp như 3D Gaussian Splatting vốn hoạt động tốt hơn khi nội suy.

*(Lưu ý: đây chỉ là kiểm tra theo VỊ TRÍ camera. Còn HƯỚNG NHÌN của camera test có nằm trong phạm vi đã biết hay không lại là một phân tích khác, không nằm trong file `eda_summary.json` này — xem `EDA_FINDINGS.md` mục 5.2, script `scripts/analysis/view_direction_ood.py`.)*

---

## 8. Bảng tra cứu nhanh (tất cả field, mỗi field 1 dòng)

| Field | Ý nghĩa ngắn gọn |
|---|---|
| `set` | Scene thuộc `public_set` (có ảnh test thật) hay `private_set1` (chỉ chấm điểm, không có ảnh GT) |
| `scene` | Tên scene/trạm BTS |
| `n_train_files` | Số ảnh dùng để train |
| `n_registered` | Số ảnh COLMAP xác định được pose thành công (tính trên `images.bin`, có thể > `n_train_files`) |
| `registration_rate` | = `n_registered / n_train_files` — có thể > 100%, xem giải thích Nhóm B |
| `n_distinct_train_cameras` | Số loại ống kính khác nhau dùng cho ảnh train (luôn = 1) |
| `train_intrinsics_sample` | Mẫu thông số ống kính ảnh train: model, kích thước, `[f, cx, cy, k]` |
| `train_center_bbox_min/max` | Hộp bao vị trí camera train trong không gian |
| `n_points3D` | Số điểm trong đám mây điểm 3D sơ bộ |
| `points3D_bbox_min/max` | Hộp bao của đám mây điểm 3D (thường lớn hơn hộp bao camera do điểm nhiễu) |
| `points3D_centroid` | Trọng tâm của đám mây điểm 3D |
| `scene_bbox_diag` | Đường chéo hộp bao điểm 3D — cẩn thận, bị thổi phồng bởi điểm nhiễu |
| `n_test_poses` | Số ảnh cần model tự sinh ra (bị chấm điểm) |
| `test_intrinsics_sample` | Thông số ống kính cho ảnh test (khớp với train) |
| `n_distinct_test_intrinsics` | Số bộ thông số ống kính khác nhau trong test (luôn = 1) |
| `train_dist_to_centroid_median` | Khoảng cách trung vị từ camera train đến trọng tâm cụm train |
| `test_w2c_dist_to_centroid_median` | Khoảng cách trung vị camera test đến trọng tâm train, tính theo cách hiểu world-to-camera |
| `test_asis_dist_to_centroid_median` | Tương tự nhưng theo cách hiểu "as-is" (đã bị bác bỏ) |
| `convention_guess` | Kết luận SƠ BỘ (heuristic) về cách đọc pose — xem lưu ý quan trọng ở Nhóm F |
| `convention_confidence_ratio` | Độ tự tin của kết luận sơ bộ trên — càng lớn càng chắc |
| `n_test_outside_train_bbox_5pct_margin` | Số camera test nằm ngoài vùng train (luôn = 0) |
| `pct_test_outside_train_bbox` | Phần trăm tương ứng (luôn = 0%) — xác nhận interpolation |
| `sample_train_image_actual_size` | Kích thước ảnh thật (đo trực tiếp) |
| `cameras_bin_size` | Kích thước ảnh theo COLMAP ghi nhận — khớp với trên |

---

## 9. Vài điều thú vị nhìn thấy khi so sánh 13 scene

- **Scene nhỏ nhất:** `HCM1439` — ít ảnh train nhất (103), ít điểm 3D nhất (48,347), ít test pose nhất (26). Đáng chú ý vì đây cũng là scene rủi ro cao nhất về góc nhìn (xem `HCM1439_READINESS_REPORT.md`).
- **`registration_rate` dao động 1.25× – 1.94×**: không có nghĩa scene nào "tệ" hơn — chỉ phản ánh scene đó có bao nhiêu ảnh "dư" (test + ảnh không giao) so với ảnh train được giao, không liên quan chất lượng SfM.
- **`scene_bbox_diag` luôn lớn hơn nhiều lần vùng camera bay thật** — đây là hiện tượng chung ở TẤT CẢ 13 scene chứ không riêng scene nào, đúng như phân tích ở `EDA_FINDINGS.md` mục 6.
- **`convention_guess` không đồng nhất (10 scene "w2c", 3 scene "as-is")** nhưng kết luận cuối cùng (dựa trên so khớp chính xác) là **đồng nhất 13/13 world-to-camera** — minh chứng rõ cho việc không nên dừng lại ở phép thử heuristic khi có thể kiểm chứng chính xác hơn.
