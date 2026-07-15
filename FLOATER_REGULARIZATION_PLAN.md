# Floater Regularization Plan — VAR 2026 Digital Twin BTS Baseline

> Kế hoạch (chưa phải code — chưa có baseline repo nào được clone vào project tại thời điểm viết).
> Căn cứ: `EDA_FINDINGS.md` §5.2 (HCM1439 nadir OOD), §6/§6.1 (point cloud outlier, track length ngắn), `assignment.md` §8.4/§10/§11.
> Cập nhật lần cuối: 2026-07-06.

---

## 1. Vì sao floater đáng lo cho bài toán này

- **Score = 0.4×(1−LPIPS) + 0.3×SSIM + 0.3×PSNR_norm** (`assignment.md` §8.4). LPIPS có trọng số cao nhất và là perceptual metric dựa trên deep feature — rất nhạy với artifact cục bộ nổi bật (như floater lơ lửng), phạt nặng hơn nhiều so với PSNR/SSIM vốn đo sai số/tương đồng trung bình toàn ảnh. Một vài floater rõ trong 1 ảnh có thể kéo LPIPS của cả scene xuống đáng kể.
- **Hai nguồn rủi ro floater đã xác định bằng dữ liệu thật** (không suy đoán):
  1. `EDA_FINDINGS.md` §6/§6.1: track length median chỉ 4–5 ảnh/điểm → constraint tam giác hóa yếu ở vùng ít overlap (bề mặt kim loại/lặp lại của BTS) → dễ sinh floaters khi train 3DGS/NeRF.
  2. `EDA_FINDINGS.md` §5.2: scene **HCM1439** có 1 test view nadir OOD (pitch −86°, lệch 28.5° so với train axis gần nhất) + là scene ít ảnh train nhất (103 ảnh) → rủi ro kép, khả năng cao render ra floater/blur ở đỉnh tháp.

## 2. Baseline tham chiếu

BTC gợi ý `https://github.com/graphdeco-inria/gaussian-splatting` (`assignment.md` §11) — vanilla 3DGS (Kerbl et al., SIGGRAPH 2023). Plan này thiết kế các regularization để thêm **lên trên** baseline đó, không thay thế toàn bộ pipeline trừ khi mục 3.4 được chọn.

## 3. Các kỹ thuật đề xuất, xếp theo ưu tiên triển khai

### 3.1. Scale regularization — ưu tiên cao nhất
Phạt Gaussian có scale quá lớn (thường là "big blob" floater lơ lửng thay vì bề mặt mỏng thật). Thêm loss phạt trực tiếp lên tham số `scaling` khi vượt ngưỡng.
- **Chi phí:** thấp — chỉ thêm 1 loss term vào training loop có sẵn.
- **Rủi ro tuân thủ luật:** không — không dùng dữ liệu/model ngoài, chỉ sửa loss function.

### 3.2. Opacity regularization / pruning — ưu tiên cao
Vanilla 3DGS đã có cơ chế opacity reset + densify/prune theo threshold sẵn. Kế hoạch: siết chặt hơn — prune đồng thời theo `opacity thấp + scale lớn` (floater thường thỏa cả 2 điều kiện) thay vì chỉ theo 1 tiêu chí.
- **Việc cần làm trước khi code:** clone baseline repo, đọc đúng tên flag/hyperparameter thực tế trong source (chưa clone tại thời điểm viết plan này — không đoán tên flag).

### 3.3. Depth regularization từ sparse SfM points — ưu tiên trung bình
Dùng chính `points3D.bin` đã lọc (qua `scripts/scene_scale.py`, filter `track_length ≥ 3` + camera-distance §6.1) làm weak depth supervision: với các pixel train có `point3D_id` tương ứng (từ `images.bin`, đã đọc được qua `scripts/colmap_read.py`), tính depth kỳ vọng và so với depth render ra từ Gaussian, thêm vào loss.
- **An toàn tuyệt đối về luật:** 100% dùng dữ liệu BTC đã cấp (sparse points + poses có sẵn) — không vi phạm §10.1 (cấm dữ liệu ngoài), và **không cần pretrained depth model ngoài** — né được câu hỏi mở "có được dùng pretrained weights không" (`EDA_FINDINGS.md` §7, vẫn chưa có câu trả lời từ BTC).

### 3.4. Kiến trúc thay thế: Mip-Splatting / 2DGS — ưu tiên thấp hơn (chi phí triển khai cao)
- **Mip-Splatting:** chống aliasing khi train/test khác độ phân giải hoặc khoảng cách lấy mẫu — giảm floaters sinh ra do multi-scale sampling.
- **2DGS:** Gaussian suy biến thành disk 2D bám bề mặt — giảm floaters "lơ lửng" về mặt cấu trúc (không có volume để lơ lửng), nhưng thay baseline architecture, chi phí triển khai/rủi ro thời gian cao hơn hẳn 3.1–3.3.
- Cả hai là kiến trúc/mã nguồn công khai, không phải dữ liệu scene — không vi phạm §10.1. **✅ Đã xác nhận với BTC (2026-07-08): dùng kiến trúc mã nguồn mở khác baseline gợi ý (Mip-Splatting/2DGS) được tính là "mô hình do thí sinh xây dựng", được chấp nhận.** Rào cản còn lại chỉ là chi phí triển khai/compute, không còn là rủi ro tuân thủ luật.

## 4. Đối chiếu với luật thi (`assignment.md` §10)

| Luật | Áp dụng thế nào |
|---|---|
| §10.4 — Cấm chỉnh sửa thủ công ảnh đầu ra | Mọi kỹ thuật ở mục 3 đều là thay đổi **trong quá trình training/loss function** — ảnh output vẫn sinh 100% tự động từ model, không đụng vào từng ảnh output. Không vi phạm. |
| §10.1 — Cấm dữ liệu ngoài | 3.1, 3.2, 3.3 chỉ dùng dữ liệu BTC cấp (poses, sparse points) — an toàn. 3.4 dùng kiến trúc mã nguồn mở công khai (không phải dữ liệu scene) — khả năng cao an toàn, nhưng nên hỏi lại BTC (mục 6). |
| §10.2 — Cấm suy đoán ground-truth | Không kỹ thuật nào ở mục 3 động đến ảnh test/ground-truth — chỉ dùng dữ liệu train. Không vi phạm. |
| §10.3 — Yêu cầu tái lập kết quả | Cần lưu config/hyperparameter của từng loss term (mục 3.1–3.3) và version baseline repo đã clone, để chứng minh tái lập được khi cần. |

**Nguyên tắc quan trọng:** **không** áp dụng fix thủ công/riêng cho scene HCM1439 (case nadir OOD, §5.2) dù đây là scene rủi ro cao nhất — mọi regularization phải áp dụng **đồng nhất cho toàn bộ 13 scene**, không hardcode theo tên scene. Lý do: (a) giữ đúng tinh thần tự động hóa của §10.4, (b) tránh overfit vào đúng 1 test view cụ thể mà không cải thiện tổng quát.

## 5. Kế hoạch benchmark (nối với task 6 trong daily-log)

HCM1439 là scene benchmark chính để đánh giá hiệu quả regularization — vừa ít ảnh train nhất (103 ảnh, `EDA_FINDINGS.md` §1) vừa có 1 test view nadir OOD (§5.2) → rủi ro kép, tín hiệu rõ nhất để biết regularization có tác dụng thật hay không.

Quy trình đề xuất:
1. Train baseline vanilla 3DGS (không regularization) trên HCM1439 + 1–2 scene khác (ví dụ 1 scene public_set để có ảnh test thật đối chiếu trực tiếp) → đo LPIPS/SSIM/PSNR làm mốc so sánh.
2. Bật lần lượt: 3.1 → 3.1+3.2 → 3.1+3.2+3.3 → so sánh cải thiện ở từng bước trước khi quyết định có cần đầu tư vào 3.4 hay không.

## 6. Việc còn thiếu trước khi chuyển từ plan sang code

- Chưa clone baseline repo (`graphdeco-inria/gaussian-splatting`) vào project — cần làm trước khi code bất kỳ mục nào ở phần 3.
- Cần xác nhận với BTC: có được dùng pretrained weights ngoài không (ảnh hưởng đến việc có nên mở rộng 3.3 bằng depth-prior network ngoài hay không) — câu hỏi mở đã ghi ở `EDA_FINDINGS.md` §7.
- ✅ **Đã xác nhận với BTC (2026-07-08):** dùng kiến trúc mã nguồn mở khác baseline gợi ý (Mip-Splatting/2DGS, mục 3.4) được tính là "mô hình do thí sinh xây dựng" — được chấp nhận. Không còn là việc-còn-thiếu.
- Chưa có ước tính time/GPU budget cho việc thử nghiệm tuần tự 4 phương án ở mục 5 — cần ước tính trước khi cam kết lịch cụ thể.
