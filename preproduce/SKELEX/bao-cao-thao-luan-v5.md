# Bản thảo thảo luận & kết luận — Reproduce SKELEX trên BTXRD (lượt chạy v5)

_Bản nháp để Tran dùng khi viết báo cáo cuối. Số liệu đọc trực tiếp từ notebook đã chạy
`skelex-reproduce-kaggle__4.ipynb` (lượt v5, 2026-11-07/08), không lấy từ trí nhớ.
Phần 11 tự sinh bảng + hình; bản này là phần chữ mà Phần 11 không sinh ra:
diễn giải kết quả, đối chiếu paper, và những điểm phải nói trung thực.
Các mục **[chờ 9A/9B]** điền sau khi chạy xong hai phần đó._

## 1. Kết quả chính (test held-out, lượt v5) so với paper

| Task | Model | Reproduce (v5) | Paper | Chênh lệch |
|---|---|---|---|---|
| Presence | **SKELEX** | **0.9346** (BACC 0.8686, F1 0.8643) | 0.953 | −0.018 |
| Presence | BiomedCLIP | 0.9047 | 0.914 | −0.009 |
| Presence | ViT-I21K | 0.8997 | 0.902 | −0.002 |
| Presence | Radio-DINO | 0.8813 | 0.867 | +0.014 |
| Presence | ViT-MAE | 0.8620 | 0.884 | −0.022 |
| Presence | ResNet-101 | 0.6798 (lr 5e-4: 0.7019) | 0.903 | −0.223 ⚠️ |
| Benign/malignant | **SKELEX** | **0.9369** (BACC 0.8655, F1 0.6897) | — | — |
| Benign/malignant | BiomedCLIP | 0.8926 | — | — |
| Subtype (9 lớp, macro AUROC) | BiomedCLIP | 0.8860 (BACC 0.5962, F1 0.5500) | — | — |
| Subtype (9 lớp, macro AUROC) | **SKELEX** | 0.8811 (BACC 0.5084, F1 0.4611) | — | — |

Test set: presence 373 ảnh; benign/malignant và subtype 186 ảnh tumor.
Paper chỉ công bố số presence cho các baseline (main text); mb/subtype không có số paper
để đối chiếu trực tiếp — ghi rõ điều này trong báo cáo thay vì để trống.

## 2. Label-efficiency (lượt v5, presence)

| Tỉ lệ train | SKELEX | ViT-MAE |
|---|---|---|
| 10% | 0.8321 | 0.7196 |
| 25% | 0.9070 | 0.8060 |
| 50% | **0.9312** | 0.8326 |
| 100% | 0.9390 | 0.8610 |

Luận điểm chính của paper được tái lập: **SKELEX chỉ dùng 50% dữ liệu (0.9312)
vẫn hơn ViT-MAE dùng 100% (0.8610)** — và hơn cả baseline tốt nhất ở 100% trong
lượt này (BiomedCLIP 0.9047). Đây là bằng chứng mạnh nhất cho giá trị của pretraining.

## 3. Ablation (lượt v5, presence, so với full 0.9346)

| Ablation | AUROC | Δ so với full |
|---|---|---|
| Resolution 112 | 0.8982 | −0.0364 |
| No-augment | 0.9505 | **+0.0159** |
| Random-init (không pretrain) | 0.6992 | −0.2354 |
| Linear-probe (đóng băng encoder) | 0.8310 | −0.1037 |

## 4. Anomaly localization — Phần 8 (lượt v5)

- Dice: **model 0.110 vs random 0.033** (n = 30 ảnh tumor có GT mask),
  Wilcoxon p ≈ 8e-8 → error map định vị tổn thương tốt hơn hẳn ngẫu nhiên,
  đúng hướng paper khẳng định.
- Lỗi tái tạo trung bình: tumor 0.0355 > normal 0.0267.
- Nói trung thực: Dice tuyệt đối 0.110 vẫn thấp — error map chỉ ra *vùng* nghi ngờ
  chứ chưa phải segmentation chính xác; ngưỡng top-15% là heuristic, không phải
  ngưỡng tối ưu theo từng ảnh.

## 5. Diễn giải — những câu được phép nói

1. **Thứ hạng được tái lập.** SKELEX đứng đầu task presence ở cả 3 lượt chạy
   (v3: 0.9347, v4: 0.9360, v5: 0.9346 — ổn định quanh 0.935, chỉ dưới paper 0.953
   khoảng 0.018). Khoảng cách nhỏ này nằm trong kỳ vọng khi split, seed và
   recipe fine-tune không giống hệt paper (paper không công bố seed/split).
2. **Pretraining là phần lớn giá trị.** Random-init rớt xuống 0.6992 (−0.24):
   cùng kiến trúc ViT-L, không có pretraining trên SNUH-1M thì gần như mất hết
   lợi thế. Linear-probe 0.8310 cho thấy representation đã học được rất nhiều,
   nhưng fine-tune toàn bộ vẫn cộng thêm ~0.10.
3. **Label-efficiency là kết quả sạch nhất.** Đường cong SKELEX dốc hơn hẳn
   ViT-MAE ở mọi tỉ lệ dữ liệu; hiệu ứng không phụ thuộc vào một con số lẻ.
4. **Độ phân giải có ý nghĩa, nhưng không thảm họa.** 112px mất 0.036 — khớp
   hướng paper nói (ổn định tới 112, tụt khi thấp hơn); tổn thương nhỏ vẫn cần 224.
5. **Calibration tốt hơn paper báo.** ECE presence (tính trong engine, Phần 5):
   SKELEX 0.0835 (paper 0.096), BiomedCLIP 0.0977 (paper 0.133). Phần 9A sẽ
   tính lại từ cùng file dự đoán — nếu khớp thì ghi con số này.
   **[Chờ 9A: điền bootstrap CI của hiệu số SKELEX − baseline, subgroup theo
   center/site/sex/age.]**
6. **[Chờ 9B: điền robustness — AUROC dưới rotate15 / dark / noise so với clean —
   và external Center 1 → Center 2+3.]**

## 6. Những điểm phải nói trung thực (không tô hồng)

- **ResNet-101 là reproduction gap chưa giải thích được.** 0.6798 ở lr 5e-5 và
  0.7019 ở lr 5e-4, đều xa paper 0.903 — giả thuyết learning-rate đã bị bác bỏ
  bằng thực nghiệm. Không bịa lý do (không rõ recipe CNN của paper, khác biệt
  preprocessing/augmentation, hay khác biệt split). Ghi thẳng là gap mở.
- **Benign/malignant dao động giữa các lượt chạy.** Cùng một pipeline, SKELEX
  đạt 0.9543 (v3), 0.9631 (v4), 0.9369 (v5). Test set chỉ 186 ảnh (malignant 342
  trong toàn bộ 1.859 ảnh tumor) nên một con số lẻ không đáng tin bằng khoảng
  dao động — báo cáo nên nêu khoảng 0.937–0.963 thay vì chỉ lấy số cao nhất.
- **Subtype: BiomedCLIP nhỉnh hơn SKELEX ở lượt v5** (0.8860 vs 0.8811, và hơn
  cả BACC/F1). Chênh 0.005 trên test 186 ảnh nằm trong nhiễu; không nên viết
  "SKELEX thắng mọi task" mà viết "SKELEX dẫn đầu presence và benign/malignant;
  ở subtype BiomedCLIP tương đương, nhỉnh hơn không đáng kể".
- **No-augment tốt hơn full (+0.0159) là điểm đáng bàn, không phải lỗi.**
  Trên tập train nhỏ (~3.350 ảnh), augmentation mạnh có thể không giúp — hoặc
  chênh lệch này là nhiễu giữa các run. Ghi nhận như một quan sát, không kết
  luận "augmentation có hại".
- **Phạm vi reproduce có giới hạn.** Không pretrain lại (dữ liệu SNUH-1M private),
  không chạy nhánh region-guided multi-head (repo thiếu `skelex/data/`, dữ liệu
  train YOLO không công khai), chỉ 3/12 task của paper trên 1 dataset (BTXRD).
  Mọi so sánh số tuyệt đối phải kèm câu này.

## 7. Checklist chốt báo cáo (sau khi chạy cell vá Phần 8)

1. Chạy cell vá vẽ lại hình Phần 8 (đã giao trong tin nhắn v6) → kiểm tra
   `anomaly_panels.png` + `anomaly_dice.png` xuất hiện trong figures.
2. Chạy **Phần 9A** (calibration + bootstrap 1.000 lần + subgroup — chỉ inference,
   vài phút). Cần có sẵn `pred_test.csv` của cả 6 backbone presence — lượt v5
   đã lưu đủ cả 6.
3. Chạy **Phần 9B**: robustness (nạp lại checkpoint `btxrd_presence__skelex`,
   chỉ run này được giữ checkpoint — đã kiểm tra engine: run external
   `external_center__btxrd_presence__skelex` 12 epoch **không** lưu thêm
   checkpoint nên không lo đầy đĩa) + external Center 1 → Center 2+3
   (~25 phút train). Cột `center` đã có trong dữ liệu và đã map đúng.
4. Chạy **Phần 11** → kiểm tra biểu đồ `compare_vs_paper.png` thấy SKELEX
   ở 0.9346 (bản v6 đã sửa lỗi lấy nhầm số ablation — đã kiểm chứng trong file).
5. Khi session kết thúc: tải về `REPORT.md`, `final_results.csv`,
   `anomaly_results.csv`, `bootstrap_presence.csv`, `robustness.csv`,
   toàn bộ `figures/*.png` và các `pred_test.csv` — hoặc Save Version để giữ output.
6. Điền các mục **[chờ 9A/9B]** ở §5 bằng số thật, rồi mới chốt câu kết luận:
   *"Trên BTXRD, SKELEX tái lập vị trí dẫn đầu ở task presence (AUROC 0.9346
   so với 0.953 của paper) và luận điểm label-efficiency; pretraining đóng góp
   ~+0.24 AUROC so với random-init."*
