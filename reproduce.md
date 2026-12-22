# Tổng hợp kết quả đã reproduce / preproduce: kiến trúc, dữ liệu, kết quả so với paper

*Ngày: 2026-12-14*

**Đề tài luận văn đã đăng ký:** "Phân lớp đa phương thức ảnh X-quang xương bảo toàn độ phân giải với ước lượng độ bất định và giải thích quyết định" (Resolution-Preserving Multimodal Bone X-ray Classification with Uncertainty-Aware Selective Prediction and Clinical Explainability).

## 0. Ý tưởng thực hiện
Gom các bài báo đã đọc và thực nghiệm lại một phần để kiểm chứng kết quả của các bài báo ở nhóm *Selected* và nhóm *Method* từ đó học hỏi các ý tưởng hay cũng như hiểu các xu hướng nghiên cứu gần với Luận văn.  

Hiện em đã reproduce 8 trên Kaggle: mỗi bài gồm trích dẫn, bài toán, kiến trúc, dữ liệu, bảng kết quả paper công bố vs. bản reproduce, verdict độ tin cậy, xếp hướng luận văn, và phần luận văn lấy / không lấy. Mục đích là để viết chương cơ sở liên quan (related work) và chương phương pháp dựa vào một số con số đã chạy ở 8 notebook.  

Các bài báo có ý tưởng gần hoặc giống với Ba hướng chính của luận văn (theo tên đề tài):

- **Hướng A High-res và UQ:** bảo toàn độ phân giải (không nén ảnh gốc xuống input nhỏ làm mất tổn thương nhỏ) + ước lượng độ bất định (uncertainty quantification) có kiểm chứng.
- **Hướng B Multimodal và Selective Prediction:** đa phương thức (kết hợp nhiều nguồn tín hiệu/nhiều góc nhìn) + dự đoán chọn lọc (mô hình được phép từ chối / chuyển tuyến ca không chắc chắn thay vì đoán bừa).
- **Hướng C XAI và XAI-as-Reasoning (image-only):** giải thích như một quá trình suy luận kiểm chứng được (chuỗi khái niệm/luật mà quyết định thật sự đi qua), **không** dùng indication của bác sĩ, không sinh văn bản làm lời giải thích


**Quy tắc** Các số reproduce lấy từ 8 file review, chi tiết kiến trúc/dữ liệu của paper lấy từ PDF gốc trong `reproduce/` và file review. Nếu không có nguồn thì ghi **"chưa có nguồn cần kiểm chứng"**. "paper" và "reproduce" là hai cột khác nhau. Nhiều bản reproduce chạy rút gọn (ít epoch hơn, subset nhỏ hơn, split tự định nghĩa vì paper không công bố split), mục đích chính là học đọc và hiểu, số chênh lệch không chứng minh paper sai; verdict ở mỗi mục phân biệt rõ chênh lệch do rút gọn với chênh lệch do cơ chế của paper không đứng được.

## 1. Bảng tổng quan 8 bài báo đã reproduce

| Bài | Venue / năm | Hướng | Verdict reproduce | Luận văn tham khảo |
|---|---|---|---|---|
| **SKELEX** | npj Digital Medicine 2026 | **A chính** + nền cho B, C | Tái hiện được về thứ hạng/cơ chế downstream; số tuyệt đối thấp hơn paper; pretraining gốc không tái hiện (dữ liệu tư nhân) | Trunk đóng băng/thích ứng nhẹ + biện minh độ phân giải, label efficiency |
| **UGPL** | ICCV Workshops 2025 | **A + B** | Số fused vượt paper nhưng fusion sụp đổ (fused = global, cứu/phá 0/0); Table 3 của paper sai | Second-look theo uncertainty **có control** + chẩn đoán fusion-collapse (w_g, cứu/phá) |
| **SURE** | MICCAI 2025 | **A chính** (+ B gián tiếp) | Khẳng định cốt lõi (dấu UCC) thất bại ở mọi phương pháp; plain U-Net/ensemble thắng DSC | Hai kiểm tra dấu uncertainty làm audit + EDL một forward làm nguồn uncertainty ứng viên |
| **XVFA** | MICCAI 2024 | **C + B** | Pattern tái hiện về chất trên data thay thế; nhánh keypoint/luật sụp vì pseudo-keypoint; số tuyệt đối paper không kiểm chứng được | Fuzzy rule head + lan truyền uncertainty bằng sampling qua rule head |
| **SEI** | MICCAI 2024 | **B chính** (+ C qua thực thể cấu trúc) | Generation MIMIC thất bại ở quy mô rút gọn + confound xoá checkpoint; ablation IU sạch hơn, cơ chế đứng một phần | "Trung gian có cấu trúc" (thực thể/khái niệm) + bài học cổng chất lượng thượng nguồn |
| **GEMeX** | ICCV 2025, tr. 21310–21320 | **C + B** | Fine-tune hỏng (loss NaN), model bỏ qua ảnh; V-score chưa bao giờ đo; paper không kiểm chứng độc lập được | Format `<answer>/<reason>/<location>` + bằng chứng reason có thể là template thuộc lòng |
| **ProbMED** | ICCV 2025 | **B chính + A** (sigma) | **Chưa từng chạy** — không có số reproduce nào | Ý tưởng Gaussian binding (mu, sigma) + khoảng trống "sigma chưa được kiểm chứng là uncertainty" |
| **IP-CRR** | MICCAI 2025 | **C chính** | Hiệu năng V-IP không tái hiện; nút thắt là bộ trả lời query; querier sụp thành thứ tự cố định | Protocol chuỗi chứng cứ có thứ tự + luật dừng + đo faithfulness; concept set nhỏ chọn lọc |

## 2. Các hướng A/B/C thử nghiệm

Khi thực hiện luận văn sẽ thực hiện từng hướng để đi tìm dần các nolvoty hoặc chạy ra được kết quả đẹp; vai trò của bài báo cho hướng A/B/C sẽ là **chính** hoặc **phụ/nền**

| Hướng | Bài (chính) | Bài (phụ / nền / gián tiếp) | Vai trò trong luận văn |
|---|---|---|---|
| **A. High-res & UQ** | SKELEX, UGPL, SURE | ProbMED (sigma của embedding Gaussian là tín hiệu bất định tiềm năng) | SKELEX là trunk + bằng chứng độ phân giải có giá trị; UGPL là tiền lệ second-look theo uncertainty (và cảnh báo thiếu control); SURE cho khung audit dấu uncertainty + EDL; ProbMED cho đầu Gaussian ứng viên |
| **B. Multimodal & Selective Prediction** | SEI, ProbMED | UGPL (fusion global+local), XVFA (fusion ảnh×luật + sampling → referral), GEMeX (ảnh+văn bản), SKELEX (nền trunk cho fusion phía trên) | SEI/ProbMED là hai họ multimodal văn bản–ảnh để đối chiếu với multimodal ảnh–tile–morphometrics của luận văn; selective prediction lấy chất liệu từ uncertainty→error (UGPL), sampling qua rule head (XVFA), sigma chưa kiểm chứng (ProbMED) |
| **C. XAI-as-Reasoning (image-only)** | IP-CRR, XVFA, GEMeX | SEI (thực thể cấu trúc như trung gian diễn giải được), SKELEX (reconstruction error map + region-guided classifier là tín hiệu evidence khởi đầu) | IP-CRR cho protocol chuỗi query/concept + faithfulness; XVFA cho rule head vi phân được; GEMeX cho format answer/reason/location kèm cảnh báo template; cả ba đều bị luận văn "dịch" sang image-only: concept đo từ ảnh, không indication, không văn bản tự do |

Tóm tắt ý chính: 
hướng A có nền thực nghiệm tốt nhất (SKELEX tái hiện được),  
hướng C có nhiều ý tưởng nhất nhưng mọi tiền lệ đều có một điểm out đã đo (bộ trả lời IP-CRR, pseudo-keypoint XVFA, template GEMeX) -> chính là khoảng trống luận văn lấp bằng concept đo được từ ảnh + kiểm chứng can thiệp (masking/re-query)  
hướng B là là điểm luận văn phải tự chứng minh nhiều và có nhiều việc vì tiền lệ fusion out hoặc chưa chạy được (UGPL fusion-collapse, ProbMED chưa chạy, SEI retrieval bằng random)

---

## 3. SKELEX: foundation model cho X-quang cơ xương

**Trích dẫn:** Kim, S., Lee, S., Shin, K., Kim, H.-S., Kim, Y., Kim, M., Nam, J., Ko, S., Kwon, D., Huh, W., Han, I., & Kwon, S. (2026). A large-scale vision foundation model for musculoskeletal radiographs. *npj Digital Medicine*  
DOI: 10.1038/s41746-026-02826-9.  
**PDF local:** [GEMeX](preproduce/GEMEX/2025%20GEMeX%20A%20Large-Scale,%20Groundable,%20and%20Explainable%20Medical%20VQA%20Benchmark%20for%20Chest%20X-ray%20Diagnosis.pdf)   
**Repo:** https://github.com/skhoha/SKELEX mục "Code availability"PDF ("The source code and pretrained as well as fine-tuned model weights are available for academic research purposes at http://github.com/skhoha/SKELEX")  
**Số reproduce:** [Notebook](preproduce/GEMEX/gemex-reproduce-kaggle.ipynb) (lượt `__5`, 25 cell, 13/13 code cell chạy, 0 lỗi, tổng thời gian train trong log khoảng 359,5 phút; Part 10 FracAtlas bỏ qua.

### Bài toán & cách giải quyết

Các mô hình AI X-quang cơ xương hiện tại thường hẹp: train cho một bệnh, một vùng cơ thể, phụ thuộc annotation chuyên gia, và hỏng khi gặp bệnh/vùng khác. SKELEX giải quyết bằng cách pretrain tự giám sát một foundation model duy nhất trên hơn 1,2 triệu ảnh X-quang cơ xương, rồi thích ứng xuống 12 task chẩn đoán downstream (gãy xương, thoái hoá khớp, u xương, v.v.). Ngoài phân loại, mô hình còn cho bản đồ bất thường không cần huấn luyện riêng (reconstruction error), và paper dựng trên đó một bộ phân loại u xương "region-guided" có thể diễn giải, triển khai thành web app công khai (bonetudx.org, theo PDF).

### Kiến trúc (mô tả của paper)

- **Backbone ViT-Large, pretrain hai giai đoạn (masked autoencoder, MAE).**   
Giai đoạn 1: khởi tạo từ MAE đã pretrain trên ImageNet-1K (ảnh tự nhiên) để có đặc trưng mức thấp  
Giai đoạn 2: tiếp tục pretrain trên SNUH-1M — 1.296.540 ảnh X-quang cơ xương không nhãn của Seoul National University Hospital, phủ 15 vùng cơ thể và hơn 89 tình trạng cơ xương (theo PDF). Mỗi ảnh resize 224×224, masking ratio 75% (che 75% patch, decoder học khôi phục phần bị che), batch 128, 50 epoch, train trên một GPU RTX A6000 Ada 40GB (theo PDF). Ý tưởng: buộc mô hình học cấu trúc giải phẫu xương từ chính việc khôi phục phần ảnh bị che, không cần nhãn  

- **Thích ứng downstream.** Encoder đã pretrain được fine-tune (hoặc linear-probe) cho từng task với đầu phân loại riêng; paper so với 5 baseline: ResNet-101 (ImageNet-1K), ViT-L/I21K, ViT-MAE/I1K (chính là init của SKELEX, so sánh này tách đóng góp của pretraining miền xương khỏi kiến trúc), BiomedCLIP và Radio-DINO (pretrain miền y khoa).

- **Anomaly localization không giám sát.** Áp N=10 mặt nạ ngẫu nhiên (random masking) lên ảnh, khôi phục bằng decoder MAE, cộng dồn sai số khôi phục thành error map; vùng bệnh lý cho sai số cao hơn vùng bình thường. Không cần mask/nhãn định vị khi train.

- **Region-guided bone tumor classifier (hai giai đoạn).** Giai đoạn 1: detector YOLO11x định vị vùng nghi ngờ (u/gãy xương/implant). Giai đoạn 2: crop vùng đó và phân loại bằng bộ phân loại đa đầu (multi-head: bất thường, u xương lành/ác/trung gian/bình thường, vị trí giải phẫu, v.v.). Đây là phần "interpretable" của paper: quyết định đi qua một vùng ảnh cụ thể nhìn thấy được.

### Dữ liệu

- **Paper:** pretraining trên SNUH-1M (1.296.540 ảnh, tư nhân, chỉ cấp quyền truy cập theo yêu cầu xét duyệt từng trường hợp — theo PDF). Downstream gồm 12 task; các dataset công khai được nhắc trong PDF gồm BTXRD (u xương), FracAtlas (gãy xương), OAI (thoái hoá khớp), GRAZPEDWRI-DX (gãy xương cổ tay trẻ em, khoảng 20.000 ảnh), MURA (bất thường cơ xương) cùng các dataset nội bộ SNUH. Quy mô từng dataset downstream: xem Supplementary Tables của paper — **chưa có nguồn trong workspace cho từng con số lẻ, cần kiểm chứng nếu trích**.

- **Bản reproduce:** dùng trọng số chính thức của SKELEX (pretraining gốc trên SNUH-1M **không** được tái hiện vì dữ liệu tư nhân), chạy downstream trên BTXRD: presence test n=373; benign/malignant và subtype test n=186; một split duy nhất (`n_splits=1`). Part 10 FracAtlas bị bỏ qua trong lượt này. Ảnh BTXRD gốc có median khoảng 1668×2317 px (theo review) — chi tiết này quan trọng cho hướng A: nén xuống input nhỏ là mất thông tin thật.

### Kết quả: paper vs. reproduce

| Task / model | AUROC reproduce | AUROC paper | Chênh |
|---|---:|---:|---:|
| Presence SKELEX | 0,9343 | 0,953 | −0,0187 |
| Presence BiomedCLIP | 0,8839 | 0,914 | −0,0301 |
| Presence ViT-I21K | 0,8818 | 0,902 | −0,0202 |
| Presence ViT-MAE | 0,8650 | 0,884 | −0,0190 |
| Presence Radio-DINO | 0,8586 | 0,867 | −0,0084 |
| Presence ResNet-101 | 0,6763 | 0,903 | **−0,2267 (chưa giải thích được)** |
| Benign/malignant SKELEX | 0,9476 | không có AUROC đối chiếu trong bảng notebook | |
| Benign/malignant BiomedCLIP | 0,9112 | | |
| Subtype SKELEX | 0,8856 | không có AUROC đối chiếu trong bảng notebook | thua BiomedCLIP |
| Subtype BiomedCLIP | 0,8995 | | cao hơn SKELEX 0,0139 (cả F1: 0,5489 vs 0,5121; SKELEX chỉ hơn BACC 0,5944 vs 0,5719) |

Bootstrap ghép cặp trên presence: SKELEX hơn mọi baseline với CI95 Confidence Interval 95% đều nằm trên 0 (hơn ViT-MAE 0,0689 [0,0364; 0,1018], ViT-I21K 0,0529 [0,0258; 0,0853], BiomedCLIP 0,0499 [0,0218; 0,0802], Radio-DINO 0,0742 [0,0420; 0,1087])

Label efficiency (presence, train 10 epoch, khác protocol core 15 epoch, không so trực tiếp 0,9461 với 0,9343):

| Tỉ lệ nhãn train | SKELEX AUROC | ViT-MAE AUROC |
|---:|---:|---:|
| 10% | 0,8382 | 0,7066 |
| 25% | 0,8907 | 0,8046 |
| 50% | 0,9292 | 0,8326 |
| 100% | 0,9461 | 0,8677 |

Ablation và phân tích phụ (presence, reproduce): resolution 112 → 0,9039 (−0,0304 so với full); random-init → 0,7010 (−0,2332); linear probe → 0,8363 (−0,0980); no-augment → 0,9523 (+0,0180, một split — chưa kết luận augmentation có hại); ECE 0,0754 / Brier 0,1031 (Brier tốt nhất nhóm, ECE vẫn đủ lớn để cần calibration); tuổi >60 AUROC 0,8295 (n=42, yếu nhất; <18 đạt 0,9711, n=110); center 1: 0,9308 (n=291), center 2: 1,0000 nhưng chỉ n=55 (**không trích 1,0000 như bằng chứng tổng quát**); external train center 1 → test center 2+3: 0,9160; robustness rotate15 −0,0076, dark −0,0135, noise +0,0003; anomaly Dice 0,110 vs random 0,033 (n=30, Wilcoxon p≈8,0×10⁻⁸; reconstruction error tumor 0,03554 vs normal 0,02668 — tín hiệu có thật về thống kê nhưng Dice tuyệt đối yếu).

**Verdict: tái hiện được một phần, phần quan trọng nhất tái hiện được.** Khẳng định trung tâm (pretraining miền xương tạo lợi thế lớn, thứ hạng presence, label efficiency, độ phân giải quan trọng) tái hiện rõ. Số tuyệt đối thấp hơn paper một cách hệ thống khoảng 0,008–0,030 ở hầu hết model, có thể do split/protocol/chi tiết huấn luyện không giống hệt. Ngoại lệ nghiêm trọng: ResNet-101 0,6763 vs paper 0,903; thử learning rate 5e-4 chỉ lên 0,7014 nên giả thuyết learning rate đã bị bác bỏ và nguyên nhân **chưa giải thích được** — không bịa lý do. Pretraining gốc không kiểm chứng độc lập được (dữ liệu tư nhân)

### Xếp hướng và phần luận văn lấy / không lấy

**Hướng A chính, đồng thời là nền (trunk) cho cả B và C.** Lý do: đóng góp của bài là biểu diễn độ phân giải gốc của ảnh xương + hiệu quả nhãn; mọi lớp phía trên của luận văn (tile native-resolution, fusion, concept chain) đều đứng trên trunk này.

- **Lấy:** đóng băng hoặc thích ứng nhẹ (LoRA/adapter) SKELEX làm trunk tri thức tái sử dụng, đóng góp luận văn nằm ở lớp budget/adaptation phía trên, không phải backbone mới; ablation resolution + kích thước ảnh gốc để biện minh crop native-resolution (kèm control center/low-res/global_hi và ghi rõ compute); label efficiency (50% nhãn thắng ViT-MAE 100% nhãn) làm nền cho few-shot/modular head khi chuyển center/dataset; ECE 0,0754 + subgroup yếu (tuổi >60, chuyển center) làm động lực cho calibration/selective prediction và phân tích lát cắt khó.
- **Không lấy / không viết:** "SKELEX thắng mọi task" (BiomedCLIP thắng subtype); "đã tái hiện pretraining SNUH-1M"; "ResNet-101 kém vì learning rate"; Dice 0,110 là grounding lâm sàng mạnh; center 2 AUROC 1,0000 chứng minh tổng quát hoá hoàn hảo; no-augment luôn tốt hơn augmentation. Reconstruction/evidence chỉ là tín hiệu khởi đầu cần faithfulness test + control, không gọi là giải thích lâm sàng.

---

## 4. UGPL: học tiến bộ có hướng dẫn bởi uncertainty cho phân loại CT

**Trích dẫn:** Venkatraman, S., S, P., Madavan, R. R., & S, C. (2025). UGPL: Uncertainty-Guided Progressive Learning for Evidence-Based Classification in Computed Tomography. *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW) 2025*, tr. 969–979. DOI: 10.1109/ICCVW69036.2025.00105; arXiv:2507.14102.  
**PDF local:** [UGPL](preproduce/UGPL/2025%20UGPL%20Uncertainty-Guided%20Progressive%20Learning%20for%20Evidence-Based%20Classification%20in%20Computed%20Tomography.pdf)  
**Repo:** https://github.com/shravan-18/UGPL (abstract)  
**Nguồn số reproduce:** [Notebook](preproduce/UGPL/ugpl-reproduce-kaggle.ipynb) (preset kaggle12h, đủ 10/10 cell code, 0 lỗi, 34 file kết quả; kidney 22 / lung 35 / COVID 35 epoch, kidney cap 7.000 ảnh phân tầng; split stratified 70/15/15 seed 42 vì paper không công bố split; dedup MD5 trước khi chia; đã sửa 4 lỗi repo gốc)

### Bài toán & cách giải quyết

Phân loại ảnh CT theo cách thường xử lý mọi vùng ảnh như nhau, trong khi dấu hiệu bệnh lý thường nhỏ và khu trú, giống bác sĩ X-quang "nhìn lại" vùng nghi ngờ sau cái nhìn toàn cục. UGPL mô phỏng đúng quy trình đó: mô hình toàn cục (global) dự đoán trước và sinh bản đồ uncertainty; các patch ở vùng uncertainty cao nhất được cắt ra phân tích chi tiết bởi mạng local; cuối cùng một cơ chế fusion thích ứng trộn dự đoán global và local theo mức tự tin. Paper tuyên bố cải thiện accuracy +3,29% (kidney), +2,46% (lung), +8,08% (COVID) so với baseline tốt nhất, **các con số phần trăm này nằm trong danh sách không được trích** (lý do ở phần kết quả)

### Kiến trúc (theo mô tả của paper)

- **Global model + evidential uncertainty.** Backbone ResNet (conv1 sửa thành 1 kênh cho ảnh CT xám, trọng số pretrained được trung bình hoá qua kênh RGB, một trong 4 lỗi repo gốc bản reproduce phải sửa). Feature map đi qua hai đầu song song: đầu phân loại (global average pooling + fully connected → logits global) và đầu evidence sinh tham số Dirichlet theo từng pixel (α, β, γ, ν cho mỗi lớp theo subjective logic), từ đó tính bản đồ uncertainty không gian U (kết hợp thành phần aleatoric và epistemic), chuẩn hoá về [0,1]. Đây là evidential deep learning (EDL): thay vì chỉ xuất xác suất, mô hình xuất "bằng chứng" cho từng lớp và suy ra mức không chắc chắn.
- **Progressive patch extraction.** Upsample bản đồ uncertainty về độ phân giải gốc; chọn tham lam K patch kích thước P×P tại các cực đại uncertainty, patch sau bị phạt theo khoảng cách tới patch trước (spatial penalty / non-maximum suppression bằng Gaussian kernel) để giữ đa dạng không gian, tránh cắt trùng một vùng.
- **Local refinement network.** Mỗi patch qua một feature extractor dùng chung, rồi hai đầu: đầu phân loại (logits theo patch) và đầu confidence (điểm tin cậy 0–1 theo patch). Dự đoán local là trung bình có trọng số confidence của các patch, patch kém tin cậy tự bị giảm trọng số, như một cơ chế attention ngầm
- **Adaptive fusion.** Một MLP nhận [logits global, uncertainty toàn cục trung bình u_g] và xuất trọng số fusion w_g qua sigmoid; logits cuối = w_g·z_global + (1−w_g)·z_local. Theo thiết kế, global tự tin thì w_g cao (tin global), uncertainty cao thì nghiêng về local
- **Loss đa thành phần:** cross-entropy cho fused/global/local + loss uncertainty (hiệu chỉnh bản đồ uncertainty theo lỗi) + consistency (KL giữa global/local theo confidence) + confidence (confidence khớp độ đúng) + diversity (phạt cosine similarity giữa các patch). Trọng số theo paper: fused 1,0; global/local 0,5; uncertainty 0,3; consistency 0,2; confidence/diversity 0,1.

### Dữ liệu

- **Paper:** 3 dataset CT: kidney disease (4 lớp: normal/cyst/tumor/stone), IQ-OTH/NCCD lung cancer (3 lớp: benign/malignant/normal), UCSD-AI4H COVID-CT (2 lớp). Ảnh resize 256×256. Train 100 epoch, Adam lr 1e-4, batch 96 (theo PDF). Paper **không công bố split**, không dedup, chia theo ảnh không theo bệnh nhân
- **Bản reproduce:** cùng 3 dataset, dedup MD5 trước khi chia, split stratified 70/15/15 seed 42. Phát hiện data-quality: kidney 12.446 → 11.929 file sau dedup (**517 file trùng nội dung, 4,2%**, paper không nhắc; không dedup thì ảnh trùng rơi cả hai phía train/test và thổi phồng điểm); lung 1.097 → 1.054 (loại 43 trùng, khớp độc lập với ghi nhận của bài Nature về dataset này); COVID 746 → 746 (0 trùng). Test n: kidney 1.050, lung 159, COVID 112. Ngoài ra chạy thêm BTXRD (cross-modality, không có số paper để đối chiếu)

### Kết quả: paper vs. reproduce

| Dataset | Fused Acc (reproduce / paper) | F1 (reproduce / paper) | Global Acc | Local Acc | w_g | Cứu/phá |
|---|---|---|---:|---:|---:|---|
| Kidney | 1,0000 / 0,9971 | 1,0000 / 0,9946 | 1,0000 | 0,5333 | 0,973 | 0/0 |
| Lung | 0,9937 / 0,9817 | 0,9865 / 0,9764 | 0,9937 | 0,5157 | 0,774 | 0/0 |
| COVID | 0,9375 / 0,8108 | 0,9373 / 0,7903 | 0,9375 | 0,6339 | 0,754 | 0/0 |

Đọc đúng bảng này: số reproduce **vượt** paper ở cả 3 dataset, nhưng **fused = global chính xác tuyệt đối ở cả 3, nhánh local cứu 0 ca và phá 0 ca**, fusion học cách bỏ qua local (w_g 0,75–0,97 và local quá yếu để lật bất kỳ quyết định nào). Toàn bộ "progressive refinement" đóng góp **0 quyết định** lúc inference trong bản cài lại trung thành này. Số cao hơn paper là vì pipeline sạch hơn (sửa 4 lỗi repo + dedup + split rõ ràng), không phải vì cơ chế hay hơn.  

Baseline cùng split cho thấy baseline của paper bị undertrain nặng: trên COVID, ResNet34 trơn đạt 0,9643 và DenseNet121 0,9464, **cả hai thắng UGPL fused 0,9375**; EfficientNetB0 reproduce 0,9107 vs paper 0,73. Kidney bão hoà hoàn toàn (mọi model ≈1,0) nên không còn khả năng phân biệt phương pháp.

Ablation: **Table 3 của paper không dùng được**, global-only COVID của paper là 0,2535 (dưới ngẫu nhiên), mâu thuẫn Table 2 của chính paper (0,7108) và số đo thật (0,8929; lưu ý ablation reproduce chạy ít epoch hơn core). Tín hiệu thật duy nhất đo được: **bỏ uncertainty-guidance khi train làm lung −3,8 điểm, COVID −6,25 điểm** (fixed-patches nằm giữa), tức chọn patch theo uncertainty lúc *train* hoạt động như regularizer/augmentation có hướng, dù lúc *inference* local bị bỏ qua. Paper không diễn giải theo hướng này. Chất lượng uncertainty (phần paper không đo): uncertainty→error AUROC COVID 0,710 (7 ca sai/112, tin được ở mức vừa); lung 0,975 nhưng dựa trên **đúng 1 ca sai** (158/159 đúng), **mong manh, không trích làm bằng chứng mạnh**. ECE fused: kidney 0,0009, lung 0,0213, COVID 0,0447. BTXRD: presence Acc 0,8790 (global 0,8754), benign/malignant Acc 0,8897 (global 0,8826), fused ≈ global; **AUROC = NaN là lỗi metric**, chỉ dùng Acc, và không so trực tiếp Acc này với AUROC của SKELEX

**Verdict: không tái hiện ở các claim chính; tái hiện được một tín hiệu phụ thật.** Claim +3,29/+2,46/+8,08% dựa trên baseline undertrain và split không công bố; Table 3 mâu thuẫn nội bộ; cơ chế trung tâm đóng góp 0 quyết định (local Acc 0,52–0,63; công bằng mà nói paper cũng tự báo local yếu tương tự ở Table 2: 0,41–0,65). Phần đáng tin: uncertainty-guided patch selection lúc train có tác dụng regularizer đo được; bản đồ uncertainty tương quan với lỗi ở mức vừa; patch 64 là lựa chọn hợp lý.

### Xếp hướng và phần luận văn lấy / không lấy

**Hướng A + B.** A vì second-look vùng uncertainty cao ở độ phân giải gốc là đúng bài toán bảo toàn độ phân giải; B vì fusion global+local là một dạng đa phương thức (hai góc nhìn) và uncertainty→error nối thẳng sang selective prediction.

- **Lấy:** UGPL như **ví dụ cảnh báo** cho chương budget map — không có control center/random/lowres/global_hi thì không quy kết được gain cho "evidence"; chẩn đoán fusion-collapse rẻ và quyết định (báo w_g + đếm cứu/phá) đưa vào protocol đánh giá; audit dedup MD5 trước split như bước methods chuẩn (kidney 517/12.446 làm ví dụ định lượng); uncertainty→error AUROC + ECE + risk–coverage cho chương selective prediction, tách "uncertainty dùng để chọn/gác cổng" khỏi "uncertainty dùng để fuse"; diễn giải lại cơ chế: chọn vùng evidence lúc train = augmentation có hướng, lúc inference cần gate ngân sách thay vì fuse mù.
- **Không lấy:** evidential/Dirichlet head như paper mô tả (trang trí — evidential loss chỉ trên giấy, code gốc không dùng thật, theo review); Table 3; claim phần trăm cải thiện; kidney làm dataset phân biệt phương pháp; AUROC BTXRD (NaN); uncertainty→error lung 0,975 như bằng chứng mạnh.

---

## 5. SURE: phân đoạn evidential có giám sát uncertainty

**Trích dẫn:** Li, Y., Sui, A., Wu, F., & Zhuang, X. (2025). Uncertainty-Supervised Interpretable and Robust Evidential Segmentation (SURE). *MICCAI 2025*, LNCS 15973, tr. 649–658. DOI: 10.1007/978-3-032-05185-1_62.   
**PDF local:** [SURE](preproduce/SURE/2025%20SURE%20Uncertainty-Supervised%20Interpretable%20and%20Robust%20Evidential%20Segmentation.pdf)  
**Repo:** https://github.com/suiannaius/SURE (abstract)  
**Nguồn số reproduce:** [Notebook](preproduce/SURE/sure-reproduce-kaggle.ipynb) (lượt v3 hoàn tất 2026-11-11, 3,50h, Part 0–12, 13/13 code cell, 0 lỗi, GPU T4, preset kaggle12h). Đây là **clean re-implementation**, không phải chạy repo gốc, repo không chạy được nguyên trạng (biến `args.epsilon` không tồn tại, import không tồn tại, đường dẫn cứng + `CUDA_VISIBLE_DEVICES=6`, thiếu dependency, không config/weights)

### Bài toán & cách giải quyết

Phân đoạn y khoa không chỉ cần đúng mà còn cần biết mình không chắc ở đâu, và uncertainty đó phải "đọc được" theo logic con người, chống chịu trước nhiễu. Các phương pháp uncertainty hiện có (như Bayesian, ensemble, TTA, EDL) cho con số uncertainty nhưng không ai *giám sát* nó: không có gì buộc uncertainty phải hành xử hợp lý. SURE đề xuất ba nguyên lý về quan hệ giữa uncertainty với gradient biên ảnh và với nhiễu, biến chúng thành hai loss giám sát tự thân (self-supervised), kèm metric mới để đo tính diễn giải/robustness của uncertainty

### Kiến trúc (theo mô tả của paper)

- **Nền EDL trên U-Net.** Backbone U-Net xuất bản đồ evidence theo từng pixel/lớp; xác suất pixel thuộc lớp được mô hình hoá bằng phân phối Dirichlet (subjective logic), uncertainty pixel u = K / Σ(e_j + 1) với K là số lớp, e là evidence, một forward duy nhất cho cả dự đoán lẫn uncertainty, rẻ hơn MC-dropout/ensemble. Loss phân đoạn L_Seg = λ_CE·L_CE + λ_Dice·L_Dice + λ_KL·L_KL (Độ phân kỳ KL phạt evidence cho lớp sai).
- **Nguyên lý 1 + loss Lgu (gradient-based supervision).** Biên rõ (gradient cao) → uncertainty thấp; biên mờ (gradient thấp) → uncertainty cao. Lgu phạt mọi cặp pixel biên (i,j) vi phạm thứ tự này: max(0, (u_i − u_j)(g_i − g_j)), gradient tính trên ảnh đã làm trơn Gaussian.
- **Nguyên lý 2, 3 + loss Lnu (noise-based supervision).** Gần biên: nhiễu càng lớn → uncertainty càng cao. Xa biên: uncertainty phải không đáng kể bất kể nhiễu. Lnu gồm hai hạng tương ứng, với ngưỡng khoảng cách tới biên d0 = 4 (theo PDF). Để train hiệu quả, paper dùng **hard sample detection** kiểu active learning: pixel mà uncertainty sau nhiễu không tăng (u1 ≤ u0) là "hard", lấy mẫu cân bằng theo lớp từ tập hard này (HSD).
- **Metric mới UCC/UR.** UCC[g] = tương quan Spearman giữa gradient và uncertainty trên pixel biên (kỳ vọng **< 0** theo Nguyên lý 1); UCC[µ] = tương quan Spearman giữa mức nhiễu và uncertainty gần biên (kỳ vọng **> 0** theo Nguyên lý 2); UR là tỉ lệ cặp pixel thoả quan hệ thứ tự tương ứng. Khẳng định cốt lõi của paper: SURE là phương pháp duy nhất đạt đồng thời UCC[g] < 0 và UCC[µ] > 0 trên cả hai dataset.

### Dữ liệu

- **Paper:** ACDC (MRI tim, 200 ảnh annotated từ 100 bệnh nhân, crop 96×96) và REFUGE (ảnh đáy mắt, 400 train + 400 test, nhãn optic cup/disc, crop 512×512). U-Net, Adam lr 0,001 (theo PDF). REFUGE test ground truth gốc bị giấu và paper không công bố split — số tuyệt đối không kiểm chứng độc lập được.
- **Bản reproduce:** ACDC 300 cặp NIfTI / 150 bệnh nhân (2.934 lát; train/val/test 2.071/427/436 lát, split theo bệnh nhân 70/15/15, 40 epoch); REFUGE 1.200 cặp, split tự định nghĩa 840/180/180 @256px (paper 512px), 25 epoch core / 20 ablation; BTXRD thư mục chính 3.746 ảnh (LabelMe JSON 1.867 tumour / 1.879 normal), cắt còn 1.400 mẫu cân bằng, split 979/210/211 @256px. Baseline là bản nhẹ tự cài (EDL-base ≈ DEviS, MC-dropout thật 8 mẫu, ensemble 3 members thay vì 4, plain U-Net + TTA); **PU không train** (repo không có trainer chạy được); một seed duy nhất, không CI. Mọi số reproduce phải ghi kèm các deviation này khi trích.

### Kết quả: paper vs. reproduce

ACDC (DSC %):

| Method | DSC reproduce | DSC paper | UCC[g] reproduce | UCC[µ] reproduce |
|---|---:|---:|---:|---:|
| SURE | 88,33 | 91,06 | **+0,148** (kỳ vọng <0) | +0,315 |
| EDL-base (≈DEviS) | 89,29 | 90,36 | +0,159 | −0,423 |
| Ensemble (3 members) | 90,03 | 88,14 | +0,168 | +0,508 |
| MC-dropout thật (8 mẫu) | 78,84 | 88,16 | +0,092 | +0,041 |
| Plain U-Net | 89,85 | | +0,229 | +0,897 |

REFUGE (DSC %):

| Method | DSC reproduce | DSC paper | UCC[g] reproduce | UCC[µ] reproduce |
|---|---:|---:|---:|---:|
| SURE | 89,49 | 84,46 | **+0,140** (kỳ vọng <0) | **−0,252** (kỳ vọng >0; paper +0,064) |
| EDL-base (≈DEviS) | 90,10 | 83,05 | +0,091 | −0,100 |
| Ensemble (3 members) | 90,49 | 83,60 | +0,109 | −0,281 |
| MC-dropout thật | 85,80 | 73,60 | +0,049 | +0,075 |
| Plain U-Net | 90,22 | | +0,069 | -0,726 |

**Verdict: khẳng định cốt lõi không tái hiện được** Không phương pháp nào (kể cả SURE) đạt cả hai dấu UCC Uncertainty Correlation Coefficient ở bất kỳ dataset nào: UCC[g] dương ở mọi hàng (+0,05…+0,23), khá dễ hiểu vì biên gradient cao cũng là nơi mơ hồ nhất nên uncertainty cao; Nguyên lý 1 đi ngược trực giác này và Lgu trong bản re-implementation không lật được dấu. Điểm sáng một phần: trên ACDC, UCC[µ] đi từ −0,423 (EDL-base) lên +0,315 (SURE) đúng chiều paper mô tả, nhưng trên REFUGE thì ngược. Về DSC, plain U-Net (89,85/90,22) và ensemble (90,03/90,49) **thắng SURE cả hai dataset** khoảng 0,6–1,7 điểm; ECE của ensemble/EDL-base cũng tốt hơn, giám sát uncertainty phải trả giá bằng hiệu năng phân đoạn trong lượt này (một seed, ít epoch hơn paper, split khác: bằng chứng gợi ý mạnh, không phải bác bỏ tuyệt đối). Ablation REFUGE không ủng hộ cơ chế (full vẫn âm UCC[µ], "none" gần 0 nhất, DSC cao nhất thuộc -Lnu và none; comparator chưa công bằng tuyệt đối vì ablation 20 epoch vs full/none 25 epoch).

Hai phần **không dùng được**: (1) Robustness Fig. 2 chỉ cần nhiễu µ=0,1, DSC sụp từ ~88–89 xuống 9,33 và đứng yên (dự đoán suy biến một lớp); nhiễu cộng trên ảnh đã chuẩn hoá [0,1] là quá mạnh/khác thang so với giao thức paper, lỗi giao thức của lượt chạy, không kết luận được về độ bền. (2) **BTXRD: DSC 46,92 giống hệt nhau giữa SURE và EDL-base, valDSC = 0,000 mọi epoch — bug metric/model suy biến thành dự đoán toàn background; không trích bất kỳ số BTXRD nào của lượt này.** (Bất thường phụ: loss plain U-Net REFUGE in `nan` mọi epoch nhưng DSC cuối 90,22 )

Về độ tin cậy của paper: DSC/HD95 tuyệt đối không kiểm chứng độc lập được (split không công bố, định nghĩa DSC của repo trung bình với dice foreground kéo số lên, HD95 phụ thuộc độ phân giải/đơn vị); metric UCC/UR mong manh theo thiết kế (UCC[µ] với 2 mức nhiễu rút gọn thành thống kê dấu; hiệu ứng paper báo trên REFUGE rất nhỏ, UCCg −0,056 / UCCµ +0,064, dấu rất dễ lật theo split/seed; UEO là oracle chọn ngưỡng trên chính test; UDrop trong repo eval với dropout **tắt** nên hàng UDrop của paper không phản ánh đúng method). Ý tưởng có cơ sở, bằng chứng định lượng yếu hơn vẻ ngoài Table 1, dấu UCC là phần kém tin cậy nhất.

### Xếp hướng và phần luận văn lấy / không lấy

**Hướng A chính, B gián tiếp** (qua selective prediction/robustness: uncertainty tốt là điều kiện để gate/referral hoạt động). Bài toán phân đoạn không phải bài toán luận văn, nhưng trục uncertainty thì trùng khớp.

- **Lấy:** hai kiểm tra dấu của SURE làm **bài audit** rẻ, dễ giải thích cho chương UQ/XAI — không làm loss mặc định; kết quả âm (dấu không đạt) cũng là đóng góp trung thực kiểu budget-map. EDL uncertainty một forward (u = K/S) là nguồn uncertainty rẻ để so với entropy/ensemble trong cổng selective prediction, nhưng phải qua cùng cổng thực dụng (Brier/risk–coverage) như các nguồn khác. Phân tầng theo khoảng cách tới biên (near d≤4 vs far) khi phân tích uncertainty/error trên mask dự đoán. Hard-sample detection bằng nhiễu như tín hiệu chọn ca khó/referral, kiểm chứng lại bằng flip-correctness/risk–coverage. Bài học phương pháp vào checklist kiểm chứng: metric dấu 2 điểm, UEO oracle, DSC trung bình với foreground, baseline eval sai, mọi claim dấu cần multi-seed + CI + ngưỡng hiệu ứng thực dụng tối thiểu.
- **Không lấy:** số BTXRD và robustness của lượt này; tuyên bố SURE thắng DSC hay đạt dấu UCC; loss Lgu nguyên trạng (chưa có bằng chứng nó giúp, có bằng chứng nó tốn DSC)

---

## 6. XVFA: phân tích gãy đốt sống giải thích được bằng luật vi phân

**Trích dẫn:** Wåhlstrand Skärström, V., Johansson, L., Alvén, J., Lorentzon, M., & Häggström, I. (2024). Explainable Vertebral Fracture Analysis with Uncertainty Estimation Using Differentiable Rule-Based Classification. *MICCAI 2024*, LNCS 15010, tr. 318–328. DOI: 10.1007/978-3-031-72117-5_30; arXiv:2407.02926.  
**PDF local: [XVFA](preproduce/XVFA/2024%20XVFA%20Explainable%20vertebral%20fracture%20analysis%20with%20uncertainty%20estimation%20using%20differentiable%20rule-based%20classification.pdf)  
**Repo:** https://github.com/waahlstrand/xvfa  
**Nguồn số reproduce:** [Notebook](preproduce/XVFA/xvfa-reproduce-kaggle.ipynb) (lượt v4 hoàn tất 1,76h, 11/11 code cell, 0 lỗi)

### Bài toán & cách giải quyết

Đánh giá gãy đốt sống (vertebral fracture) theo thang Genant: bác sĩ đo tỉ lệ chiều cao đốt sống (trước/giữa/sau) rồi áp luật ngưỡng để xếp grade. XVFA biến đúng quy trình lâm sàng đó thành một mạng vi phân được: nhánh ảnh CNN dự đoán trực tiếp, nhánh luật dự đoán keypoint → tính tỉ lệ hình học → áp luật mờ (fuzzy rules) có ngưỡng học được, và uncertainty của keypoint được lan truyền qua luật bằng lấy mẫu (sampling) để ra phân phối trên quyết định. Hứa hẹn: accuracy không thua CNN thuần mà quyết định đọc được thành luật.

### Kiến trúc (theo file review; paper gốc không có trong workspace)

- **Nhánh ảnh (image-only CNN):** phân loại trực tiếp từ ảnh đốt sống.
- **Nhánh keypoint/luật:** mô hình hồi quy landmark dự đoán 6 keypoint trên đốt sống kèm uncertainty aleatoric (RLE residual log-likelihood estimation, kết hợp normalizing flow RealNVP, theo review). Từ keypoint tính các tỉ lệ hình học ha/hm/hp (chiều cao trước/giữa/sau tương đối), đưa qua ngưỡng sigmoid mềm và luật min-AND vi phân được (fuzzy rule head) để ra điểm grade; GSQ là thành phần phụ trợ trong ablation của paper (chi tiết GSQ: **chưa có nguồn cần kiểm chứng** từ paper gốc; dòng GSQ-only của Table 1 paper có số trích xuất không tin cậy, không dùng).
- **Fusion nhân (multiplicative) image×rule:** điểm hai nhánh nhân với nhau ra quyết định cuối.
- **Uncertainty sampling (§3.5 của paper):** lấy mẫu keypoint từ phân phối dự đoán, đẩy từng mẫu qua rule head, được phân phối trên quyết định uncertainty hình học lan truyền thành uncertainty quyết định, nối thẳng sang selective prediction/referral.

### Dữ liệu

- **Paper:** SUPERB — dataset **tư nhân** (2.919 bệnh nhân / 11.605 đốt sống, DXA/VFA, 6 keypoint + grade Genant do người chấm, 94,5% normal). Không có bản sao, không DUA, không weights, hyperparameters chỉ ở supplement không truy cập được. Repo không chạy được nguyên trạng (thiếu datamodule/configs/requirements, DINO phải clone + compile CUDA) và chứa 4 bug đã xác nhận từ source, không rõ code nào sinh số trong paper.
- **Bản reproduce:** dataset thay thế VerSe 2D Projections (Zenodo 8115942; fold1 train 1.352 / fold4 val 1.252 / fold5 test 1.154 sau khi loại 3 mask gần rỗng; hard label {0: 3.386, 1: 239, 2: 92, 3: 41}; test g23 normal+mild vs moderate+severe, chỉ **35 ca dương**) + BTXRD 3.746 ảnh (split 70/15/15 của notebook; test presence 562 / benmal 281). Khác biệt cốt lõi so với paper: pseudo-keypoint suy từ cực trị mask thay vì keypoint người chấm, nhãn là vote của non-expert, ảnh là CT projection thay vì DXA, train chỉ 62 ca dương g23.

### Kết quả: paper (mốc SUPERB) vs. reproduce (VerSe)

VerSe test fold5, task g23:

| Cấu hình | AUC reproduce | F1 reproduce | Mốc paper (SUPERB) |
|---|---:|---:|---|
| XVFA full (combined) | 0,949 | 0,586 | Table 1: 0,99 / 0,73 |
| CNN image-only | 0,960 | 0,737 | CNN: 0,97 / 0,72 |
| RandomForest (ratio GT) | 0,707 | 0,141 | RF: 0,95 / 0,56 |
| Crisp rules (ratio GT) | 0,452 | 0,064 | |
| RLE-only (ablation) | 0,363 | 0,061 | 0,97 / 0,42 |
| RLE+GSQ (ablation) | 0,363 | 0,062 | 0,97 / 0,45 |
| Uncertainty sampling §3.5 | 0,954 | 0,829* | 0,985 / 0,842 |

\* F1 §3.5 chạy trên subset 300 ảnh chứa đủ 35 ca dương (prevalence 11,7% vs 3,0% của test đầy đủ) nên bị thổi lên bởi prevalence — **không so ngang hàng với F1 toàn test**; AUC 0,954 mới là số so được.

Đọc đúng: AUC ổn định, F1 không, lượt v2 trước đó image-only F1 là 0,282 so với 0,737 ở v4 (AUC chỉ lệch ~0,01); với 35 ca dương, CI95 của AUC ≈ ±0,05 nên chênh full vs image-only (0,011) nằm gọn trong nhiễu; chỉ trích AUC kèm lưu ý n_pos=35. Pattern của paper tái hiện về chất nhưng thứ tự đảo: paper full hơn image-only 0,01 AUC, ở đây image-only nhỉnh hơn full — hợp lý vì nhánh luật của bản reproduce hỏng và fusion nhân với nhánh yếu kéo kết quả xuống. Kết luận chung của cả hai: **nhánh luật không đóng góp accuracy; giá trị của nó là explainability** và luận văn cần phải chứng minh explainability bằng faithfulness test, điều paper gốc không làm. Phát hiện chính của lượt reproduce: **nhánh keypoint/luật sụp đổ** (RLE-only 0,363 vs mốc paper 0,97; nhánh keypoint trong full AUC 0,361, dưới đoán mò; keypoint uncertainty 8,9px@224 vs paper model 5,3px, người 4,5px) vì pseudo-keypoint từ cực trị mask ≠ keypoint người chấm **chất lượng concept/keypoint là yếu tố chịu lực của toàn bộ nhánh luật**. Caveat thêm: ảnh blended của VerSe 2D chứa overlay mask trộn vào projection, nhánh ảnh có thể khai thác silhouette; không có ablation bỏ overlay nên không lượng hoá được mức thổi phồng của image-only 0,960.

BTXRD: **presence fused 0,997 / image-only 1,000 là RÒ RỈ, không trích, không so với SKELEX.** Ảnh u được crop quanh bbox ground-truth (+10% margin), ảnh normal resize toàn ảnh, và nhánh fused nhận morphometrics từ mask GT trong đó cờ `has_mask` đúng cho 1.865/1.867 ảnh u và 0/1.879 ảnh normal — feature này một mình gần như là nhãn. Rule-only presence 0,118 (đảo dấu) cho thấy head fuzzy train hỏng, không trích như bằng chứng "luật vô dụng". Benign/malignant dùng được với nhãn **"annotation-assisted"**: fused 0,933 / image-only 0,899 / rule-only 0,556 (F1 0,754/0,672/0,355) — cả hai lớp đều là ảnh u có bbox/mask nên không rò nhãn, nhưng crop/morphometrics vẫn từ annotation GT nên 0,933 là cận trên kiểu oracle; chênh +0,034 AUC là bằng chứng morphometrics mang tín hiệu bổ sung thật, và luận văn phải thay mask GT bằng mask **dự đoán** rồi đo lại

**Verdict: tái hiện được một phần về pattern; số tuyệt đối của paper không kiểm chứng độc lập được** (SUPERB tư nhân, không weights, supplement không truy cập được, repo không chạy được với 4 bug đã xác nhận). Ý tưởng đáng tin, con số cần kiểm tra thêm

### Xếp hướng và phần luận văn lấy / không lấy

**Hướng C + B.** C vì rule head là tiền thân trực tiếp của XAI-as-reasoning/concept chain; B vì uncertainty sampling qua rule head là cơ chế referral/selective prediction, và fusion ảnh×luật là một dạng đa phương thức.

- **Lấy:** fuzzy rule head như tầng reasoning kiểm chứng được (ratio hình học → ngưỡng sigmoid mềm → luật min-AND vi phân được), kèm bài học bắt buộc: concept phải sạch và phải có faithfulness test, nếu không rule head chỉ là trang trí, chính lượt reproduce này là bằng chứng (nhánh keypoint 0,361). Lan truyền uncertainty bằng sampling qua rule head, ý tưởng XVFA đáng lấy nhất cho trục uncertainty, báo cáo trên prevalence thật. Aleatoric uncertainty cho hồi quy landmark (RLE + flow) như nguồn uncertainty ứng viên (chỉ aleatoric, không thay epistemic). Bằng chứng fusion với nhánh yếu làm hại kết quả (full < image-only) củng cố lập luận budget/gate. Morphometrics từ mask dự đoán (không phải GT) làm feature diễn giải được. Checklist chống rò rỉ rút ra từ chính lượt này: crop theo bbox GT, cờ `has_mask`, overlay trong ảnh blended, subset prevalence làm giàu.
- **Không lấy:** BTXRD presence 0,997/1,000; rule-only 0,118 như kết luận về luật; F1 §3.5 so ngang F1 toàn test; patient-level (không có patient ID); dòng GSQ-only Table 1; bất kỳ khẳng định "tái hiện được AUC 0,99 của paper".

---

## 7. SEI: trích xuất thực thể cấu trúc + indication cho sinh báo cáo X-quang ngực

**Trích dẫn:** Liu, K., Ma, Z., Kang, X., Zhong, Z., Jiao, Z., Baird, G., Bai, H., & Miao, Q. (2024). Structural Entities Extraction and Patient Indications Incorporation for Chest X-ray Report Generation (SEI). *MICCAI 2024*, LNCS 15003, tr. 433–443. DOI: 10.1007/978-3-031-72384-1_41.   
**PDF local:**  [SEI](preproduce/SEI/2024%20SEI%20Structural%20Entities%20Extraction%20and%20Patient%20Indications%20Incorporation.pdf)
**Repo:** https://github.com/mk-runner/SEI (abstract)  
**Nguồn số reproduce:** [Notebook](preproduce/SEI/sei-reproduce-kaggle.ipynb) (lượt v2 ngày 2026-11-11, 3,28h, đủ 12 Part; preset kaggle12h: MIMIC subset 12.000/758/1.500, IU full 2.335/333/669, BTXRD 3.746; stage-1 4–6 epoch so với paper 100, stage-2 3–4 epoch so với paper 30). Mọi CX/RG/MTR của notebook là **proxy có dấu \*** (lexicon labeler / entity-overlap / METEOR đơn giản hoá), không phải CheXbert/RadGraph/METEOR gốcs  

### Bài toán & cách giải quyết

Sinh tự động báo cáo X-quang ngực từ ảnh để giảm tải bác sĩ X-quang. Hai khó khăn paper nhắm vào: (1) báo cáo tốt phải đáp ứng indication riêng của bệnh nhân (lý do khám, tiền sử), thông tin không suy ra được từ ảnh; (2) căn chỉnh ảnh–văn bản (cross-modal alignment) bị nhiễu vì từ vựng "phong cách trình bày" (cấu trúc câu, ngữ pháp) được đối xử ngang hàng với từ vựng "sự thật" (finding). SEI giải quyết bằng cách chưng cất report thành chuỗi thực thể sự thật (factual entity sequence), căn chỉnh ảnh với chuỗi đó, truy hồi ca lịch sử tương tự, rồi hợp nhất ảnh + ca tương tự + indication để sinh báo cáo.

### Kiến trúc (theo mô tả của paper)

- **SEE Structural Entities Extraction.** Dùng RadGraph trích thực thể khỏi report, loại thực thể vắt qua hai câu, khử trùng lặp (giữ thực thể dài nhất tại cùng vị trí), sắp xếp theo thứ tự gốc, chèn "no"/"maybe" cho thực thể phủ định/không chắc (OBS-DA/OBS-U), nối các chuỗi con bằng token [SEP]. Kết quả là chuỗi thực thể sự thật đã bỏ lớp vỏ trình bày.
- **Stage 1 Cross-modal alignment.** Image encoder ResNet101 (pretrain ImageNet) và text encoder SciBERT 6 lớp; căn chỉnh toàn cục hai chiều (image→report, report→image) + căn chỉnh cục bộ theo phương pháp PRIOR, nhưng phía văn bản là chuỗi thực thể SEE thay vì report gốc. Train 100 epoch, AdamW lr 5e-5 (theo PDF). Mục tiêu: đặc trưng ảnh "giữ" được tương đồng ngữ nghĩa với report tương ứng.
- **Retrieval ca tương tự (SHC).** Dùng mô hình stage-1 trích đặc trưng ảnh đã căn chỉnh, truy hồi gradient-free (dot product + Faiss) K ca lịch sử tương tự nhất từ tập train cho mỗi mẫu.
- **Stage 2 Cross-modal fusion + sinh báo cáo.** Mạng fusion gồm ba lớp Transformer Decoder (self-attention + cross-attention + feed-forward): làm giàu đặc trưng ảnh và indication bằng thông tin từ SHC, rồi hợp nhất; có "output rules" để vẫn dùng được khi mẫu thiếu indication. Text decoder là memory-driven Transformer (kế thừa R2Gen) train từ đầu, tối ưu negative log-likelihood của report; indication được tiền xử lý (bỏ ký tự/ từ vô nghĩa, chuẩn hoá giới tính thành "man"/"woman"). Train 30 epoch, RAdam lr 5e-5 (theo PDF). SEI-n nghĩa là dùng n ca tương tự (SEI-0: không SHC, SEI-1: một ca).

### Dữ liệu

- **Paper:** MIMIC-CXR, split chính thức, dùng phần findings làm report tham chiếu, lọc mẫu rỗng/vô nghĩa: train 269.239 ảnh (150.957 report), val 2.113 (1.182), test 3.852 (2.343) (theo PDF).
- **Bản reproduce:** MIMIC subset 12.000/758/1.500 (so với 150.957 report train của paper), IU X-Ray full 2.335/333/669 (paper không báo số IU — đây là kiểm chứng cơ chế), BTXRD 3.746 (chuyển giao mẫu, không phải tái hiện). Hai sự kiện dữ liệu quyết định kết quả: bản MIMIC curated trên Kaggle **không có trường indication (phủ 0,00%)** trong khi paper có, còn IU phủ indication thật 98,41%; và **confound xoá checkpoint** — cơ chế giữ tối đa 4 checkpoint đã xoá `mimic_s1.pt` trước khi train SEI-1 MIMIC và xoá `iu_s1.pt` trước **toàn bộ** stage-2 IU, nên SEI-1 MIMIC train không có khởi tạo stage-1 và ablation (b) IU thực chất là một run base thứ hai.

### Kết quả: paper vs. reproduce

MIMIC (eval n=400; proxy có dấu \*):

| Run | BL4 | MTR\* | RL | RG\* | CX14\* |
|---|---:|---:|---:|---:|---:|
| Base (a) reproduce | 0,0144 | 0,1317 | 0,2034 | 0,1469 | 0,2451 |
| SEI-0 (d) reproduce | 0,0174 | 0,1419 | 0,2138 | 0,1603 | 0,2496 |
| SEI-1 (e) reproduce | 0,0076 | 0,1054 | 0,1779 | 0,0496 | 0,0736 |
| Paper R2Gen | 0,097 | 0,135 | 0,266 | 0,211 | 0,338 |
| Paper SEI-1 | 0,128 | 0,154 | 0,296 | 0,249 | 0,460 |

Generation trên MIMIC thất bại về chất lượng (BL4 thấp hơn paper ~7–17 lần) do nguyên nhân chồng nhau không tách được: train 12k/151k report, 3–4/30 epoch, SEE-lite thay RadGraph, indication phủ 0,00%, và SEI-1 mất stage-1 init do checkpoint bị xoá. CX5\* = 0,000 ở 3/4 run **không trích CX5\* như số CheXbert**.

Retrieval: nút thắt cơ chế (entity-overlap top-1 vs ngẫu nhiên): MIMIC 0,252 vs 0,247; IU 0,394 vs 0,397; BTXRD 0,789 vs 0,682. Stage-1 alignment trên CXR **không học được retrieval hơn ngẫu nhiên** ở quy mô này, nên SHC lấy từ retrieval như vậy là nhiễu — khớp với việc SEI-1 MIMIC tệ hơn SEI-0. BTXRD retrieval chạy được vì entity là nhãn đóng (template), không phải vì alignment tốt hơn.

IU ablation: phần sạch nhất của lượt chạy (mọi run cùng điều kiện không stage-1 init, indication thật 98,41%; paper không có số IU): SEI-1 tốt nhất BL4 0,0946 (BL2 0,1788, MTR\* 0,2912, RL 0,3507, RG\* 0,4586, CX5\* 0,1032); nhưng indication một mình (SEI-0, BL4 0,0659) hay SHC một mình (SEI-1 w/o indications, 0,0672) đều **kém base (0,0825)** — khác paper, nơi từng thành phần riêng lẻ đều giúp; top-k: k=1 tốt nhất, k=3 tụt (BL4 0,0831). Ablation (b) "+cross-modal" không có stage-1 init thật nên đọc như run base lặp lại, chênh (a)/(b) là nhiễu.

Part 9 đối chiếu predictions chính thức của repo (300 dòng, không tốn train): BL4 chấm lại 0,1338 vs chính thức 0,1347 (BL2 0,2492 vs 0,2475, RL 0,2937 vs 0,2989) **cài đặt BLEU/ROUGE-L của notebook đúng**; ngược lại proxy lệch hệ thống (MTR\* 0,308 vs METEOR thật 0,158; RG\* 0,371 vs 0,249; CX5\*/CX14\* 0,427/0,359 vs CheXbert 0,541/0,460) nên chỉ so trong nội bộ notebook. BTXRD: **BL4 0,94 / RL 0,98 là ghi nhớ template (vocab 165 token, pseudo-report từ nhãn) — tuyệt đối không trích như kết quả**; label-match từ văn bản sinh ra (n=200): presence acc 1,000, benign/malignant acc 0,798 (n=99 ca có u) chỉ là sanity check, yếu hơn đầu phân loại trực tiếp.

**Verdict: không tái hiện được ở quy mô rút gọn này, và lượt chạy không đủ sạch để kết luận paper sai.** Số MIMIC không trích như "tái hiện thất bại của SEI" vì quá nhiều confound; nếu nhắc, ghi là "chạy rút gọn không đạt, nguyên nhân không tách được". Phần cơ chế kiểm chứng được (IU) cho kết quả hỗn hợp: SHC + indication cùng lúc mới thắng, từng cái một thì hại, thêm ca (k=3) không đơn điệu tốt.

### Xếp hướng và phần luận văn lấy / không lấy

**Hướng B chính, C phụ qua thực thể cấu trúc.** B vì đây là multimodal ảnh+văn bản+ca lịch sử điển hình; C phụ vì chuỗi thực thể sự thật là một dạng "trung gian có cấu trúc" diễn giải được, đặt cạnh concept chain của luận văn. Vai trò đúng trong luận văn là related work + bài học cơ chế, không phải kết quả chính; và indication là đúng thứ hướng C của luận văn chủ động loại bỏ (image-only), nên SEI cũng là điểm đối chiếu để biện minh lựa chọn đó

- **Lấy:** họ phương pháp "trung gian có cấu trúc" (chuỗi thực thể sự thật thay văn bản tự do) trong related work; **bài học budget/gate** đầu vào thêm (SHC, indication) chỉ trả lãi khi chất lượng thượng nguồn qua cổng: retrieval bằng random thì SHC làm hại, k=3 kém k=1 cùng logic với cổng thực dụng second-look của luận văn, trích như bằng chứng độc lập từ task khác; audit dữ liệu (tuyên bố multimodal phụ thuộc dữ liệu thật sự có modality đó: MIMIC curated indication 0,00% vs IU 98,41%); kiểm chứng cài đặt metric bằng predictions chính thức (Part 9) như một câu methods/appendix.
- **Không lấy / không trích:** BL4/CX14\* MIMIC như bằng chứng SEI thất bại mà không kèm confound; BTXRD BL4 0,94 và presence acc 1,0 (template); CX5\* = 0 và MTR\*/RG\* so với số paper (proxy lệch hệ thống); số IU như số tái hiện paper; sinh văn bản tự do và retrieval-làm-input trong pipeline luận văn.

---

## 8. GEMeX: benchmark VQA y khoa có căn cứ và giải thích được

**Trích dẫn:** Liu, B., Zou, K., Zhan, L., Lu, Z., Dong, X., Chen, Y., Xie, C., Cao, J., Wu, X.-M., & Fu, H. (2025). GEMeX: A Large-Scale, Groundable, and Explainable Medical VQA Benchmark for Chest X-ray Diagnosis. *ICCV 2025*, tr. 21310–21320 (kiểm chứng ngày 2026-12-14 từ openaccess.thecvf.com). arXiv:2411.16778v2.  
**PDF local:** [GEMeX](preproduce/GEMEX/2025%20GEMeX%20A%20Large-Scale,%20Groundable,%20and%20Explainable%20Medical%20VQA%20Benchmark%20for%20Chest%20X-ray%20Diagnosis.pdf)  
**Repo: chưa có nguồn cần kiểm chứng.** PDF không ghi link GitHub nào; trang benchmark ghi trong PDF và arXiv là www.med-vqa.com/GEMeX. Không tìm thấy repo GitHub chính thức của paper; chỉ thấy mẫu công khai nhỏ trên Hugging Face (`BoKelvin/GEMeX-VQA`, 80 QA mẫu khớp với ghi nhận trong review: 80 QA, 11 ảnh, 104 box)   
**Nguồn số reproduce:** [Notebook](preproduce/GEMEX/gemex-reproduce-kaggle.ipynb) (lượt v5 ngày 2026-11-16, preset kaggle12h, Tesla T4; Parts 0–7 + eval Part 8 hoàn tất, ablation re-train bị cắt, **Parts 9–11 chưa từng chạy** không có số SLAKE/BTXRD; **V-score chưa bao giờ được đo** vì track CXR có 0 QA có box)  

### Bài toán & cách giải quyết

Medical VQA (hỏi–đáp trên ảnh y khoa) hiện thiếu hai thứ: lời giải thích (đặc biệt là giải thích thị giác vùng ảnh nào làm căn cứ) và đa dạng dạng câu hỏi (thiếu trắc nghiệm nhiều lựa chọn). GEMeX không đề xuất một kiến trúc mô hình mới; nó xây một **benchmark/dataset** VQA X-quang ngực quy mô lớn mà mỗi cặp hỏi–đáp kèm đáp án + lý do văn bản + vị trí vùng ảnh, rồi benchmark 12 LVLM (large vision-language model) và fine-tune một LVLM trên dữ liệu đó làm baseline mạnh.

### Kiến trúc (pipeline xây dữ liệu + baseline của paper)

- **Stage I Re-grounding report.** Nền là Chest ImaGenome (report gắn vùng giải phẫu, nhưng một câu thường gắn nhiều vùng chồng lấp, mơ hồ). Cùng bác sĩ X-quang, paper định nghĩa lại 30 vùng giải phẫu cốt lõi (gộp vùng tương tự, bỏ vùng phụ), rồi dùng medical LLM OpenBioLLM-70B chọn lại đúng một vùng cho mỗi câu, tinh chỉnh prompt lặp với phản hồi bác sĩ (độ chính xác prompt tự báo cáo khoảng 98,4% trên tập kiểm tra 100 cặp chuỗi sinh nhãn này không kiểm chứng độc lập được). Kết quả: report "re-grounded" với tương ứng câu–vùng một-một.
- **Stage II Sinh VQA bằng GPT-4o.** Từ report re-grounded, GPT-4o (bản 2024-08-06) sinh cho mỗi ảnh 11 câu: 3 open-ended, 2 closed-ended, 3 single-choice, 3 multi-choice; mỗi QA có answer + reason + location (tên vùng, hậu xử lý map sang bounding box). Prompt có ví dụ mẫu thủ công (30 ảnh, 7 loại nội dung câu hỏi) và luật chất lượng. Tổng: 151.025 ảnh, 1.605.575 câu hỏi theo paper là dataset VQA X-quang ngực lớn nhất hiện tại. Split theo phân phối MIMIC-CXR: train 149.535 ảnh / 1.588.975 QA, val 1.190 / 12.640, test 300 / 3.960 (test "golden" được bác sĩ rà soát, sửa khoảng 10 đáp án sai, thêm khoảng 600 câu).
- **Baseline LLaVA-Med-GEMeX.** Fine-tune LLaVA-Med-v1-7B bằng instruction tuning có "type prompt" theo loại câu hỏi; đầu ra theo bộ ba `<answer>… <reason>… <location>…`. Đánh giá bằng ba họ metric: A (accuracy đáp án), AR-score (GPT-4o chấm lý do, thang GPTScore 1–10), V-score (mIoU của box dự đoán so với box thật). Ngoài baseline, 12 LVLM (7 general + 5 medical) được đánh giá zero-shot.

### Dữ liệu

- **Paper:** GEMeX xây từ MIMIC-CXR + Chest ImaGenome (cả hai cần credential PhysioNet); dữ liệu đầy đủ **không công khai** chỉ khoảng 176 dòng mẫu / 80 QA công khai, trang project không có link tải. Không ai ngoài nhóm tác giả chạy lại được đúng thí nghiệm. SLAKE-CXR 740 QA khớp đếm thật trên Hugging Face nhưng là tất cả ngôn ngữ; tiếng Anh chỉ 361 và paper không nói có lọc ngôn ngữ hay không.
- **Bản reproduce:** QA template tự dựng từ report MIMIC/OpenI (6.000 train / 600 test cân bằng 4 loại câu hỏi), mô hình Qwen2-VL-2B zero-shot và LoRA fine-tune. Track BTXRD có box thật nhưng chưa chạy tới nên không có V-score; không có số SLAKE.

### Kết quả: paper vs. reproduce

Template QA của notebook, test 600 QA (A = accuracy %):

| Model | A tổng | open | closed | single | multi | parse % |
|---|---:|---:|---:|---:|---:|---:|
| Random (notebook) | 29,7 | 20,7 | 56,7 | 28,7 | 12,7 | 100 |
| Majority (notebook) | 39,0 | 32,7 | 66,0 | 28,7 | 28,7 | 100 |
| Qwen2-VL-2B zero-shot | 17,2 | 2,0 | 40,7 | 22,0 | 4,0 | 25,2 |
| Qwen2-VL-2B + LoRA (loss NaN) | 39,2 | 28,0 | 82,7 | 34,0 | 12,0 | 100 |
| LLaVA-Med-GEMeX (PAPER, tham chiếu) | | 77,4 | 73,1 | 67,4 | | |

Zero-shot A = 17,2 **thấp hơn random 29,7 và majority 39,0** (closed zero-shot 40,7 còn thấp hơn random 56,7 thiên lệch đáp án rõ rệt, phát hiện thật trích được). Fine-tune LoRA: **loss NaN ở gần như mọi step** (review ghi NaN ở 75/76 dòng log, một giá trị hữu hạn duy nhất 0,4446 ở step 480; 750/750 step, 507 phút = 8,45h trên T4 cho 6.000 QA), A tổng 39,2 **bằng đúng majority 39,0** model học phân phối đáp án closed + format + văn phong reason mẫu, không học nội dung thị giác. Ablation subset 200 QA: FT-main 39,5; bỏ type-prompt 38,5; **ảnh trắng 38,0 bỏ ảnh chỉ mất 1,5 điểm**, đáp án open giống hệt nhau ở mọi cấu hình (cùng một danh sách thuộc lòng bất kể ảnh). Đây là bằng chứng sạch nhất của sụp đổ bỏ qua ảnh (image-ignoring collapse). Nguyên nhân NaN khả dĩ nhất (chưa chứng minh được từ output): cắt sequence `max_len=512` cắt mất target nằm cuối chuỗi, để lại nhãn toàn −100, cross-entropy trên 0 token cho NaN. Dù cơ chế là gì, **tín hiệu huấn luyện đã hỏng nên A = 39,2 không phải bằng chứng về GEMeX-style training và tuyệt đối không trích như kết quả tái hiện paper**.

Về paper: schema/format là thật (mẫu công khai 80 QA, bộ ba answer/reason/location có thật, type-prompt khớp nguyên văn) và chiều tác động fine-tune cải thiện tuân thủ format là tin được (parse 25,2% → 100% trong lượt reproduce). Nhưng số hiệu năng không kiểm chứng được: dữ liệu không công khai; AR-score là GPT-4o chấm điểm (phụ thuộc phiên bản model + prompt chấm, dễ bị "đánh lừa" bởi reason trôi chảy thuộc template đúng thứ lượt reproduce chứng minh model học được trong 1 epoch; AR 86,0 của LLaVA-Med-GEMeX so với 82,3 của GPT-4o-mini cùng họ với giám khảo cần đọc dè dặt); không ablation, không khoảng tin cậy trong toàn paper; V-score 48–55 dựa trên chuỗi sinh nhãn không kiểm chứng độc lập được; repo không có code đánh giá, script train chứa placeholder.

**Verdict: không tái hiện được (fine-tune hỏng, grounding chưa đo); paper trích như đóng góp dữ liệu/format, không trích số hiệu năng như sự thật đã kiểm chứng.**

### Xếp hướng và phần luận văn lấy / không lấy

**Hướng C + B.** C vì bộ ba answer+reason+location là một format giải thích; B vì VQA là multimodal ảnh+văn bản. Nhưng hướng C của luận văn là image-only, nên GEMeX được lấy ở mức format + cảnh báo, không lấy mô hình.

- **Lấy:** bộ ba answer+reason+location như format giải thích **kèm cảnh báo thực nghiệm của chính mình** reason sinh ra có thể là template thuộc lòng và model bỏ qua ảnh (ảnh trắng −1,5 điểm), động lực trực tiếp cho hướng C image-only + kiểm chứng faithfulness bằng can thiệp thay vì tin văn bản giải thích; trích được như kết quả âm + bài học thiết kế. Tuân thủ format (parse rate) báo cáo riêng, tách khỏi accuracy. Prompt/schema đầu ra có kiểu theo loại câu hỏi rẻ, dùng được cho đầu ra khái niệm có kiểu mà không cần VLM. AR-score giám khảo LLM như ví dụ cảnh báo metric thưởng sự trôi chảy.
- **Không lấy:** fine-tune VLM làm thành phần luận văn (2B sụp về prior ngôn ngữ, 7B không khả thi trên phần cứng hiện có, hướng C là image-only); số AR; tuyên bố V-score/grounding; FT A = 39,2 như kết quả tái hiện; AR-proxy 56,0 của notebook như AR/GPTScore; số SLAKE/BTXRD (chưa chạy).

---

## 9. ProbMED: framework xác suất cho binding đa phương thức y khoa

**Trích dẫn:** Gao, Y., Kim, S., You, J., & McIntosh, C. (2025). ProbMED: A Probabilistic Framework for Medical Multimodal Binding. *ICCV 2025*.  
**PDF local:** [ProbMED](preproduce/ProdMED/2025%20ProbMED%20A%20Probabilistic%20Framework%20for%20Medical%20Multimodal%20Binding.pdf)  
**Repo:** https://github.com/mcintoshML/probMED . Repo chính thức **inference-only** (không train loop/dataloader/loss/eval), license CC BY-NC-ND 4.0  
**Nguồn đánh giá:** [Notebook](preproduce/ProdMED/probmed-reproduce-kaggle.ipynb)  


### Bài toán & cách giải quyết

Quyết định y khoa tích hợp nhiều modality (ảnh, ECG, siêu âm tim, văn bản lâm sàng) và quan hệ giữa chúng là **many-to-many**: một ảnh X-quang ngực có nhiều diễn giải văn bản đều đúng, một lần khám có nhiều ECG và nhiều CXR. Các mô hình vision-language y khoa hiện tại biểu diễn mỗi mẫu bằng một điểm embedding xác định (deterministic), ép quan hệ many-to-many thành cặp dương/âm cứng nhắc, và phần lớn chỉ căn chỉnh CXR–text. ProbMED biểu diễn mỗi mẫu bằng một **phân phối Gaussian** trong không gian embedding chung của 4 modality (CXR, ECG, ECHO, text), dùng contrastive learning xác suất để các phân phối chồng lấp nhau một cách mềm thay vì khớp điểm cứng.

### Kiến trúc (theo mô tả của paper)

- **Encoder riêng từng modality, khởi tạo từ trọng số pretrained:** CXR dùng Swin Transformer (pretrain ImageNet-1k; lưu ý review ghi ba nguồn mâu thuẫn về kích thước: paper chính nói Swin, supplementary Table 8 nói Swin-TINY, config repo nói Swin-BASE); ECG dùng XResNet-1d-101; text dùng BioBERT; ECHO dùng ECHO-CLIP pretrained.
- **Đầu Gaussian song song:** trên mỗi encoder gắn hai lớp song song dự đoán mean µ (khởi tạo từ backbone pretrained) và log-variance log ω² (khởi tạo ngẫu nhiên, một lớp), đặc trưng gộp bằng Generalized Pooling Operator (GPO), có Batch Normalization trước GPO. Mỗi mẫu thành phân phối N(µ, diag(ω²)) sigma theo từng chiều embedding là "độ bất định" tiềm năng của biểu diễn.
- **Binding bằng InfoNCE xác suất:** độ tương tự giữa hai phân phối đo bằng khoảng cách Hellinger (đối xứng, có dạng đóng) thay cho cosine; loss InfoNCE trên các cặp modality–text (CXR–TEXT, ECG–TEXT, ECHO–TEXT) và cặp phi văn bản duy nhất đủ dữ liệu là CXR–ECG, với văn bản làm "neo" nối các modality không có cặp trực tiếp. Mỗi bước gradient lấy một cặp modality ngẫu nhiên (kiểu ImageBind), không đòi hỏi đủ 4 modality của cùng bệnh nhân.
- **SIS Synthetic Instance Sampling loss:** lấy mẫu hai instance từ cùng phân phối Gaussian của một mẫu (reparameterization trick) và tối đa hoá độ tương tự giữa chúng, buộc phân phối học được có ý nghĩa trong nội bộ modality. **VIB loss** (KL giữa phân phối latent và N(0,I), trọng số rất nhỏ 0,0001 theo review) chống sigma collapse về 0. Loss cuối = InfoNCE cặp + SIS + VIB.

### Dữ liệu

- **Paper:** train chỉ trên các dataset MIMIC (MIMIC-CXR, MIMIC-ECG, MIMIC-ECHO và text đi kèm), đánh giá trên 13 dataset y khoa (3 MIMIC + 10 external) cho retrieval xuyên modality, zero-shot và few-shot classification, và prognostication kết hợp CXR+ECG
- **Bản reproduce:** chưa chạy  

### Kết quả: chỉ có số paper (chưa kiểm chứng)

Toàn paper chỉ có hai họ chỉ số: Recall@K retrieval (gộp thành RSUM) và AUROC% zero-shot/few-shot. Không accuracy/F1, không CI, không độ lệch seed, và quan trọng nhất với luận văn **không có bất kỳ kiểm chứng nào rằng sigma thực sự là độ bất định dùng được** (không ECE, không selective risk/coverage, không OOD detection, không tương quan sigma–lỗi).

| Hạng mục (số paper) | Giá trị paper báo cáo |
|---|---|
| Table 1 TEXT→CXR RSUM | 196,8 (MIMIC R@1/R@5 47,9/71,4; OpenI 12,7/27,5; CheXpert5x200 8,9/28,4) |
| Table 1 TEXT→ECG RSUM | 150,3 (PTB-XL R@1/R@5 chỉ 2,8/12,2) |
| Table 1 TEXT→ECHO RSUM | 10,2 (R@1 chỉ 2,4%) |
| Table 3 AUROC ZS/4S/16S | COVID 86,4/86,5/91,8; RSNA 82,5/82,2/84,7; Montgomery 84,3/93,1/93,7; PTB-XL 64,5/82,6/87,6; EchoNet 82,6/87,7/96,2 |
| Table 6 ablation RSUM | cosine 251,4; Bhattacharyya 241,1; Hellinger 260,3; +SIS 261,3; +BN 262,3; +cả hai 264,8 |

**Verdict: chưa chạy** Về độ tin cậy của paper (theo review): ý tưởng binding Gaussian lấy text làm neo là hợp lý và có tiền lệ (PCME++), Hellinger thắng cosine trong ablation nội bộ nhất quán với lý thuyết, AUROC zero/few-shot 82–86% trên CXR ngoài là plausible. Phải dè chừng: RSUM che giấu mức tuyệt đối thấp (R@1 ECHO 2,4%, PTB-XL 2,8% retrieval gần như không dùng được ở mức tuyệt đối); đóng góp "probabilistic" cộng thêm rất nhỏ (Hellinger 260,3 → +SIS+BN 264,8, toàn bộ SIS/BN chỉ +4,5 RSUM, không CI nên không biết +1,0 của SIS có vượt nhiễu seed không); prompt filtering (Table 5) tune k trên test nên số 331,6 bị lạc quan hoá; không thắng ở mọi nơi (Montgomery ZS 84,3 thua MedCLIP 88,3 và BioViL-T 88,6); emergent few-shot không ổn định; claim "7,8% gain" Table 4 không khớp phép trừ trực tiếp nào từ bảng; tái lập yếu (repo inference-only, mâu thuẫn Swin/Swin-TINY/Swin-BASE giữa ba nguồn).

### Xếp hướng và phần luận văn lấy / không lấy

**Hướng B chính + A qua sigma.** B vì đây là multimodal binding điển hình; A vì sigma của embedding Gaussian là một nguồn uncertainty ứng viên nhưng chính paper chưa chứng minh điều đó, và khoảng trống này là chỗ luận văn mạnh hơn nếu làm đúng.

- **Lấy (ý tưởng, không lấy số):** sigma như tín hiệu uncertainty cho selective prediction **nhưng phải kiểm chứng** viết related work theo hướng "ProbMED biểu diễn uncertainty nhưng không đánh giá nó; chúng tôi đánh giá trực tiếp…" là câu chuyện novelty sạch, không cần chạy lại ProbMED. SIS sampling (lấy mẫu quanh mu theo sigma, đo độ tán logit) như nguồn uncertainty rẻ đưa vào danh sách ứng viên so với entropy/MC-dropout. VIB KL trọng số rất nhỏ như regularizer chống sigma collapse, kèm bài học phải log phân phối sigma theo class/đúng-sai. Text làm neo binding khi thiếu cặp song song hướng mở rộng nếu dataset bệnh viện có report kèm ảnh; với dữ liệu hiện tại (image-only ở hướng C) không phải trục chính, và BTXRD pseudo-text sinh từ nhãn là synthetic/inflated, không bao giờ dùng làm bằng chứng retrieval. Bài học báo cáo ngược: RSUM cộng dồn, tune-trên-test, không CI luận văn làm ngược lại (CI ghép cặp, Holm, tiêu chí ghi trước, cổng thực dụng).
- **Không lấy:** bất kỳ con số ProbMED nào như benchmark đã kiểm chứng; pretrain 4-modality quy mô paper trên Kaggle (không dữ liệu, không đủ giờ); claim sigma là uncertainty khi chưa đo.

---

## 10. IP-CRR: Information Pursuit cho phân loại report X-quang ngực giải thích được

**Trích dẫn:** Ge, Y., Chan, K. H. R., Messina, P., & Vidal, R. (2025). IP-CRR: Information Pursuit for Interpretable Classification of Chest Radiology Reports. *MICCAI 2025*, LNCS 15973, tr. 305–315. DOI: 10.1007/978-3-032-05185-1_30; arXiv:2505.00191.   
**PDF local:** [IPCRR](preproduce/IPCRR/2025%20IP-CRR%20Information%20Pursuit%20for%20Interpretable%20Classification%20of%20Chest%20Radiology%20Reports.pdf)
**Repo:** https://github.com/Glourier/MICCAI2025-IP-CRR (abstract)
**Nguồn số reproduce:** [Notebook](preproduce/IPCRR/ipcrr-reproduce-kaggle.ipynb) (lượt v4 đầy đủ 12/12 Part, 678 phút, Kaggle T4, preset kaggle12h, seed 926).

### Bài toán & cách giải quyết

Phân loại report X-quang ngực (report có bệnh X hay không) bằng mô hình hộp đen thì chính xác nhưng không giải thích được; giải thích post-hoc (heatmap, attribution) lại thiếu faithfulness lời giải thích có thể không phải lý do thật của mô hình. IP-CRR là interpretable-by-design: quyết định chỉ được phép đi qua một chuỗi ngắn các "query" diễn giải được về report (ví dụ "bóng tim có to không?"), mỗi query có đáp án ba trị Yes/No/Unknown, và lời giải thích chính là chuỗi query–đáp án đã chọn. Query được chọn tuần tự theo lượng thông tin (information gain) như bác sĩ hỏi thêm khi chưa chắc.

### Kiến trúc (theo mô tả của paper)

- **Sinh tập query (520 fact đại diện).** Phân tích hơn 220k report MIMIC-CXR, tách hơn 660k câu, trích hơn 590k fact (GPT-3.5/GPT-4 sinh fact mẫu cho một tập con, rồi fine-tune T5-small học trích fact), mã hoá fact vào không gian 128 chiều bằng fact encoder CXRFE, k-means clustering toàn bộ fact, lấy fact gần tâm cụm nhất, khử trùng lặp cosine > 0,97 → 520 fact ngắn diễn giải được (ví dụ "moderate size hiatal hernia").

- **Bộ trả lời query (NLI).** Với mỗi cặp (report, query), một mô hình suy luận ngôn ngữ tự nhiên trả lời fact được report kéo theo (entail) hay không: paper dùng Flan-T5-large với prompt instruction + premise (report) + hypothesis (fact), đầu ra 0/1/2 = negative/unknown/positive, chuẩn hoá thành đáp án {−1, 0, 1}. Điểm mới so với Information Pursuit gốc cho ảnh: xử lý đáp án **Unknown** (report không nhắc tới thì không trả lời được, dù ảnh có thể thấy).

- **V-IP Variational Information Pursuit.** Thay vì mô hình hoá phân phối chung của mọi đáp án, V-IP học đồng thời một **querier** g (chọn query giàu thông tin nhất given lịch sử query–đáp án) và một **classifier/predictor** f (hậu nghiệm P(Y | lịch sử + query mới)) bằng mục tiêu biến phân tối thiểu hoá KL giữa hậu nghiệm thật và hậu nghiệm xấp xỉ với phân loại, tương đương cross-entropy. Lịch sử biểu diễn bằng vector masked độ dài |Q| = 520; querier và classifier đều là MLP 5 lớp. Dừng khi hậu nghiệm đạt ngưỡng tin cậy 0,85 hoặc tối đa 200 query. Train 1.000 epoch, batch 128, AdamW lr 1e-4, weighted BCE chống mất cân bằng lớp (theo PDF).

### Dữ liệu

- **Paper:** MIMIC-CXR, chia ngẫu nhiên train/val/test 7:1:2, nhãn multi-label từ annotation đi kèm dataset, 6 task nhị phân: Lung Opacity (LO), Calcification of the Aorta (CA), Support Devices (SD), Cardiomegaly (CM), Pleural Effusion (PE), Pneumonia (PN). Lưu ý phương pháp luận: **nhãn trích từ chính report đang phân loại** nên AP/F1 không phải độ chính xác chẩn đoán lâm sàng và không có đánh giá gold-standard của bác sĩ.

- **Bản reproduce:** deviation phải ghi kèm khi trích số bộ trả lời DeBERTa NLI thay Flan generation, train 6.000 report (paper: toàn bộ MIMIC), 60 epoch (paper: 1.000), 5/6 task (**CA = N/A vì bản curated thiếu nhãn Calcification of the Aorta**), split curated thay random 7:1:2. Thêm transfer OpenI không train lại và BTXRD synthetic (pseudo-report từ nhãn).

### Kết quả: paper vs. reproduce

AP test, 5 task (CA = N/A):

| Method | LO | SD | CM | PE | PN |
|---|---:|---:|---:|---:|---:|
| Paper IP-CRR (V-IP) | 0,972 | 0,959 | 0,892 | 0,925 | 0,468 |
| Reproduce V-IP @200 | 0,603 | 0,753 | 0,560 | 0,758 | 0,236 |
| Paper CXR-BERT FT-All | 0,984 | 0,970 | 0,964 | 0,962 | 0,641 |
| Reproduce CXR-BERT FT-All | 0,924 | 0,970 | 0,927 | 0,970 | 0,606 |
| TF-IDF+LR (notebook) | 0,841 | 0,931 | 0,852 | 0,899 | 0,474 |
| CBM-linear (notebook) | 0,607 | 0,766 | 0,552 | 0,715 | 0,184 |

**Verdict: hiệu năng V-IP của paper không tái hiện được trong điều kiện notebook này** (thua paper −0,17…−0,37 AP), nhưng lượt chạy cho chuỗi phát hiện chẩn đoán rõ hơn một lần tái hiện "sạch":

- **Nút thắt là bộ trả lời query.** Đáp án DeBERTa (train): Unknown 63,9% / Negative 33,2% / Positive 2,9%; mỗi report trung vị có 79,4% query trả Unknown. Kiểm chứng Flan-T5-large (scoring, 19.500 cặp): agreement với DeBERTa 72,3% nhưng **Cohen kappa = 0,012** (gần như ngẫu nhiên) Flan trả Unknown 98,2%, Negative 0%, Positive 1,8%, còn suy biến hơn DeBERTa. Với prompt dạng Fig. 2 của paper, bộ trả lời sụp về đáp án an toàn; paper không hề đánh giá chất lượng đáp án này. (Agreement 72,3% phải luôn đi kèm kappa 0,012 và ma trận nhầm lẫn, nếu không gây hiểu lầm hai bộ trả lời đồng thuận.)
- **Pipeline/dữ liệu không hỏng:** CXR-BERT FT-All tái hiện gần paper (SD khớp tuyệt đối, PE cao hơn nhẹ), và TF-IDF+LR thắng V-IP ở mọi task thông tin trong report đủ để phân loại tốt, mất mát xảy ra khi nén report thành 520 đáp án ba trị. Claim "gần tối đa với <20% query" không tái hiện (LO AP@30 = 0,549 so với paper 0,95; AP@100 = 0,570 so với 0,97); early-stop tốn AP ở mọi task.
- **Querier sụp thành thứ tự cố định:** 30 query đầu giống hệt nhau, cùng thứ tự, cho cả 1.500 ca test "information pursuit" trên thực tế là một thứ tự query toàn cục đã học, không thích ứng theo ca (querier vẫn thắng thứ tự ngẫu nhiên ở @30 nhưng ~0 ở @200). **Top-K theo mutual information ≥ 520 query** (LO K=100 AP 0,629 > 0,603; PN K=50 0,247 > 0,236) phần lớn query là nhiễu/thừa dưới bộ trả lời này.
- **Unknown mang tín hiệu thật:** dự đoán đúng có tỉ lệ Unknown cao hơn dự đoán sai (LO 0,690 vs 0,578); nhị phân hoá đáp án làm LO rớt 0,603 → 0,450. Split random không thổi phồng (0,579 < 0,603). Transfer OpenI giữ được một phần (LO AP 0,618 / AUROC 0,849). OOD: 520 query ngực trên pseudo-report xương, model vẫn tự tin ≥0,85 ở 50% ca tự tin vô cớ ngoài miền, liên quan trực tiếp selective prediction.
- **BTXRD synthetic presence AP = 1,000 là demo rò rỉ template** (chỉ 54 text khác nhau/1.500 mẫu, wording mã hoá sẵn presence) **không bao giờ trích như hiệu năng**, chỉ trích như demo tính tròn nhãn–input. Benmal AP 0,550 / AUROC 0,668.

### Xếp hướng và phần luận văn lấy / không lấy

**Hướng C chính.** Đây là tiền lệ gần nhất của XAI-as-Reasoning: quyết định đi qua chuỗi concept/query có thứ tự, có luật dừng, lời giải thích là chính chuỗi đó. Luận văn "dịch" protocol này từ text sang image-only: query thành concept đo từ ảnh, bộ trả lời thành scorer ảnh có giám sát.

- **Lấy:** protocol chuỗi chứng cứ có thứ tự + luật dừng + đo faithfulness (early-stop vs @200 đồng ý 0,90–0,97; @30 vs @200 chỉ 0,73–0,87 chuỗi giải thích sớm chưa ổn định, phải đo); phân tích nút thắt bộ trả lời làm bằng chứng định lượng rằng chất lượng concept/answer quyết định trần hiệu năng của kiến trúc concept-chain; kiểm tra querier collapse (đếm query theo ca) làm tiêu chí kiểm chứng trước khi claim "pursuit/reasoning"; Unknown như tín hiệu + selective prediction (khi nào dừng/hỏi thêm/chuyển tuyến); top-K MI làm luận cứ cho concept set nhỏ chọn lọc (12 concept lõi) thay hàng trăm concept nhiễu; demo rò rỉ/tính tròn cho phần phương pháp luận đánh giá trung thực.
- **Không lấy:** claim tái hiện hiệu năng V-IP của paper; BTXRD presence AP 1,000 như hiệu năng; query text, NLI, pseudo-report trong pipeline luận văn; CBM/Flan-ZS của notebook trình bày như implementation gốc (chúng là operationalization của notebook).

---

## 11. Thông tin / kết quả chạy lại 8 paper

Các con số dưới đây **dùng để tìm hiểu và đưa ra hướng đi** trong luận văn. Chỉ được dùng các chỉ số kèm nhãn warning bên dưới.

| Bài | Không trích dẫn | Lý do + Kết luận đúng |
|---|---|---|
| SKELEX | "SKELEX thắng mọi task"; center 2 AUROC 1,0000; Dice 0,110 là grounding mạnh; "ResNet-101 kém vì learning rate"; "đã tái hiện pretraining SNUH-1M"; "no-augment luôn tốt hơn" | BiomedCLIP thắng subtype (0,8995 vs 0,8856); center 2 chỉ n=55; Dice tuyệt đối yếu (n=30); giả thuyết LR đã bị bác bỏ (5e-4 → 0,7014), gap 0,6763 vs 0,903 chưa giải thích được; pretraining dùng dữ liệu tư nhân, chỉ dùng trọng số chính thức; no-augment +0,018 là một split |
| UGPL | Claim +3,29/+2,46/+8,08%; toàn bộ Table 3 của paper; AUROC BTXRD của lượt reproduce; uncertainty→error lung 0,975 như bằng chứng mạnh; kidney làm dataset phân biệt phương pháp | Baseline paper undertrain (ResNet34 trơn COVID 0,9643 thắng UGPL fused 0,9375); Table 3 global-only COVID 0,2535 mâu thuẫn Table 2 (0,7108) và số đo thật (0,8929); AUROC = NaN là bug metric; lung 0,975 dựa trên đúng 1 ca sai; kidney bão hoà ~1,0 mọi model |
| SURE | Mọi số BTXRD của lượt reproduce (DSC 46,92, valDSC 0,000); số robustness Fig. 2 của lượt reproduce; "SURE thắng DSC"; "SURE đạt dấu UCC" | DSC giống hệt SURE/EDL-base, model suy biến toàn background — bug metric; nhiễu sai thang làm DSC sụp xuống 9,33 — lỗi giao thức; plain U-Net/ensemble thắng DSC cả 2 dataset; UCC[g] dương ở mọi phương pháp (+0,148/+0,140, kỳ vọng <0) |
| XVFA | BTXRD presence 0,997/1,000; rule-only presence 0,118 như kết luận về luật; F1 §3.5 (0,829) so ngang F1 toàn test; "tái hiện được AUC 0,99 của paper"; dòng GSQ-only Table 1 | Crop theo bbox GT + cờ `has_mask` từ mask GT = rò rỉ nhãn; 0,118 là head fuzzy train hỏng/đảo dấu; subset prevalence 11,7% vs 3,0% thổi F1; SUPERB tư nhân, không weights, repo 4 bug — số tuyệt đối không kiểm chứng độc lập được; số trích xuất GSQ không tin cậy |
| SEI | BTXRD BL4 0,94 và presence acc 1,0; CX5\* = 0 như số CheXbert; MTR\*/RG\* so với số paper; số MIMIC như "tái hiện thất bại của SEI" không kèm confound; số IU như số tái hiện paper | Ghi nhớ template (vocab 165 token); proxy lệch hệ thống đã đo ở Part 9 (MTR\* phồng ~2×, RG\* ~1,5×); confound chồng nhau (12k/151k, 3–4/30 epoch, indication 0,00%, checkpoint stage-1 bị xoá); paper không báo IU |
| GEMeX | FT A = 39,2 như kết quả tái hiện/tốt; AR-proxy 56,0 như AR/GPTScore; bất kỳ V-score nào; số SLAKE/BTXRD; số AR/V-score của paper như sự thật đã kiểm chứng | Loss NaN gần như mọi step, A = majority, ảnh trắng 38,0 — model bỏ qua ảnh; AR-proxy là cosine MiniLM, không phải GPT-4o judge; V-score chưa bao giờ đo (0 QA có box ở track CXR); Parts 9–11 chưa chạy; dữ liệu paper không công khai, không ablation/CI |
| ProbMED | **Mọi số ProbMED như số reproduce hoặc benchmark đã kiểm chứng** | Chưa từng chạy (v4 0 output; v3 crash Part 5 trước batch train đầu tiên). Chỉ viết "ProbMED báo cáo…" kèm giới hạn; chỉ mượn ý tưởng Gaussian binding |
| IP-CRR | BTXRD synthetic presence AP 1,000 như hiệu năng; agreement 72,3% không kèm kappa; claim tái hiện hiệu năng V-IP của paper | Demo rò rỉ template (54 text/1.500 mẫu), chỉ trích như demo tính tròn; kappa = 0,012, Flan Unknown 98,2%/Negative 0%; V-IP reproduce 0,603/0,753/0,560/0,758/0,236 vs paper 0,972/0,959/0,892/0,925/0,468, kèm deviation khi nhắc |

## 12. Mục "chưa có nguồn — cần kiểm chứng" còn lại

1. **Repo chính thức của GEMeX** — PDF và arXiv chỉ ghi trang benchmark www.med-vqa.com/GEMeX; tìm kiếm web 2026-12-14 không thấy repo GitHub chính thức (chỉ có mẫu Hugging Face `BoKelvin/GEMeX-VQA` 80 QA). Không ghi link repo GEMeX cho tới khi xác minh được.
2. **PDF gốc của XVFA** — không có trong workspace; kiến trúc XVFA trong tài liệu này dựa trên file review, chi tiết thành phần GSQ chưa có nguồn. Cần PDF/arXiv bản đầy đủ nếu luận văn mô tả GSQ hoặc trích Table 1 của paper.
3. **Quy mô từng dataset downstream của SKELEX** (12 task) và từng dataset của ProbMED (13 dataset) — nằm trong supplementary của paper, chưa trích vào workspace; cần kiểm chứng từ PDF/supplementary trước khi ghi từng con số lẻ.
4. **Nguyên nhân khoảng trống ResNet-101 của SKELEX** (0,6763 vs paper 0,903) — chưa giải thích được; giả thuyết learning rate đã bị bác bỏ. Ghi nguyên trạng "chưa giải thích được", không suy đoán.
5. **Nguyên nhân chính xác loss NaN của GEMeX fine-tune** — giả thuyết cắt sequence `max_len=512` là khả dĩ nhất nhưng chưa chứng minh được từ output (notebook không log số token nhãn từng ví dụ).
6. **Kích thước encoder CXR của ProbMED** — ba nguồn mâu thuẫn (paper chính: Swin; supplementary Table 8: Swin-TINY; config repo: Swin-BASE). Cần chốt một nguồn trước khi mô tả kiến trúc trong luận văn.
7. **Split gốc của UGPL và REFUGE (SURE)** — paper không công bố; mọi so sánh tuyệt đối với hai paper này phải ghi rõ split reproduce là tự định nghĩa.

## Thông tin
**PDF paper trong `preproduce`:** SKELEX (2026), UGPL (2025), SURE (2025), SEI (2024), GEMeX (2025), ProbMED (2025), IP-CRR (2025)

**Kiểm chứng repo:** SKELEX repo lấy từ mục Code availability trong chính PDF; UGPL/SURE/SEI/ProbMED/IP-CRR repo ghi trong PDF tương ứng; XVFA repo theo trích dẫn đã kiểm chứng từ proceedings/arXiv; GEMeX không tìm thấy repo chính thức (PDF + arXiv chỉ ghi www.med-vqa.com/GEMeX; tìm kiếm web 2026-12-14 không thấy GitHub chính thức).
