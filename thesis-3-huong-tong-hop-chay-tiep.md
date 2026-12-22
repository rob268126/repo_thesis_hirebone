# Ba hướng luận văn 

Đề tài: *Phân loại đa phương thức ảnh X-quang xương bảo toàn độ phân giải với ước lượng độ bất định và giải thích quyết định.*

**Cách đọc:** mỗi con số ghi rõ nguồn run (v13/v14/v15/v16b/v17/v18), không gộp số giữa các run thành một thí nghiệm. BTXRD/FracAtlas test đã dùng lại nhiều lần nên các kết quả trên hai dataset này là **khám phá (exploratory)**, không phải xác nhận (confirmatory). GRAZ v12 (split seed 2028) và v13 (split seed 2031) là hai split bệnh nhân mới của cùng một dataset, khác v11 (2025): v13 là nhân rộng trên split mới. Tuy nhiên recipe đã được chỉnh sau khi xem kết quả v11/v12 nên chưa phải xác nhận hoàn toàn độc lập, và nhãn `confirmatory_external_full_graz` trong verdict.json là sai/mâu thuẫn — GRAZ không phải external validation.

**Ý tưởng:**
- Các weight sau khi trainning y tế đang có kết quả rất tốt được train trên các bộ dữ liệu rất y tế lớn và tin cậy việc tận dụng tốt các weights này để đi tiếp vừa tiết kiệm tài nguyên vừa có độ tin cậy tốt 
- Một pileline nhẹ (có thể là foundation model nhẹ) chạy ít tốn tài nguyên nhưng có thể sử dụng được thật
- Sử dụng Uncertain kết hợp XAI as reasoning (second look), khi không chắc chắc với kết quả dự đoán mô hình sẽ dùng độ phân giải cao hơn để suy nghĩ thêm và đưa ra dự đoán  
- Dùng nhiều weights mà freeze tốt lẫn hỗ trợ mô hình với Uncertain giúp Domain Shift có cơ sở để làm tiếp (đổi center sẽ gây khó cho mô hình nhưng Uncertain giúp mô hình đưa kết quả kèm việc tự tin hay không khi chuyển domain)

Chưa thực hiện
- Tận dụng weight hoặc chia nhỏ mô hình (ý tưởng MoE của LLM)

**Ý tưởng chung:** mô hình đọc cả ảnh ở độ phân giải thấp trước. Nếu nó "phân vân" (bất định cao) thì nhìn lại một vùng nhỏ ở độ phân giải cao hơn rồi trộn hai kết quả. Vùng nhìn lại chọn bằng bản đồ evidence ("chỗ nào khả năng là tổn thương"). Ba hướng dưới đây là ba cách làm, mức độ chắc chắn giảm dần từ hướng 1 đến hướng 3.

---

## Hướng 1: Budget decision map (bản đồ quyết định theo ngân sách compute) -> đã có số chắc nhất

[Trực quan Hướng 1](https://share.gemini.google/YrF8rInqYrKb)

### Notebook đã chạy
- [hire-bone-v12-muse-graz-full-confirm__1.ipynb](working_direction/d_A/hire-bone-v12-muse-graz-full-confirm__1.ipynb) (GRAZ full, split 2028) và [hire-bone-v13-muse-graz-mura-factorial__3.ipynb](working_direction/d_A/hire-bone-v13-muse-graz-mura-factorial__3.ipynb) (GRAZ split 2031 + MURA, 7,02h T4)
- [hire-bone-v14-muse-budget-map-globalhi-mura__2.ipynb](working_direction/d_A/hire-bone-v14-muse-budget-map-globalhi-mura__2.ipynb) (BTXRD/FracAtlas LoRA + MURA multi-view, 3,53h)
- Uncertain first v15 [hire-bone-v15-uncertainty-first](working_direction/d_A/hire-bone-v15-uncertainty-first_3_ws5w.ipynb) (entropy Pareto, 5 head seeds).
- [Hướng 1/A gộp đầy đủ](working_direction/d_A/hire-bone-v17-d1-budget-resolution-uncertainty-xai%20(1).ipynb) (split seed 2041, 4 dataset): 16/16 code cells, 0 lỗi mềm, slim zip 68 file khớp notebook. Exploratory/replication, thiết kế sau v12–v15, không confirmatory.

### Method
DINOv2-B frozen hoặc LoRA nhẹ (98k tham số, adapt 2,3–3,7 phút/seed trên T4) + head phân loại + evidence head học từ bbox/mask train. Ca bất định (entropy cao) được crop vùng evidence 8/24 ở độ phân giải gốc và fuse. Mọi so sánh đều có control: crop random, crop vùng evidence thấp nhất (low), crop giữa ảnh (center-prior, bắt buộc), crop evidence hạ độ phân giải (evid_lowres), và tăng độ phân giải toàn ảnh (global_hi, tốn compute hơn nên không cùng ngân sách). Endpoint chính ΔBrier ghép cặp + Holm + cổng thực dụng giảm Brier tương đối ≥3%.

### Result (theo từng run)
- **v13 GRAZ** (test 2.971 ảnh/911 bệnh nhân, bootstrap theo bệnh nhân): LoRA ensemble + evidence8 Brier 0,0309 vs global 0,0341 (giảm tương đối 9,60% sau verify zip); ΔBrier vs global/random/low/center/evid_lowres = +0,0033/+0,0042/+0,0043/+0,0015/+0,0014, CI dưới >0, Holm đạt. Factorial interaction native×evidence +0,00100 [0,00013; 0,00187]. Evidence Dice 0,744 (detector học bbox). Selective không cải thiện (−0,0004, CI chứa 0). MURA study AUROC LoRA+attention-crop 0,8919 vs frozen 0,8794 (chưa tách được LoRA vs crop trong v13).
- **v14 BTXRD/FracAtlas LoRA ensemble:** evidence8 thắng global/random/low/center8 ở cả hai task (BTXRD ΔBrier vs global +0,0113, FracAtlas +0,0043; practical gate 14,3%/6,2%), nhưng chưa chứng minh thắng global_hi (CI chứa 0, global_hi tốn compute hơn: 1,84/1,68 vs 1,37/1,30 đơn vị/ảnh) và chưa thắng evid_lowres ở FracAtlas. Phân rã: BTXRD native increment +0,0063 [0,0037; 0,0091] là thật; FracAtlas chủ yếu zoom/re-encode (+0,0037), native +0,0006 CI chứa 0. MURA: LoRA-global study AUROC 0,8893 > frozen 0,8799, attention-crop không cộng thêm (0,8872).
- **v15 frozen:** entropy gate ở tỉ lệ 0,3–0,4 thu phần lớn lợi ích always-crop (BTXRD ΔBrier 0,0199–0,0237 vs always 0,0265; FracAtlas 0,0089–0,0091 vs 0,0098) ở compute 1,30–1,40× vs 1,99×. Không nguồn bất định nào (disagreement, ensemble entropy…) chứng minh tốt hơn entropy theo tiêu chí khai trước. MURA uncertainty-weighted pooling không hơn mean-logit (+0,000089, CI chứa 0).

- **v17 fix3 (Hướng 1):** verdict `DROP_OR_INCONCLUSIVE_SECOND_LOOK`, Holm12 5/12. BTXRD evidence8 vs global ΔBrier +0,0023 CI [-0,0026; 0,0071], giảm tương đối 2,71% < cổng 3%; GRAZ +0,0024 [0,0007; 0,0042], Holm p=0,044, giảm 6,24%; FracAtlas vs global +0,0088 [0,0030; 0,0150], giảm 11,43% nhưng center/evid_lowres CI chứa 0. Evidence không thắng center sau Holm; thua điểm trước `global_hi_cm` compute-matched ở BTXRD/GRAZ, thắng mô tả ở FracAtlas +0,0102 [0,0041; 0,0161]. LoRA 1 seed là đòn bẩy chính (BTXRD global Brier frozen 0,1207 → LoRA 1 seed 0,0917–0,0934 → ensemble 0,0864), ensemble cộng thêm nhỏ ở 3 forward. Entropy selective referral thắng random cùng coverage 0,8/0,9 ở 3 task trong phân phối; faithfulness logit ca dương thắng center/random/low mọi LoRA seed. Native increment BTXRD +0,0040/GRAZ +0,0014/FracAtlas +0,0015 CI chứa 0; factorial interaction âm CI chứa 0 cả 3 task.

### Ý tưởng lấy từ bài báo nào
- **SKELEX** (npj Digital Medicine 2026): trunk foundation X-quang cơ xương đóng băng/thích ứng nhẹ, biện minh độ phân giải và label efficiency; reproduce cho thấy pretraining miền xương thắng rõ (presence 0,9343 vs ViT-MAE 0,8650) nhưng số tuyệt đối dưới paper.
- **UGPL** (ICCV Workshops 2025): tiền lệ second-look theo uncertainty nhưng trong lần tái hiện của chúng tôi, với ngân sách và code hiện tại, fusion của UGPL chưa tái hiện được (fused = global) không kết luận bài gốc sai, nên luận văn lấy ý tưởng kèm control chặt (center/random/lowres/global_hi) mà UGPL thiếu.
- **ProbMED** (ICCV 2025, chưa từng chạy reproduce): sigma Gaussian chưa được kiểm chứng là uncertainty khoảng trống để luận văn tự kiểm chứng gate bằng ΔBrier/CI thay vì chỉ biểu diễn bất định.
- **SURE** (MICCAI 2025): audit dấu uncertainty; trong lần tái hiện của chúng tôi, với ngân sách và code hiện tại, chưa tái hiện được khẳng định cốt lõi của SURE không kết luận bài gốc sai, nên chỉ lấy khung kiểm tra, không lấy claim.

### Novelty đáng chú ý
Không phải thuật toán mới, mà là **bản đồ quyết định có kiểm soát**: với ngân sách forward/train cho trước thì chi vào đâu trước v17 tách được: LoRA 1 seed là đòn bẩy chính, ensemble cộng thêm nhỏ và tốn 3 forward, second-look evidence chỉ cho ca bất định, native detail chỉ đáng khi ảnh gốc đủ lớn (GRAZ/BTXRD có, FracAtlas là dataset có ảnh gốc nhỏ (cạnh crop gốc khoảng 124 px), phần native gần 0 nhận xét hậu nghiệm, không phải negative control thiết kế từ đầu), entropy đơn giản đủ làm gate, nguồn bất định đắt hơn không đáng. Mẫu hình "chỉ khi crop gốc có nhiều pixel hơn input mô hình thì bảo toàn độ phân giải mới có thêm giá trị" khớp tiêu đề và kiểm chứng được, nhưng mới là phù hợp giả thuyết trên 3 dataset, chưa chứng minh.

### Điểm yếu
LoRA ensemble = 3 forward; v17 đã báo LoRA 1 seed, vẫn phải kèm độ dao động seed (ΔBrier second-look từng seed BTXRD ở v14: 0,0034/0,0098/0,0215). Second-look verdict v17 inconclusive: không claim thắng center/global_hi_cm cùng ngân sách. Evidence thắng center chỉ sát ngưỡng (GRAZ +0,0015 Holm 0,0265; FracAtlas LoRA Holm 0,094 không đạt) không viết thành kết luận chung. Cấm: SOTA, sẵn sàng lâm sàng, external validation, giải thích nhân quả/grounding, selective prediction cải thiện, crop8 hơn crop12, DINOv2 thắng SKELEX, pixel gốc là nguyên nhân duy nhất.

### Bước chạy tiếp cụ thể
Hướng này **không cần run cơ chế mới**. Việc còn lại là trình bày: bảng claim mỗi ô ghi nguồn run, LoRA 1-seed vs ensemble kèm compute thật, bảng "tiêu đề so với bằng chứng". Nếu thầy muốn độ bền: một split-seed sensitivity duy nhất chạy lại cả pipeline (không resplit trong notebook để tránh rò mask test vào evidence head).

**Trạng thái 2026-12-22:** v17 fix3 đã chạy xong (xem Result). Không chạy lại để chase Holm

---

## Hướng 2 — Uncertainty khi đổi miền/center + calibration repair -> trục chính đề xuất

[Trực quan hướng 2](https://share.gemini.google/78wbCN1X3zob)

### Notebook đã chạy
- [HiRE v15 uncertainty-first](working_direction/d_B/hire-bone-v15-uncertainty-first.ipynb) (entropy Pareto; BTXRD/FracAtlas/MURA)
- [HiRE v16 hire-bone-v16-value-of-second-look.ipynb](working_direction/d_B/hire-bone-v16-value-of-second-look.ipynb) (20 cells, 17 code cells chạy đủ, 0 lỗi mềm; papermill khoảng 1,32h T4). P1 value-gate thất bại, P2 held-out center là phát hiện ban đầu.
- [HiRE full v16b hire-bone-v16b-fix1-direction2-4dataset-shift-repair.ipynb](working_direction/d_B/hire-bone-v16b-direction2-4dataset-shift-repair%20(2).ipynb) chạy full 2026-12-17: 28 cells, 23 code cells chạy đủ, 0 lỗi mềm, 4,83h T4, slim zip khớp notebook. Đủ 4 dataset, full MURA/GRAZ, DINOv2-B + SKELEX frozen, LOGO 5 seed, matched lặp 5 lần, repair lặp 50 lần, bootstrap 2000. Exploratory; fix1 tăng dữ liệu/seed sau khi thấy số một phần bản đầu nên không gọi confirmatory.

### Method
v15 kiểm entropy gate/Pareto và nguồn bất định. v16 P1 học value-gate, P2 held-out center BTXRD. v16b mở rộng leave-one-group-out đúng tên trục: BTXRD center thật, FracAtlas vùng cơ thể, MURA body part mức study, GRAZ age_band (device gần như toàn Siemens). Miền đích chia test/cal/pool; train-size-matched control tách đổi miền khỏi ít dữ liệu; repair curve 20/50/100/200/toàn bộ cal so intercept/Platt/temperature; entropy gate global_hi và evid_s8 trước/sau repair; ablation backbone/pooling/seed/subgroup/XAI

### Result (v15/v16/v16b, ghi rõ nguồn)
- **Giữ từ v15:** entropy gate/Pareto in-distribution chạy được; không nguồn bất định phức tạp nào thắng entropy theo tiêu chí khai trước; MURA mean_logit hơn entropy-weighted pooling. v16b in-distribution evid_s8 entropy thắng random CI dưới >0 ở BTXRD/FracAtlas
- **Giữ từ v16 P1:** learned value-gate thua entropy rõ ở BTXRD, stop rule giữ nguyên, không cơ chế gate mới.
- **v16b xác nhận và tách confound P2:** BTXRD center 1 DINO AUROC 0,522 vs matched 0,830, center 2 0,726 vs 0,833; ECE 0,279/0,227. Đổi center làm hỏng phân biệt thật, không chỉ ít dữ liệu. SKELEX chuyển center tốt hơn DINO (0,678/0,861/0,806 ở center 1/2/3, paired ΔBrier CI dưới >0) nhưng ECE vẫn khoảng 0,24–0,25.
- **Dịch chuyển không đồng nhất:** FracAtlas hand/leg thấp hơn matched khoảng 0,04–0,05 AUROC, mixed gần matched; MURA wrist thấp hơn matched 0,015 và một số body part mô tả thấp hơn khoảng 0,03; GRAZ age AUROC gần matched nhưng calibration/prior shift rõ ở 0–4. Không gọi mọi trục là center/domain shift thuần.
- **Repair phải chọn theo mức lệch:** fold eligible có >=200 nhãn cal, intercept giảm Brier tương đối trung vị 3,8% DINO/7,1% SKELEX. Nhưng BTXRD center 1 DINO intercept all-cal ECE 0,279→0,251, Brier 0,348→0,332; Platt all-cal ECE→0,002, Brier→0,248; ở 200 nhãn Platt giảm Brier tương đối 28,7% vs intercept 4,4%. Prior shift không giải thích hết. FracAtlas leg/GRAZ 0–4 intercept đã đủ; fold calibration nguồn ổn thì repair ít giúp hoặc tệ nhẹ.
- **Gate dưới dịch chuyển yếu hơn in-distribution:** global_hi entropy thắng random CI dưới >0 chỉ 3/10 fold eligible DINO trước và sau intercept repair; evid_s8 1/5 trước, 3/5 sau repair. BTXRD center 1 entropy thua random rõ cả sau intercept repair và error-detection AUROC 0,492. Gate chỉ đáng tin khi mô hình nền còn phân biệt được; repair calibration không cứu gate nếu AUROC gần 0,5.
- **Second-look phụ thuộc backbone:** global_hi giúp DINO in-distribution ở 4 dataset, không giúp SKELEX; evidence crop giúp DINO BTXRD/FracAtlas. Seed ensemble hơn single nhưng tính đủ forward.

### Ý tưởng lấy từ bài báo nào
- **SKELEX:** weight y tế đóng băng và subgroup/center yếu là động lực kiểm chuyển miền/calibration; v16b cho thấy lợi thế chuyển center thật ở BTXRD nhưng không phổ quát mọi dataset.
- **Generalizability đa trung tâm:** kiểm toán weight công bố khi chuyển quần thể/center; novelty là quyết định dùng weight nào, repair thế nào, khi nào second-look, khi nào không tin.
- **ProbMED/SURE:** bất định phải kiểm chứng hành vi gate dưới dịch chuyển, không chỉ biểu diễn sigma/entropy.

### Novelty đáng chú ý
Câu chuyện trung thực và hợp tiêu đề nhất: **mô hình có thể sụp phân biệt và calibration khi đổi center, weight y tế giảm sụp nhưng không tự hiệu chỉnh, một ít nhãn đích sửa xác suất nếu chọn đúng intercept/Platt, và entropy gate chỉ đáng tin trong điều kiện phân biệt còn giữ được**. Đây là đóng góp thực nghiệm đo trung thực/làm theo được, chưa phải thuật toán mới.

### Điểm yếu
Chỉ BTXRD có center thật; FracAtlas/MURA là giải phẫu, GRAZ là tuổi. MURA nhiều fold test valid nhỏ nên mô tả. Evidence head đã thấy mask train mọi nhóm nên tầng evidence không held-out. Test dùng lại, exploratory. SKELEX không thắng phổ quát (thua FracAtlas leg, GRAZ 0–4/5–9). Không claim gate đáng tin sau repair, selective cải thiện, external validation, SOTA/lâm sàng. License SKELEX CC-BY-NC-ND: frozen tham chiếu

### Bước chạy tiếp cụ thể
1. Mang review v16b-fix1 hỏi nghĩa đa phương thức ? explanation vs routing, T1/A1.
2. Nếu thầy giữ Hướng 2 làm trục chính: một run xác nhận gọn, khai trước tiêu chí, trên split/seed mới cho BTXRD center + DINO/SKELEX + intercept/Platt + gate; không tune cơ chế mới.
3. Hướng 3 explanation reliability + faithfulness logit thật nếu thầy chọn.
4. Viết methods/results quanh budget map + shift/repair; không v17 cơ chế crop/gate

## Hướng 3 — Explanation reliability / selective display — đã chạy v18 fix2, verdict DROP 0/3 nhưng có bằng chứng bounded

[Trực quan Hướng 3](https://share.gemini.google/VDAk7qStYpl5)

### Notebook đã chạy
- v18 fix2 `hire-bone-v18-direction3-explanation-reliability.ipynb` (split seed 2053, 4 dataset): 16/16 code cells, 0 lỗi mềm, extraction xong 9,48h T4, slim zip 54 file khớp notebook; review `thesis-results-v18-fix2-review.md`. Fix1 crash muộn do empty-mask NaN, fix2 đã sửa; không rerun chase Holm.

### Method
LoRA ensemble evidence map; reliability model dự đoán pointing-hit từ peak/concentration/entropy/head-agreement, selective display coverage mục tiêu 0,5 (ngưỡng val_cal) so display-all và peak-only, Holm 3 task có mask, KEEP ≥2/3. Kèm faithfulness masking logit có control center/random/low, stability/perturbation, weight routing nhẹ, MURA weakly-supervised attention (không mask, ngoài Holm chính).

### Result (v18 fix2)
- **Verdict `DROP_OR_INCONCLUSIVE_SELECTIVE_DISPLAY`, 0/3 KEEP.** Pointing hiển thị vs tất cả: BTXRD 0,979 vs 0,803 (+0,176 CI dưới >0), FracAtlas 0,868 vs 0,750 (+0,118), GRAZ 0,998 vs 0,968 (+0,030, dưới cổng Δ≥0,05 do trần cao). Nhưng Δ vs peak-only CI chứa 0 cả 3 task, Holm fail — reliability model phức tạp không chứng minh hơn peak đơn giản. Coverage thực tế lệch theo score nên so peak chưa khớp coverage tuyệt đối
- Reliability AUROC dự đoán pointing-hit 0,907/0,765/0,918 (BTXRD/FracAtlas/GRAZ); peak 0,883/0,659/0,925; combined-z 0,925/0,764/0,923 mô tả tốt nhất nhưng hậu nghiệm, chưa phải policy xác nhận. ECE reliability 0,076/0,087/0,030, chưa gọi xác suất tin cậy lâm sàng
- **Faithfulness mạnh:** che evidence làm logit rơi hơn center/random/low, CI trên 0, cả 4 dataset (BTXRD drop 5,51; FracAtlas 1,51; GRAZ 9,52; MURA attention 1,05). Được viết evidence liên quan quyết định classifier; không phải nhân quả lâm sàng; black-fill artefact phải báo kèm
- Routing chỉ thắng rõ FracAtlas (+0,065 CI dưới >0), BTXRD CI chứa 0, GRAZ thua; Brier xấu hơn always LoRA ens cả 3 task, không giữ routing làm đóng góp chính. MURA study mean-logit AUROC 0,900 (v18), attention chỉ weakly-supervised.

### Ý tưởng lấy từ bài báo nào
- **IP-CRR** (MICCAI 2025): protocol chuỗi chứng cứ + đo faithfulness; trong lần tái hiện của chúng tôi, hiệu năng V-IP chưa tái hiện được, lấy protocol đo, không lấy claim hiệu năng.
- **XVFA** (MICCAI 2024): rule head vi phân + uncertainty qua luật; pattern tái hiện về chất, số tuyệt đối không kiểm chứng được.
- **GEMeX** (ICCV 2025): format answer/reason/location; trong lần tái hiện của chúng tôi fine-tune chưa tái hiện được — cảnh báo explanation văn bản/template, giữ image-only.
- **SEI** (MICCAI 2024): trung gian có cấu trúc đo từ ảnh thay văn bản tự do.

### Novelty đáng chú ý
Selective display với score đơn giản (peak/combined-z) giữ heatmap đáng tin hơn hiển thị tất cả, cộng faithfulness masking có control trên 4 dataset: hệ thống biết khi nào không nên hiển thị heatmap. Đây là novelty bounded cho direction C image-only; model reliability phức tạp không hơn peak là kết quả âm trung thực.

### Điểm yếu
Cấm: reliability thắng peak-only, KEEP selective display, evidence là giải thích nhân quả/grounding lâm sàng, MURA attention là định vị đã xác thực, oracle là policy, SOTA/external/confirmatory/clinical. Evidence head là detector học bbox. Seed-map Dice BTXRD 0,397/FracAtlas 0,277 bất ổn. SKELEX chỉ frozen (license ND).

### Bước chạy tiếp cụ thể
Trình thầy dạng bounded trên. Nếu thầy giữ Hướng 3: khóa policy peak/combined-z, kiểm chứng split/center mới với coverage khớp tuyệt đối; không thêm cơ chế, không rerun v18 chase Holm.

---

## Bảng tiêu đề so với bằng chứng

| Thành phần tiêu đề | Hiện có gì |
|---|---|
| Bảo toàn độ phân giải | Nhìn lại có lợi, chủ yếu zoom/re-encode; native increment có ở GRAZ/BTXRD, gần 0 ở FracAtlas — phù hợp giả thuyết kích thước ảnh gốc |
| Ước lượng bất định | Entropy gate tiết kiệm compute in-distribution (v15/v16b); đổi center BTXRD sụp phân biệt/calibration đã tách khỏi ít dữ liệu, repair intercept/Platt theo mức lệch (v16b); gate yếu dưới dịch chuyển và sụp khi AUROC gần 0,5; nguồn bất định phức tạp/value-gate không thắng entropy |
| Selective prediction | Entropy referral thắng random cùng coverage trong phân phối (v17), nhưng gate yếu dưới center shift (v16b) — không claim cải thiện phổ quát |
| Giải thích quyết định | v18: selective display thắng display-all, không thắng peak-only (DROP 0/3); faithfulness masking mạnh 4 dataset; chưa nhân quả lâm sàng |
| Đa phương thức | MURA multi-view study-level mô tả (v14/v15); nghĩa "đa phương thức" cần hỏi thầy (multi-view/multi-stream ảnh được không) |

## Thứ tự chạy tiếp đề xuất
1. Gặp thầy với 3 hướng + bảng trên; hỏi nghĩa đa phương thức, explanation vs routing, T1 headline/A1 narrowed.
2. Nếu thầy giữ Hướng 2: run xác nhận gọn BTXRD center trên split/seed mới; nếu giữ Hướng 3: khóa peak/combined-z, validate split/center mới coverage khớp.
3. Viết luận văn: headline hướng 2 trên nền hướng 1, kết quả âm v15/v16 kể trung thực; không rerun v17/v18 chase Holm, không cơ chế crop/gate mới.

---

## Claude review: đối chiếu kết luận Claude

Claude đúng phần lớn: Hướng 2 vẫn là trục chính; BTXRD center collapse không do ít dữ liệu; dịch chuyển chỉ rõ ở BTXRD center; intercept-only không đủ ở center 1 vì lệch slope/quá tự tin; entropy gate in-distribution thắng random; SKELEX frozen chuyển center BTXRD tốt hơn DINOv2-B nhưng không phổ quát; Hướng 1+2 đủ số để viết, Hướng 3 cần run riêng nếu thầy chọn.

Bốn điểm phải sửa/bổ sung:
1. **v16b có chạy evid_s8 dưới held-out**, không chỉ `global_hi`: BTXRD center 1 entropy−random = −0,0139 [−0,0204; −0,0073] trước repair và −0,0065 [−0,0128; −0,0008] sau intercept repair. Nhưng evidence head đã thấy mask train mọi center, nên tầng evidence không held-out thuần; repair cho gate chỉ là intercept-only. Kết luận đúng: gate evid đã được kiểm một phần và thua random ở center 1, nhưng chưa kiểm với Platt/temperature repair và evidence head loại target-center.
2. **Always-evid ở center 1 vẫn có lợi lớn** (gain Brier +0,0300, CI dưới >0) trong khi entropy gate thua random. Nghĩa là nội dung second-look còn giá trị, khâu chọn ca bằng entropy mới sụp khi phân biệt gần 0,5. Đây là điểm mới đáng kể cho thầy và là lý do v17a phải tách always vs entropy vs random sau Platt repair.
3. **Số repair phải ghi ngân sách nhãn:** Platt 200 nhãn ở BTXRD center 1 cho ECE 0,021 và giảm Brier 28,4%; Platt all-cal (878 nhãn) cho ECE 0,002. Temperature 20 nhãn đã giảm Brier 26,9% và ổn định hơn Platt 20 nhãn. Quy tắc không chỉ là “kiểm ECE nguồn + ≥100 nhãn”: lệch nặng và ít nhãn thì temperature an toàn hơn; Platt cần khoảng ≥100 nhãn và kiểm slope âm (Platt ít nhãn có thể làm AUROC tụt, nên câu “repair không đổi AUROC” chỉ đúng với intercept/temperature hoặc Platt slope dương).
4. **Budget line SKELEX vs DINO+second-look phải tách operating point:** AUROC/Brier 0,945/0,095 BTXRD và 0,927/0,069 FracAtlas là always-evid_s8 (2 forward), không phải entropy gate rate 0,3 (Brier gate BTXRD 0,101). SKELEX frozen 0,949/0,089 và 0,928/0,071. Chỉ viết second-look thu hẹp khoảng cách; chưa có paired CI và SKELEX còn khác input 384, tham số/thời gian, provenance/license.

Evidence Dice trong v16b: Claude dùng Dice trung bình trên ca dương (BTXRD 0,359; FracAtlas 0,273), review dùng micro Dice (0,489; 0,383); pointing khoảng 0,68 cả hai. Hướng 3 cũng không phải trắng hoàn toàn: v6 đã có paired logit-drop re-query với control, nhưng đó là global/concept path, sample cân bằng 192/task và evidence supervised, nên vẫn chưa đủ để claim explanation reliability.

Quyết định chạy tiếp giữ nguyên: lập bảng; v17a chỉ chạy nếu giữ Hướng 2 và muốn chốt gate dưới center, với evidence head train loại target-center, Platt/temperature repair, always/entropy/random cùng rate và tiêu chí khai trước. Không mở value-gate, uncertainty phức tạp, routing/merging hay crop mechanism mới.

**Cập nhật v17 fix3 full run 2026-12-18:** 16/16 code cells, 0 lỗi mềm, slim zip 68 file khớp notebook; verdict `DROP_OR_INCONCLUSIVE_SECOND_LOOK`, Holm12 đạt 5/12. BTXRD evidence vs global +0,0023 CI chứa 0, giảm tương đối 2,71% dưới cổng 3%; GRAZ +0,0024 Holm đạt, giảm 6,24%; evidence không thắng center sau Holm và thua điểm trước global_hi compute-matched ở BTXRD/GRAZ, trong khi FracAtlas evidence thắng global/global_hi_cm ở phân tích mô tả. LoRA 1 seed là đòn bẩy chính, ensemble cộng thêm nhỏ với 3 forward. Entropy selective referral thắng random cùng coverage ở 3 task trong phân phối; faithfulness logit ca dương thắng center/random/low ở mọi LoRA seed. Không chạy lại để chase Holm; review đầy đủ: `thesis-results-v17-fix3-review.md`.

## Dataset
- Đã chạy: BTXRD (thanhngan123/btxrd-data, có center/bbox), FracAtlas (orvile/fracatlas, bbox), MURA (robviet/mura-dataset, multi-view study, split theo study), GRAZPEDWRI-DX (robviet/grazpedwri-dx, split theo patient, bbox). MURA/GRAZ mirror có rủi ro license/takedown, trích nguồn gốc.
- Chưa chạy: VinDr-SpineXR đã tải, để dành offline RTX 3060; dataset bệnh viện của thầy đang chờ. Không đưa dữ liệu bệnh viện/PhysioNet lên Kaggle.
