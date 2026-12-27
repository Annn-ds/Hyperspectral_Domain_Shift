# Pipeline 03: biểu diễn vật lý, cổng rủi ro và thích nghi chống chuyển giao âm

Kế hoạch gốc (giữ nguyên văn): [PLAN.md](PLAN.md). Bản đọc kèm bảng và hình: [Pipeline_03_Physics_ReliableShift.ipynb](Pipeline_03_Physics_ReliableShift.ipynb). Chỗ làm khác kế hoạch: [mục 9](#9-khác-biệt-so-với-kế-hoạch).

## 0. Hiệu chỉnh 03.1

Quy trình và tiêu chí được viết trước khi chạy: [REVISION_03_1.md](REVISION_03_1.md). Kết quả 03.0 ở các mục sau giữ nguyên. **Không giả thuyết nào trong 5 giả thuyết đạt trọn tiêu chí**, nhưng chúng cho ra khuyến nghị dùng cụ thể hơn.

![](results/figures/fig6_revision.png)

| Mã | Câu hỏi | Kết quả | Đạt? |
|---|---|---|---|
| R1 | Gộp 8 biểu diễn có hơn phổ thô? | AUC 0,756 so với 0,767 | Không |
| R2 | Trừ trung bình từng nhóm (dùng phổ đích không nhãn)? | AUC không đổi (+0,002). Brier 0,267 → 0,205 (Holm p = 0,002), accuracy 0,616 → 0,714 | Không (AUC) |
| R3 | Dữ liệu cũ, trọng số 4 lá, có giúp few-shot? | Chuyển năm −0,037 (9/12 ô kém hơn 0,01); LODO +0,009 | Không |
| R4 | 5 lá khỏe + ngưỡng từ nguồn ở ruộng 10% | Precision 0,33 (mốc 0,27), recall 0,29 (mốc 0,30) | Một phần |
| R5 | Cổng hiệu chuẩn trên bộ hạn hán | AUC phát hiện lỗi 0,58 (p = 0,18), mốc 0,46 | Không |

- **Mốc nên dùng vẫn là hồi quy logistic trên phổ thô.** Tự chọn biểu diễn bằng CV trên nguồn còn làm chuyển năm tệ đi (AUC −0,094, Holm p = 0,046): CV trong nguồn không báo được biểu diễn nào bền qua năm. PROSPECT 7 vẫn cao nhất khi chuyển năm (0,716), nhưng nó được nhận ra sau khi xem kết quả đích.
- **Trừ trung bình nhóm chỉ nên dùng khi lô mẫu gần cân bằng.** Lợi ích nằm ở ngưỡng và xác suất, không ở thứ hạng. Ở 10% nhiễm, precision của phổ thô giảm từ 0,195 xuống 0,175. Phép thử theo tỷ lệ nhiễm này được thêm sau khi xem kết quả R2.
- **Few-shot chuyển năm: bỏ dữ liệu năm cũ.** Với mô hình gộp, trọng số càng lớn càng kém, tới −0,077 ở mức 16 lá. Riêng phổ thô tăng nhẹ (+0,022, p = 0,33) nhưng vẫn thua mô hình gộp chỉ dùng lá mới (0,713 so với 0,764). Khi có 3 nhóm nguồn, trọng số rất nhỏ (1 lá) tăng 0,023 (p = 0,009, chưa hiệu chỉnh cho các mức trọng số).
- **Bổ sung cho báo cáo 03.0:** bảng 03.0 đã có một cấu hình tốt hơn mà tôi chưa nêu. LR trên 11 đặc trưng với 5 lá khỏe và z > 1,645 đạt precision 0,29, recall 0,48 ở 10% nhiễm. Ở mức chi phí 5:1 nó rẻ hơn cách mới (0,38 so với 0,41). Cách mới chỉ có ưu thế khi cần ít báo động giả (6,6% so với 13,2%).

## 1. Kết luận chính

1. **Giữ biên độ phản xạ là cải tiến rõ nhất.** Với cùng một hồi quy logistic, 7 tham số PROSPECT đạt AUC chuyển năm 0,716 và phổ thô 0,664, so với 0,50–0,64 của các biểu diễn bỏ biên độ. Cả hai hơn ngẫu nhiên sau hiệu chỉnh Holm. Chuyển năm khá hơn nhưng chưa giải quyết xong.
2. **Ký sinh có dấu hiệu sinh lý cùng chiều ở cả 4 nhóm:** cấu trúc mô lá, phản xạ NIR, diệp lục, carotenoid, nước và protein ước lượng đều giảm.
3. **Mô hình phức tạp không hơn hồi quy logistic.** Trung bình 16 tác vụ ở chế độ A: logistic trên phổ thô 0,767, trên PROSPECT 0,757; mô hình tốt nhất trong 7 mô hình mới là 0,747.
4. **Cổng v2 không đạt.** Với ngưỡng đăng ký trước, cổng chỉ chặn 1/6 tác vụ chuyển năm.
5. **Lỗi "cắt biên trước CORAL" có thật nhưng không phải nguyên nhân làm chế độ B tụt.** Sửa xong, AUC không tăng (0,646 → 0,634).
6. **HTL chặn được chuyển giao âm nhưng không tạo thêm lợi ích.** Trên cùng đặc trưng, nó bằng cách chỉ dùng k lá mới (chênh lệch trung bình 0,000).
7. **Ở ruộng nhiễm 10%, neo cây khỏe nâng precision từ 0,15 lên 0,27**, đổi lại chỉ bắt được 30% cây bệnh. Nếu có 5 lá khỏe lấy tại ruộng, LR đạt precision 0,29 và recall 0,48 ([mục 0](#0-hiệu-chỉnh-031)).
8. **Chưa thấy vai trò của rối lượng tử.** Bỏ hết cổng CNOT, Brier chỉ đổi 0,006.

## 2. Đối chiếu với tiêu chí của kế hoạch

| Mã | Tiêu chí | Kết quả | Đạt? |
|---|---|---|---|
| Gate 0 | RMSE nghịch đảo < 0,02, `N_struct` không suy biến | 0,008 (lớn nhất 0,015); không tham số nào chạm biên | Đạt |
| B1 | CORAL / di-PLS tăng AUC từ A sang B khi chuyển môi trường | Không sửa mối nối: SVM 0,729 → 0,694, di-PLS 0,827 → 0,776. Có sửa: SVM 0,750 → 0,775, di-PLS 0,790 → 0,772 | Không |
| B2 | Biểu diễn mới tốt hơn 8 tỷ số | Logistic: chuyển năm 0,639 → 0,716; LODO 0,599 → 0,759 | Đạt |
| B3 | Mở ≥ 75% tác vụ có AUC ≥ 0,70; AUC phát hiện lỗi ≥ 0,80 | Mở 4/6; AUC phát hiện lỗi 0,46 | Không |
| B4 | Precision ≥ 0,26 ở 10% nhiễm; chi phí thấp hơn P02 ở 2:1–10:1 | Precision 0,27; chi phí thấp hơn ở 2:1 và 5:1, cao hơn ở 10:1 | Một phần |
| B5 | Không thua `target-only` quá 0,01 | HTL trên phổ: đạt 12/12 ô chuyển năm, 11/12 ô LODO. HTL trên 11 đặc trưng: thua ở 8/12 ô chuyển năm | Một phần |
| B6 | Đóng góp của rối nằm trong ±0,01 Brier | Chênh lệch −0,006 trên 16 tác vụ, nhưng hậu nghiệm trên 4 nhóm LODO chưa đủ chắc (17% nằm trong ROPE) | Chưa kết luận |

## 3. Biểu diễn vật lý

![](results/figures/fig2_representation.png)

- **Mối nối đầu dò ASD là lỗi thật.** Bước nhảy tại 1000 nm lên tới 0,014 và khác nhau theo nhóm (trung bình −0,006 ở 2025_GH, +0,003 ở 2025_Field). Nhưng sửa nó **không** làm AUC tăng nhất quán: SVM trên 8 tỷ số giảm từ 0,702 xuống 0,574 ở chế độ A, di-PLS trên đạo hàm không làm mượt tăng từ 0,693 lên 0,707.
- **Độ tin cậy của PROSPECT không đều.** Đối chiếu với số đo thật của khoảng 1.900 lá CABO: nước tốt (R² 0,71), khối lượng lá khá (0,45), diệp lục yếu (0,31), protein (0,26) và carotenoid (0,17) kém. Nên đọc chúng như trục đặc trưng, không phải hàm lượng đo được.
- **`N_struct` là giá trị hiệu dụng.** Phản xạ NIR khoảng 0,6 cao hơn mức thường gặp ở một lá đơn, nên có thể lá đã được xếp chồng khi đo.
- **EPO và GLSW không giúp thêm** so với đạo hàm không lọc trên các tác vụ đa nguồn.
- Bảng này so 8 biểu diễn × 2 bộ phân loại trên chính 16 tác vụ. Holm đã tính cho 16 phép thử, nhưng lựa chọn "PROSPECT + logistic" vẫn cần kiểm chứng trên dữ liệu mới.

## 4. Bảy mô hình mới

![](results/figures/fig1_auc_heatmap.png)

| Mô hình | AUC, A | AUC, B | Chuyển năm, A | Chuyển năm, B |
|---|---|---|---|---|
| DI-SpectralFormer-v3 | **0,747** | **0,744** | 0,636 | 0,628 |
| TabPFN-v2 | 0,727 | 0,698 | 0,605 | 0,620 |
| SPORT/PORTO-PLS | 0,700 | 0,680 | 0,596 | 0,577 |
| EPO/di-PLS-v3 | 0,676 | 0,690 | 0,556 | 0,568 |
| Phys-ResNet1D | 0,668 | 0,634 | 0,533 | 0,435 |
| UOT-GP-ARD | 0,627 | 0,689 | 0,559 | 0,624 |
| MPS-TensorNet | 0,531 | 0,720 | 0,462 | 0,641 |

- **So với P02:** sau hiệu chỉnh Holm, chỉ `MPS-TensorNet` hơn `DR-VQC` ở chế độ B (AUC +0,112, p = 0,024). Các cải thiện AUC khác so với P02 đều chưa có ý nghĩa. Mốc tốt nhất của P02 là 0,740 (A) và 0,767 (B).
- **Tiền huấn luyện trên GreenHyperSpectra** giảm Brier 0,041 ở chế độ A (Holm p = 0,016); AUC tăng 0,053 nhưng không còn ý nghĩa sau Holm. Ở chế độ B không có lợi ích.
- **MLLS và RLLS làm kết quả kém đi** vì giả định dịch chuyển nhãn thuần túy không đúng ở đây.

## 5. Cổng miền v2 và conformal

![](results/figures/fig3_gate.png)

- **Ngưỡng của kế hoạch không chuyển được sang không gian mới.** Trên PROSPECT, hai năm nằm gần nhau hơn (MMD² 0,10–0,29, dưới ngưỡng 0,45), nên cổng mở gần hết các tác vụ chuyển năm. Tôi giữ nguyên ngưỡng, không chỉnh lại theo kết quả.
- **Tương quan ρ = −0,82 của P02 chủ yếu phản ánh việc tách "chuyển năm" khỏi phần còn lại.** Bỏ 6 tác vụ chuyển năm, nó còn −0,37.
- **Thẩm định trên dữ liệu độc lập** (hạn hán, 240 cặp miền có hướng): `domain_AUC` (ρ = −0,31, Holm p = 0,03) và nuclear norm (ρ = +0,23, Holm p = 0,02) có tín hiệu thật nhưng yếu. Ba trạng thái của cổng không xếp đúng thứ tự: AUC là 0,55 ở Đỏ và 0,52 ở Vàng. Trạng thái Xanh cao hơn (0,66) chủ yếu do các cặp đo lại cùng một cây.
- **WCP cải thiện độ phủ nhưng chưa đạt 80%:** chuyển năm 0,47 → 0,66, chuyển môi trường 0,57 → 0,64, đổi lại từ chối 33–48% số lá. `ESS/n` không báo được dịch chuyển khái niệm: ở 2024→2025 nó là 0,96.

## 6. Ruộng nhiễm thấp (5–20%)

![](results/figures/fig4_low_prevalence.png)

- **Neo cây khỏe gần như tương đương "lấy 10% điểm cao nhất"** (precision 0,27 so với 0,26). Lợi ích đến từ việc báo động ít hơn.
- **Khi bỏ sót chỉ đắt gấp 2 lần báo động giả, không phương pháp nào trong hình hơn việc không xử lý gì.** Ở 5:1 neo cây khỏe tốt nhất; ở 10:1 ngưỡng trung vị lại rẻ hơn.
- **MLLS ước lượng tỷ lệ nhiễm 44% khi thực tế là 10%,** nên không dùng được.
- **nnPU không có tác dụng** (AUC khoảng 0,5). Lần chạy đầu cho AUC 0,92 do rò rỉ: trọng số mô phỏng tỷ lệ nhiễm làm lộ nhãn của các lá dùng để học. Kết quả đó đã bị loại và thay bằng bản chéo-gấp.

## 7. Few-shot

![](results/figures/fig5_fewshot.png)

Với k = 6 lá, dùng trọn phổ và chỉ k lá mới đạt khoảng 0,91 và 0,82 khi đích là 2024, 0,75 và 0,64 khi đích là 2025. Thêm dữ liệu năm cũ không cải thiện. Tinh chỉnh mạng sâu là cách kém nhất.

## 8. Dữ liệu ngoại vi

- **Hạn hán (7 loài cây khác):** mô hình không nhầm riêng hạn hán với *O. minor* (AUC hạn/đủ nước 0,47–0,57). Nhưng áp thẳng lên loài khác thì tỷ lệ báo nhiễm sai là 39–100%, kể cả cây đủ nước. Cổng v2 báo Đỏ đúng ở cả 8/8 nhóm này. Phép thử này khác loài và khác máy đo, nên chưa thay được đối chứng hạn trên chính cỏ ba lá đỏ.
- **Montesinho (12 loài, 6 ô lưới):** CV ngẫu nhiên cho 0,55, CV tách theo cây chỉ còn 0,38. CV ngẫu nhiên lạc quan khoảng 0,15.

| Nguồn | Dùng để | Giấy phép / DOI |
|---|---|---|
| EcoSIS, Burnett et al. 2020 | hạn hán, thẩm định cổng | 10.21232/UTK8ZAW4 |
| EcoSIS, CABO 2018–2019 v2 | kiểm tra nghịch đảo PROSPECT | EcoSIS a12286ac |
| GreenHyperSpectra | tiền huấn luyện (10.960 phổ) | CC-BY-NC-4.0 |
| Montesinho, Zenodo 10798148 | CV theo không gian | CC-BY-4.0 |

## 9. Khác biệt so với kế hoạch

| Kế hoạch | Thực hiện | Lý do |
|---|---|---|
| `skada` | `POT` và tự viết UOT, DEV, SND | `skada` buộc nâng scikit-learn 1.4 → 1.7, ảnh hưởng các pipeline cũ |
| TabPFN v2.5 / Drift-Resilient | TabPFN v2 | v2.5 cần chấp nhận giấy phép bằng tài khoản của bạn |
| `TorchRTM` | Tự viết PROSPECT-PRO, đối chiếu phản xạ với `TorchRTM` (sai khác < 2e-5) | Docstring của gói ghi sai thứ tự tham số so với bảng hệ số |
| `Prior_1131` của Spafford | Hồi quy lại N từ R(1131) bằng mô phỏng | Chưa có công thức gốc để đối chiếu |
| Ngưỡng χ² của DD-SIMCA | Phân vị 95% trên mẫu nguồn giữ lại | Ngưỡng χ² báo động giả 16% thay vì 5% |
| Luật cổng có khoảng trống | Ca không Xanh, không Đỏ → Vàng | Ví dụ `domain_AUC` ≥ 0,96 nhưng MMD nhỏ |
| Lấy mẫu con theo tỷ lệ nhiễm | Trọng số chính xác | Nhóm chỉ có 10–35 cây khỏe, không tạo được 5% bằng lấy mẫu |
| Máy đo bộ hạn hán là ASD | Thực tế là PSR+ | Theo metadata |
| LOPEX, ANGERS, *P. ramosa* | Chưa dùng | Đường tải LOPEX/ANGERS hỏng; chưa tìm thấy phổ thô *P. ramosa* |

**Trích dẫn:** tôi đối chiếu 38 mục với Crossref ([bảng](results/tables/citation_audit.csv)). Một mục sai: PROSDM (Wan et al. 2021) là bài 112761, không phải 112724. Chưa xác nhận được Delilbasic 2026 và Lins 2007; Benavoli 2017 không có trên Crossref.

## 10. Giới hạn

- Vẫn chỉ có 4 nhóm và 1 cặp năm. Với n = 20, hai mô hình phải chênh AUC khoảng 0,26 mới phát hiện được.
- Cây nhiễm và cây khỏe ngoài ruộng tách thành hai cụm cách nhau 10 m, nên khác biệt về biên độ NIR có thể lẫn hiệu ứng vị trí.
- Ngưỡng cổng do người viết kế hoạch chọn sau khi đã xem kết quả P02 trên cùng 16 tác vụ; chỉ phép thử hạn hán là tiến cứu.
- Siêu tham số mạng dùng cấu hình cố định, 3 seed.

## 11. Chạy lại

```
set PY=C:\Users\Admin\anaconda3\envs\plantgpu\python.exe
%PY% tests.py physics          (và: algebra, leakage)
%PY% src/nets_p03.py           (tiền huấn luyện MAE, cần external/greenhyper.npz)
%PY% run_pipeline03.py --stage domain      (rồi: fewshot, lowprev, nnpu, ablation, quantum)
%PY% external_eval.py gate     (và: prospect, stress, spatial)
%PY% analyze_p03.py domain compare gate extgate conformal fewshot lowprev ablation
%PY% refine_p03.py test        (03.1; rồi: run, analyze, prevalence)
%PY% make_figures.py
%PY% build_report_p03.py
```

Thêm `--overwrite` để chạy lại các file đã có. Mã dùng lại `src/` của Pipeline 02 nên hai thư mục phải nằm cạnh nhau.
