# Pipeline 02: dịch chuyển miền và học máy lượng tử cho *Orobanche minor* trên cỏ ba lá đỏ

Kế hoạch gốc (giữ nguyên văn): [PLAN.md](PLAN.md). Những chỗ triển khai khác kế hoạch: xem [mục 6](#6-khác-biệt-so-với-kế-hoạch).
Bản đọc kèm bảng và hình: [Pipeline_02_DomainShift_Quantum.ipynb](Pipeline_02_DomainShift_Quantum.ipynb).

## 1. Kết luận chính

1. **Tái lập được paper gốc.** Accuracy của PLS-DA khớp Table 3 và Table 4 ở cả 16/16 ô. Pipeline 01 không tái lập được vì tiền xử lý khác (làm mượt SG, gộp băng, giữ vùng nước) và vì cách chọn số thành phần.
2. **Chuyển môi trường (nhà kính ↔ đồng ruộng) cải thiện được mà không cần nhãn.** Trung bình 9 mô hình, accuracy tăng từ 0,58 lên 0,74 và AUC từ 0,70 lên 0,78 khi căn chỉnh bằng phổ đích chưa gán nhãn và dời ngưỡng.
3. **Chuyển năm (2024 ↔ 2025) chưa giải quyết được.** AUC trung bình là 0,54 (không thấy miền đích) và 0,55 (căn chỉnh không nhãn), accuracy 0,52–0,54.
4. **Chưa thấy lợi thế lượng tử.** Trong 5 cặp so sánh định trước, không mô hình lượng tử hay lai nào hơn đối chứng cổ điển về AUC hoặc accuracy; nhiều cặp kém hơn có ý nghĩa.
5. **8 đặc trưng "bất biến" chỉ bất biến về quang học, không bất biến về sinh học.** Chúng tách lớp rất mạnh năm 2024 (|d| tới 4,9) nhưng yếu ở 2025 (đa số |d| < 0,8).
6. **Cổng miền áp dụng 3 tầng chưa dùng được như thiết kế.** Nó báo Đỏ 15/16 tác vụ, kể cả những tác vụ mô hình chạy tốt.

## 2. Dữ liệu và cách đánh giá

114 phổ lá ASD, 4 nhóm (năm × môi trường), cân bằng lớp. Sau khi bỏ 4 dải nhiễu còn 1.641 kênh. Có 16 tác vụ train → test, luôn tách hẳn năm hoặc môi trường.

| Chế độ | Mô hình được thấy gì ở miền đích |
|---|---|
| A | Không gì cả |
| B | Toàn bộ phổ đích, không nhãn |
| C | k = 2, 4, 6 lá có nhãn (20 lần rút) |

"+T" là dời ngưỡng về trung vị điểm số của miền đích. Cách này **giả định tỷ lệ nhiễm khoảng 50%**, đúng với bộ dữ liệu này nhưng không đúng ngoài đồng.

## 3. Kết quả chuyển miền

Trung bình 16 tác vụ. AUC không đổi khi dời ngưỡng.

| Họ | Mô hình | Tham số | AUC (A) | Acc (A) | Acc (A+T) | AUC (B) | Acc (B) | Acc (B+T) |
|---|---|---|---|---|---|---|---|---|
| ML | di-PLS-DA | – | **0,740** | **0,619** | **0,689** | 0,693 | 0,628 | 0,642 |
| ML | CORAL-SVM-RBF | – | 0,702 | 0,572 | 0,670 | 0,646 | 0,594 | 0,632 |
| DL | DI-SpectralFormer | 18.297 | 0,704 | 0,587 | 0,655 | **0,767** | **0,714** | **0,717** |
| DL | MixStyle-ResNet1D | 15.269 | 0,640 | 0,595 | 0,592 | 0,682 | 0,642 | 0,655 |
| Lượng tử | PQK-SVM | – | 0,607 | 0,574 | 0,600 | 0,640 | 0,600 | 0,623 |
| Lượng tử | DR-VQC | 49 | 0,616 | 0,554 | 0,567 | 0,608 | 0,561 | 0,591 |
| Lượng tử | Spectral-QCNN | 45 | 0,557 | 0,516 | 0,542 | 0,644 | 0,609 | 0,634 |
| Lai | Dressed-QNN | 480 | 0,672 | 0,578 | 0,599 | 0,723 | 0,685 | 0,673 |
| Lai | Physics-QKA-SVM | 42 | 0,599 | 0,569 | 0,569 | 0,690 | 0,641 | 0,635 |
| Đối chứng | PM-MLP | 480 | 0,729 | 0,580 | 0,669 | 0,706 | 0,655 | 0,665 |

![AUC theo tác vụ](results/figures/fig1_auc_heatmap.png)

**Theo loại dịch chuyển** (trung bình 9 mô hình cốt lõi):

| Loại | AUC A → B | Acc A → A+T → B+T |
|---|---|---|
| Chuyển môi trường | 0,70 → 0,78 | 0,58 → 0,65 → 0,74 |
| LODO 3→1 | 0,74 → 0,72 | 0,64 → 0,68 → 0,66 |
| Chuyển năm | 0,54 → 0,55 | 0,52 → 0,52 → 0,54 |

- Lấy trung bình 16 tác vụ, mọi mô hình đều hơn ngẫu nhiên (hoán vị nhãn, Holm p < 0,05). Riêng 6 tác vụ chuyển năm, chỉ DI-SpectralFormer (0,642) và di-PLS-DA (0,638) ở chế độ A vượt ngẫu nhiên.
- Căn chỉnh không nhãn không phải lúc nào cũng có lợi: AUC của di-PLS-DA và CORAL-SVM giảm từ A sang B.

![Ngưỡng](results/figures/fig2_threshold.png)

**Few-shot (chuyển năm).** Mốc 85% chỉ đạt khi đích là năm 2024: 2025_GH→2024_GH cần 2 lá (PQK-SVM, CORAL-SVM), 2025_Field→2024_Field cần 6 lá (PQK-SVM). Khi đích là năm 2025, không mô hình nào đạt với k ≤ 6. Mốc so sánh quan trọng là bộ phân loại **chỉ dùng k lá đích, không dùng dữ liệu nguồn**:

| Đích, k = 6 | Chỉ lá đích | Mô hình chuyển giao tốt nhất |
|---|---|---|
| 2024_GH | 1,00 | 0,98 (PQK-SVM, CORAL-SVM) |
| 2024_Field | 0,88 | 0,85 (PQK-SVM) |
| 2025_GH | 0,79 | 0,69 (Physics-QKA-SVM) |
| 2025_Field | 0,65 | 0,71 (MixStyle-ResNet1D) |

Ở 3/4 trường hợp, dữ liệu năm cũ không giúp thêm gì so với vài lá mới có nhãn. Cột "chỉ lá đích" lấy bản tốt hơn trong hai bộ đặc trưng, nên hơi lạc quan.

![Few-shot](results/figures/fig5_fewshot.png)

## 4. Kiểm chứng các giả thuyết của kế hoạch

| Giả thuyết | Kết quả |
|---|---|
| Chuyển môi trường chủ yếu là lệch ngưỡng | **Đúng một phần.** Dời ngưỡng nâng accuracy 0,58 → 0,65. Nhưng hiệu "AUC − Acc" không đo trực tiếp lệch ngưỡng: với AUC 0,75, ngưỡng hoàn hảo cũng chỉ cho accuracy khoảng 0,68. Ở P01, khoảng 2/3 độ chênh khi chuyển môi trường là do khác thang đo ([p01_gap_audit.csv](results/tables/p01_gap_audit.csv)). |
| Chuyển năm là đảo dấu khái niệm | **Phù hợp với dữ liệu, nhưng thường là mất tín hiệu hơn là đảo dấu.** Dời ngưỡng và căn chỉnh đều không giúp. |
| Bỏ vùng nước giúp tái lập paper (A1) | **Chỉ một phần.** LOOCV ở 2025_Field: P01 `d1` 0,60; bỏ vùng nước nhưng vẫn làm mượt 0,75; đúng cách của paper (không làm mượt) 0,95. Phần lớn chênh lệch đến từ làm mượt SG. Bỏ vùng nước cũng không cải thiện chuyển miền rõ rệt. |
| 8 đặc trưng bất biến tốt hơn phổ đầy đủ (A2) | **Không.** Với PQK-SVM, 8 đặc trưng kém PCA-8 của phổ `d1` (AUC −0,08; p = 0,017). Với CORAL-SVM và DR-VQC, khác biệt không có ý nghĩa. |
| Lõi lượng tử có giá trị riêng (A4) | **Không thấy.** Xem bảng dưới. |
| T² và Q phân biệt lệch ngưỡng với đảo khái niệm (A5) | **Không.** Hai loại dịch chuyển nằm lẫn nhau (fig4). |
| Out-of-AOA báo trước mức sụt | **Có tín hiệu.** Spearman ρ = 0,64 trên 16 tác vụ (p = 0,009, chưa hiệu chỉnh cho 7 chỉ số). |
| Random CV bị thổi phồng do phụ thuộc cục bộ | **Chưa kết luận được.** Accuracy giảm ở đa số trường hợp, nhưng 0/40 cặp có ý nghĩa (Nadeau–Bengio). |

**So sánh lượng tử với cổ điển** (a − b, hoán vị 10.000 lần theo cây, p đã hiệu chỉnh Holm):

| Cặp | ΔAUC (A) | p | ΔAUC (B) | p |
|---|---|---|---|---|
| PQK-SVM − CORAL-SVM | −0,094 | <0,001 | −0,005 | 1,0 |
| Dressed-QNN − PM-MLP (đều 480 tham số) | −0,057 | 0,017 | +0,017 | 0,24 |
| DR-VQC − di-PLS-DA | −0,124 | 0,007 | −0,084 | 0,024 |
| Spectral-QCNN − di-PLS-DA | −0,183 | <0,001 | −0,049 | 0,24 |
| Physics-QKA-SVM − di-PLS-DA | −0,141 | 0,007 | −0,002 | 1,0 |

- Điểm duy nhất nghiêng về lượng tử: Dressed-QNN có Brier thấp hơn PM-MLP ở chế độ B (−0,018; p = 0,042). Chênh lệch này nhỏ và chỉ sát ngưỡng ý nghĩa.
- **Vì sao PQK không khác nhân cổ điển:** ở 13/16 tác vụ, g/√N chỉ từ 0,12 đến 0,31. Bộ chọn siêu tham số thường lấy băng thông nhỏ (α = 0,1–0,25), khi đó nhân PQK gần trùng nhân RBF (tương quan 0,95–1,00).
- Không thấy barren plateau hay tập trung hàm mũ ở quy mô 6–8 qubit.

![Hướng hiệu ứng](results/figures/fig3_effect_direction.png)

**Vì sao đặc trưng bất biến không đủ:** hồ sơ chênh lệch trên phổ thô giống nhau giữa các nhóm (tương quan 0,63–0,97), còn trên đạo hàm thì không (−0,23 đến 0,60). Một phần tín hiệu ổn định có vẻ nằm ở biên độ, chủ yếu là NIR giảm, đúng thứ mà phép bất biến affine loại bỏ. Đây là giải thích hậu nghiệm vì có dùng nhãn của cả 4 nhóm.

![Cổng miền](results/figures/fig4_gate.png)

**Conformal:** với mức danh nghĩa 80%, độ phủ thực tế chỉ 73% (LODO), 65% (môi trường) và 53% (năm). Bảo đảm lý thuyết không còn hiệu lực khi dịch miền.

**Tỷ lệ nhiễm thấp:** khi chỉ 10% cây bị nhiễm, dời ngưỡng về trung vị vẫn giữ balanced accuracy khoảng 0,61, nhưng precision chỉ còn 0,13. Hiệu chỉnh EM không giúp.

## 5. Hạn chế

- Chỉ có **4 nhóm độc lập**. 16 tác vụ dùng lại cùng 4 nhóm này, nên không thể coi là 16 bằng chứng riêng. "Chuyển năm" thực chất chỉ là một cặp năm.
- Mỗi tập test có 20–70 cây; với n = 20–24, accuracy phải từ 0,75 mới khác ngẫu nhiên.
- **Nhiễu do vị trí vẫn còn.** Tách năm loại bỏ việc train và test chung một cụm, nhưng trong từng ruộng, cây nhiễm vẫn từ một cụm và cây khỏe cách khoảng 10 m.
- 8 đặc trưng cố định được chọn dựa trên bảng VIP của paper, vốn dùng nhãn của cả 4 nhóm, nên kết quả của chúng có thể hơi lạc quan. Nhánh `stab` không dùng bảng này.
- Mạng biến phân và DL dùng cấu hình cố định, không tinh chỉnh, trung bình 3 seed. Cấu hình khác có thể cho kết quả khác.
- Lượng tử được mô phỏng chính xác, không nhiễu; chưa chạy trên phần cứng thật.
- Các tài liệu trích dẫn trong PLAN.md chưa được đối chiếu với nguồn.

## 6. Khác biệt so với kế hoạch

| Kế hoạch | Đã làm | Lý do |
|---|---|---|
| Mô phỏng bằng PennyLane-lightning | Mô phỏng tự viết trên GPU ([src/qsim.py](src/qsim.py)), khớp PennyLane trong [tests.py](tests.py) | Huấn luyện hàng trăm mạch cùng lúc |
| Gom cụm phân cấp cho blocked CV | Cụm phổ bằng nhau, mỗi fold cân bằng lớp | Cụm phân cấp rất lệch (có fold chỉ một lớp), làm accuracy rơi xuống khoảng 0,15 một cách giả tạo |
| Random 5-fold | Random 4-fold | Cùng cỡ tập train với blocked CV |
| Jackknife+ | CV+ 4-fold | Cùng họ phương pháp, ít lần huấn luyện hơn |
| Meta-evaluation trên 144 điểm | Kiểm định trên 16 tác vụ | Chỉ số của cổng giống nhau cho cả 9 mô hình, nên 144 điểm không độc lập |
| QCNN chia sẻ M = 3 | M tối đa 4 | 4 khối ở tầng đầu dùng chung trọng số |
| PQK-SVM có 2 siêu tham số | Tìm trên C, γ, α, r và kiểu căn chỉnh | Đúng số lượng thực sự được chọn |
| Phổ đầy đủ cho mô hình 8 chiều | PCA-8 của phổ | Mạch 8 qubit chỉ nhận 8 đầu vào |

`SpatialBlockSplitter` đã viết sẵn nhưng chưa dùng, vì dữ liệu không có tọa độ. EPO (tùy chọn trong kế hoạch) chưa làm.

## 7. Cách chạy lại

Chạy trong thư mục này. File kết quả đã có sẽ được bỏ qua; thêm `--overwrite` để chạy lại.

```powershell
$py = "C:\Users\Admin\anaconda3\envs\plantgpu\python.exe"
& $py tests.py                                             # đối chiếu PennyLane, số tham số, kiểm tra rò rỉ
& $py gate0.py                                             # tái lập paper, kiểm tra bất biến
& $py run_pipeline02.py --stage domain   --models all      # chế độ A và B
& $py run_pipeline02.py --stage within   --models all      # random CV và blocked CV
& $py run_pipeline02.py --stage fewshot  --models all      # chế độ C, cần chạy domain trước
& $py run_pipeline02.py --stage ablation                   # A1, A2
& $py analyze.py                                           # results/tables/*.csv
& $py make_figures.py                                      # results/figures/*.png
& $py build_report_notebook.py                             # notebook
```

Toàn bộ mất khoảng 15 phút trên RTX 4070 và CPU 20 luồng.

| Thư mục | Nội dung |
|---|---|
| `src/` | Mã nguồn theo mô-đun |
| `results/runs/` | Dự báo từng cây của từng lượt chạy, siêu tham số, trọng số |
| `results/tables/` | Bảng số liệu; `domain_metrics.csv` có đủ AUC, PR-AUC, MCC, sens/spec, Brier, ECE và khoảng tin cậy |
| `results/figures/` | Hình |
| `docs/plan_figures/` | Hình đính kèm kế hoạch |
