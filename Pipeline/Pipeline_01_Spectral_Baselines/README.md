# Baseline phân loại Orobanche minor trên cỏ ba lá đỏ (phổ ASD)

Dữ liệu: Bhattarai et al., Mendeley Data, DOI 10.17632/4kmm7j3kfz.1. Gồm 114 phổ lá, 350–2500 nm, chia 4 nhóm:

| Nhóm | 2024 GH | 2024 Field | 2025 GH | 2025 Field |
|---|---|---|---|---|
| Số mẫu / lớp | 12 | 12 | 23 | 10 |

> **Lưu ý:** đây là phổ điểm (mỗi lá 1 vector), **không phải ảnh hyperspectral**. Vì vậy HybridSN, SpectralFormer và các model HSI khác đều được chuyển sang dạng chỉ-phổ. Chi tiết cách chuyển xem [papers/notes.md](papers/notes.md).

## Cách chạy
Chạy mọi lệnh trong thư mục `Pipeline/Pipeline_01_Spectral_Baselines/`. Dữ liệu đọc từ `Data/raw/` ở gốc dự án.

Bản tổng hợp để đọc: [Pipeline_01_Spectral_Baselines.ipynb](Pipeline_01_Spectral_Baselines.ipynb), gồm README, đặc tả dữ liệu, kiến trúc, toàn bộ mã nguồn, bảng và hình kết quả.

Môi trường dùng: `C:\Users\Admin\anaconda3\envs\plantgpu\python.exe`.

```bash
# PLS-DA theo cách của paper (CV trong từng nhóm + LOOCV)
python run_baselines.py --protocol within,within_loo --models plsda --preproc raw,d1
# 7 model cổ điển × 3 kiểu tiền xử lý × 3 protocol (CPU, khoảng 30 phút)
python run_baselines.py --protocol within,pooled,logo --models classic --preproc raw,d1,snv_d1
# 4 model DL, 3 lần lặp, 150 epoch, ensemble 3 seed (GPU)
python run_baselines.py --protocol within,pooled,logo --models dl --preproc d1 --repeats 3
# P4: VQC lượng tử + ParamMatched-MLP, tiền xử lý 2 kênh, 60 epoch (CPU, reup2 khoảng 1,5 giờ)
python run_baselines.py --protocol within,pooled,logo --models vqc --preproc sg2ch --repeats 3 --epochs 60
python run_baselines.py --summarize      # ghi results/summary*.csv và summary.md
python make_figures.py                   # ghi results/figures/*.png và results/vip_by_region.csv
python make_architecture.py              # ghi results/figures/architecture_*.png
python build_notebook.py                 # sinh lại notebook từ các file .py, README và results
```
Kết quả từng fold nằm ở `results/folds/<protocol>__<model>__<preproc>.csv`. Nếu file đã có thì lần chạy sau bỏ qua; muốn chạy lại thì thêm `--overwrite`.

## Pipeline
- **Tiền xử lý** ([src/preprocess.py](src/preprocess.py)): không có trạng thái học từ dữ liệu, nên không rò rỉ thông tin giữa các fold. Thứ tự: [SNV] → đạo hàm Savitzky–Golay (cửa sổ 15, bậc 2, tính trên toàn dải) → cắt 400–2400 nm → gộp band 5 nm, còn 400 band.
  - `raw`: chỉ cắt và gộp band.
  - `d1`: thêm đạo hàm bậc 1, như paper khuyến nghị.
  - `snv_d1`: SNV rồi đạo hàm bậc 1.
- **Model cổ điển** ([src/models_classic.py](src/models_classic.py)): PLS-DA (ngưỡng 0.5, kèm VIP), SVM-RBF, LogReg-ElasticNet, PCA-LDA, kNN, RF, LightGBM. Siêu tham số chọn bằng grid search trong CV bên trong (nested CV).
- **Model DL** ([src/models_dl.py](src/models_dl.py), [src/train_dl.py](src/train_dl.py)):
  - 1D-CNN (Hu 2015)
  - **HybridSN-spectral**: Conv3D 8/16/32 với kernel phổ 7/5/3 → Conv2D 64 → FC256 → FC128, dropout 0.4
  - ResNet1D
  - SpectralFormer-lite
  - Huấn luyện: AdamW + cosine LR, 150 epoch, augmentation (nhiễu, gain/offset, mixup), ensemble 3 seed. Không tách tập validation vì dữ liệu quá ít.
- **P4: Spectral-Sequence Re-uploading VQC** ([src/spectral_vqc.py](src/spectral_vqc.py), chi tiết ở [spectral_vqc.md](spectral_vqc.md)): phổ 2 kênh `sg2ch` (SNV của phổ làm mượt và của đạo hàm bậc 1), chia thành 10 cửa sổ 200 nm, đưa lần lượt vào mạch 6 qubit (PennyLane, CPU). `vqc_reup0/1/2` là số lần nạp lại dữ liệu vào mạch. `pm_mlp` dùng cùng bộ chia phổ và lớp phân loại nhưng thay mạch bằng MLP có số tham số tương đương, làm đối chứng. Train cố định 60 epoch và lấy model ở epoch cuối; script gốc chọn epoch theo test fold nên đã bỏ.
- **Protocol đánh giá** ([src/evaluate.py](src/evaluate.py)):
  - `within`: CV phân tầng 5-fold trong từng nhóm, lặp 10 lần (DL lặp 3 lần).
  - `within_loo`: leave-one-out trong từng nhóm.
  - `pooled`: gộp 114 mẫu, phân tầng theo cả nhóm và nhãn, 5-fold, lặp 10 lần (DL lặp 3 lần).
  - `logo`: train trên 3 nhóm rồi test trên nhóm còn lại; thêm các cặp GH→Field, Field→GH, 2024→2025, 2025→2024.

## Kết quả (accuracy trung bình; bảng đầy đủ ở [results/summary.md](results/summary.md))

### 1. Trong từng nhóm, tiền xử lý tốt nhất của mỗi model

| Model | Tiền xử lý | 2024 Field | 2024 GH | 2025 Field | 2025 GH | TB |
|---|---|---|---|---|---|---|
| SpectralFormer-lite | d1 | 0.89 | 0.97 | 0.80 | 0.90 | **0.89** |
| RF | snv_d1 | 0.92 | 0.96 | 0.75 | 0.89 | 0.88 |
| ResNet1D | d1 | 0.80 | 0.94 | **0.83** | **0.94** | 0.88 |
| LogReg-ElasticNet | d1 | 0.91 | 0.98 | 0.74 | 0.86 | 0.87 |
| LightGBM | d1 | 0.84 | 0.91 | 0.82 | 0.88 | 0.86 |
| 1D-CNN (Hu) | d1 | 0.88 | **0.99** | 0.72 | 0.85 | 0.86 |
| PLS-DA | d1 | 0.85 | 0.96 | 0.67 | 0.87 | 0.84 |
| PLS-DA, LOOCV | d1 | 0.92 | 0.96 | 0.75 | 0.87 | 0.87 |
| PLS-DA | raw | 0.84 | 0.93 | 0.70 | 0.77 | 0.81 |
| **HybridSN-spectral** | d1 | 0.67 | 0.84 | 0.55 | 0.80 | 0.72 |
| *Paper gốc (PLS-DA d1)* | | | | | | *0.935–1.00* |

### 2. Gộp cả 4 nhóm (pooled)
ResNet1D d1 đạt **0.90**, SVM snv_d1 0.88, 1D-CNN / LogReg / LightGBM / SpectralFormer khoảng 0.86, PLS-DA d1 0.85, HybridSN 0.80.

### 3. Train nhóm này, test nhóm khác (logo)
Tốt nhất chỉ khoảng **0.72–0.73**, tính trung bình trên 4 nhóm bị giữ lại (RF/LightGBM raw, SpectralFormer d1). GH→Field đạt tối đa 0.75 (LogReg d1). Nhiều cặp nằm quanh 0.5, tức gần đoán ngẫu nhiên, ví dụ 2025→2024.

## Nhận xét
1. **Đạo hàm bậc 1 tốt hơn raw** ở hầu hết model khi đánh giá trong nhóm, khớp với paper.
2. **Không tái lập được 93.5–100% của paper** khi dùng nested CV. PLS-DA d1 chỉ đạt 0.67–0.96 (LOOCV: 0.75–0.96). Có thể paper báo cáo độ chính xác trên chính tập dùng để fit, hoặc chọn số thành phần trên toàn bộ dữ liệu. Cần đọc paper gốc để xác nhận.
3. **HybridSN không hợp với dữ liệu này.** Model có khoảng 0.56M tham số, trong khi mỗi lần train chỉ có 16–90 phổ, và khối 3D→2D được thiết kế để khai thác thông tin không gian, thứ dữ liệu không có. Các model chỉ-phổ gọn hơn (ResNet1D, SpectralFormer-lite, 1D-CNN) và cả model tuyến tính đơn giản đều tốt hơn rõ rệt.
4. **Vấn đề chính là lệch miền giữa nhóm/năm, không phải chọn model.** Trong cùng nhóm đạt khoảng 0.85–0.9, nhưng sang nhóm khác chỉ còn khoảng 0.5–0.75. Phổ raw khác nhau đáng kể giữa GH/Field và giữa hai năm (xem `results/figures/spectra_mean_by_class.png`). Hướng tiếp theo nên tập trung vào chuẩn hoá/thích nghi miền (domain adaptation), đặc trưng bất biến (ví dụ chỉ số red-edge), hoặc đánh giá theo leave-one-group-out.
5. **VIP** (`results/figures/vip_plsda_d1.png`, `results/vip_by_region.csv`): vùng red-edge có tỉ lệ band VIP>1 cao ở 3/4 nhóm (0.82–0.90). Vùng VIS nổi bật ở nhóm 2024, còn NIR/SWIR nổi bật ở nhóm 2025. Thứ tự vùng quan trọng không ổn định giữa các nhóm.

## Hạn chế
- Mẫu rất ít (10–23 mỗi lớp mỗi nhóm), nên độ lệch chuẩn giữa các fold là 0.1–0.24. Chênh nhau dưới khoảng 0.05 không nên coi là khác biệt thật.
- Model DL chỉ lặp 3 lần CV và chỉ chạy với d1. Siêu tham số DL không được tune; dùng cấu hình mặc định cố định.
- Kết quả `logo` mỗi trường hợp chỉ có một lần chia train/test, nên không có độ lệch chuẩn.

## P4 (VQC): kết quả

Accuracy trung bình 4 nhóm (logo: trung bình 4 lần giữ một nhóm làm test). 3 lần lặp, 60 epoch.

| Model | Tham số (lượng tử) | Trong từng nhóm | Gộp (pooled) | Train nhóm khác (logo) |
|---|---|---|---|---|
| vqc_reup1 | 391 (180) | 0.837 | 0.743 | 0.522 |
| vqc_reup2 | 571 (360) | 0.837 | 0.731 | 0.507 |
| pm_mlp (đối chứng) | 1 099 (0) | 0.756 | 0.687 | 0.548 |
| vqc_reup0 | 1 075 (132) | 0.721 | 0.691 | 0.541 |
| *Tốt nhất P1–P3: SpectralFormer d1* | | *0.891* | *0.860* | *0.721* |

- **Nạp lại dữ liệu có ích:** reup1 và reup2 hơn pm_mlp khoảng 8 điểm trong từng nhóm và 5 điểm khi gộp, dù ít tham số hơn. reup0 (không nạp lại) không hơn pm_mlp.
- **Vẫn kém P1–P3:** trong từng nhóm, VQC ngang PLS-DA d1 (0.836) nhưng thấp hơn các model mạnh nhất (0.86–0.89). Khi gộp 4 nhóm, VQC thấp hơn mọi model P1–P3 dùng d1.
- **Không chuyển được sang nhóm khác:** logo của mọi model P4 chỉ khoảng 0.50–0.55, gần mức đoán ngẫu nhiên. Các model P1–P3 dùng d1 đạt 0.57–0.72.
- Khoảng cách VQC so với pm_mlp chưa chắc có ý nghĩa thống kê, vì mỗi nhóm chỉ có 20–46 mẫu và chỉ lặp CV 3 lần.
