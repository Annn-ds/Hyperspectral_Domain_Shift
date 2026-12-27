# P4 — Spectral-Sequence Re-uploading VQC (phổ ASD, Orobanche minor)

Pipeline thứ tư của bộ baseline. Code nằm ở [src/spectral_vqc.py](src/spectral_vqc.py) và chạy qua [run_baselines.py](run_baselines.py), nên dùng chung dữ liệu, cách chia fold và định dạng kết quả với P1–P3.

Bản này chỉnh từ `spectral_vqc_benchmark.py` và file hướng dẫn đi kèm (hai file gốc vẫn để nguyên ở thư mục gốc dự án). Bản gốc viết cho bài toán phân loại 17 giống nho trên ảnh UAV VNIR 270 band, chia theo lô.

## 1. Những gì đã thay đổi so với bản gốc

| Mục | Bản gốc | P4 trong dự án này |
|---|---|---|
| Dữ liệu | Pixel UAV, VNIR 270 band, 400–1000 nm, file `.npz`/`.csv` | 114 phổ ASD, 350–2500 nm, đọc bằng `src/data.py` từ `Data/raw/*.xlsx` |
| Nhãn | 17 giống nho | 2 lớp: healthy / parasitized |
| Tiền xử lý | SG cửa sổ 11 band (~24.5 nm), SNV, 2 kênh | SG cửa sổ 25 nm (dữ liệu 1 nm/band), SNV từng kênh, cắt 400–2400 nm, gộp 5 nm → đầu vào (2, 400) |
| Cửa sổ phổ | T = 10 × 27 band (~60 nm) | T = 10 × 40 band (200 nm) |
| Cách chia | Plot-wise `StratifiedGroupKFold` | Protocol chung: `within`, `pooled`, `logo` |
| Baseline đi kèm | PLS-DA, RF, SVM, XGBoost, 1D-CNN, BiGRU, ParamMatched-MLP | Bỏ hết, vì P1–P3 đã có; chỉ giữ ParamMatched-MLP làm đối chứng |
| Chọn epoch | **Lấy epoch có F1 cao nhất trên tập test** | Train cố định số epoch, đánh giá model ở epoch cuối |
| Batch / epoch | 64 / 30–40 | 16 / 60 (mỗi fold chỉ có 16–91 mẫu train) |
| Thiết bị | GPU nếu có | CPU (mạch 6 qubit chạy trên CPU nhanh hơn GPU khoảng 2 lần) |

> **Lỗi đã sửa.** Hàm `train_and_eval_torch_model` gốc lưu `best_preds` theo `val_f1` tính trên test fold. Như vậy là chọn model bằng chính tập test, và kết quả sẽ cao hơn thực tế. P4 bỏ bước này.

Cửa sổ phổ (400 band, 5 nm):

| Token | Khoảng (nm) | Nội dung chính |
|---|---|---|
| W0 | 400–600 | Xanh lam, xanh lá (sắc tố) |
| W1 | 600–800 | Đỏ (hấp thụ chlorophyll) và red-edge |
| W2–W3 | 800–1200 | NIR plateau |
| W4 | 1200–1400 | Cuối NIR, đầu dải hấp thụ nước 1400 |
| W5–W6 | 1400–1800 | SWIR1, nước |
| W7 | 1800–2000 | Dải hấp thụ nước 1900 |
| W8–W9 | 2000–2400 | SWIR2 (cellulose, protein, lignin) |

## 2. Các model

| Tên trong `run_baselines.py` | Mô tả | Tham số (tổng / lượng tử) |
|---|---|---|
| `pm_mlp` | Đối chứng: cùng tokenizer và cosine head, thay mạch lượng tử bằng MLP 2 lớp | 1.099 / 0 |
| `vqc_reup0` | Nén 10 token thành một vector, nạp vào mạch 1 lần, sau đó 10 lớp biến phân | 1.075 / 132 |
| `vqc_reup1` | Quét tuần tự 10 cửa sổ 400→2400 nm, mỗi cửa sổ: nạp dữ liệu (RY/RZ) + lớp biến phân + CNOT vòng | 391 / 180 |
| `vqc_reup2` | Quét 2 lượt: 400→2400 nm rồi 2400→400 nm, độ sâu 20 lớp | 571 / 360 |

Mạch dùng 6 qubit trên `default.qubit` của PennyLane, đầu ra là ⟨Z_i⟩ và ⟨X_i⟩ (12 đặc trưng), qua cosine head. Hàm mất mát là cross-entropy có trọng số lớp và label smoothing 0.05. Tối ưu bằng AdamW, lr 3e-3, cosine annealing, cắt gradient ở 2.

## 3. Cài đặt

```bash
C:\Users\Admin\anaconda3\envs\plantgpu\python.exe -m pip install pennylane   # đã cài: 0.42.3
```

## 4. Chạy

Chạy trong thư mục `Pipeline/Pipeline_01_Spectral_Baselines/`:

```bash
# cả 4 model P4, 3 protocol (khoảng 3 giờ nếu chạy tuần tự trên CPU)
python run_baselines.py --protocol within,pooled,logo --models vqc --preproc sg2ch --repeats 3 --epochs 60

# chạy song song từng model (mỗi tiến trình 4 luồng)
OMP_NUM_THREADS=4 python -u run_baselines.py --protocol within,pooled,logo --models vqc_reup2 --preproc sg2ch --repeats 3 --epochs 60

# gộp kết quả với P1–P3
python run_baselines.py --summarize
```

Kết quả từng fold nằm ở `results/folds/<protocol>__<model>__sg2ch.csv`. Bảng tổng hợp ở `results/summary_*.csv` và `results/summary.md`. Log chạy ở `results/log_p4_<model>.txt`.

## 5. Lưu ý khi so sánh với P1–P3

- P4 dùng tiền xử lý riêng (`sg2ch`, 2 kênh) chứ không dùng `d1`. Vì vậy so P4 với P1–P3 là so cả pipeline (tiền xử lý + model), không chỉ model.
- Phép so sánh đúng để đánh giá phần lượng tử là **`vqc_reup*` với `pm_mlp`**, vì hai bên chỉ khác nhau ở lõi lượng tử.
- Giống P3, phần `within` và `pooled` chỉ lặp CV 3 lần; độ lệch chuẩn giữa các fold khoảng 0.1–0.2 nên chênh nhau dưới khoảng 0.05 không có ý nghĩa.
