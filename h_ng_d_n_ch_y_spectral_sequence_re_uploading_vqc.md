# Spectral-Sequence Re-uploading VQC Benchmark (VNIR 270-Band UAV)

Kho mã nguồn thực nghiệm mô hình **Spectral-Sequence Re-uploading VQC** cho bài toán phân loại 17 giống nho trên ảnh siêu phổ UAV theo thiết lập **Plot-Wise Split** (chống rò rỉ không gian tuyệt đối giữa tập huấn luyện và kiểm thử).

Pipeline được căn chỉnh trực tiếp cho phổ gốc **VNIR 270 band (399.9–1000.9 nm, bước sóng ~2.23 nm)**, chia chẵn thành **10 cửa sổ phổ** (27 band $\approx 60.3\text{ nm}$/cửa sổ) và so sánh công bằng với các baseline cổ điển lẫn học sâu 1D.

---

## 1. Cài đặt môi trường

Yêu cầu Python $\ge 3.9$. Cài đặt các thư viện cần thiết bằng lệnh:

```bash
pip install numpy pandas scipy scikit-learn matplotlib torch pennylane xgboost
```

> **Lưu ý:** Nếu máy có GPU NVIDIA, hãy cài đặt phiên bản `torch` hỗ trợ CUDA tương ứng để tăng tốc các mô hình học sâu 1D. Riêng mô phỏng mạch lượng tử (`default.qubit`) chạy tốt trên cả CPU và GPU.

---

## 2. Chuẩn bị dữ liệu đầu vào

Script hỗ trợ 2 định dạng tệp dữ liệu đã trích xuất phổ cấp điểm ảnh (đã lọc tán lá bằng NDVI):

### Định dạng A: Tệp `.npz` (Khuyên dùng)
Chứa 3 mảng NumPy với các khóa (keys) tương ứng:
* `X`: mảng 2D kích thước `(N, 270)` kiểu `float32` (phổ phản xạ 270 band).
* `y`: mảng 1D kích thước `(N,)` chứa nhãn giống nho (số nguyên hoặc chuỗi).
* `plot_ids`: mảng 1D kích thước `(N,)` chứa mã định danh lô/hàng nho dùng để chia tập **plot-wise**.

### Định dạng B: Tệp `.csv`
* Gồm **270 cột phổ**, 1 cột nhãn giống nho (mặc định `label`) và 1 cột mã lô (mặc định `plot_id`).
* Nếu có các cột phụ không phải đặc trưng phổ (ví dụ `x_coord`, `y_coord`, `ndvi`), truyền qua tham số `--ignore-cols`.

---

## 3. Hướng dẫn chạy lệnh

### 3.1. Chạy thử nhanh (Chế độ `--demo`)
Kiểm tra toàn bộ pipeline trên dữ liệu VNIR 270-band mô phỏng (17 giống nho có dịch chuyển miền theo lô):

```bash
python spectral_vqc_benchmark.py --demo --n-folds 3 --epochs 20 --reup-list 0 1 2
```

### 3.2. Chạy trên dữ liệu thật dạng `.npz`
```bash
python spectral_vqc_benchmark.py \
  --data-path mateus_270bands.npz \
  --n-folds 5 \
  --max-per-plot 300 \
  --n-windows 10 \
  --n-qubits 6 \
  --reup-list 0 1 2 \
  --epochs 40 \
  --batch-size 64 \
  --out-dir results_mateus_plotwise
```

### 3.3. Chạy trên dữ liệu thật dạng `.csv`
```bash
python spectral_vqc_benchmark.py \
  --data-path mateus_270bands.csv \
  --label-col variety \
  --plot-col plot_id \
  --ignore-cols x_coord,y_coord,ndvi \
  --n-folds 5 \
  --max-per-plot 300 \
  --reup-list 0 1 2 \
  --epochs 40 \
  --out-dir results_mateus_plotwise
```

### 3.4. Chạy riêng Ablation cho VQC (Bỏ qua các baseline)
Khi đã có kết quả baseline và chỉ muốn tinh chỉnh số lần re-upload (ví dụ thử thêm `3` lượt) hoặc số cửa sổ phổ (`15` cửa sổ $\times 18$ band):

```bash
python spectral_vqc_benchmark.py \
  --data-path mateus_270bands.npz \
  --skip-classical \
  --skip-dl \
  --n-windows 10 \
  --reup-list 0 1 2 3 \
  --epochs 50 \
  --out-dir results_vqc_ablation
```

---

## 4. Bảng tham số dòng lệnh (CLI Arguments)

| Tham số | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--data-path` | `None` | Đường dẫn tới tệp dữ liệu `.npz` hoặc `.csv`. |
| `--demo` | `False` | Chạy dữ liệu mô phỏng VNIR 270 band (17 lớp) để kiểm thử pipeline. |
| `--label-col` | `label` | Tên cột nhãn lớp (chỉ dùng cho `.csv`). |
| `--plot-col` | `plot_id` | Tên cột mã lô để chia plot-wise (chỉ dùng cho `.csv`). |
| `--ignore-cols` | `""` | Danh sách cột không phải phổ cần bỏ qua, cách nhau bằng dấu phẩy (cho `.csv`). |
| `--n-folds` | `4` | Số fold chia theo `StratifiedGroupKFold` / `GroupKFold` (0 lô trùng giữa train/test). |
| `--max-per-plot` | `None` | Giới hạn số pixel lấy mẫu cân bằng trên mỗi lô (khuyên dùng `200`–`500` để tối ưu tốc độ mô phỏng lượng tử). |
| `--sg-window` | `11` | Kích thước cửa sổ lọc Savitzky-Golay (số lẻ, `11` band $\approx 24.5\text{ nm}$). |
| `--n-windows` | `10` | Số cửa sổ phổ $T$ (`10` cửa sổ $\Rightarrow 27$ band/cửa sổ cho phổ 270 band). |
| `--n-qubits` | `6` | Số qubit của mạch VQC (đo $\langle Z_i \rangle, \langle X_i \rangle$ tạo vector $12$ chiều). |
| `--reup-list` | `0 1 2` | Các chế độ re-upload cần chạy: `0` (NoReup), `1` (quét xuôi 1 lượt), `2` (quét hai chiều 2 lượt), `3` (3 lượt). |
| `--epochs` | `30` | Số epoch huấn luyện cho các mô hình PyTorch và VQC. |
| `--batch-size` | `64` | Kích thước mini-batch. |
| `--lr` | `3e-3` | Tốc độ học cho AdamW (kèm lịch Cosine Annealing). |
| `--device` | `auto` | Thiết bị chạy PyTorch (`auto`, `cpu`, `cuda`). |
| `--skip-classical` | `False` | Bỏ qua nhóm baseline cổ điển (PLS-DA, RF, RBF-SVM, XGBoost). |
| `--skip-dl` | `False` | Bỏ qua nhóm baseline học sâu 1D (1D-CNN, BiGRU, ParamMatched-MLP). |
| `--out-dir` | `results_spectral_vqc` | Thư mục lưu bảng kết quả, ma trận nhầm lẫn và biểu đồ. |
| `--seed` | `42` | Hạt giống ngẫu nhiên đảm bảo tái lập kết quả. |

---

## 5. Kết quả đầu ra

Sau khi chạy xong, thư mục `--out-dir` sẽ tự động chứa các tệp sau:

```text
results_spectral_vqc/
├── benchmark_results_summary.csv   # Bảng tổng hợp Mean +/- Std (OA, AA, Macro-F1, Kappa, Time, Params)
├── benchmark_fold_details.csv      # Kết quả chi tiết theo từng fold của mọi mô hình
├── benchmark_comparison.png        # Biểu đồ cột so sánh OA, Macro-F1 và Kappa giữa các mô hình
├── training_curves_vqc.png         # Biểu đồ Loss và Validation Macro-F1 so sánh NoReup vs Reup1 vs Reup2
└── cm_<ModelName>.csv              # Ma trận nhầm lẫn tổng hợp trên tất cả các fold cho từng mô hình
```