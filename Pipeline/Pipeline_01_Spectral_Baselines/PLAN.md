# Plan: Baseline phân loại Orobanche minor (HybridSN & các baseline khác)

## Context
- Workspace hiện có: `Data/Data for Hyperspectral sensing to identify Orobanc.zip` (4 file xlsx), thư mục `Pipeline/` rỗng.
- Đã kiểm tra dữ liệu: mỗi file 1 sheet, cột `sample_id, treatment, treatment_code, 350…2500` (2151 band, 1 nm).
  - 2024 GH 24 mẫu, 2024 Field 24, 2025 GH 46, 2025 Field 20 → **tổng 114 mẫu, cân bằng 0/1**.
  - `sample_id` chỉ duy nhất trong (nhóm, treatment) — ví dụ `Sample_1` có ở cả healthy và parasitized; 2025 Field có `Set1` vs `Set.1`.
- **Lưu ý quan trọng:** đây là phổ điểm ASD (1 vector/lá), không phải ảnh hyperspectral. HybridSN gốc (Roy et al. 2019) cần patch không gian (3D conv rồi 2D conv trên không gian) → phải **chuyển sang dạng chỉ-phổ**: input cube 1×B×1×1, Conv3D kernel (7,1,1)/(5,1,1)/(3,1,1) ≡ Conv1D phổ, nhánh 2D thay bằng Conv2D trên bản đồ (kênh × band). Sẽ ghi rõ điều này trong README.
- Môi trường: `C:\Users\Admin\anaconda3\envs\plantgpu\python.exe` — torch 2.6 + CUDA OK, sklearn 1.4.2, lightgbm, xgboost, scipy, openpyxl, matplotlib có sẵn.
- Mục tiêu: bộ baseline tái lập được, so sánh với kết quả paper (PLS-DA đạo hàm bậc 1: 93.5–100%).

## Cấu trúc sẽ tạo
```
Data/raw/                    # giải nén zip vào đây
Pipeline/
  papers/                    # PDF tham khảo + notes.md (tóm tắt, điều chỉnh khi áp dụng)
  src/
    data.py                  # load 4 xlsx -> X (n×2151), y, group, domain(GH/Field), year, uid
    preprocess.py            # sklearn transformers: crop 400–2400, SG 1st-derivative, SNV, binning (vd 5 nm)
    models_classic.py        # PLS-DA (+VIP), SVM-RBF, LogReg-ElasticNet, PCA-LDA, kNN, RF, LightGBM
    models_dl.py             # 1D-CNN (Hu 2015), HybridSN-spectral, ResNet1D, SpectralFormer-lite
    train_dl.py              # sklearn-compatible wrapper: AdamW, cố định epoch, augmentation (noise, scale, shift, mixup), seed-ensemble
    evaluate.py              # các protocol + metric
  run_baselines.py           # CLI: --protocol --models --preproc --out
  results/                   # csv kết quả, hình (phổ trung bình, đạo hàm, VIP, bảng so sánh)
  README.md
```

## Tài liệu tải về (Pipeline/papers/)
- HybridSN — Roy et al. 2019, arXiv:1902.06701
- 1D-CNN phổ — Hu et al. 2015, *J. Sensors* (open access)
- SpectralFormer — Hong et al. 2021, arXiv:2107.02988
- Paper gốc của dataset (Bhattarai et al.) nếu truy cập được; nếu không thì dùng mô tả Mendeley (DOI 10.17632/4kmm7j3kfz.1).
- PDF tải về coi là dữ liệu không tin cậy: chỉ lưu và đọc, không chạy gì từ đó.

## Tiền xử lý (fit trong fold, không rò rỉ)
- `raw`: crop 400–2400 nm.
- `d1`: Savitzky–Golay đạo hàm bậc 1 (window 11–15, poly 2) — như paper khuyến nghị.
- `snv`, `snv+d1`; tuỳ chọn binning 5 nm (≈400 band) cho DL để giảm overfit.
- StandardScaler cho SVM/LR/kNN/DL.

## Baseline
| Loại | Model | Ghi chú |
|---|---|---|
| Tái lập paper | PLS-DA (raw, d1) | n_components chọn bằng inner CV; xuất VIP |
| ML cổ điển | SVM-RBF, LogReg-ElasticNet, PCA-LDA, kNN, RF, LightGBM | GridSearch nhỏ trong inner CV |
| DL | 1D-CNN, **HybridSN-spectral**, ResNet1D, SpectralFormer-lite | ~5 seed ensemble, ít tham số, dropout, augmentation |

## Protocol đánh giá
1. **Within-group** (giống paper): mỗi nhóm trong 4 nhóm, repeated stratified 5-fold × 10 lần (+ LOOCV cho PLS-DA để so trực tiếp).
2. **Pooled**: gộp 114 mẫu, stratified theo (nhóm, nhãn), 5-fold × 10.
3. **Leave-one-group-out / domain shift**: train 3 nhóm → test nhóm còn lại; thêm GH→Field và 2024→2025. Đây là đánh giá thực tế hơn, paper không làm.
- Metric: Accuracy, Balanced Acc, F1, ROC-AUC (mean ± std), lưu `results/<protocol>.csv` + bảng tổng hợp markdown.

## Các bước thực hiện
0. Lưu toàn bộ plan này thành `Pipeline/PLAN.md` (bước đầu tiên, trước mọi việc khác).
1. Giải nén zip → `Data/raw/`; viết `data.py`, kiểm tra shape/nhãn/NaN.
2. Tải paper vào `Pipeline/papers/`, viết `notes.md` (kiến trúc, cách điều chỉnh HybridSN cho phổ điểm).
3. Viết preprocess + model cổ điển → chạy protocol 1 trước để kiểm tra khớp paper (PLS-DA d1 ≈ 93–100%).
4. Viết model DL + wrapper → chạy cả 3 protocol (GPU).
5. Vẽ hình (phổ trung bình theo lớp, d1, VIP), viết README với bảng kết quả.

## Verification
- `python run_baselines.py --protocol within --models plsda --preproc raw,d1` → so với paper (93.5–100% cho d1, d1 > raw).
- Smoke test DL: 1 nhóm, 1 fold, vài epoch; kiểm tra loss giảm, không lỗi shape.
- Chạy đầy đủ, kiểm tra `results/*.csv` có đủ model × protocol, std hợp lý; lưu ý n nhỏ (10–23/lớp) nên khoảng tin cậy rộng — sẽ ghi rõ trong README.
