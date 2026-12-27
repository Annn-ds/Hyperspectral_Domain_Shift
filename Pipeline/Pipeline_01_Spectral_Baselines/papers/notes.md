# Ghi chú tài liệu tham khảo

| File | Paper | Dùng cho |
|---|---|---|
| `HybridSN_Roy2019_arXiv1902.06701.pdf` | Roy, Krishna, Dubey, Chaudhuri. *HybridSN: Exploring 3-D–2-D CNN Feature Hierarchy for Hyperspectral Image Classification*. IEEE GRSL 2020. arXiv:1902.06701 | `hybridsn` |
| `SpectralFormer_Hong2021_arXiv2107.02988.pdf` | Hong et al. *SpectralFormer: Rethinking Hyperspectral Image Classification with Transformers*. IEEE TGRS 2022. arXiv:2107.02988 | `spectralformer` |
| (không tải được: Hindawi/Wiley chặn tải tự động) | Hu, Huang, Wei, Zhang, Li. *Deep Convolutional Neural Networks for Hyperspectral Image Classification*. J. Sensors 2015, 258619. https://doi.org/10.1155/2015/258619 | `cnn1d_hu` |
| (dataset) | Bhattarai et al. *Data for: Hyperspectral sensing to identify Orobanche minor parasitism in red clover*. Mendeley Data, DOI 10.17632/4kmm7j3kfz.1 | PLS-DA + đạo hàm bậc 1 + VIP |

## Khác biệt chính: dữ liệu là phổ điểm, không phải ảnh
Dataset là phổ ASD FieldSpec 4 (350–2500 nm, 1 nm, mỗi lá 1 vector). Không có chiều không gian, nên mọi model HSI dựa trên patch phải chuyển sang dạng **chỉ-phổ**.

### HybridSN (gốc)
- Input: patch S×S×B sau PCA (S=25, B=30 trên Indian Pines).
- Conv3D 8@3×3×7 → 16@3×3×5 → 32@3×3×3 (ReLU) → reshape (S', S', 32·B') → Conv2D 64@3×3 → Flatten → FC256 → Dropout 0.4 → FC128 → Dropout 0.4 → Softmax.
- Adam lr 1e-3, 100 epoch, batch 256.

### HybridSN-spectral (bản dùng ở đây, `src/models_dl.py`)
- Input 1×B×1×1 (B = 400 band sau khi gộp 5 nm, không dùng PCA).
- Conv3D kernel (7,1,1)/(5,1,1)/(3,1,1) với 8/16/32 kênh, giữ đúng số tầng và độ rộng phổ của kernel.
- Không còn mặt phẳng không gian cho Conv2D → Conv2D 64@3×3 chạy trên mặt phẳng (kênh × band) của output 3D.
- AdaptiveAvgPool về 4×8 trước FC256/FC128 (dropout 0.4), để số tham số khoảng 0.56M thay vì hàng chục triệu.
- Huấn luyện: AdamW, cosine LR, 150 epoch, có augmentation (nhiễu, gain/offset, mixup) và ensemble 3 seed.

### 1D-CNN (Hu 2015)
Conv1D (20 map, kernel ≈ B/9) → MaxPool (để còn khoảng 30–40 điểm) → FC100 → out, kích hoạt tanh. Bản gốc vốn đã là model chỉ-phổ, nên không phải sửa.

### SpectralFormer (bản rút gọn)
Bản pixel-wise của paper: group-wise spectral embedding (mỗi token gồm 10 band cạnh nhau cộng 1 nhóm láng giềng mỗi bên), CLS token, 4 lớp Transformer (dim 64), cross-layer adaptive fusion (CAF) giữa lớp l-2 và l.

## Tiền xử lý theo paper dataset
- Bỏ <400 nm và >2400 nm (nhiễu thiết bị).
- Lấy đạo hàm bậc 1 trước khi chạy PLS. Ở đây dùng Savitzky–Golay, cửa sổ 15, bậc 2, tính trên toàn dải trước khi cắt.
- Lưu ý: ASD có điểm nối detector ở khoảng 1000 nm và 1800 nm, nên có thể xuất hiện gai trên phổ đạo hàm tại đó.
