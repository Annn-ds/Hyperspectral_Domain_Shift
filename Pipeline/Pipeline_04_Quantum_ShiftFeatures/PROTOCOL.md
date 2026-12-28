# Giao thức Pipeline 04 (viết trước khi chạy)

Kế hoạch gốc: [PLAN.md](PLAN.md). File này giữ các mạch của kế hoạch nhưng tổ chức lại theo ba giả thuyết của bản nháp:

- **H1**: biểu diễn giữ biên độ phản xạ chuyển năm tốt hơn biểu diễn triệt tiêu biên độ.
- **H2**: đặc trưng lượng tử giữ cấu trúc phân lớp dưới dịch chuyển miền tốt hơn đặc trưng cổ điển tương ứng.
- **H3**: căn chỉnh bằng phổ đích không nhãn bù được dịch chuyển môi trường, không bù được dịch chuyển năm.

16 tác vụ gốc đã được dùng nhiều lần ở Pipeline 02 và 03. Khóa giao thức ở đây chỉ ngăn việc chọn kết quả của các mạch **mới**; nó không biến 16 tác vụ thành bằng chứng độc lập. Bằng chứng độc lập là bộ hạn hán EcoSIS, chưa từng dùng để so sánh biểu diễn hay mạch lượng tử.

## Thay đổi so với kế hoạch

| Kế hoạch | Ở đây | Lý do |
|---|---|---|
| H4.1: mạch mới hơn PQK cũ ≥ 0,12 là đạt | Chỉ là kiểm tra cơ chế. H2 đòi hỏi hơn cặp song sinh cổ điển **và** hơn chính đầu vào | Sửa một mạch hỏng về bằng đầu vào của nó không phải là đặc trưng được giữ tốt hơn |
| Q2 có/không kênh biên độ, Q4 có/không chuẩn | Dùng làm phép thử H1 bên trong mạch lượng tử | Cùng mạch, chỉ khác biên độ |
| Q4a (`QNDWT`) so với wavelet cổ điển | Chỉ dùng cho H1 | Năng lượng đo được bằng đúng năng lượng wavelet cổ điển, không có gì để so |
| Q5 với 11 đầu vào | Giữ 67 đầu vào, 480 tham số; đổi nội dung đầu vào (đạo hàm + tỷ số ↔ phổ thô gộp + PROSPECT + NIR); thay vòng CNOT bằng cổng trao đổi XY | So sánh 2 × 5 sạch, đúng số tham số của bản nháp |
| H4.3: Bures–Wasserstein, HTL | H3 = (mức tăng ở môi trường) − (mức tăng ở năm) | Đúng câu hỏi của H3. Few-shot đã làm ở Pipeline 03 |
| 3D LMA, Apple 2024–2025, Apple Drought+Heat | Không dùng | 3D LMA và Apple 2024–2025 không có nhãn lớp; Apple Drought+Heat chỉ có 12 cây, đo lặp qua các ngày |
| Mê-tric Tekeli, ETK, QFI, chiều hữu hiệu, classical shadows, trôi T1 | Bỏ; giữ sai khác hình học Huang và nhiễu shot | Mạch 6–8 qubit mô phỏng cổ điển được chính xác, nên lợi thế tính toán đã bị loại trừ; các chỉ số này không quyết định H1–H3 |

## Thiết lập cố định

Đầu vào chuẩn hóa bằng thống kê nguồn, cắt ở ±3. Đầu đọc: hồi quy logistic C = 1 như Pipeline 03 (SVM-RBF C = 1 là kiểm tra độ bền). α = 0,5 cho mọi mạch (bằng PQK cũ), β = 0,5, Ω = 1, t = 1, γ = 1. Lưới α, β ∈ {0,25; 0,5; 1} được báo cáo đầy đủ, không dùng để chọn.

- **Q1** `MonoDiff-XY` (16 chiều), bản tách rời β = 0, song sinh `sin(π/2·tanh αx)` + `tanh((xi−xj)/2)`; biến thể `Aniso+ObsSel` khi có ≥ 2 miền nguồn.
- **Q2** `U1` bất biến (26) ± kênh biên độ (27), song sinh cos/sin của hiệu + độ lệch khỏi trung bình ± cùng kênh biên độ.
- **Q3** neo 5 lá khỏe đích, 30 lần rút (thăm dò), song sinh cùng neo + khoảng cách L2.
- **Q4a** năng lượng wavelet Haar ± chuẩn phổ. **Q4b** chuỗi spin trên 8 cửa sổ phổ, đầu vào có biên độ ↔ SNV, song sinh `tanh z` + hiệu lân cận.
- **Q5** năm mạng 480 tham số (CNOT, trao đổi XY, tách rời, Fourier, MLP) × 2 đầu vào × 5 seed.
- **Chế độ B** cho bản đồ cố định: vận chuyển Bures–Wasserstein trên đặc trưng đầu ra, λ = 1. Phụ: chuẩn hóa từng miền ở đầu vào. Mạng: như Pipeline 02.

## Phép kiểm chính

Hoán vị cặp theo cây (4.000 lần), hiệu chỉnh Holm trong từng họ. "Năm" = trung bình 6 tác vụ chuyển năm, Chế độ A, hồi quy logistic.

| Họ | So sánh |
|---|---|
| H1 (4) | năm: Q2 có − không kênh biên độ; Q4a có − không chuẩn; Q4b phổ gốc − SNV; Dressed-QNN đầu vào biên độ − đạo hàm |
| H2 (4) | năm: Q1, Q2 (có kênh), Q4b, mạng trao đổi XY (đầu vào biên độ), mỗi cái − song sinh cổ điển (mạng: − MLP) |
| H3 (5) | (B−A môi trường) − (B−A năm) cho PROSPECT, Q1, Q2, Q4b, mạng trao đổi XY |

**Kết luận**

- H1 *được ủng hộ trong mạch lượng tử* nếu ≥ 3/4 hiệu dương với p_H < 0,05; *một phần* nếu ≥ 1; ngược lại *không*.
- H2 *được ủng hộ* nếu ít nhất một mạch hơn song sinh ≥ 0,02 với p_H < 0,05 **và** hơn chính đầu vào của nó; ngược lại *không*.
- H3 *được ủng hộ* nếu ≥ 3/5 hiệu dương với p_H < 0,05 và mức tăng ở môi trường dương; *một phần* nếu ≥ 1.

**Bộ hạn hán (kiểm chứng ngoài, 7 loài):** nhãn tưới/hạn, miền = loài × nơi × giai đoạn như Pipeline 03, chỉ xét cặp khác loài. Lấy hiệu trung bình theo loài đích, đổi dấu chính xác 2⁷ (p nhỏ nhất 0,016). H1: PROSPECT và phổ thô − đạo hàm bậc 1; và ba phép có/không biên độ của Q2, Q4a, Q4b. H2: Q1, Q2, Q4b − song sinh. Đây là loại stress khác và dịch chuyển khác (loài, không phải năm), nên chỉ cho biết kết luận có khái quát được không.

**Cơ chế:** dạng đóng của Eq. (1); bậc thang sửa mạch PQK cũ → mã hóa đơn điệu → tương tác hiệu → đại lượng chiral; năm dịch chuyển tổng hợp trên đặc trưng thật.

## Bổ sung: mô hình ML và DL mạnh (viết sau khi chạy các mạch lượng tử, **trước khi xem kết quả của chúng**)

Người dùng yêu cầu thêm. Mục đích là làm rõ H1–H3 có đúng ngoài mạch lượng tử hay không, không phải thi đua điểm số.

- **ML**: PLS-DA, SVM-RBF, Random Forest, XGBoost, Gaussian process, TabPFN-v2. Trừ GP (tối ưu likelihood) và TabPFN (không cần chỉnh), siêu tham số chọn bằng CV chỉ trên miền nguồn.
- **DL**: ResNet1D và SpectralFormer, cấu hình cố định của Pipeline 02/03, 3 seed.
- **Đầu vào khớp nhau**: ML nhận đúng 7 đặc trưng PROSPECT của Q1/Q2, và đúng hai vectơ 67 chiều (biên độ, đạo hàm) của các mạng 480 tham số. DL nhận phổ gộp 5 nm: phản xạ (SpectralFormer thêm 7 đặc trưng PROSPECT) ↔ đạo hàm.
- **Chế độ B**: chuẩn hóa từng miền ở đầu vào như các mạng; ResNet1D và SpectralFormer thêm căn chỉnh hiệp phương sai đã có sẵn trong hàm mất mát.
- **Phép kiểm phụ (chuyển năm, Holm trong từng họ)**: H1 = biên độ − đạo hàm của từng mô hình (8). H2 = Q1, Q2 − từng ML trên 7 đặc trưng (12); mạng trao đổi XY và Dressed-QNN − từng ML/DL trên đầu vào biên độ (16). H3 = hiệu mức tăng của từng mô hình trên đầu vào biên độ (8). Các họ này không đổi kết luận chính đã khóa; chúng cho biết kết luận đó rộng đến đâu.

## Kiểm tra hậu nghiệm (thêm **sau khi** đã xem kết quả, chỉ để thử bác bỏ hai kết quả bất ngờ)

1. Q4b hơn song sinh và hơn đầu vào khi chuyển năm. Thử: tắt liên kết giữa các qubit (β = 0, tính được bằng tay trên từng qubit); đa thức bậc 2; đặc trưng Fourier ngẫu nhiên 30 chiều (20 seed); cùng đầu vào 8 cửa sổ cho SVM; lặp lại trên bộ hạn hán.
2. SpectralFormer + đạo hàm đạt AUC chuyển năm cao ở Chế độ B. Thử: 10 seed, xem từng seed và từng tác vụ.
3. (Sau khi 10 seed xác nhận mục 2.) Đảo nhãn đích để chắc chắn dự báo không đổi; tách phần tăng do chuẩn hóa từng miền và phần do hàm mất mát căn chỉnh; đổi tỷ lệ nhiễm của lô đích không nhãn.

## Phần 2 (viết trước khi chạy): tiền xử lý, không gian biểu diễn, hình dạng đặc trưng

**Tiền xử lý.** (a) Kiểm tra dữ liệu thô: đơn vị, giá trị thiếu, ngoài [0, 1], bước nhảy đầu dò, nhiễu, phổ lạc loài. (b) Kiểm tra đầu vào ngay trước khi tính đặc trưng: trung bình, SD, phần bị cắt ở ±3, đặc trưng PROSPECT chạm biên, và phép thử "đổi phổ đích thì đặc trưng nguồn không đổi". (c) Đổi từng bước tiền xử lý và báo cáo **mọi** cấu hình; không dùng AUC đích để chọn lại cấu hình của các phép kiểm chính.

**Không gian biểu diễn.** Không dùng đầu đọc huấn luyện, chỉ dùng hình học: với mỗi cây đích, điểm số = tỷ lệ cây nhiễm trong k = 5 cây nguồn gần nhất (khoảng cách Euclid trên đặc trưng chuẩn hóa bằng nguồn, có trọng số 1/khoảng cách). AUC của điểm số này cho biết đa tạp hai lớp ở đích có nằm cạnh đúng lớp ở nguồn không. k = 3, 9 và khoảng cách trắc địa (đồ thị láng giềng) là kiểm tra độ bền. Mô tả thêm: khoảng cách miền (energy distance chuẩn hóa), tỷ số khoảng cách cùng lớp/khác lớp giữa hai miền (< 1 là tốt), silhouette theo lớp ở đích, số chiều nội tại (TwoNN).

Phép kiểm (hoán vị cặp theo cây, Holm trong từng họ, chuyển năm, Chế độ A):

- **H1 (5)**: phổ thô − đạo hàm; PROSPECT − đạo hàm; Q2 có − không biên độ; Q4b phản xạ − SNV; latent Dressed-QNN biên độ − đạo hàm.
- **H2 (5)**: Q1 − song sinh; Q2 − song sinh; Q4b − song sinh; Q4b − Q4b không liên kết; latent Dressed-QNN − MLP (đầu vào biên độ).
- **H3 (5)**: (B−A môi trường) − (B−A năm) cho PROSPECT, Q1, Q4b (chuẩn hóa từng miền), latent Dressed-QNN và SpectralFormer (đạo hàm).

Đây vẫn là 16 tác vụ cũ, nên phần này kiểm tra tính nhất quán của kết luận bằng một phép đo khác, không phải bằng chứng độc lập.

**Hậu nghiệm cho phần 2** (thêm sau khi thấy chuẩn hóa một SD chung cho AUC chuyển năm cao hơn z-score từng kênh): lặp lại với C từ 10⁻³ đến 10³ để tách thang đo khỏi độ mạnh điều chuẩn; áp dụng cùng cách chuẩn hóa cho các biểu diễn triệt tiêu biên độ; chọn C chỉ bằng CV trên nguồn; lặp lại trên bộ hạn hán.
Kết quả của lưới trên cho thấy C mới là yếu tố chính, nên thêm một phép so sánh cuối: mọi bản đồ (kể cả mạch lượng tử và song sinh) trên cùng lưới C, kiểm định ở C = 0,01.
