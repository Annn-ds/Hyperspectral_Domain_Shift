# Pipeline 04: kiểm định lại H1, H2, H3 bằng mạch lượng tử được thiết kế cho dịch chuyển miền và mô hình ML/DL mạnh

Kế hoạch gốc: [PLAN.md](PLAN.md). Giao thức, thay đổi so với kế hoạch và phần hậu nghiệm: [PROTOCOL.md](PROTOCOL.md) (mã băm hai phiên bản đầu ở `results/runs/protocol_sha256.txt`). Mã dùng lại `src/` của Pipeline 02 và 03, nên ba thư mục phải nằm cạnh nhau.

## Kết luận

| Giả thuyết | Theo quy tắc đã khóa | Đọc kết quả thế nào |
|---|---|---|
| **H1** giữ biên độ thì chuyển năm tốt hơn | Một phần (2/4 phép kiểm đạt) | Đúng với Q4b, Q2, SVM, Gaussian process. Không thấy ở XGBoost, ResNet1D, SpectralFormer và các mạng 480 tham số. PROSPECT vẫn hơn mọi biểu diễn triệt tiêu biên độ khi điều chuẩn mạnh; phổ thô thì không (phần 2) |
| **H2** đặc trưng lượng tử được giữ tốt hơn | **Đạt** (Q4b hơn song sinh và hơn đầu vào) | **Không có lợi thế so với mô hình cổ điển đơn giản**: hồi quy logistic điều chuẩn mạnh trên PROSPECT đạt 0,807, Q4b 0,802 ở cùng C. Liên kết giữa các qubit có ích hay không tùy đầu đọc: 0,787 so với 0,771 ở C = 1 (p = 0,17), 0,802 so với 0,739 ở C = 0,01 (p Holm 0,002). Bộ hạn hán không lặp lại |
| **H3** phổ đích không nhãn bù môi trường, không bù năm | Một phần (1/5) | Phụ thuộc biểu diễn. Với đầu vào đạo hàm: môi trường 0,79 → 0,84, năm 0,62 → 0,57. Với đầu vào biên độ gần như không đổi. SpectralFormer là phản ví dụ |

AUC chuyển năm, Chế độ A trừ khi ghi khác:

| Mô hình | Đầu vào | AUC |
|---|---|---|
| **SpectralFormer, Chế độ B** (hậu nghiệm) | đạo hàm | **0,826** |
| Hồi quy logistic, C = 0,01 (hậu nghiệm) | PROSPECT | 0,807 |
| Q4b chuỗi spin, C = 0,01 (hậu nghiệm) | 8 cửa sổ phổ | 0,802 |
| Q4b chuỗi spin | 8 cửa sổ phổ | 0,787 |
| Q4b không liên kết (cổ điển, hậu nghiệm) | 8 cửa sổ phổ | 0,771 |
| SVM-RBF, C = 1 | 8 cửa sổ phổ | 0,742 |
| Q1 `MonoDiff-XY` | PROSPECT | 0,727 |
| Hồi quy logistic, C chọn bằng CV trên nguồn (hậu nghiệm) | PROSPECT | 0,757 |
| Hồi quy logistic, C = 1 | PROSPECT | 0,716 |
| SVM-RBF chỉnh trên nguồn | 67 biến biên độ | 0,697 |
| Random Forest / PLS-DA / TabPFN-v2 / XGBoost | PROSPECT | 0,669 / 0,683 / 0,635 / 0,613 |
| Dressed-QNN / mạng trao đổi XY | 67 biến biên độ | 0,650 / 0,623 |
| Q2 đồng biến U(1) + biên độ | PROSPECT | 0,626 |
| PQK của bản nháp | PROSPECT | 0,534 |

## H1: biên độ

| So sánh (chuyển năm) | Có | Không | Hiệu [KTC 95 %] | p Holm |
|---|---|---|---|---|
| Q4b: phản xạ − SNV | 0,787 | 0,603 | +0,184 [0,08; 0,28] | 0,001 |
| Q2: có − không kênh biên độ | 0,626 | 0,569 | +0,057 [0,01; 0,10] | 0,008 |
| Q4a: có − không chuẩn phổ | 0,638 | 0,606 | +0,032 [−0,01; 0,07] | 0,21 |
| Dressed-QNN: biên độ − đạo hàm | 0,650 | 0,663 | −0,012 [−0,10; 0,07] | 0,78 |

Trong 8 mô hình ML/DL, 5 mô hình có hiệu dương; 2 còn ý nghĩa sau Holm (SVM +0,170; Gaussian process +0,094). Trên bộ hạn hán (chuyển giữa 7 loài) không có lợi thế nào của biên độ: mọi bản đồ ở đó chỉ đạt 0,48–0,58.

## H2: đặc trưng lượng tử

- **Eq. (1) hỏng do cách mã hóa, đã kiểm chứng.** Dạng đóng khớp mô phỏng tới 8 × 10⁻¹⁶. Sửa từng bước: 0,534 → 0,608 (mã hóa đơn điệu) → 0,731 (thay tích bằng hiệu); đọc đại lượng lẻ và chiral giữ 0,727 nhưng đưa độ đồng nhất dấu lên 90 % (PQK cũ 52 %). Khi cộng +2 SD vào đặc trưng thật, PQK rơi từ 0,84 xuống 0,37, còn PROSPECT + logistic 0,91 → 0,88.
- **Sửa xong thì về bằng đầu vào.** Q1 so với PROSPECT: +0,011 (p = 0,67). Q2 thấp hơn đầu vào 0,090 (p Holm 0,022): bất biến U(1) xóa luôn tín hiệu chung.
- **Q1 và Q4b hơn song sinh cổ điển** (+0,094 và +0,157, cùng p Holm 0,012), nhưng song sinh do kế hoạch đặt ra là đối thủ yếu: thấp hơn cả đầu vào của nó.
- **Q4b ở C = 1 gần như không cần vướng víu** (hậu nghiệm): 0,771 so với 0,787, p = 0,17. *Đính chính: ở C = 0,01 điều này không còn đúng, xem phần 2.* Phần có ích là tích của các kỳ vọng từng qubit; bỏ các tích này thì còn 0,598. Đổi đầu đọc sang SVM, Q4b chỉ còn 0,661, thấp hơn SVM trên chính 8 cửa sổ (0,742).
- Trên cả 16 tác vụ, không hiệu nào giữa mạch và song sinh có ý nghĩa.
- So với ML/DL mạnh cùng đầu vào: Q1 cao hơn cả 6 mô hình ML nhưng không hiệu nào qua Holm (sát nhất: XGBoost, 0,054). Mạng trao đổi XY **thua** SVM (−0,074, p Holm 0,012).

## H3: phổ đích không nhãn

- Vận chuyển Bures–Wasserstein trên bản đồ cố định: không bản đồ nào vừa tăng ở môi trường vừa có hiệu có ý nghĩa. Hiệu dương duy nhất qua Holm (Q4b, +0,091) là vì **năm bị giảm** 0,088, không phải vì môi trường tăng (+0,003).
- Đầu vào đạo hàm (hậu nghiệm, 13 mô hình): 5 hiệu còn ý nghĩa sau Holm (Dressed-QNN, Separable, MLP, XGBoost, ResNet1D), đều đúng chiều H3.
- **Phản ví dụ:** SpectralFormer + đạo hàm tăng chuyển năm từ 0,673 lên 0,826. Ổn định qua 10 seed (0,77–0,85), không rò nhãn (đảo nhãn đích, dự báo trùng tuyệt đối ở cả 6 tác vụ). Phần lớn mức tăng đến từ hàm mất mát căn chỉnh (0,825 khi chỉ có nó; 0,737 khi chỉ chuẩn hóa từng miền). Lô đích chỉ 20 % cây nhiễm thì còn 0,778. Đây là kết quả tốt nhất trong 26 tổ hợp mô hình × đầu vào nên có thiên lệch chọn; bản SpectralFormer của Pipeline 03 với đầu vào khác không có mức tăng này (0,659 → 0,613).

## Neo 5 lá khỏe (Q3, thăm dò) và nhiễu đo

Chuyển năm: Q3 AUC 0,802, song sinh cổ điển 0,788, PROSPECT không neo 0,752; độ chính xác cân bằng 0,752 / 0,730 / 0,647. Neo có ích, mạch thì không rõ. Q1 với 1.000 lần đo mỗi mạch: AUC chuyển năm 0,731 so với 0,727 khi tính chính xác.

## Phần 2: tiền xử lý, không gian biểu diễn, hình dạng đặc trưng

### Tiền xử lý trước khi tính đặc trưng

**Dữ liệu thô sạch**: không thiếu, không trùng, 1.641 kênh nằm trong 0,03–0,72, không có phổ lạc loài (ngưỡng 5 MAD), không đặc trưng PROSPECT nào chạm biên. Bước nhảy đầu dò tại 1000 nm năm 2025 lớn hơn 2024 khoảng 2–3 lần và nhiễu cũng cao hơn; bước nhảy đã được sửa trước khi tính đặc trưng.

**Chuẩn hóa đúng và không rò rỉ**: trung bình 0, SD 1 trên nguồn; đổi phổ đích thì đặc trưng nguồn không đổi. Phổ đích lệch trung bình khoảng 1,1 SD khi chuyển năm. Cắt ở ±3 chạm 3 % giá trị PROSPECT, 7 % phổ thô, 13 % đầu vào của mạng, nhưng bỏ cắt không đổi AUC (tối đa 0,01).

**Điểm chưa ổn là độ mạnh điều chuẩn của đầu đọc** (hậu nghiệm, báo cáo cả lưới C). C = 1 quá yếu cho chuyển năm:

| Chuyển năm | C = 0,01 | C = 1 | C = 100 |
|---|---|---|---|
| PROSPECT | **0,807** | 0,716 | 0,605 |
| Q4b | 0,802 | 0,787 | 0,689 |
| Q4b không liên kết | 0,739 | 0,771 | 0,662 |
| Q1 | 0,780 | 0,727 | 0,595 |
| Phổ thô | 0,721 | 0,667 | 0,497 |
| Đạo hàm bậc 1 | 0,698 | 0,575 | 0,550 |
| PQK cũ | 0,545 | 0,534 | 0,534 |

- H1 ở C = 0,01: PROSPECT vẫn hơn cả bốn biểu diễn triệt tiêu biên độ (+0,10 đến +0,17, p Holm ≤ 0,003). Phổ thô chỉ hơn đạo hàm 0,023 (không có ý nghĩa), nên một phần khoảng cách 0,12 trong bản nháp cũ là do điều chuẩn yếu.
- C không tự tìm được mức tốt nhất từ dữ liệu nguồn: CV trên nguồn cho PROSPECT 0,757.
- Với chuyển môi trường thì ngược lại: đạo hàm thích điều chuẩn yếu (0,825 → 0,872).
- Chia cho một SD chung thay vì từng kênh giúp phổ thô và đạo hàm ở C = 1, không giúp PROSPECT. Không lặp lại trên bộ hạn hán.

### Không gian biểu diễn (láng giềng gần nhất, không dùng đầu đọc huấn luyện)

AUC cho biết cây đích có nằm cạnh đúng lớp ở nguồn không, k = 5, chuyển năm:

| Họ | So sánh | Hiệu | p Holm |
|---|---|---|---|
| H1 | Phổ thô 0,714 − đạo hàm 0,596 | +0,118 | **0,032** |
| H1 | Q4b − SNV / latent Dressed-QNN biên độ − đạo hàm / PROSPECT − đạo hàm / Q2 có − không biên độ | +0,109 / +0,082 / +0,057 / +0,032 | 0,14–0,15 |
| H2 | Q2 0,715 − song sinh 0,570 | +0,146 | **0,005** |
| H2 | Q4b − song sinh / Q4b − không liên kết / Q1 − song sinh / Dressed-QNN − MLP | +0,089 / +0,036 / +0,006 / −0,021 | ≥ 0,28 |
| H3 | Dressed-QNN + đạo hàm: môi trường +0,166, năm −0,041 | +0,207 | **0,009** |
| H3 | Q4b / SpectralFormer / Q1 / PROSPECT | +0,113 / +0,030 / +0,015 / +0,004 | ≥ 0,28 |

Hình học khớp với kết luận chính: H1 cả năm hiệu đều dương nhưng chỉ một đủ mạnh; H2 không có mạch nào vượt phổ thô rõ ràng (Q4b 0,752, 8 cửa sổ thô 0,729); H3 đúng với mạng dùng đạo hàm. SpectralFormer lại là ngoại lệ: tăng ở cả năm (+0,173) lẫn môi trường (+0,203), và tỷ số khoảng cách cùng lớp/khác lớp giữa hai năm giảm từ 0,88 xuống 0,55, trong khi các biểu diễn khác hầu như chỉ thu hẹp khoảng cách miền. Phổ thô − đạo hàm và Dressed-QNN giữ chiều với k = 3, 9 và khoảng cách trắc địa, nhưng mất ý nghĩa ở k = 9.

### Hình dạng đặc trưng

- [Hình dạng](results/figures/p4_feature_shapes.png): dấu tác động giữ nguyên ở cả 4 miền với 5/7 đặc trưng PROSPECT, nhưng chỉ 3/21 của PQK cũ, 6/16 của Q1, 8/30 của Q4b. Phần ổn định của Q4b nằm ở các "dòng" J giữa các cửa sổ NIR và SWIR.
- [Đáp ứng](results/figures/p4_response.png): khi láng giềng lệch 2 SD, đặc trưng PQK cũ đảo chiều theo chính đầu vào của nó; Q1 giữ chiều tăng ở vùng giữa.
- [Đa tạp 2024 → 2025](results/figures/p4_manifold.png), [láng giềng](results/figures/p4_neighbours.png), [tiền xử lý](results/figures/p4_preprocessing.png).

## Giới hạn

- Vẫn 4 miền và một cặp năm; 16 tác vụ đã được dùng nhiều lần.
- Phần ML/DL được thêm sau khi chạy mạch, trước khi xem kết quả. Phần "hậu nghiệm" được thêm sau khi xem.
- Số của năm mạng khác bản nháp cũ (Dressed-QNN + đạo hàm: 0,663 ở đây, 0,576 trước đó) vì dùng phổ đã sửa mối nối đầu dò và 5 seed. Chênh lệch này cho thấy các mạng nhạy với thiết lập đến mức nào.
- Bộ hạn hán đo loại stress khác và dịch chuyển giữa loài, không phải năm.
- `scipy.linalg.expm` trả kết quả sai trong môi trường `plantgpu`; kiểm thử dùng phân rã trị riêng. Pipeline 01–03 không dùng hàm này.

## Chạy lại

```
python tests_p04.py
python run_pipeline04.py <clover|sens|synth|anchor|shots|nets|ml|tabpfn|dl|drought|audit|sfseeds|sfcheck|leak>
python analyze_p04.py <primary|strong|drought|mechanism|audit>
python make_figures.py
python manifold.py <audit|prep|latents MODEL|geometry|tests|scaling|scaling_ext|regular>   # MODEL: Dressed-QNN, PM-MLP, SpectralFormer
python make_figures2.py
```

`drought` cần `external/drought.*` của Pipeline 03 (không kèm trong repo). Hình: [H1 và H2](results/figures/p4_differences.png), [H3](results/figures/p4_alignment.png).
