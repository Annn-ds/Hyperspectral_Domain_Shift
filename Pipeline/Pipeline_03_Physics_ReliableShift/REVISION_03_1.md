# Pipeline 03.1: quy trình hiệu chỉnh (viết TRƯỚC khi chạy)

Dữ liệu, 16 tác vụ, lượt rút few-shot và các kết quả 03.0 giữ nguyên. Mọi so sánh dưới đây là **thăm dò**:
kết quả 03.0 trên cùng 16 tác vụ đã được xem trước khi viết quy trình này. Không chỉnh cấu hình sau khi xem kết quả.

Bộ phân loại duy nhất: hồi quy logistic C = 1 (R1, R2, R4), ridge (R3), cùng cách chuẩn hóa như ablation B2.
Tám biểu diễn: 8 ratios, PROSPECT 7, PROSPECT + EMSC 11, EMSC, paper_d1, SG d1, CWT, raw.

| Mã | Câu hỏi | Cấu hình cố định | Mốc | Đạt khi |
|---|---|---|---|---|
| R1 | Gộp biểu diễn có hơn một biểu diễn? | **ENS8** = trung bình logit của cả 8 (không chọn lựa). Phụ: ENS3 = raw + PROSPECT 7 + CWT (chọn sau khi xem 03.0), NEST = chọn 1 biểu diễn bằng CV chỉ trên nguồn | LR raw, Mode A | AUC 16 tác vụ cao hơn, Holm p < 0,05 (hoán vị cấp cây) |
| R2 | Phổ đích không nhãn có giúp LR? | Trừ trung bình từng nhóm ở cả nguồn và đích, rồi ENS8 | ENS8 Mode A | AUC cao hơn, Holm p < 0,05 |
| R3 | Dữ liệu cũ có giúp few-shot khi giữ biên độ? | Ridge lam = 1; nguồn được trừ trung bình từng nhóm và có tổng trọng số bằng **n0 = 4 lá**; ENS8. Độ nhạy: n0 = 0, 1, 2, 8, 16 | cùng mô hình với n0 = 0 | accuracy cao hơn (đảo dấu cấp cây p < 0,05) và không ô chuyển năm nào kém quá 0,01 |
| R4 | Neo 5 lá khỏe ở ruộng 10% | ENS8 so với lá khỏe từng nhóm; ngưỡng = phân vị 95% điểm OOF của lá khỏe nguồn | precision 0,27 và recall 0,30 của 03.0 | cả precision và recall cao hơn |
| R5 | Cổng hiệu chuẩn bằng dữ liệu độc lập | Logistic dự báo AUC < 0,70 từ domain_AUC và nuclear norm, học CHỈ trên bộ hạn hán, áp lên cỏ ba lá | AUC phát hiện lỗi 0,46 của 03.0 | AUC phát hiện lỗi >= 0,70 |
