# Hyperspectral_Domain_Shift

Phát hiện *Orobanche minor* ký sinh trên cỏ ba lá đỏ bằng phổ lá (350–2500 nm), tập trung vào dịch chuyển miền giữa các năm (2024 ↔ 2025) và giữa nhà kính với đồng ruộng.

Dữ liệu gồm 114 phổ lá, chia 4 nhóm theo năm và môi trường.

## Nội dung

| Thư mục | Nội dung | Kế hoạch | Hình |
|---|---|---|---|
| [Data/](Data/) | Dữ liệu phổ gốc | | |
| [Paper/](Paper/) | Bài báo gốc | | |
| [Paper/acm_draft/](Paper/acm_draft/) | Bản thảo bài báo của nhóm (mẫu ACM sigconf, tiếng Anh); xem nhanh: [PDF](Paper/ACM_draft_P04.pdf). Nhánh `overleaf` chỉ chứa thư mục này để mở trên Overleaf | | [figures](Paper/acm_draft/figures/) |
| [Pipeline 01](Pipeline/Pipeline_01_Spectral_Baselines/README.md) | Các mô hình cơ sở | [PLAN](Pipeline/Pipeline_01_Spectral_Baselines/PLAN.md) | [figures](Pipeline/Pipeline_01_Spectral_Baselines/results/figures/) |
| [Pipeline 02](Pipeline/Pipeline_02_DomainShift_Quantum/README.md) | Dịch chuyển miền và học máy lượng tử | [PLAN](Pipeline/Pipeline_02_DomainShift_Quantum/PLAN.md) | [figures](Pipeline/Pipeline_02_DomainShift_Quantum/results/figures/) |
| [Pipeline 03](Pipeline/Pipeline_03_Physics_ReliableShift/README.md) | Đặc trưng vật lý (PROSPECT), cổng rủi ro, few-shot | [PLAN](Pipeline/Pipeline_03_Physics_ReliableShift/PLAN.md) | [figures](Pipeline/Pipeline_03_Physics_ReliableShift/results/figures/) |
| [Pipeline 04](Pipeline/Pipeline_04_Quantum_ShiftFeatures/README.md) | Kiểm định lại H1–H3: mạch lượng tử thiết kế cho dịch chuyển miền, đối chứng cổ điển, ML/DL mạnh | [PLAN](Pipeline/Pipeline_04_Quantum_ShiftFeatures/PLAN.md), [PROTOCOL](Pipeline/Pipeline_04_Quantum_ShiftFeatures/PROTOCOL.md) | [figures](Pipeline/Pipeline_04_Quantum_ShiftFeatures/results/figures/) |

Pipeline 03 dùng lại mã của Pipeline 02, Pipeline 04 dùng lại mã của cả hai, nên các thư mục phải nằm cạnh nhau. Cách chạy có trong README của từng pipeline.

## Kết quả chính

- Chuyển năm vẫn chưa giải quyết được. Giữ biên độ phản xạ giúp một phần: hồi quy logistic đạt AUC 0,716 trên 7 tham số PROSPECT và 0,664 trên phổ thô.
- Chuyển môi trường cải thiện được nhờ căn chỉnh bằng phổ đích không nhãn, chủ yếu khi đầu vào là đạo hàm.
- Chưa thấy lợi thế lượng tử: bản đồ chuỗi spin đạt AUC chuyển năm 0,787 (0,802 khi điều chuẩn mạnh), còn hồi quy logistic điều chuẩn mạnh trên đặc trưng PROSPECT đạt 0,807 (phân tích hậu nghiệm).
- SpectralFormer + đạo hàm + phổ đích không nhãn đạt 0,826 khi chuyển năm; kết quả hậu nghiệm, cần mùa vụ mới để xác nhận.
- Giới hạn lớn nhất: chỉ có 4 nhóm và một cặp năm.

## Nguồn và giấy phép

- Bài báo: Bhattarai et al. (2026), *Frontiers in Plant Science* 17:2001033, [doi:10.3389/fpls.2026.2001033](https://doi.org/10.3389/fpls.2026.2001033), CC BY.
- Dữ liệu cỏ ba lá đỏ: Mendeley Data, [doi:10.17632/4kmm7j3kfz.1](https://doi.org/10.17632/4kmm7j3kfz.1).
- `external/greenhyper.npz`: xử lý lại từ GreenHyperSpectra, CC BY-NC 4.0 (không dùng cho mục đích thương mại).
- `external/montesinho.*`: xử lý lại từ Montesinho, Zenodo 10798148, CC BY 4.0.

Không kèm trong repo:

- `external/cabo.*` (EcoSIS, CABO 2018–2019 v2) và `external/drought.*` (EcoSIS, Burnett et al. 2020, doi:10.21232/UTK8ZAW4). Tạo lại từ file gốc bằng `src/external_benchmarks.py` của Pipeline 03. Chỉ các phép thử trên dữ liệu ngoài cần chúng.
- PDF của HybridSN ([arXiv:1902.06701](https://arxiv.org/abs/1902.06701)) và SpectralFormer ([arXiv:2107.02988](https://arxiv.org/abs/2107.02988)).
