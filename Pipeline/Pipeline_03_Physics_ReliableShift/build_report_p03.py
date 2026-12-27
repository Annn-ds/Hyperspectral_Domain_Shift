"""Build and execute Pipeline_03_Physics_ReliableShift.ipynb from README, tables, figures and source."""
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
R = Path(__file__).resolve().parent; md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
c = [md((R / "README.md").read_text(encoding="utf8")), md("# Bảng số liệu đầy đủ"), code("import pandas as pd\npd.set_option('display.width', 200, 'display.max_columns', 40, 'display.max_rows', 200)\nrd = lambda n: pd.read_csv('results/tables/' + n + '.csv').round(3)")]
for t, s in [("03.1: AUC, accuracy, Brier", "rd('r31_shift').groupby(['mode','model'])[['auc','acc','brier']].mean().round(3)"), ("03.1: so sánh cặp", "rd('r31_comparisons')"), ("03.1: few-shot, thay đổi so với n0 = 0", "rd('r31_fewshot_gain')"), ("03.1: neo 5 lá khỏe", "rd('r31_anchor')"), ("03.1: trừ trung bình nhóm theo tỷ lệ nhiễm", "rd('r31_prevalence')"), ("03.1: cổng học từ bộ hạn hán", "rd('r31_gate')"),
             ("Chỉ số trung bình trên 16 tác vụ", "rd('domain_metrics').groupby(['variant','model'])[['auc','pr_auc','acc','mcc','sens','spec','brier','ece']].mean().round(3)"), ("So với ngẫu nhiên", "rd('vs_chance').pivot_table(index='model', columns=['mode','kind'], values=['mean_auc','p_holm'])"),
             ("So sánh cặp: hoán vị cấp cây và Bayes phân tầng (ROPE)", "rd('comparisons')"), ("B1: sửa lỗi và sửa mối nối", "rd('ablation_B1').pivot_table(index=['model','splice','mode','variant'], columns='kind', values='auc').round(3)"),
             ("B2: biểu diễn", "rd('ablation_B2').pivot_table(index=['rep','clf'], columns='kind', values='value').round(3)"), ("B2: so với ngẫu nhiên", "rd('ablation_B2_vs_chance')"), ("Độ lớn hiệu ứng (Cohen d)", "rd('effect_sizes')"), ("Kiểm tra nghịch đảo trên CABO", "rd('prospect_validation')"),
             ("Cổng v2 theo tác vụ", "rd('gate_v2_tasks')"), ("Đánh giá meta cổng v2", "rd('gate_v2_meta')"), ("Tái kiểm tương quan của P02", "rd('gate_replication')"), ("Thẩm định cổng trên bộ hạn hán", "rd('gate_external')"), ("Conformal, danh nghĩa 0,80", "rd('conformal').groupby(['kind','method'])[['coverage','abstain','acc_singleton','ESS']].mean().round(3)"),
             ("AURC", "rd('aurc').groupby('model')[['aurc','risk']].mean().round(3)"), ("Tỷ lệ nhiễm thấp: ngưỡng", "rd('lowprev_thresholds')"), ("Tỷ lệ nhiễm thấp: căn chỉnh và một lớp", "rd('lowprev_alignment')"), ("Few-shot: accuracy", "rd('fewshot').pivot_table(index='model', columns=['task','k'], values='acc')"),
             ("Few-shot: giá trị của chuyển giao trên cùng đặc trưng", "rd('fewshot_same_features')"), ("Độ đặc hiệu với hạn hán", "rd('stress_specificity')"), ("Montesinho", "rd('spatial_montesinho')"), ("Lực kiểm định", "rd('mdd')"), ("Kiểm toán trích dẫn", "rd('citation_audit')")]:
    c += [md("### " + t), code(s)]
c.append(md("# Mã nguồn"))
for f in [*sorted((R / "src").glob("*.py")), *(R / n for n in ("run_pipeline03.py", "external_eval.py", "analyze_p03.py", "refine_p03.py", "tests.py"))]:
    c.append(md(f"<details><summary><code>{f.relative_to(R).as_posix()}</code></summary>\n\n```python\n{f.read_text(encoding='utf8')}\n```\n\n</details>"))
nb = nbf.v4.new_notebook(cells=c, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=120).preprocess(nb, {"metadata": {"path": str(R)}}); nbf.write(nb, R / "Pipeline_03_Physics_ReliableShift.ipynb"); print("cells", len(c), "errors", sum(o.output_type == "error" for x in nb.cells if x.cell_type == "code" for o in x.outputs))
