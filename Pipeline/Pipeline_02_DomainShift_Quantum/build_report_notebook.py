"""Build and execute Pipeline_02_DomainShift_Quantum.ipynb from README, result tables, figures and source."""
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
R = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
c = [md((R / "README.md").read_text(encoding="utf8")), md("# Bảng số liệu đầy đủ"),
     code("import pandas as pd\npd.set_option('display.width', 200, 'display.max_columns', 40, 'display.max_rows', 200)\nT = 'results/tables/'\nrd = lambda n: pd.read_csv(T + n + '.csv').round(3)")]
for t, s in [("Gate 0: tái lập Table 3 và Table 4 của paper", "rd('gate0_paper_reproduction')"), ("Tỷ số dịch chuyển trên tín hiệu (SSR) đo trên phổ thật", "rd('gate0_ssr_real').set_index('shift').T"),
             ("Chỉ số trung bình trên 16 tác vụ", "rd('domain_metrics').groupby(['variant','model'])[['auc','pr_auc','acc','bal_acc','mcc','sens','spec','brier','ece']].mean().round(3)"),
             ("Từng tác vụ, chế độ A, kèm khoảng tin cậy Clopper–Pearson", "m = rd('domain_metrics'); m[m.variant=='A'].drop(columns=['variant','pr_auc','acc_oracle'])"),
             ("So với ngẫu nhiên", "rd('vs_chance').pivot_table(index='model', columns=['mode','kind'], values=['mean_auc','p_holm'])"), ("So sánh cặp lượng tử – cổ điển", "rd('quantum_audit')"),
             ("DeLong theo tác vụ (có ý nghĩa sau Holm)", "d = rd('delong'); d[d.p_holm < .05]"), ("Cổng miền theo tác vụ", "rd('gate')"), ("Đánh giá meta cổng miền", "rd('gate_meta')"),
             ("Conformal CV+, danh nghĩa 0,80", "rd('conformal').groupby('kind')[['coverage','abstain','acc_singleton']].mean().round(3)"), ("Độ nhạy với tỷ lệ nhiễm", "rd('prevalence')"),
             ("Few-shot: accuracy", "rd('fewshot').pivot_table(index='model', columns=['task','k'], values='acc')"), ("Random CV và blocked CV", "rd('within').pivot(index='model', columns='group', values=['random','blocked'])"),
             ("A1: tiền xử lý", "rd('ablation_A1')"), ("A2: bộ đặc trưng (AUC trung bình)", "rd('ablation_A2').pivot_table(index=['model','variant'], columns='kind', values='auc').round(3)"),
             ("Chẩn đoán nhân lượng tử", "rd('quantum_kernel')"), ("Ngưỡng nhị thức chính xác", "rd('binomial_thresholds')")]:
    c += [md("### " + t), code(s)]
c.append(md("# Mã nguồn"))
for f in [*sorted((R / "src").glob("*.py")), R / "run_pipeline02.py", R / "analyze.py", R / "gate0.py", R / "tests.py"]:
    c.append(md(f"<details><summary><code>{f.relative_to(R).as_posix()}</code></summary>\n\n```python\n{f.read_text(encoding='utf8')}\n```\n\n</details>"))
nb = nbf.v4.new_notebook(cells=c, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=120).preprocess(nb, {"metadata": {"path": str(R)}})
nbf.write(nb, R / "Pipeline_02_DomainShift_Quantum.ipynb"); print("cells", len(c), "errors", sum(o.output_type == "error" for x in nb.cells if x.cell_type == "code" for o in x.outputs))
