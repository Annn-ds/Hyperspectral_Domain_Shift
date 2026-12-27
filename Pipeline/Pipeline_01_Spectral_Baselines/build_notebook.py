"""Build Pipeline_01_Spectral_Baselines.ipynb from the .py sources, README and results, then execute it.

  python build_notebook.py             # build + execute (outputs embedded)
  python build_notebook.py --no-exec   # build only
The .py files are the source of truth: edit them and rebuild, do not edit the notebook's code cells.
"""
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent
OUT = ROOT / f"{ROOT.name}.ipynb"
LOCAL = "data|preprocess|evaluate|models_classic|models_dl|train_dl|spectral_vqc|make_figures"


def inline(path):
    """Source of a module, minus what only makes sense in a script (local imports, __file__, __main__)."""
    s = (ROOT / path).read_text(encoding="utf-8")
    s = s.split('\nif __name__ == "__main__":')[0]
    s = re.sub(rf"^[ \t]*from ({LOCAL}) import .*\n", "", s, flags=re.M)
    s = re.sub(r"^(ROOT = Path\(__file__\)|sys\.path\.insert|matplotlib\.use).*\n", "", s, flags=re.M)
    s = re.sub(r"^RAW_DIR = .*$", 'RAW_DIR = PROJECT / "Data" / "raw"', s, flags=re.M)
    assert "__file__" not in s, path
    return f"# ===== {path} =====\n{s.strip()}"


def embed_md(path, levels=1):
    """Markdown file with headings demoted (outside code fences) so they nest under the notebook section."""
    out, fence = [], False
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fence = not fence
        out.append("#" * levels + line if line.startswith("#") and not fence else line)
    return "\n".join(out)


cells = []


def md(s):
    cells.append(new_markdown_cell(s.strip()))


def code(s):
    cells.append(new_code_cell(s.strip()))


def show(name, caption):
    md(caption)
    code(f'display(Image(filename=str(FIG / "{name}"), width=1000))')


md("""
# Pipeline 01: Baseline phổ cho phát hiện *Orobanche minor* trên cỏ ba lá đỏ

Notebook này gộp toàn bộ pipeline: README, đặc tả dữ liệu, kiến trúc, mã nguồn, hình và file kết quả.

1. README
2. Thiết lập
3. Đặc tả dữ liệu
4. Kiến trúc
5. Mã nguồn (toàn bộ file `.py`)
6. Kiểm tra lại và huấn luyện
7. Kết quả: bảng
8. Kết quả: hình
9. Danh mục file

> Các ô code ở mục 5 được sinh tự động từ file `.py` bằng `build_notebook.py`. Muốn sửa code thì sửa file `.py` rồi chạy lại script đó.
> Chạy hết notebook **không** huấn luyện lại và không ghi đè `results/`, trừ khi đặt `RUN_TRAINING = True` hoặc `REDRAW_FIGURES = True` ở mục 2.
""")
md("# 1. README")
md(embed_md("README.md"))

md("# 2. Thiết lập\nKernel cần dùng: env `plantgpu`. Notebook phải nằm trong folder của pipeline.")
code('''
import importlib.util
# PennyLane imports jax; jax must be loaded before sklearn (see run_baselines.py)
if importlib.util.find_spec("jax") is not None:
    import jax  # noqa: F401
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
assert (ROOT / "run_baselines.py").exists(), "Hãy mở notebook từ trong folder pipeline"
PROJECT = ROOT.parents[1]
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 50)

RUN_TRAINING = False     # True: chạy lại huấn luyện (vài giờ)
REDRAW_FIGURES = False   # True: vẽ lại và ghi đè results/figures
''')

md("""
# 3. Đặc tả dữ liệu

| Mục | Mô tả |
|---|---|
| Nguồn | Bhattarai et al., Mendeley Data, DOI 10.17632/4kmm7j3kfz.1 |
| Thiết bị | ASD FieldSpec 4, 350–2500 nm, lưu ở bước 1 nm |
| Đơn vị mẫu | Một phổ phản xạ cho mỗi dòng (phổ điểm, **không phải ảnh**) |
| File | `Data/raw/`: 4 file `.xlsx`, mỗi file 1 sheet, ứng với 1 nhóm (năm × môi trường) |
| Nhãn | `healthy` = 0, `parasitized` = 1, cân bằng trong từng nhóm |
| Miền (domain) | Môi trường: GH / Field; năm: 2024 / 2025 |

**Các cột**

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `sample_id` | chuỗi | Mã mẫu, chỉ duy nhất trong (nhóm, treatment) |
| `treatment` | chuỗi | `healthy` / `parasitized` |
| `treatment_code` | 0 / 1 | Nhãn dùng để train |
| `350` … `2500` | số thực | Độ phản xạ tại từng bước sóng, 2151 cột |

`load_all()` tạo thêm `group`, `domain`, `year` và `uid = group|treatment|sample_id`.
""")
code(inline("src/data.py"))
code('''
X, y, meta, wl = load_all()
print("X:", X.shape, X.dtype, "| bước sóng:", wl[0], "-", wl[-1], "nm")
spec = []
for g, (fname, domain, year) in GROUPS.items():
    m = (meta.group == g).to_numpy()
    spec.append({"nhóm": g, "file": fname, "môi trường": domain, "năm": year, "số mẫu": m.sum(),
                 "healthy": (y[m] == 0).sum(), "parasitized": (y[m] == 1).sum(),
                 "min": X[m].min(), "max": X[m].max(), "trung bình": X[m].mean(),
                 "NaN": int(np.isnan(X[m]).sum()), "phổ trùng": int(pd.DataFrame(X[m]).duplicated().sum())})
display(pd.DataFrame(spec).round(3))
''')
code('''
# Vài dòng mẫu và độ phản xạ trung bình theo vùng phổ
display(pd.concat([meta, pd.DataFrame(X[:, ::430], columns=[f"{w} nm" for w in wl[::430]])], axis=1)
        .groupby("group", sort=False).head(1).round(3))
vung = {"VIS 400-700": (400, 700), "red edge 700-750": (700, 750), "NIR 750-1300": (750, 1300), "SWIR 1300-2400": (1300, 2400)}
display(pd.DataFrame({k: pd.Series(X[:, (wl >= a) & (wl < b)].mean(1)).groupby([meta.group, meta.treatment]).mean()
                      for k, (a, b) in vung.items()}).round(3))
''')

md("# 4. Kiến trúc")
code('FIG = ROOT / "results" / "figures"')
show("architecture_overview.png", "## 4.1 Toàn bộ pipeline")
show("architecture_models.png", "## 4.2 Các model deep learning và VQC")
md("## 4.3 Chi tiết P4 (VQC)\n" + embed_md("spectral_vqc.md", 2))
md("## 4.4 Ghi chú tài liệu và cách chuyển model sang dạng chỉ-phổ\n" + embed_md("papers/notes.md", 2))

md("# 5. Mã nguồn\n`src/data.py` đã nằm ở mục 3.")
for p, t in [("src/preprocess.py", "Tiền xử lý"), ("src/models_classic.py", "Model cổ điển (P1, P2)"),
             ("src/models_dl.py", "Model deep learning (P3)"), ("src/train_dl.py", "Huấn luyện deep learning"),
             ("src/spectral_vqc.py", "VQC và MLP đối chứng (P4)"), ("src/evaluate.py", "Protocol đánh giá và metric"),
             ("run_baselines.py", "Chạy thí nghiệm và tổng hợp"), ("make_figures.py", "Vẽ hình kết quả"),
             ("make_architecture.py", "Vẽ sơ đồ kiến trúc")]:
    md(f"## {t}: `{p}`")
    code(inline(p))

md("""
# 6. Kiểm tra lại và huấn luyện
## 6.1 Số tham số của từng model
Tính trực tiếp từ các class ở mục 5, với 400 band.
""")
code('''
rows = []
for name, cls in ARCHS.items():
    rows.append({"model": name, "tham số": sum(p.numel() for p in cls(400).parameters()), "trong đó lượng tử": 0})
for name, make in P4_MODELS.items():
    m = make(400)
    rows.append({"model": name, "tham số": sum(p.numel() for p in m.parameters()),
                 "trong đó lượng tử": m.count_quantum_params() if hasattr(m, "count_quantum_params") else 0})
display(pd.DataFrame(rows).set_index("model"))
''')
md("""
## 6.2 Chạy lại PLS-DA và so với file kết quả
Chạy PLS-DA (`d1`) theo protocol `logo` bằng code trong notebook, rồi so từng dự đoán với file đã lưu. Không ghi gì vào `results/`.
""")
code('''
saved = pd.read_csv(FOLDS / "logo__plsda__d1.csv", dtype={"y_true": str, "y_pred": str}).set_index("split")
Xd1 = make_preproc("d1", wl, bin_nm=5).fit_transform(X)
rows = []
for split, k, tr, te in make_splits(meta, "logo"):
    est, grid = get_model("plsda", k, None)
    pred, score, params, _ = fit_predict(est, grid, Xd1[tr], y[tr], Xd1[te], seed=k)
    rows.append({"split": split, "n_train": len(tr), "n_test": len(te), **params, "acc (chạy lại)": metrics(y[te], pred, score)["acc"],
                 "acc (đã lưu)": saved.acc[split], "dự đoán khác": sum(a != b for a, b in zip("".join(map(str, pred)), saved.y_pred[split]))})
display(pd.DataFrame(rows).round(3))
''')
md("## 6.3 Huấn luyện lại (mặc định tắt)\nFold nào đã có file kết quả thì được bỏ qua; muốn chạy lại thật thì thêm `--overwrite`.")
code('''
if RUN_TRAINING:
    import subprocess
    for a in ["--protocol within,within_loo --models plsda --preproc raw,d1",
              "--protocol within,pooled,logo --models classic --preproc raw,d1,snv_d1",
              "--protocol within,pooled,logo --models dl --preproc d1 --repeats 3",
              "--protocol within,pooled,logo --models vqc --preproc sg2ch --repeats 3 --epochs 60"]:
        subprocess.run([sys.executable, "run_baselines.py", *a.split()], check=True, cwd=ROOT)
if REDRAW_FIGURES:
    fig_spectra(X, meta, wl); fig_vip(X, meta, wl); fig_diff(X, meta, wl)
    fig_results(); fig_confusion(); fig_overview(); fig_models()
print("RUN_TRAINING =", RUN_TRAINING, "| REDRAW_FIGURES =", REDRAW_FIGURES)
''')

md("""
# 7. Kết quả: bảng
Mọi bảng đọc trực tiếp từ `results/`. `within` và `pooled`: trung bình ± độ lệch chuẩn giữa các fold. `logo`: mỗi trường hợp chỉ một lần chia.

## 7.1 Tổng quan: accuracy theo ba protocol
`logo` là trung bình của 4 lần giữ lại một nhóm. Cột cuối là mức giảm khi chuyển sang nhóm chưa thấy.
""")
code('''
within, pooled, logo = (pd.read_csv(RES / f"summary_{p}.csv") for p in ("within", "pooled", "logo"))
key = ["model", "preproc"]
ov = pd.DataFrame({"within": within.groupby(key).acc_mean.mean(), "pooled": pooled.groupby(key).acc_mean.mean(),
                   "logo": logo[logo.split.str.startswith("test=")].groupby(key).acc_mean.mean()})
ov["within − logo"] = ov["within"] - ov["logo"]
display(ov.sort_values("logo", ascending=False).style.format("{:.3f}").background_gradient(cmap="Blues", subset=["within", "pooled", "logo"], vmin=0.5, vmax=1))
''')
code('''
def bang(df, metric):
    s = df.set_index(key + ["split"])
    v = s[f"{metric}_mean"].map("{:.3f}".format)
    if s[f"{metric}_std"].notna().any():
        v = v + " ± " + s[f"{metric}_std"].map("{:.3f}".format)
    return v.unstack("split")

for name, df in [("within", within), ("pooled", pooled), ("logo", logo)]:
    for metric in ("acc", "bal_acc", "f1", "auc"):
        display(Markdown(f"**{name}: {metric}**"), bang(df, metric))
''')
md("## 7.2 LOOCV của PLS-DA và VIP theo vùng phổ")
code('''
display(pd.read_csv(RES / "summary_within_loo.csv").round(3))
display(pd.read_csv(RES / "vip_by_region.csv").pivot(index="group", columns="region", values="frac_VIP>1").round(3))
''')
md("## 7.3 Kết quả từng fold\nGộp mọi file trong `results/folds/`.")
code('''
folds = pd.concat([pd.read_csv(f, dtype={"y_true": str, "y_pred": str}) for f in sorted(FOLDS.glob("*.csv"))], ignore_index=True)
print(len(list(FOLDS.glob("*.csv"))), "file,", len(folds), "dòng")
display(folds.drop(columns=["uids"]).head(8))
''')

md("# 8. Kết quả: hình")
show("spectra_mean_by_class.png", "## 8.1 Phổ trung bình theo lớp (raw và đạo hàm bậc 1)")
show("diff_parasitized_minus_healthy.png", "## 8.2 Hiệu phổ trung bình: parasitized − healthy")
show("vip_plsda_d1.png", "## 8.3 VIP của PLS-DA theo từng nhóm")
show("accuracy_by_model.png", "## 8.4 Accuracy theo model: trong nhóm và chuyển miền")
show("cm_within.png", "## 8.5 Ma trận nhầm lẫn: trong từng nhóm")
show("cm_logo.png", "## 8.6 Ma trận nhầm lẫn: leave-one-group-out")
show("cm_logo_by_group.png", "## 8.7 Ma trận nhầm lẫn theo từng nhóm bị giữ lại")

md("# 9. Danh mục file")
code('''
files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and not {"folds", "__pycache__", ".ipynb_checkpoints"} & set(p.parts)]
display(pd.DataFrame({"file": [p.relative_to(ROOT).as_posix() for p in files], "KB": [round(p.stat().st_size / 1024, 1) for p in files]}))
print("results/folds:", len(list(FOLDS.glob("*.csv"))), "file csv")
''')

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3 (plantgpu)", "language": "python"},
    "language_info": {"name": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i:03d}"
nbformat.validate(nb)
if "--no-exec" not in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbformat.write(nb, OUT)
print("notebook ->", OUT, f"({len(nb.cells)} cells)")
