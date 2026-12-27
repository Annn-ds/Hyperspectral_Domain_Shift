"""Static figures from results/tables -> results/figures."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
R = Path(__file__).resolve().parent / "results"; T, F = R / "tables", R / "figures"; F.mkdir(exist_ok=True)
INK, INK2, GRID, AX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"; C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": AX, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left"})
DIV = LinearSegmentedColormap.from_list("d", ["#c4471a", "#f47230", "#efefef", "#257de0", "#0f4a96"])
M = pd.read_csv(T / "domain_metrics.csv"); KN = {"year": "Chuyển năm", "env": "Chuyển môi trường", "LODO": "LODO 3→1"}
MODELS = ["PQK-SVM", "DR-VQC", "Spectral-QCNN", "Dressed-QNN", "Physics-QKA-SVM", "di-PLS-DA", "CORAL-SVM-RBF", "MixStyle-ResNet1D", "DI-SpectralFormer", "PM-MLP"]
TA = [t for k in KN for t in M[M.kind == k].task.unique()]
def save(f, n): f.savefig(F / n, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(f)
def heat(ax, V, rows, cols, lim, fmt="{:.2f}", mid=0.0):
    im = ax.imshow(V, cmap=DIV, vmin=mid - lim, vmax=mid + lim, aspect="auto")
    for i, j in np.ndindex(V.shape): ax.text(j, i, fmt.format(V[i, j]), ha="center", va="center", fontsize=8.5, color="white" if abs(V[i, j] - mid) > .72 * lim else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right"); ax.set_yticks(range(len(rows)), rows); ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0); ax.spines[:].set_visible(False); return im

f, ax = plt.subplots(1, 2, figsize=(15, 6.6), sharey=True, constrained_layout=True)
for a, v, t in zip(ax, "AB", ("Chế độ A: không thấy miền đích", "Chế độ B: thấy phổ đích, không nhãn")):
    im = heat(a, M[M.variant == v].pivot(index="task", columns="model", values="auc").loc[TA, MODELS].to_numpy(), TA, MODELS, .5, mid=.5); a.set_title(t)
    for y in (5.5, 11.5): a.axhline(y, color=INK, lw=1.2)
f.colorbar(im, ax=ax, shrink=.6, label="ROC-AUC (0,5 = ngẫu nhiên; cam = xếp hạng bị đảo)"); f.suptitle("Căn chỉnh không nhãn cải thiện chuyển môi trường, không cứu được chuyển năm (6 hàng đầu)", x=.01, ha="left", fontweight="bold", fontsize=13); save(f, "fig1_auc_heatmap.png")

f, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True, constrained_layout=True); X = M[(M.model != "PM-MLP")].groupby(["kind", "variant"])[["auc", "acc"]].mean()
V = ["A", "A+T", "B", "B+T"]; VN = ["A, ngưỡng gốc", "A, ngưỡng trung vị", "B, ngưỡng gốc", "B, ngưỡng trung vị"]
for a, k in zip(ax, KN):
    for i, v in enumerate(V):
        u, w = X.loc[(k, v), "acc"], X.loc[(k, v), "auc"]; a.plot([u, w], [i, i], color=AX, lw=2, zorder=1)
        a.scatter(u, i, s=70, color=C[0], zorder=3, label="Accuracy" if i == 0 else None); a.scatter(w, i, s=70, color=C[1], zorder=2, label="ROC-AUC" if i == 0 else None)
        a.text(u - .012, i, f"{u:.2f}", ha="right", va="center", fontsize=9, zorder=4, bbox=dict(fc="white", ec="none", pad=1))
    a.axvline(.5, color=INK2, ls="--", lw=1); a.set_title(KN[k]); a.set_yticks(range(4), VN if a is ax[0] else [""] * 4); a.set_ylim(3.5, -.5); a.set_xlim(.42, .82); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False); f.suptitle("Dời ngưỡng không nhãn chỉ có ích khi hướng phân tách còn giữ (trung bình 9 mô hình)", x=.01, ha="left", fontweight="bold", fontsize=13); save(f, "fig2_threshold.png")

d = pd.read_csv(T / "diag_effect_direction.csv", index_col=0); g = ["2024_GH", "2024_Field", "2025_GH", "2025_Field"]
f, a = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True); im = heat(a, d[g].to_numpy(), d.index, g, 5, "{:+.1f}"); a.set_xticks(range(4), g, rotation=0); f.colorbar(im, label="Cohen d (nhiễm − khỏe)")
f.suptitle("8 đặc trưng bất biến tách lớp mạnh năm 2024,\nnhưng gần như mất tín hiệu năm 2025", x=.01, ha="left", fontweight="bold", fontsize=13); save(f, "fig3_effect_direction.png")

G = pd.read_csv(T / "gate.csv"); f, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True); X = pd.read_csv(T / "gate_meta_144.csv").groupby("task").dAUC.mean()
for (k, n), c, mk in zip(KN.items(), C, "osD"):
    q = G[G.kind == k]; ax[0].scatter(q.T2_ratio, q.Q_ratio, s=75, color=c, marker=mk, edgecolor="white", lw=1.5, label=n, zorder=3); ax[1].scatter(q.out_AOA, q.task.map(X), s=75, color=c, marker=mk, edgecolor="white", lw=1.5, zorder=3)
ax[0].axhline(1, color=INK2, ls="--", lw=1); ax[0].axvline(1, color=INK2, ls="--", lw=1); ax[0].text(6.4, 1.06, "giới hạn 95% của nguồn", ha="right", fontsize=8.5, color=INK2)
ax[0].set(xlabel="Hotelling T² / giới hạn", ylabel="Q-residual / giới hạn", title="T² và Q không tách được hai kiểu dịch chuyển"); ax[1].set(xlabel="Tỷ lệ mẫu ngoài AOA", ylabel="Mức sụt AUC (nguồn − đích)", title="Out-of-AOA có tương quan với mức sụt (ρ = %.2f, n = 16)" % pd.read_csv(T / "gate_meta.csv").set_index("signal").rho16_dAUC["out_AOA"])
for a in ax: a.grid(color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False); save(f, "fig4_gate.png")

S = pd.read_csv(T / "fewshot.csv"); f, ax = plt.subplots(1, 4, figsize=(14.5, 3.8), sharey=True, constrained_layout=True); L = [("target-only:sig", "Chỉ k lá đích (8 đặc trưng)"), ("PQK-SVM", "PQK-SVM"), ("di-PLS-DA", "di-PLS-DA"), ("DI-SpectralFormer", "DI-SpectralFormer")]
for a, t in zip(ax, ["2025_GH->2024_GH", "2025_Field->2024_Field", "2024_GH->2025_GH", "2024_Field->2025_Field"]):
    for (m, n), c, mk in zip(L, C, "osD^"):
        q = S[(S.model == m) & (S.task == t)].sort_values("k"); x, y = list(q.k), list(q.acc)
        if q.acc0.notna().all(): x, y = [0] + x, [q.acc0.iloc[0]] + y
        a.plot(x, y, color=c, marker=mk, ms=7, lw=2, label=n, mec="white")
    a.axhline(.85, color=INK2, ls="--", lw=1); a.axhline(.5, color=AX, lw=1); a.set(title=t, xlabel="Số lá có nhãn ở miền đích (k)", xticks=[0, 2, 4, 6], ylim=(.35, 1.03)); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_ylabel("Accuracy trung bình (20 lần rút)"); ax[0].text(6.1, .86, "85%", fontsize=8.5, color=INK2, ha="right", va="bottom"); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
f.suptitle("Few-shot chỉ đạt 85% khi đích là năm 2024; đích năm 2025 chưa đạt với k ≤ 6", x=.01, ha="left", fontweight="bold", fontsize=13); save(f, "fig5_fewshot.png")
