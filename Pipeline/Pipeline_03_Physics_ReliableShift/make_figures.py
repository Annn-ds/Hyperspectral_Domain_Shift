"""Static figures from results/tables -> results/figures (palette and style of Pipeline 02)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
R = Path(__file__).resolve().parent / "results"; T, F = R / "tables", R / "figures"
INK, INK2, GRID, AX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"; C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": AX, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left"})
DIV = LinearSegmentedColormap.from_list("d", ["#c4471a", "#f47230", "#efefef", "#257de0", "#0f4a96"])
KN = {"year": "Chuyển năm", "env": "Chuyển môi trường", "LODO": "LODO 3→1"}
def save(f, n): f.savefig(F / n, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(f)
def title(f, s): f.suptitle(s, x=.01, ha="left", fontweight="bold", fontsize=13)
def heat(ax, V, rows, cols, lim, fmt="{:.2f}", mid=0.0):
    im = ax.imshow(V, cmap=DIV, vmin=mid - lim, vmax=mid + lim, aspect="auto")
    for i, j in np.ndindex(V.shape): ax.text(j, i, fmt.format(V[i, j]), ha="center", va="center", fontsize=8.5, color="white" if abs(V[i, j] - mid) > .72 * lim else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right"); ax.set_yticks(range(len(rows)), rows); ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0); ax.spines[:].set_visible(False); return im

M = pd.read_csv(T / "domain_metrics.csv"); MO = ["EPO/di-PLS-v3", "SPORT/PORTO-PLS", "UOT-GP-ARD", "TabPFN-v2", "DI-SpectralFormer-v3", "Phys-ResNet1D", "MPS-TensorNet"]; TA = [t for k in KN for t in M[M.kind == k].task.unique()]
f, ax = plt.subplots(1, 2, figsize=(14, 6.6), sharey=True, constrained_layout=True)
for a, v, t in zip(ax, "AB", ("Chế độ A: không thấy miền đích", "Chế độ B: thấy phổ đích, không nhãn")):
    im = heat(a, M[M.variant == v].pivot(index="task", columns="model", values="auc").loc[TA, MO].to_numpy(), TA, MO, .5, mid=.5); a.set_title(t); [a.axhline(y, color=INK, lw=1.2) for y in (5.5, 11.5)]
f.colorbar(im, ax=ax, shrink=.6, label="ROC-AUC (0,5 = ngẫu nhiên; cam = xếp hạng bị đảo)"); title(f, "Bảy mô hình mới vẫn chưa giải quyết được chuyển năm (6 hàng đầu)"); save(f, "fig1_auc_heatmap.png")

B = pd.read_csv(T / "ablation_B2.csv"); B = B[B.kind.isin(KN) & (B.clf == "LR")].groupby(["rep", "kind"]).value.mean().unstack(); E = pd.read_csv(T / "effect_sizes.csv", index_col=0)
f, ax = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True, width_ratios=[1.15, 1]); r = ["raw", "PROSPECT 7", "PROSPECT + EMSC 11", "8 ratios (P02)", "EMSC spectrum", "CWT", "paper_d1", "SG d1 (P02)"]
rn = ["Phổ thô", "PROSPECT (7 tham số)", "PROSPECT + EMSC (11)", "8 tỷ số bất biến (P02)", "Phổ EMSC (bỏ biên độ)", "Wavelet CWT", "Đạo hàm không làm mượt", "Đạo hàm SG (P02)"]
for (k, n), c, mk in zip(KN.items(), C, "osD"): ax[0].scatter(B.loc[r, k], range(8), s=75, color=c, marker=mk, edgecolor="white", lw=1.2, label=n, zorder=3)
ax[0].axhline(2.5, color=INK2, lw=1, ls=":"); ax[0].text(.915, 2.45, "↑ giữ biên độ phản xạ", fontsize=8.5, color=INK2, va="bottom", ha="right"); ax[0].axvline(.5, color=INK2, ls="--", lw=1); ax[0].set_yticks(range(8), rn); ax[0].invert_yaxis(); ax[0].set(xlim=(.46, .92), xlabel="ROC-AUC trung bình, cùng một hồi quy logistic"); ax[0].grid(color=GRID); ax[0].set_axisbelow(True); ax[0].tick_params(length=0); ax[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3)
g = ["2024_GH", "2024_Field", "2025_GH", "2025_Field"]; er = ["N_struct", "NIR 800-1100", "EMSC_b", "Cab", "Car", "Cw", "Cp", "CBC", "Canth"]; im = heat(ax[1], E.loc[er, g].to_numpy(), er, g, 4, "{:+.1f}"); ax[1].set_xticks(range(4), g, rotation=0); f.colorbar(im, label="Cohen d (nhiễm − khỏe)"); ax[1].set_title("Bảy hàng đầu cùng dấu ở cả 4 nhóm")
title(f, "Với hồi quy logistic, biểu diễn giữ biên độ chuyển năm tốt hơn (0,66–0,72 so với 0,50–0,64)"); save(f, "fig2_representation.png")

G = pd.read_csv(T / "gate_v2_tasks.csv"); G2 = pd.read_csv(Path(__file__).resolve().parents[1] / "Pipeline_02_DomainShift_Quantum/results/tables/gate.csv").set_index("task"); X = pd.read_csv(T / "gate_external.csv").set_index(["subset", "signal"])
f, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True, sharey=True); G["d2"] = G.task.map(G2.domain_AUC); q = pd.read_csv(T / "gate_replication.csv"); rho = lambda fn: q[(q.signal == "domain_AUC") & (q.features == fn) & (q.models == "P03 models")].rho.iloc[0]
for a, c_, fn, t in ((ax[0], "d2", "8 ratios (P02)", "Trên 8 tỷ số của P02"), (ax[1], "domain_AUC", "7 PROSPECT traits", "Trên 7 tham số PROSPECT")):
    for (k, n), c, mk in zip(KN.items(), C, "osD"): z = G[G.kind == k]; a.scatter(z[c_], z.auc, s=75, color=c, marker=mk, edgecolor="white", lw=1.2, label=n, zorder=3)
    a.axhline(.7, color=INK2, ls="--", lw=1); a.set(xlabel="domain_AUC (khả năng phân biệt hai miền)", title=f"{t}: ρ = {rho(fn):+.2f}".replace(".", ",")); a.grid(color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_ylabel("ROC-AUC thật ở miền đích (trung bình 7 mô hình)"); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False); title(f, "Tín hiệu cảnh báo tốt nhất của P02 biến mất khi đổi không gian đặc trưng"); save(f, "fig3_gate.png")

L = pd.read_csv(T / "lowprev_thresholds.csv"); f, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True, width_ratios=[1, 1.2]); S = [("median (P02)", "Ngưỡng trung vị (P02)"), ("BCTS+MLLS", "BCTS + MLLS"), ("top 10%", "Lấy top 10%"), ("healthy-anchor z>1.645", "Neo cây khỏe z > 1,645")]; x = np.arange(3); w = .2
for i, ((k, n), c) in enumerate(zip(S, C)):
    v = L[L.threshold == k].set_index("prev").precision_pooled.loc[[.05, .1, .2]]; b = ax[0].bar(x + (i - 1.5) * w, v, w * .92, color=c, label=n); [ax[0].text(u, h + .008, f"{h:.2f}".replace(".", ","), ha="center", fontsize=8.5) for u, h in zip(x + (i - 1.5) * w, v)]
    q = L[(L.threshold == k) & (L.prev == .1)].iloc[0]; ax[1].plot([2, 5, 10], [q.cost2, q.cost5, q.cost10], color=c, marker="osD^"[i], ms=7, lw=2, mec="white")
ax[0].set_xticks(x, ["5%", "10%", "20%"]); ax[0].set(xlabel="Tỷ lệ nhiễm thật", title="Precision gộp"); ax[1].plot([2, 5, 10], [.2, .5, 1.0], color=INK, ls="--", lw=1.4); ax[1].text(7.4, .79, "không xử lý gì", fontsize=9, color=INK, rotation=27); ax[1].axhline(.9, color=INK2, ls=":", lw=1.2); ax[1].text(2, .91, "xử lý toàn bộ ruộng", fontsize=9, color=INK2); ax[1].set(xticks=[2, 5, 10], xlabel="Chi phí bỏ sót : báo động giả", title="Chi phí kỳ vọng ở 10% nhiễm (thấp hơn là tốt)", ylim=(.1, 1.05))
for a in ax: a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False); title(f, "Neo cây khỏe tăng precision gần gấp đôi, nhưng chỉ đáng dùng khi bỏ sót đắt hơn nhiều"); save(f, "fig4_low_prevalence.png")

S = pd.read_csv(T / "fewshot.csv"); f, ax = plt.subplots(1, 4, figsize=(14.5, 3.9), sharey=True, constrained_layout=True); LN = [("target-only-spectrum", "Chỉ k lá đích (phổ)"), ("HTL-spectrum", "HTL thích nghi (phổ)"), ("TabPFN-v2", "TabPFN v2 (gộp nguồn + k lá)"), ("P02:di-PLS-DA", "di-PLS-DA của P02 (gộp 50/50)")]
for a, t in zip(ax, ["2025_GH->2024_GH", "2025_Field->2024_Field", "2024_GH->2025_GH", "2024_Field->2025_Field"]):
    for i, ((m, n), c, mk) in enumerate(zip(LN, C, "osD^")): q = S[(S.model == m) & (S.task == t)].sort_values("k"); a.plot(q.k, q.acc, color=c, marker=mk, ms=9 if i == 0 else 6, lw=4 if i == 0 else 2, alpha=.55 if i == 0 else 1, label=n, mec="white")
    a.axhline(.85, color=INK2, ls="--", lw=1); a.axhline(.5, color=AX, lw=1); a.set(title=t.replace("->", " → "), xlabel="Số lá có nhãn (k)", xticks=[2, 4, 6], ylim=(.45, 1)); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_ylabel("Accuracy trung bình (20 lần rút)"); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False); title(f, "HTL chặn được chuyển giao âm, nhưng dữ liệu năm cũ không đem lại lợi ích thêm"); save(f, "fig5_fewshot.png")

S = pd.read_csv(T / "r31_fewshot.csv"); S = S[~S.model.str.startswith("03.0")]; A = pd.read_csv(T / "r31_anchor.csv"); L = pd.read_csv(T / "lowprev_thresholds.csv"); L2 = pd.read_csv(T / "lowprev_alignment.csv"); V = pd.read_csv(T / "r31_prevalence.csv")
f, ax = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True, width_ratios=[1, 1, 1.35]); X = [0, 1, 2, 4, 8, 16]
for a, yr, t in ((ax[0], True, "Few-shot, chuyển năm"), (ax[1], False, "Few-shot, LODO (3 nhóm nguồn)")):
    for (m, n), c, mk in zip((("ENS8", "Gộp 8 biểu diễn"), ("raw", "Phổ thô")), C, "os"): a.plot(range(6), S[(S.model == m) & (S.year == yr)].groupby("n0").acc.mean().loc[X], color=c, marker=mk, ms=7, lw=2, mec="white", label=n)
    a.set_xticks(range(6), X); a.set(title=t, xlabel="Trọng số dữ liệu cũ (quy ra số lá)", ylim=(.62, .82)); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_ylabel("Accuracy trung bình (k = 2, 4, 6)"); ax[0].legend(frameon=False, loc="lower left")
g = lambda D, **k: D[np.logical_and.reduce([D[c] == v for c, v in k.items()])].iloc[0]
o, n = g(L, prev=.1, threshold="healthy-anchor z>1.645"), g(L2, prev=.1, model="LR (5 anchors)", threshold="healthy-anchor z>1.645"); q, v, w = g(A, prev=.1, rule="anchor q95"), g(V, prev=.1, mode="A", model="raw"), g(V, prev=.1, mode="B", model="raw")
for (x, y, s), c, mk, (dx, ha) in zip([(o.recall, o.precision_pooled, "03.0: neo cây khỏe\n(không cần lá mẫu)"), (n.recall, n.precision_pooled, "03.0: LR + 5 lá khỏe, z > 1,645"), (q.recall, q.precision, "03.1: gộp 8 + 5 lá khỏe,\nngưỡng từ nguồn"), (v.recall, v.precision, "Phổ thô, ngưỡng 0"), (w.recall, w.precision, "Phổ thô, trừ TB nhóm")], [INK2, C[1], C[0], INK2, INK2], "osDos", [(.02, "left"), (.02, "left"), (.02, "left"), (.02, "left"), (0, "center")]):
    ax[2].scatter(x, y, s=80, color=c, marker=mk, edgecolor="white", zorder=3); ax[2].text(x + dx, y - (.022 if ha == "center" else 0), s, fontsize=9, va="center", ha=ha)
ax[2].axhline(.1, color=INK2, ls="--", lw=1); ax[2].text(.2, .104, "báo động ngẫu nhiên", fontsize=8.5, color=INK2); ax[2].set(xlim=(.18, .92), ylim=(.08, .36), xlabel="Recall", ylabel="Precision gộp", title="Ruộng nhiễm 10%"); ax[2].grid(color=GRID); ax[2].set_axisbelow(True); ax[2].tick_params(length=0)
title(f, "Với mô hình gộp, dữ liệu năm cũ làm few-shot chuyển năm kém đi; ở ruộng nhiễm thấp, 5 lá khỏe có ích nhất"); save(f, "fig6_revision.png")
