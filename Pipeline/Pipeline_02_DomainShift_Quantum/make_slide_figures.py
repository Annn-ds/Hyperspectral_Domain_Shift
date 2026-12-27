"""Explanatory figures for the slide deck -> docs/slide_figures (data, splits, spatial blocks)."""
import sys; from pathlib import Path
R = Path(__file__).resolve().parent; sys.path.insert(0, str(R / "src"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import Rectangle
from data_and_splits import *
from spectral_physics import SEGMENTS, clean, clean_wl
O = R / "docs/slide_figures"; O.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, AX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"; C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 12, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": AX, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left"})
save = lambda f, n: (f.savefig(O / n, dpi=170, bbox_inches="tight", facecolor="white"), plt.close(f))
X, y, meta, wl = load_all(); dom = meta.group.to_numpy()

# 1. mean spectra, removed water bands, the wavelengths used by the 8 signatures
f, ax = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True, width_ratios=[1.35, 1])
for (a, b) in [(350, 399), (1356, 1480), (1791, 2021), (2397, 2500)]: ax[0].axvspan(a, b, color="#f4d9cc", lw=0)
for g, c in zip(G, C):
    for l, ls in ((0, "--"), (1, "-")): ax[0].plot(wl, X[(dom == g) & (y == l)].mean(0), color=c, ls=ls, lw=1.6)
ax[0].set(xlim=(350, 2500), ylim=(0, .72), xlabel="Bước sóng (nm)", ylabel="Phản xạ", title="Phổ trung bình: 4 nhóm × 2 lớp")
for w in (580, 635, 670, 700, 715, 740, 780, 850, 970, 1150, 1200, 1265, 1520, 1621, 1660, 1696, 1788): ax[0].axvline(w, color=INK2, lw=.6, alpha=.5, ymax=.07)
ax[0].text(1418, .66, "hấp thụ\nnước", ha="center", fontsize=10, color="#c4471a"); ax[0].text(1906, .66, "hấp thụ\nnước", ha="center", fontsize=10, color="#c4471a")
from matplotlib.lines import Line2D
ax[0].legend([Line2D([], [], color=c, lw=2) for c in C] + [Line2D([], [], color=INK2, ls="-"), Line2D([], [], color=INK2, ls="--")], G + ["nhiễm", "khỏe"], frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(.5, -.15), fontsize=11)
ax[0].grid(color=GRID); ax[0].set_axisbelow(True)
for g, c in zip(G, C):
    d = X[(dom == g) & (y == 1)].mean(0) - X[(dom == g) & (y == 0)].mean(0); ax[1].plot(wl, d, color=c, lw=1.6, label=g)
for (a, b) in [(350, 399), (1356, 1480), (1791, 2021), (2397, 2500)]: ax[1].axvspan(a, b, color="#f4d9cc", lw=0)
ax[1].axhline(0, color=INK2, lw=1); ax[1].set(xlim=(350, 2500), xlabel="Bước sóng (nm)", ylabel="Phản xạ nhiễm − khỏe", title="Hiệu trung bình (nhiễm − khỏe)"); ax[1].grid(color=GRID); ax[1].set_axisbelow(True); ax[1].legend(frameon=False, fontsize=10)
save(f, "s_spectra.png")

# 2. the 16 tasks: source / target per group
f, ax = plt.subplots(figsize=(9.5, 8.6), constrained_layout=True); L = {"1A": "Chuyển năm", "1B": "Chuyển môi trường", "1C": "LODO 3→1", "1D": "Gộp 2→2"}
n = {g: (dom == g).sum() for g in G}
for i, t in enumerate(TASKS):
    for j, g in enumerate(G):
        s, d = g in t[2], g in t[3]; ax.add_patch(Rectangle((j, i), .94, .86, color=C[0] if s else C[1] if d else "#eeeeec"))
        if s or d: ax.text(j + .47, i + .45, "train" if s else "test", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
ax.set_xlim(0, 4); ax.set_ylim(16, 0); ax.set_xticks(np.arange(4) + .47, [f"{g}\n(n = {n[g]})" for g in G]); ax.set_yticks(np.arange(16) + .43, [t[0] for t in TASKS]); ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.xaxis.tick_top()
for i in (4, 8, 12): ax.axhline(i - .07, color=INK, lw=1.2)
for i, k in zip((2, 6, 10, 14), L): ax.text(4.08, i, L[k], va="center", fontsize=12, color=INK, fontweight="bold")
save(f, "s_tasks.png")

# 3. spatial-proxy blocks inside one group (2025_GH) and the two CV schemes
g = "2025_GH"; ix = np.flatnonzero(dom == g); nir = clean(X, wl)[:, clean_wl(wl) >= 730][ix]; cl = spectral_clusters(nir, y[ix])
Z = (nir - nir.mean(1, keepdims=True)) / nir.std(1, keepdims=True); Z -= Z.mean(0); P = Z @ np.linalg.svd(Z, full_matrices=False)[2][:2].T
f, ax = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True, width_ratios=[1.1, 1, 1]); u = np.unique(cl)
cc = {k: C[i % 4] for i, k in enumerate(sorted(u[u < 100]))}; cc.update({k: C[i % 4] for i, k in enumerate(sorted(u[u >= 100]))})
for k in u:
    m = cl == k; ax[0].scatter(P[m, 0], P[m, 1], s=70, color=cc[k], marker="o" if k < 100 else "^", edgecolor="white", lw=1)
ax[0].set(title=f"{g}: 4 cụm phổ trong mỗi lớp", xlabel="PC1 (NIR, SNV)", ylabel="PC2"); ax[0].grid(color=GRID); ax[0].set_axisbelow(True)
ax[0].legend([Line2D([], [], marker="o", ls="", color=INK2), Line2D([], [], marker="^", ls="", color=INK2)], ["khỏe (màu = cụm)", "nhiễm (màu = cụm)"], frameon=False, loc="best", fontsize=10)
o = np.lexsort((cl, y[ix]))
for a, sch, t in ((ax[1], "random", "CV ngẫu nhiên: cây cùng cụm\nở cả train và test"), (ax[2], "blocked", "CV chia khối: cả cụm\nra test cùng lúc")):
    sp = within_splits(sch, y[ix], cl, 0); M = np.zeros((4, len(ix)))
    for fo, (_, te) in enumerate(sp): M[fo, te] = 1
    M = M[:, o]
    for fo in range(4):
        for j in range(len(ix)): a.add_patch(Rectangle((j, fo), .9, .8, color=C[1] if M[fo, j] else "#dfe6ee"))
    a.set_xlim(0, len(ix)); a.set_ylim(4, -.6); a.set_yticks(np.arange(4) + .4, [f"fold {k + 1}" for k in range(4)]); a.set_xticks([]); a.tick_params(length=0); a.spines[:].set_visible(False); a.set_title(t)
    b = np.r_[0, np.flatnonzero(np.diff(cl[o]) != 0) + 1, len(ix)]
    for s_, e_ in zip(b[:-1], b[1:]): a.add_patch(Rectangle((s_, -.5), e_ - s_ - .2, .32, color=cc[cl[o][s_]]))
    a.set_xlabel("46 cây, xếp theo lớp rồi theo cụm (dải màu trên cùng = cụm)")
save(f, "s_blocked_cv.png")

# 4. random vs blocked accuracy (within group)
W = pd.read_csv(R / "results/tables/within.csv"); q = W.groupby("group")[["random", "blocked"]].mean().loc[G]; m = W.groupby("model")[["random", "blocked"]].mean().sort_values("random")
f, ax = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
for a, Q, t in ((ax[0], q, "Theo nhóm (trung bình 10 mô hình)"), (ax[1], m, "Theo mô hình (trung bình 4 nhóm)")):
    yy = np.arange(len(Q)); a.hlines(yy, Q.blocked, Q.random, color=AX, lw=3); a.scatter(Q.random, yy, s=90, color=C[0], zorder=3, label="CV ngẫu nhiên"); a.scatter(Q.blocked, yy, s=90, color=C[1], zorder=3, label="CV chia khối")
    a.set_yticks(yy, Q.index); a.set(title=t, xlabel="Accuracy"); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2); save(f, "s_within.png")
print(pd.Series(cl).value_counts().sort_index().to_dict(), q.round(3).to_dict(), (W.random - W.blocked).mean().round(3), (W["drop"] > 0).mean().round(3), len(W))
