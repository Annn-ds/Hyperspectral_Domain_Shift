"""English figures for the ACM draft, from the stored tables of Pipelines 02/03 -> ../acm_draft/figures/*.pdf"""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; P3 = ROOT / "Pipeline/Pipeline_03_Physics_ReliableShift"; T = P3 / "results/tables"; F = ROOT / "Paper/acm_draft/figures"
sys.path[:0] = [str(P3 / "src"), str(P3)]
import base, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from data_and_splits import load_all
from spectral_physics import clean, clean_wl, paper_d1
C = ["#1f6fc4", "#d9541e", "#00876c", "#8a6d00"]; INK2 = "#555555"; GRID = "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
G = ["2024_GH", "2024_Field", "2025_GH", "2025_Field"]; GN = ["2024 GH", "2024 Field", "2025 GH", "2025 Field"]
def save(f, n): f.savefig(F / f"{n}.pdf", bbox_inches="tight"); plt.close(f)

# 1. class difference of every group, in reflectance and in the first derivative
X, y, meta, wl = load_all(); cwl = clean_wl(wl); g = meta.group.to_numpy()
f, ax = plt.subplots(2, 1, figsize=(3.35, 3.5), sharex=True, constrained_layout=True)
for a, Z, t in ((ax[0], clean(X, wl, 0, smooth=False), "(a) Reflectance"), (ax[1], paper_d1(X, wl), "(b) First derivative (10-nm means)")):
    W = cwl if Z.shape[1] == len(cwl) else None
    if W is None:                                              # derivative: lower wavelength of adjacent pairs
        from spectral_physics import SEGMENTS
        W = np.concatenate([cwl[(cwl >= p) & (cwl <= q)][:-1] for p, q in SEGMENTS]); assert len(W) == Z.shape[1]
    D = np.array([Z[(g == k) & (y == 1)].mean(0) - Z[(g == k) & (y == 0)].mean(0) for k in G]); r = np.corrcoef(D)[np.triu_indices(4, 1)]; print(t, "correlation of difference profiles, all pairs", r.min().round(2), r.max().round(2), "| cross-year same environment (GH, Field)", np.corrcoef(D)[0, 2].round(2), np.corrcoef(D)[1, 3].round(2))
    if a is ax[1]:
        b = W // 10; u = np.unique(b); D = np.array([[d[b == v].mean() for v in u] for d in D / Z.std(0)]); W = u * 10 + 5
    for d, c, n, ls in zip(D, C, GN, ("-", "--", "-", "--")):
        d, w = d.astype(float).copy(), W.astype(float)
        for i in np.flatnonzero(np.diff(w) > 15): d = np.insert(d, i + 1, np.nan); w = np.insert(w, i + 1, w[i] + 1); break
        s = np.split(np.arange(len(w)), np.flatnonzero(np.diff(w) > 15) + 1)
        for j, q in enumerate(s): a.plot(w[q], d[q], color=c, ls=ls, lw=1.1, label=n if j == 0 else None)
    a.axhline(0, color="k", lw=.6); a.set_title(t); a.grid(color=GRID, lw=.5)
ax[0].set_ylabel("Parasitized − healthy"); ax[1].set_ylabel("Parasitized − healthy (SD)"); ax[1].set_xlabel("Wavelength (nm)"); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, columnspacing=1, handlelength=1.6); save(f, "difference_profiles")

# 2. representations and trait effects
B = pd.read_csv(T / "ablation_B2.csv"); B = B[B.kind.isin(["year", "env", "LODO"])].groupby(["clf", "rep", "kind"]).value.mean().unstack(); E = pd.read_csv(T / "effect_sizes.csv", index_col=0)
r = ["PROSPECT 7", "PROSPECT + EMSC 11", "raw", "8 ratios (P02)", "EMSC spectrum", "CWT", "paper_d1", "SG d1 (P02)"]; rn = ["PROSPECT traits (7)", "PROSPECT + EMSC (11)", "Raw reflectance", "Affine-invariant ratios (8)", "EMSC spectrum", "Wavelet (CWT)", "First derivative", "Smoothed derivative"]
f, ax = plt.subplots(1, 3, figsize=(7, 2.75), constrained_layout=True, width_ratios=[1, 1, .95])
for a, clf, t in ((ax[0], "LR", "(a) Logistic regression"), (ax[1], "SVM", "(b) RBF-SVM")):
    for k, n, c, m in (("year", "Cross-year", C[0], "o"), ("env", "Cross-environment", C[1], "s"), ("LODO", "Leave-one-domain-out", C[2], "D")): a.scatter(B.loc[clf].loc[r, k], range(8), s=24, color=c, marker=m, label=n, zorder=3, edgecolor="white", lw=.5)
    a.axvline(.5, color=INK2, ls="--", lw=.8); a.axhline(2.5, color=INK2, ls=":", lw=.8); a.set_yticks(range(8), rn if a is ax[0] else [""] * 8); a.invert_yaxis(); a.set(xlim=(.32, .92), xlabel="ROC-AUC", title=t); a.grid(color=GRID, lw=.5); a.set_axisbelow(True)
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
er = ["N_struct", "Cab", "Car", "Cw", "Cp", "CBC", "Canth", "NIR 800-1100"]; en = ["$N$ (structure)", "Chlorophyll", "Carotenoids", "Water", "Protein", "Other C-based", "Anthocyanin", "NIR reflectance"]; V = E.loc[er, G].to_numpy()
im = ax[2].imshow(V, cmap=LinearSegmentedColormap.from_list("d", ["#b23c10", "#f0f0f0", "#1f6fc4"]), vmin=-4, vmax=4, aspect="auto")
for i, j in np.ndindex(V.shape): ax[2].text(j, i, f"{V[i, j]:+.1f}", ha="center", va="center", fontsize=6.5, color="white" if abs(V[i, j]) > 2.6 else "black")
ax[2].set_xticks(range(4), [n.replace(" ", "\n") for n in GN]); ax[2].set_yticks(range(8), en); ax[2].tick_params(length=0); ax[2].spines[:].set_visible(False); ax[2].set_title("(c) Effect size (Cohen's $d$)"); save(f, "representations")

# 3. retention of quantum features
L = pd.read_csv(T / "qr_latents.csv"); L = L[(L["mode"] == "A") & (L.kind == "year")]; Q = pd.read_csv(T / "qr_fixed_maps.csv"); Q = Q[(Q.input == "trait") & (Q["mode"] == "A") & (Q.kind == "year")].groupby("map")[["transfer", "same_sign"]].mean()
N = ["Dressed-QNN", "Separable-Dressed-QNN", "PM-Fourier-MLP", "PM-MLP"]; NN = ["Dressed-QNN\n(entangled)", "Separable\n(no CNOT)", "Fourier\n(classical)", "MLP\n(classical)"]
f, ax = plt.subplots(1, 2, figsize=(7, 2.35), constrained_layout=True, width_ratios=[1.35, 1])
for i, n in enumerate(N):
    z = L[L.model == n]; h, c = z["head"].mean(), z.ceiling.mean(); s = z.groupby("seed")["head"].mean()
    ax[0].plot([i, i], [h, c], color="#bbbbbb", lw=2, zorder=1); ax[0].scatter([i - .13] * len(s), s, s=7, color=C[0], alpha=.45, label="Trained readout, single seeds" if i == 0 else None); ax[0].scatter(i, h, s=34, color=C[0], label="Trained readout, mean" if i == 0 else None, zorder=3); ax[0].scatter(i, c, s=34, color=C[1], marker="s", label="Readout refitted on target labels" if i == 0 else None, zorder=3)
    ax[0].text(i + .09, h, f"{h:.2f}", va="center"); ax[0].text(i + .09, c, f"{c:.2f}", va="center")
ax[0].axhline(.5, color=INK2, ls="--", lw=.8); ax[0].set_xticks(range(4), NN); ax[0].set(ylim=(.45, .95), xlim=(-.4, 3.5), ylabel="Cross-year ROC-AUC", title="(a) Trained 12-d latents"); ax[0].legend(loc="upper left", ncol=2, fontsize=6.5)
A = [.25, .5, 1.0]
for k, n, c, m in (("product", "Product circuit (no entanglers)", C[2], "s"), ("PQK", "PQK circuit (entangled)", C[0], "o")): ax[1].plot(A, [Q.transfer[f"{k} a={a}"] for a in A], color=c, marker=m, ms=5, lw=1.4, label=n)
ax[1].axhline(Q.transfer["classical x"], color=C[1], lw=1.4, label="Traits without a circuit"); ax[1].axhline(.5, color=INK2, ls="--", lw=.8); ax[1].set(xticks=A, xlabel=r"Encoding bandwidth $\alpha$", title="(b) Fixed maps of PROSPECT traits", ylim=(.4, .95)); ax[1].legend(loc="upper right", fontsize=6.5)
for a in ax: a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
save(f, "retention"); print(Q.round(3))
