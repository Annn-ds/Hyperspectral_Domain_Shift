"""English figures for the README and the ACM draft: results/figures/*.png, and *.pdf in Paper/acm_draft/figures."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import common04; from common04 import RUN4, TAB4, FIG4, R4
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = ["#1f6fc4", "#d9541e", "#00876c", "#8a6d00"]; INK2, GRID = "#555555", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
S = pd.read_csv(TAB4 / "auc_summary.csv").set_index(["map", "input", "mode"]); rd = lambda n: pd.read_csv(TAB4 / f"{n}.csv")


def save(f, n):
    f.savefig(FIG4 / f"{n}.png", dpi=200, bbox_inches="tight"); f.savefig(R4.parents[1] / f"Paper/acm_draft/figures/{n}.pdf", bbox_inches="tight"); plt.close(f)


# 1. paired differences behind H1 and H2
A, Q, V, S1 = rd("primary_h1_h2"), rd("secondary_year"), rd("audit_tests"), rd("strong_h1_h2")
f, ax = plt.subplots(1, 2, figsize=(7, 3.3), constrained_layout=True)
g = lambda T, a, b: T[(T.a == a) & (T.b == b)].iloc[0]
L = [("Q4b: reflectance vs. SNV", g(A, "Q4b, reflectance windows", "Q4b, SNV windows"), 0), ("Q2: with vs. without amplitude", g(A, "Q2 + amplitude channel", "Q2 invariant"), 0), ("Q4a: with vs. without norm", g(A, "Q4a + norm", "Q4a without norm"), 0), ("Dressed-QNN", g(A, "Dressed-QNN, amplitude input", "derivative input"), 0)] + [(m, g(S1, m + ", amplitude", "derivative"), 1) for m in ("SVM-RBF", "Gaussian process", "PLS-DA", "TabPFN-v2", "Random Forest", "XGBoost", "SpectralFormer", "ResNet1D")]
R = [("Q1 vs. twin", g(A, "Q1", "twin"), 0), ("Q2 vs. twin", g(A, "Q2", "twin"), 0), ("Q4b vs. twin", g(A, "Q4b", "twin"), 0), ("Exchange-QNN vs. MLP", g(A, "Exchange-QNN", "MLP"), 0), ("Q1 vs. its input", g(Q, "Q1", "traits"), 0), ("Q2 vs. its input", g(Q, "Q2", "traits"), 0), ("Q4b vs. its input", g(Q, "Q4b", "windows"), 0), ("Q1 vs. Q1 without coupling", g(Q, "Q1", "Q1 separable"), 2), ("Q4b vs. Q4b without coupling", g(V, "Q4b", "Q4b no coupling (classical)"), 2), ("Exchange-QNN vs. Separable", g(Q, "Exchange-QNN", "Separable"), 2)]
for a, D, t, lb in ((ax[0], L, "(a) H1: amplitude kept minus removed", {0: "Quantum model", 1: "Classical ML / DL"}), (ax[1], R, "(b) H2: quantum minus reference", {0: "Classical reference", 2: "Same circuit, no coupling"})):
    for i, (n, r, c) in enumerate(D): a.plot([r.lo, r.hi], [i, i], color=C[c], lw=1.3); a.scatter(r["diff"], i, s=26, color=C[c] if r.p_holm < .05 else "white", edgecolor=C[c], lw=1.2, zorder=3)
    for c, n in lb.items(): a.plot([], [], color=C[c], marker="o", ms=4, lw=1.3, label=n)
    a.scatter([], [], s=26, color="white", edgecolor=INK2, label="not significant"); a.axvline(0, color="k", lw=.7); a.set_yticks(range(len(D)), [n for n, _, _ in D]); a.invert_yaxis(); a.set(title=t, xlabel="Difference in cross-year ROC-AUC", xlim=(-.2, .32)); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True)
    a.legend(loc="upper center", bbox_to_anchor=(.4, -.17), ncol=3, fontsize=6, columnspacing=1).set_in_layout(False)
save(f, "p4_differences")

# 2. gains from unlabelled target spectra
f, ax = plt.subplots(1, 2, figsize=(7, 2.9), constrained_layout=True, sharey=True, sharex=True)
N = [("Dressed-QNN", 0), ("Exchange-QNN", 0), ("Separable-Dressed-QNN", 0), ("PM-Fourier-MLP", 1), ("PM-MLP", 1), ("PLS-DA", 1), ("SVM-RBF", 1), ("Random Forest", 1), ("XGBoost", 1), ("Gaussian process", 1), ("TabPFN-v2", 1), ("ResNet1D", 1), ("SpectralFormer", 1)]; short = {"Separable-Dressed-QNN": "Separable", "PM-Fourier-MLP": "Fourier", "PM-MLP": "MLP"}
for a, i, t in ((ax[0], "derivative", "(a) Derivative input"), (ax[1], "amplitude", "(b) Amplitude input")):
    for k, (m, _) in enumerate(N):
        for kd, c, mk, o in (("year", C[0], "o", -.13), ("env", C[1], "s", .13)): u, v = S.loc[(m, i, "A"), kd], S.loc[(m, i, "B"), kd]; a.annotate("", (v, k + o), (u, k + o), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=6)); a.scatter(u, k + o, s=9, color=c, marker=mk, label={"year": "Cross-year", "env": "Cross-environment"}[kd] if k == 0 else None)
    a.axvline(.5, color=INK2, ls="--", lw=.8); a.set(title=t, xlabel="ROC-AUC, from Mode A (dot) to Mode B (arrow head)", xlim=(.38, .92)); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True)
ax[0].set_yticks(range(len(N)), [short.get(m, m) for m, _ in N]); ax[0].invert_yaxis(); f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=2); save(f, "p4_alignment")
