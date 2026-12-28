"""Part 2 figures (English): preprocessing, shapes of the computed features, representation spaces."""
import make_figures as M                                       # style, save(), common04
from make_figures import *
import manifold as V
from manifold import *
from matplotlib.colors import LinearSegmentedColormap
C, save = M.C, M.save                                         # names shadowed by the star imports
from sklearn.manifold import Isomap
d, y, dom, meta = clover(); cwl = R.clean_wl_(); HC, PC = C[0], C[1]; yr = np.array([g[:4] for g in dom]); GN = ["2024\nGH", "2024\nField", "2025\nGH", "2025\nField"]
eff = lambda F: np.array([[(F[(dom == g) & (y == 1), k].mean() - F[(dom == g) & (y == 0), k].mean()) / (np.sqrt((F[(dom == g) & (y == 1), k].var(ddof=1) + F[(dom == g) & (y == 0), k].var(ddof=1)) / 2) + 1e-9) for g in G] for k in range(F.shape[1])])
def line(a, w, v, **k):
    for j, s in enumerate(np.split(np.arange(len(w)), np.flatnonzero(np.diff(w) > 15) + 1)): a.plot(w[s], v[s], **{**k, "label": k.get("label") if j == 0 else None})

# A. preprocessing
f, ax = plt.subplots(1, 3, figsize=(7, 2.35), constrained_layout=True); tr, te = np.flatnonzero(yr == "2024"), np.flatnonzero(yr == "2025")
Xr = d["raw"]; line(ax[0], cwl, (Xr[te].mean(0) - Xr[tr].mean(0)) / Xr[tr].std(0), color=C[0], lw=1.2, label="Reflectance"); X1 = d["d1"]; line(ax[0], cwl, (X1[te].mean(0) - X1[tr].mean(0)) / X1[tr].std(0), color=C[1], lw=.6, alpha=.8, label="Smoothed derivative")
ax[0].axhline(0, color="k", lw=.6); ax[0].set(title="(a) Offset 2024 to 2025", xlabel="Wavelength (nm)", ylabel="Mean shift (source SD)"); ax[0].legend(fontsize=6)
q = pd.read_csv(TAB4 / "prep_inputs.csv"); n = ["trait", "raw", "win", "paper_d1", "hyb"]; nn = ["PROSPECT\ntraits", "Reflect-\nance", "8 win-\ndows", "First\nderivative", "Network\ninput"]
for o, k, c, l in ((-.2, "year", C[0], "Cross-year"), (.2, "env", C[1], "Cross-environment")): ax[1].bar(np.arange(5) + o, [100 * q[(q.input == i) & (q.kind == k)].clipped_tgt.iloc[0] for i in n], .36, color=c, label=l)
ax[1].set_xticks(range(5), nn, fontsize=5); ax[1].set(title="(b) Values beyond 3 SD", ylabel="Share clipped (%)"); ax[1].legend(fontsize=6)
r = pd.read_csv(TAB4 / "regular.csv"); r = r[r.kind == "year"].set_index("map")
for m, l, c, s in (("traits", "PROSPECT traits", C[0], "-"), ("raw", "Reflectance", C[0], "--"), ("first derivative", "First derivative", C[1], "-"), ("Q4b", "Q4b (quantum)", C[2], "-"), ("Q4b no coupling", "Q4b, no coupling", C[2], ":"), ("PQK", "Generic PQK", C[3], "-")): ax[2].plot(range(-3, 4), r.loc[m, [str(k) for k in range(-3, 4)]].astype(float), color=c, ls=s, lw=1.3, label=l)
ax[2].axvline(0, color=INK2, lw=.6, ls="--"); ax[2].axhline(.5, color=INK2, lw=.6); ax[2].set(title="(c) Readout regularization", xlabel="log$_{10}$ C  (weaker to the right)", ylabel="Cross-year ROC-AUC", ylim=(.4, 1.02)); ax[2].legend(fontsize=5, ncol=2, loc="upper center", columnspacing=1, handlelength=1.6)
for a in ax: a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
save(f, "p4_preprocessing")

# B. shape of the features
Z = zscore(d["trait"], np.arange(114))[:, ORDER]; W = zscore(d["win"], np.arange(114)); wn = ["Blue", "Green", "Red", "Red edge", "NIR 1", "NIR 2", "SWIR 1", "SWIR 2"]; tn = ["N", "Cab", "Car", "Cw", "Cp", "CBC", "Canth"]; e8 = [f"{k}–{k+1}" for k in range(1, 8)]
H = [("Reflectance", d["win"], wn), ("PROSPECT traits", d["trait"][:, ORDER], tn), ("Generic PQK", legacy(Z[:, np.argsort(ORDER)]), [f"{p} {tn[ORDER.index(k)] if 0 else ['N','Cab','Car','Canth','Cw','Cp','CBC'][k]}" for p in "XYZ" for k in range(7)]), ("Q1", q1(Z), [f"X {t}" for t in tn] + [f"J {tn[i]}–{tn[j]}" for i, j in EDGES]), ("Q4b spin chain", spin(W), [f"Z {k+1}" for k in range(8)] + [f"Y {k+1}" for k in range(8)] + ["J " + e for e in e8] + ["S " + e for e in e8])]
f = plt.figure(figsize=(7, 5.6), constrained_layout=True); s = f.subfigures(2, 1, height_ratios=[1, 1.65]); ax = s[0].subplots(1, 2)
for a, X_, t in ((ax[0], Xr, "(a) Reflectance"), (ax[1], X1 * 1e3, "(b) Smoothed derivative")):
    for u, ls in (("2024", "-"), ("2025", "--")):
        for c, col, l in ((0, HC, "healthy"), (1, PC, "parasitized")): line(a, cwl, X_[(yr == u) & (y == c)].mean(0), color=col, ls=ls, lw=1, label=f"{u} {l}")
    a.set(title=t, xlabel="Wavelength (nm)", ylabel="Reflectance" if a is ax[0] else "Change per nm (×10$^{-3}$)"); a.grid(color=GRID, lw=.5)
ax[0].legend(fontsize=6); ax = s[1].subplots(1, 5, width_ratios=[1] * 5); cm = LinearSegmentedColormap.from_list("d", ["#b23c10", "#f4f4f4", "#1f6fc4"])
for i, (a, (t, F, nm)) in enumerate(zip(ax, H)):
    E = eff(F); im = a.imshow(E, cmap=cm, vmin=-2.5, vmax=2.5, aspect="auto"); st = (np.abs(np.sign(E).sum(1)) == 4); a.set_yticks(range(len(nm)), nm, fontsize=5.5 if len(nm) < 25 else 4.6); a.set_xticks(range(4), GN, fontsize=5); a.tick_params(length=0); a.spines[:].set_visible(False); a.axvline(1.5, color="white", lw=1.5); a.set_title(f"({'cdefg'[i]}) {t}\n{st.sum()} of {len(st)} keep sign", fontsize=5.8); print(t, st.sum(), len(st))
s[1].colorbar(im, ax=ax, shrink=.6, aspect=25, pad=.01, label="Effect of parasitism (Cohen's $d$)"); save(f, "p4_feature_shapes")

# C. response curves: one feature against its own input, for several values of a neighbouring input
f, ax = plt.subplots(1, 3, figsize=(7, 2.1), constrained_layout=True, sharey=True); g = np.linspace(-3, 3, 121)
for v, c in ((-2, C[1]), (0, INK2), (2, C[0])):
    x = np.zeros((121, 7)); x[:, 1] = g; x[:, [0, 2, 6]] = v; ax[0].plot(g, legacy(x)[:, 1], color=c, lw=1.4, label=f"neighbours at {v:+d} SD" if v else "neighbours at 0"); x = np.zeros((121, 7)); x[:, 1] = g; x[:, [0, 2, 4]] = v; ax[1].plot(g, q1(x)[:, 1], color=c, lw=1.4); w = np.zeros((121, 8)); w[:, 4] = g; w[:, [3, 5]] = v; ax[2].plot(g, spin(w)[:, 4], color=c, lw=1.4)
for a, t in zip(ax, (r"(a) Generic PQK, $\langle X\rangle$", r"(b) Q1, $\langle X\rangle$", r"(c) Q4b, $\langle Z\rangle$")): a.axhline(0, color="k", lw=.5); a.set(title=t, xlabel="Own input (SD)"); a.grid(color=GRID, lw=.5)
ax[0].set_ylabel("Feature value"); ax[0].legend(fontsize=6); save(f, "p4_response")

# D. representation spaces for 2024 -> 2025
t = [q for q in TASKS if q[0] == "2024->2025"][0]; tr, te = task_indices(t, meta); L = dict(np.load(RUN4 / "latent_SpectralFormer.npz")); o = maps(d, y, dom, tr); K = [("First derivative", o["first derivative"]), ("PROSPECT traits", o["traits"]), ("Generic PQK", o["PQK"]), ("Q4b spin chain", o["Q4b"]), ("SpectralFormer, Mode A", L[f"derivative|A|{t[0]}|0"].astype(float)), ("SpectralFormer, Mode B", L[f"derivative|B|{t[0]}|0"].astype(float))]
f, ax = plt.subplots(2, 6, figsize=(7.2, 3.1), constrained_layout=True)
for k, (n, F) in enumerate(K):
    S = scale(F, tr); w = S[tr][y[tr] == 1].mean(0) - S[tr][y[tr] == 0].mean(0); w /= np.linalg.norm(w); u = S @ w; Q = S - np.outer(u, w); v = Q @ np.linalg.svd(Q - Q.mean(0), full_matrices=False)[2][0]; a_ = roc_auc_score(y[te], u[te]); I = Isomap(n_neighbors=8, n_components=2).fit_transform(S)
    for a, P_ in ((ax[0, k], np.c_[u, v]), (ax[1, k], I)):
        for c, col in ((0, HC), (1, PC)): i = tr[y[tr] == c]; j = te[y[te] == c]; a.scatter(*P_[i].T, s=9, facecolor="none", edgecolor=col, lw=.6); a.scatter(*P_[j].T, s=9, color=col, lw=0, alpha=.85)
        a.set_xticks([]); a.set_yticks([])
    ax[0, k].axvline((u[tr][y[tr] == 1].mean() + u[tr][y[tr] == 0].mean()) / 2, color=INK2, lw=.7, ls="--"); ax[0, k].set_title(n + f"\nAUC along axis {a_:.2f}", fontsize=5.8)
ax[0, 0].set_ylabel("Residual PC 1", fontsize=6.5); ax[1, 0].set_ylabel("Isomap 2", fontsize=6.5); [a.set_xlabel("Source class axis", fontsize=6.5) for a in ax[0]]; [a.set_xlabel("Isomap 1", fontsize=6.5) for a in ax[1]]
h = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc=("none" if s_ else c), mec=c) for c in (HC, PC) for s_ in (1, 0)]; f.legend(h, ["Healthy, 2024 (source)", "Healthy, 2025 (target)", "Parasitized, 2024 (source)", "Parasitized, 2025 (target)"], loc="outside lower center", ncol=4, fontsize=6.5); save(f, "p4_manifold")

# E. nearest-neighbour transfer
T = pd.read_csv(TAB4 / "manifold_auc.csv").query("metric == 'knn5'").set_index(["map", "input", "mode"]); N = [("first derivative", "-", "First derivative"), ("windows SNV", "-", "SNV windows"), ("raw", "-", "Reflectance"), ("traits", "-", "PROSPECT traits"), ("PQK", "-", "Generic PQK"), ("Q1", "-", "Q1"), ("Q1 twin", "-", "Q1 twin"), ("Q2", "-", "Q2"), ("Q4b", "-", "Q4b"), ("Q4b no coupling", "-", "Q4b, no coupling"), ("Dressed-QNN", "derivative", "Dressed-QNN, derivative"), ("Dressed-QNN", "amplitude", "Dressed-QNN, amplitude"), ("PM-MLP", "derivative", "MLP, derivative"), ("PM-MLP", "amplitude", "MLP, amplitude"), ("SpectralFormer", "derivative", "Transformer, derivative")]
f, a = plt.subplots(figsize=(3.35, 3.7), constrained_layout=True)
for k, (m, i, n) in enumerate(N):
    for kd, c, mk, off in (("year", C[0], "o", -.15), ("env", C[1], "s", .15)): u, v = T.loc[(m, i, "A"), kd], T.loc[(m, i, "B"), kd]; a.annotate("", (v, k + off), (u, k + off), arrowprops=dict(arrowstyle="-|>", color=c, lw=1, shrinkA=0, shrinkB=0, mutation_scale=6)); a.scatter(u, k + off, s=9, color=c, marker=mk, label={"year": "Cross-year", "env": "Cross-environment"}[kd] if k == 0 else None)
a.axvline(.5, color=INK2, ls="--", lw=.8); a.set_yticks(range(len(N)), [n for *_, n in N]); a.invert_yaxis(); a.set(xlabel="Nearest-neighbour ROC-AUC\nMode A (dot) to Mode B (arrow)", xlim=(.45, .92)); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True); f.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=2); save(f, "p4_neighbours")
