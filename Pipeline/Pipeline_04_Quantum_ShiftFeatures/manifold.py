"""Part 2: preprocessing audit and geometry of the representation spaces (no trained readout).
  python manifold.py audit | prep | latents <Dressed-QNN|PM-MLP|SpectralFormer> | geometry | tests | scaling | scaling_ext | regular"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import common04
from common04 import RUN4, TAB4
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, silhouette_score
import run_pipeline04 as R
from run_pipeline04 import clover, maps, pred, readout, zscore
from data_and_splits import *
from qmaps import *
from analyze_p04 import KIND, save, show, compare, h3


# ------------------------------------------------------------------ preprocessing
def audit():
    from spectral_physics import SEGMENTS, clean_wl, clean
    from splice_and_prospect import splice_correct, LO, HI, TRAITS
    X, y, meta, wl = load_all(); S, J = splice_correct(X, wl); c = clean(X, wl, smooth=False); g = meta.group.to_numpy(); rows = []
    print("shape", X.shape, "| missing", int(np.isnan(X).sum()), "| duplicates", len(X) - len(np.unique(X.round(8), axis=0)), "| kept channels", c.shape[1], "min %.4f max %.4f" % (c.min(), c.max()), "| channels < 0:", int((c < 0).sum()), "> 1:", int((c > 1).sum()))
    hf = c - clean(X, wl, 0); u = c / np.linalg.norm(c, axis=1, keepdims=True)
    for d in G:
        i = np.flatnonzero(g == d)
        for l in (0, 1):
            k = i[y[i] == l]; m = u[k].mean(0); a = np.degrees(np.arccos(np.clip(u[k] @ m / np.linalg.norm(m), -1, 1))); q = np.median(np.abs(a - np.median(a))) * 1.4826
            rows.append(dict(domain=d, label=l, n=len(k), mean_NIR=X[k][:, (wl >= 800) & (wl <= 1100)].mean(), step_1000=np.abs(J[k, 0]).mean(), step_1800=np.abs(J[k, 1]).mean(), noise_1e4=hf[k].std() * 1e4, max_angle_deg=a.max(), outliers=int((a > np.median(a) + 5 * q).sum())))
    show("raw spectra by domain and class", save(pd.DataFrame(rows), "prep_raw_audit"))
    d, y, dom, meta = clover(); P = np.exp(d["trait"]); print("traits at a bound (within 1 %):", {t: int(((P[:, k] < LO[k] * 1.01) | (P[:, k] > HI[k] * .99)).sum()) for k, t in enumerate(TRAITS)})
    from scipy.stats import skew
    o = []
    for t in TASKS:
        tr, te = task_indices(t, meta)
        for n in ("trait", "win", "raw", "paper_d1", "hyb"):
            X_ = d[n]; mu, sd = X_[tr].mean(0), X_[tr].std(0) + 1e-12; Z = (X_ - mu) / sd; w = X_.copy(); w[te] = w[te] * 3 + 7; ok = np.array_equal(zscore(X_, tr)[tr], zscore(w, tr)[tr])
            o.append(dict(kind=KIND[t[0]], input=n, raw_scale_ratio=X_[tr].std(0).max() / X_[tr].std(0).min(), src_mean=np.abs(Z[tr].mean(0)).max(), src_sd=np.abs(Z[tr].std(0) - 1).max(), src_skew=np.abs(skew(Z[tr])).mean(), target_mean_shift=np.abs(Z[te].mean(0)).mean(), target_sd=Z[te].std(0).mean(), clipped_src=(np.abs(Z[tr]) > 3).mean(), clipped_tgt=(np.abs(Z[te]) > 3).mean(), no_leak=ok))
    o = pd.DataFrame(o); print("source features unchanged when target spectra are altered:", bool(o.no_leak.all())); show("inputs after source standardisation", save(o.groupby(["input", "kind"]).mean(numeric_only=True).reset_index(), "prep_inputs"))


def _prep_task(t, V, y, dom, meta):
    tr, te = task_indices(t, meta); o = []
    Sc = {"none (centred)": lambda X: X - X[tr].mean(0), "one global SD": lambda X: (X - X[tr].mean(0)) / X[tr].std(), "z-score": lambda X: (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-12), "z-score, clip 3": lambda X: zscore(X, tr),
          "robust (median, IQR), clip 3": lambda X: np.clip((X - np.median(X[tr], 0)) / ((np.subtract(*np.percentile(X[tr], [75, 25], axis=0))) / 1.349 + 1e-12), -3, 3), "min-max": lambda X: 2 * (X - X[tr].min(0)) / (np.ptp(X[tr], axis=0) + 1e-12) - 1}
    from sklearn.linear_model import LogisticRegression
    a = lambda s: roc_auc_score(y[te], s); lin = lambda Z: LogisticRegression(C=1., max_iter=3000).fit(Z[tr] / max(Z.shape[1] / 8, 1) ** .5, y[tr]).decision_function(Z[te] / max(Z.shape[1] / 8, 1) ** .5)
    for n, X in V.items(): o.append(dict(part="spectrum", variant=n, model="logistic regression", auc=a(readout(*(lambda Z: (Z[tr], y[tr], Z[te]))(zscore(X, tr))))))
    for n, f in Sc.items():
        for m, X in (("raw + LR", V["splice corrected"]), ("PROSPECT + LR", V["_trait"])): o.append(dict(part="scaler", variant=n, model=m, auc=a(lin(f(X)))))
        for m, q in (("Q1", lambda: q1(f(V["_trait"])[:, ORDER])), ("PQK", lambda: legacy(f(V["_trait"]))), ("Q4b", lambda: spin(f(V["_win"]))), ("Q4b no coupling", lambda: R.spin_classical(f(V["_win"])))): F = q(); o.append(dict(part="scaler", variant=n, model=m, auc=a(readout(F[tr], y[tr], F[te]))))
    return [dict(q, task=t[0], kind=KIND[t[0]]) for q in o]


def prep():
    from run_pipeline03 import build_data
    from spectral_physics import clean, clean_wl
    from splice_and_prospect import splice_correct
    X, y, meta, wl = load_all(); d, _, dom, _ = clover(); S = splice_correct(X, wl)[0]; c = lambda A, **k: clean(A, wl, smooth=False, **k); r = d["raw"]
    V = {"as published": c(X), "splice corrected": c(S), "splice + smoothing": clean(S, wl, 0), "splice + absorbance log(1/R)": -np.log10(c(S).clip(1e-4)), "splice + vector norm": c(S) / np.linalg.norm(c(S), axis=1, keepdims=True), "splice + SNV": snv(c(S)), "splice + EMSC": d["emsc"], "splice + first derivative": d["paper_d1"], "splice + smoothed derivative": d["d1"], "_trait": d["trait"], "_win": d["win"]}
    def job(t):
        v = {k: x for k, x in V.items()}; return _prep_task(t, {**v}, y, dom, meta)
    o = pd.DataFrame([q for a in Parallel(12)(delayed(job)(t) for t in TASKS) for q in a]); o = o[~o.variant.str.startswith("_")]; o.to_csv(RUN4 / "prep.csv", index=False)
    q = save(o.groupby(["part", "model", "variant", "kind"], sort=False).auc.mean().unstack().reset_index(), "prep_ablation"); show("preprocessing", q)


# ------------------------------------------------------------------ latents of trained networks
def latents(m, seeds=3):
    from torch.func import functional_call
    import nets_p03 as N
    from train_torch import DEV, standardise
    from run_pipeline03 import domain_jobs, masks, onehot
    from spectral_physics import binned
    d, y, dom, meta = clover(); A, B = domain_jobs(y, dom, meta, folds=False); J = A + B; W, T_ = masks(J, len(y)); out = {}
    if m == "SpectralFormer": inp, nm = {"derivative": np.concatenate([np.repeat(binned(d["d1"], R.clean_wl_())[:, None], 3, 1), np.zeros((114, 3, 3))], 2)}, "SpectralFormer-scratch"
    else: inp, nm = {"amplitude": R.amplitude67(d), "derivative": d["hyb"]}, m
    for i, X in inp.items():
        par = N.fit_nets(nm, X, y, onehot(dom), W, T_, seeds=seeds, want_params=True)[2]; net = N.NETS[nm]().to(DEV)
        for k, j in enumerate(J):
            x = torch.tensor(standardise(X, W[k] > 0, T_[k] if T_[k].any() else None, onehot(dom)), device=DEV).float()
            for s in range(seeds):
                with torch.no_grad(): out[f"{i}|{j['mode']}|{j['task']}|{s}"] = functional_call(net, ({a: v[k * seeds + s].to(DEV) for a, v in par.items()}, dict(net.named_buffers())), (x,), {"train": False})[1].cpu().numpy()
    np.savez_compressed(RUN4 / f"latent_{m}.npz", **out)


# ------------------------------------------------------------------ geometry
def scale(F, tr): F = F[:, F[tr].std(0) > 1e-9]; return (F - F[tr].mean(0)) / F[tr].std(0) / F.shape[1] ** .5


def knn(D, ys, k):
    ix = np.argsort(D, 1)[:, :k]; w = 1 / (np.take_along_axis(D, ix, 1) + 1e-9); return (w * ys[ix]).sum(1) / w.sum(1)


def twonn(D):
    s = np.sort(D + np.diag(np.full(len(D), np.inf)), 1); r = np.sort(s[:, 1] / s[:, 0]); r = r[:int(.9 * len(r))]; f = np.arange(1, len(r) + 1) / len(D); x = np.log(r); return (x @ -np.log(1 - f)) / (x @ x)


def geom(F, y, tr, te):
    Z = scale(F, tr); D = cdist(Z, Z); X = D[np.ix_(te, tr)]; same = y[te][:, None] == y[tr][None]; u = np.r_[tr, te]; E = D[np.ix_(u, u)]
    A = np.where(np.argsort(np.argsort(E, 1), 1) <= 6, E, 0); gd = shortest_path(np.maximum(A, A.T), directed=False); gd[np.isinf(gd)] = gd[np.isfinite(gd)].max() * 2; gd = gd[len(tr):, :len(tr)]
    e = 2 * X.mean() - D[np.ix_(tr, tr)].mean() - D[np.ix_(te, te)].mean()
    return {"knn5": knn(X, y[tr], 5), "knn3": knn(X, y[tr], 3), "knn9": knn(X, y[tr], 9), "geodesic5": knn(gd, y[tr], 5)}, dict(domain_gap=e / X.mean(), class_ratio=X[same].mean() / X[~same].mean(), silhouette_src=silhouette_score(D[np.ix_(tr, tr)], y[tr], metric="precomputed"), silhouette_tgt=silhouette_score(D[np.ix_(te, te)], y[te], metric="precomputed"), dimension=twonn(E))


KEEP = ["raw", "first derivative", "traits", "PQK", "Q1", "Q1 twin", "Q2", "Q2 inv", "Q2 twin", "windows", "windows SNV", "Q4b", "Q4b SNV", "Q4b twin"]


def _geom_task(t, d, y, dom, meta, L):
    tr, te = task_indices(t, meta); per = dom.copy().astype(object); per[te] = "target"; P, Q = [], []; F = []
    for md, p in (("A", None), ("B", per)):
        o = maps(d, y, dom, tr, p); F += [(k, "-", md, [o[k]]) for k in KEEP] + [("Q4b no coupling", "-", md, [R.spin_classical(o["windows"])])]
        F += [(m, i, md, [z[f"{i}|{md}|{t[0]}|{s}"].astype(float) for s in range(3)]) for m, z in L.items() for i in ("amplitude", "derivative") if f"{i}|{md}|{t[0]}|0" in z]
    for m, i, md, fs in F:
        r = [geom(f, y, tr, te) for f in fs]
        for n in r[0][0]: P.append(pred(te, y, np.mean([a[n] for a, _ in r], 0), task=t[0], map=m, input=i, mode=md, metric=n))
        Q.append(dict(task=t[0], kind=KIND[t[0]], map=m, input=i, mode=md, **pd.DataFrame([b for _, b in r]).mean().to_dict()))
    return P, Q


def geometry():
    d, y, dom, meta = clover(); L = {m: dict(np.load(RUN4 / f"latent_{m}.npz")) for m in ("Dressed-QNN", "PM-MLP", "SpectralFormer")}; r = Parallel(12)(delayed(_geom_task)(t, d, y, dom, meta, L) for t in TASKS)
    pd.concat([p for a, _ in r for p in a]).to_csv(RUN4 / "manifold_pred.csv.gz", index=False); pd.DataFrame([q for _, b in r for q in b]).to_csv(RUN4 / "manifold_geometry.csv", index=False)


def tests():
    p = pd.read_csv(RUN4 / "manifold_pred.csv.gz"); a = p.groupby(["metric", "mode", "input", "map", "task"]).apply(lambda x: roc_auc_score(x.y, x.score)).reset_index(name="auc"); a["kind"] = a.task.map(KIND)
    T = save(a.groupby(["metric", "mode", "input", "map", "kind"]).auc.mean().unstack().reset_index(), "manifold_auc"); show("nearest-neighbour transfer, cross-year", T.pivot_table(index=["input", "map"], columns=["mode", "metric"], values="year")); show("cross-environment, knn5", T[T.metric == "knn5"].pivot_table(index=["input", "map"], columns="mode", values=["env", "LODO"]))
    g = pd.read_csv(RUN4 / "manifold_geometry.csv"); show("geometry", save(g.groupby(["kind", "mode", "input", "map"]).mean(numeric_only=True).reset_index(), "manifold_geometry").query("kind != 'LODO'").pivot_table(index=["input", "map"], columns=["kind", "mode"], values=["domain_gap", "class_ratio", "silhouette_tgt"])); show("dimension, source silhouette (year, A)", g[(g.kind == "year") & (g["mode"] == "A")].groupby(["input", "map"])[["dimension", "silhouette_src"]].mean())
    F = lambda m, i="-": (m, i, "A"); D = "Dressed-QNN"; out = []
    for met in ("knn5", "knn3", "knn9", "geodesic5"):
        P = {k: {t: x.sort_values("i") for t, x in q.groupby("task")} for k, q in p[p.metric == met].groupby(["map", "input", "mode"])}
        S = [("H1", a, F(a), b, F(b)) for a, b in (("raw", "first derivative"), ("traits", "first derivative"), ("Q2", "Q2 inv"), ("Q4b", "Q4b SNV"))] + [("H1", D + " amplitude", F(D, "amplitude"), "derivative", F(D, "derivative"))]
        S += [("H2", a, F(a), b, F(b)) for a, b in (("Q1", "Q1 twin"), ("Q2", "Q2 twin"), ("Q4b", "Q4b twin"), ("Q4b", "Q4b no coupling"))] + [("H2", D, F(D, "amplitude"), "MLP", F("PM-MLP", "amplitude"))]
        out.append(compare(P, S).assign(metric=met)); h = h3(P, [("traits", "traits", "-"), ("Q1", "Q1", "-"), ("Q4b", "Q4b", "-"), (D, D, "derivative"), ("SpectralFormer", "SpectralFormer", "derivative")]); out.append(h.assign(metric=met, a=h.model, b="gain env - gain year"))
    o = save(pd.concat(out), "manifold_tests"); show("PRIMARY k = 5", o[o.metric == "knn5"].drop(columns=["metric", "model"])); show("robustness: difference (p_holm)", o.assign(v=o["diff"].map("{:+.3f}".format) + " (" + o.p_holm.map("{:.3f}".format) + ")").pivot_table(index=["family", "a", "b"], columns="metric", values="v", aggfunc="first"))


# ------------------------------------------------------------------ post-hoc: per-channel z-score or one common scale?
CS = 10. ** np.arange(-3, 4)
REP = {"raw": "raw", "PROSPECT traits": "trait", "8 windows": "win", "SNV windows": "win_snv", "first derivative": "paper_d1", "smoothed derivative": "d1", "EMSC spectrum": "emsc", "wavelet": "cwt", "8 ratios": "sig"}


def _fit(X, tr, ev, y, how, C):
    from sklearn.linear_model import LogisticRegression
    Z = X - X[tr].mean(0); Z = Z / (Z[tr].std(0) + 1e-12) if how == "per channel" else Z / Z[tr].std(); Z = Z / max(Z.shape[1] / 8, 1) ** .5
    return LogisticRegression(C=C, max_iter=5000).fit(Z[tr], y[tr]).decision_function(Z[ev])


def _scal(t, n, X, y, dom, meta):
    tr, te = task_indices(t, meta); o, P = [], []
    for h in ("per channel", "one scale"):
        S = [_fit(X, tr, te, y, h, c) for c in CS]; sp = inner_splits(y[tr], dom[tr]); v = [np.mean([roc_auc_score(y[tr][b], _fit(X[tr], a, b, y[tr], h, c)) for a, b in sp]) for c in CS]; k = int(np.argmax(np.round(v, 6)))
        o += [dict(task=t[0], kind=KIND[t[0]], rep=n, scaler=h, C=c, auc=roc_auc_score(y[te], s)) for c, s in zip(CS, S)]; P += [pred(te, y, S[3], task=t[0], map=n, input=h, mode="C = 1"), pred(te, y, S[k], task=t[0], map=n, input=h, mode="C by source CV")]
    return o, P


def scaling():
    d, y, dom, meta = clover(); r = Parallel(12)(delayed(_scal)(t, n, d[k], y, dom, meta) for n, k in REP.items() for t in TASKS); o = pd.DataFrame([q for a, _ in r for q in a]); o.to_csv(RUN4 / "scaling.csv", index=False); p = pd.concat([q for _, b in r for q in b]); p.to_csv(RUN4 / "scaling_pred.csv.gz", index=False)
    show("cross-year AUC over C", save(o.groupby(["kind", "rep", "scaler", "C"], sort=False).auc.mean().unstack().reset_index(), "scaling").query("kind == 'year'")); P = {k: {t: x.sort_values("i") for t, x in q.groupby("task")} for k, q in p.groupby(["map", "input", "mode"])}
    a = p.groupby(["mode", "map", "input", "task"]).apply(lambda x: roc_auc_score(x.y, x.score)).reset_index(name="auc"); a["kind"] = a.task.map(KIND); show("all shifts", save(a.groupby(["mode", "map", "input", "kind"]).auc.mean().unstack().reset_index(), "scaling_auc")); S = []
    for md in ("C = 1", "C by source CV"):
        S += [("scale, " + md, n, (n, "one scale", md), "per channel", (n, "per channel", md)) for n in REP] + [("H1 one scale, " + md, a_, (a_, "one scale", md), b_, (b_, "one scale", md)) for a_ in ("raw", "PROSPECT traits") for b_ in ("first derivative", "smoothed derivative", "EMSC spectrum", "8 ratios")]
    Q = pd.read_csv(RUN4 / "clover_pred.csv.gz"); Q = Q[(Q.clf == "LR") & (Q["mode"] == "A") & Q["map"].isin(["Q1", "Q4b"])]; P.update({(m, "q", ""): {t: x.sort_values("i") for t, x in g.groupby("task")} for m, g in Q.groupby("map")})
    S += [("H2 vs simple model", q, (q, "q", ""), "traits, one scale", ("PROSPECT traits", "one scale", "C = 1")) for q in ("Q1", "Q4b")]; show("tests, cross-year", save(compare(P, S), "scaling_tests"))


def _reg(t, d, y, dom, meta):
    tr, te = task_indices(t, meta); o = maps(d, y, dom, tr); z = lambda k: zscore(d[k], tr); P = []; o = {k: o[k] for k in KEEP}; o.update({"Q4b no coupling": R.spin_classical(o["windows"]), "smoothed derivative": z("d1"), "EMSC spectrum": z("emsc"), "8 ratios": z("sig"), "PROSPECT + EMSC": z("phys11")})
    return [pred(te, y, _fit(F, tr, te, y, "per channel", c), task=t[0], map=n, input=str(k - 3), mode="A") for n, F in o.items() for k, c in enumerate(CS)]


def regular():
    d, y, dom, meta = clover(); p = pd.concat([q for r in Parallel(12)(delayed(_reg)(t, d, y, dom, meta) for t in TASKS) for q in r]); p.to_csv(RUN4 / "regular_pred.csv.gz", index=False); p["input"] = p.input.astype(int)
    P = {k: {t: x.sort_values("i") for t, x in q.groupby("task")} for k, q in p.groupby(["map", "input", "mode"])}; a = pd.DataFrame([dict(map=k[0], logC=k[1], kind=KIND[t], auc=roc_auc_score(x.y, x.score)) for k, q in P.items() for t, x in q.items()]).groupby(["kind", "map", "logC"]).auc.mean().unstack()
    save(a.reset_index(), "regular"); show("AUC over log10 C", a); F = lambda m, c=-2: (m, c, "A"); S = [("H1, C = 0.01", a_, F(a_), b_, F(b_)) for a_ in ("traits", "raw") for b_ in ("first derivative", "smoothed derivative", "EMSC spectrum", "8 ratios")] + [("H1, C = 0.01", a_, F(a_), b_, F(b_)) for a_, b_ in (("Q2", "Q2 inv"), ("Q4b", "Q4b SNV"))]
    S += [("H2, C = 0.01", a_, F(a_), b_, F(b_)) for a_, b_ in (("Q1", "Q1 twin"), ("Q2", "Q2 twin"), ("Q4b", "Q4b twin"), ("Q4b", "Q4b no coupling"), ("Q1", "traits"), ("Q2", "traits"), ("Q4b", "traits"), ("PQK", "traits"))] + [("C = 0.01 vs 1", m, F(m), "C = 1", F(m, 0)) for m in ("traits", "raw", "first derivative", "Q1", "Q4b", "PQK")]
    show("tests, cross-year", save(compare(P, S), "regular_tests"))


def scaling_ext():
    """Drought collection, transfer between species: same comparison on independent data."""
    from external_eval import load, feats
    from sklearn.linear_model import LogisticRegression
    X, m = load("drought"); k = (m.Days_Into_Treatment >= 7).to_numpy(); X, m = X[k], m[k].reset_index(drop=True); y = (m.Treatment == "droughted").astype(int).to_numpy(); rg = np.random.default_rng(0); keep = []
    for g, i in m.groupby("Species").groups.items(): c = [np.asarray(i)[y[i] == v] for v in (0, 1)]; n = min(60, *map(len, c)); keep += [*rg.choice(c[0], n, replace=False), *rg.choice(c[1], n, replace=False)]
    m, y, X = m.loc[keep].reset_index(drop=True), y[keep], X[keep]; F = feats(X, m); sp = m.Species.to_numpy(); o = []
    for n, Z in (("raw", X), ("PROSPECT traits", F["trait"]), ("first derivative", F["paper_d1"]), ("EMSC spectrum", F["emsc"])):
        for h in ("per channel", "one scale"):
            for g in np.unique(sp):
                s = _fit(Z, np.flatnonzero(sp == g), np.arange(len(y)), y, h, 1.); o += [dict(rep=n, scaler=h, source=g, target=q, auc=roc_auc_score(y[sp == q], s[sp == q])) for q in np.unique(sp) if q != g]
    o = pd.DataFrame(o); show("drought, between species", save(o.groupby(["rep", "scaler"]).auc.mean().unstack().reset_index(), "scaling_drought")); w = o.pivot_table(index=["rep", "target"], columns="scaler", values="auc"); print((w["one scale"] - w["per channel"]).unstack().round(3).to_string())


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
