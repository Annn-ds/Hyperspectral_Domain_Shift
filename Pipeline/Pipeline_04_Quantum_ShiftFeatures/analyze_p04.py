"""results/runs -> results/tables. Independent parts:  python analyze_p04.py primary | strong | drought | mechanism | audit"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import common04
from common04 import RUN4, TAB4
import itertools
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from data_and_splits import TASKS, is_cross_year
from metrics_stats import fast_auc, holm
from bayesian_stats import hier_rope
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
KIND = {t[0]: "year" if is_cross_year(t[0]) else "env" if t[1] == "1B" or t[0] in ("GH->Field", "Field->GH") else "LODO" for t in TASKS}
save = lambda d, n: (d.to_csv(TAB4 / f"{n}.csv", index=False), d)[1]
show = lambda ti, d: print(f"\n== {ti}\n{d.round(3).to_string()}")


def load():
    """{(family, map, input, mode)}: {task: predictions}"""
    c = pd.read_csv(RUN4 / "clover_pred.csv.gz"); c["input"] = "-"; c["map"] = np.where(c.clf == "SVM", c["map"] + " [SVM]", c["map"])
    n = pd.concat([pd.read_csv(RUN4 / f"{f}_pred.csv.gz") for f in ("nets", "ml", "tabpfn", "dl")])
    return {k: {t: x.sort_values("i") for t, x in q.groupby("task")} for k, q in pd.concat([c.drop(columns="clf"), n]).groupby(["map", "input", "mode"])}


def auc_table(P):
    r = pd.DataFrame([dict(map=m, input=i, mode=o, task=t, kind=KIND[t], auc=roc_auc_score(x.y, x.score), brier=((x.prob - x.y) ** 2).mean()) for (m, i, o), q in P.items() for t, x in q.items()])
    return r


def swap(A, B, w, n=4000, seed=0):
    """Plant-level swap test of sum_t w_t (AUC_A - AUC_B); every plant is swapped in all tasks at once."""
    rg = np.random.default_rng(seed); pre = [(w[t], A[t].i.to_numpy(), A[t].y.to_numpy(), rankdata(A[t].score), rankdata(B[t].score)) for t in w]
    def st(sw):
        o = np.zeros(len(sw))
        for c, i, L, a, b in pre: s = sw[:, i]; o += c * (fast_auc(L, np.where(s, b, a)) - fast_auc(L, np.where(s, a, b)))
        return o
    ob = st(np.zeros((1, 114), bool))[0]; nu = np.concatenate([st(rg.random((1000, 114)) < .5) for _ in range(n // 1000)])
    return ob, (1 + (np.abs(nu) >= abs(ob) - 1e-12).sum()) / (n + 1)


def ci(A, B, w, n=1000):
    """Percentile interval from resampling plants within group x class (shared by all tasks)."""
    from data_and_splits import load_all
    _, y, meta, _ = load_all(); key = (meta.group + meta.y.astype(str)).to_numpy(); rg = np.random.default_rng(1); cl = [np.flatnonzero(key == k) for k in np.unique(key)]; o = np.zeros(n)
    W = np.concatenate([np.stack([np.bincount(rg.integers(0, len(c), len(c)), minlength=len(c)) for _ in range(n)]) for c in cl], 1); W = W[:, np.argsort(np.concatenate(cl))].astype(float)
    def wa(x):
        v, i, L = x.score.to_numpy(), x.i.to_numpy(), x.y.to_numpy(); p, q = L == 1, L == 0; K = (v[p][:, None] > v[q]) + .5 * (v[p][:, None] == v[q]); a, b = W[:, i[p]], W[:, i[q]]; return ((a @ K) * b).sum(1) / a.sum(1) / b.sum(1)
    for t, c in w.items(): o += c * (wa(A[t]) - wa(B[t]))
    return np.quantile(o, [.025, .975])


mean_w = lambda k: {t: 1 / sum(v == k for v in KIND.values()) for t in KIND if KIND[t] == k}
YEAR, ENV, ALL = mean_w("year"), mean_w("env"), {t: 1 / 16 for t in KIND}
CONTRAST = {**ENV, **{t: -v for t, v in YEAR.items()}}


def _cmp(A, B, w):
    d, p = swap(A, B, w); lo, hi = ci(A, B, w); m = lambda Q: sum(v * roc_auc_score(Q[t].y, Q[t].score) for t, v in w.items())
    return dict(auc_a=m(A), auc_b=m(B), diff=d, lo=lo, hi=hi, p=p)


def compare(P, rows, w=YEAR, adjust=True):
    """rows: (family, name a, key a, name b, key b)"""
    r = Parallel(8)(delayed(_cmp)(P[a], P[b], w) for _, _, a, _, b in rows)
    o = pd.DataFrame([dict(family=f, a=na, b=nb, **q) for (f, na, _, nb, _), q in zip(rows, r)])
    if adjust: o["p_holm"] = o.groupby("family").p.transform(lambda q: holm(q.to_numpy()))
    return o


F_ = lambda m, o="A": (m, "-", o)
N_ = lambda m, i="amplitude", o="A": (m, i, o)


def h3(P, keys):
    o = []
    for n, m, i in keys:
        a, b = P[m, i, "B"], P[m, i, "A"]; d, p = swap(a, b, CONTRAST); lo, hi = ci(a, b, CONTRAST); e, pe = swap(a, b, ENV); y, py = swap(a, b, YEAR); o.append(dict(family="H3", model=n, gain_env=e, p_env=pe, gain_year=y, p_year=py, diff=d, lo=lo, hi=hi, p=p))
    o = pd.DataFrame(o); o["p_holm"] = holm(o.p.to_numpy()); return o


def primary():
    P = load(); R = save(auc_table(P), "auc_by_task"); M = R.groupby(["map", "input", "mode", "kind"]).auc.mean().unstack("kind")[["year", "env", "LODO"]].reset_index(); save(M, "auc_summary")
    show("AUC, Mode A / B", M[~M["map"].str.contains("SVM\\]")].pivot_table(index=["input", "map"], columns="mode", values=["year", "env", "LODO"]))
    show("AUC with an RBF-SVM readout, Mode A", M[M["map"].str.contains("SVM\\]") & (M["mode"] == "A")])
    H1 = [("H1", "Q2 + amplitude channel", F_("Q2"), "Q2 invariant", F_("Q2 inv")), ("H1", "Q4a + norm", F_("Q4a"), "Q4a without norm", F_("Q4a no norm")), ("H1", "Q4b, reflectance windows", F_("Q4b"), "Q4b, SNV windows", F_("Q4b SNV")), ("H1", "Dressed-QNN, amplitude input", N_("Dressed-QNN"), "derivative input", N_("Dressed-QNN", "derivative"))]
    H2 = [("H2", "Q1", F_("Q1"), "twin", F_("Q1 twin")), ("H2", "Q2", F_("Q2"), "twin", F_("Q2 twin")), ("H2", "Q4b", F_("Q4b"), "twin", F_("Q4b twin")), ("H2", "Exchange-QNN", N_("Exchange-QNN"), "MLP", N_("PM-MLP"))]
    A = save(compare(P, H1 + H2), "primary_h1_h2"); show("PRIMARY H1, H2 (cross-year, Mode A)", A)
    K = [("PROSPECT traits", "traits", "-"), ("Q1", "Q1", "-"), ("Q2", "Q2", "-"), ("Q4b", "Q4b", "-"), ("Exchange-QNN", "Exchange-QNN", "amplitude")]; show("PRIMARY H3", save(h3(P, K), "primary_h3"))
    S = [("vs own input", "Q1", F_("Q1"), "traits", F_("traits")), ("vs own input", "Q2", F_("Q2"), "traits", F_("traits")), ("vs own input", "Q4b", F_("Q4b"), "windows", F_("windows")),
         ("vs old PQK", "Q1", F_("Q1"), "PQK", F_("PQK")), ("vs old PQK", "Q2", F_("Q2"), "PQK", F_("PQK")), ("vs old PQK", "Q1 twin", F_("Q1 twin"), "PQK", F_("PQK")),
         ("entanglement", "Q1", F_("Q1"), "Q1 separable", F_("Q1 separable")), ("entanglement", "Exchange-QNN", N_("Exchange-QNN"), "Separable", N_("Separable-Dressed-QNN")), ("entanglement", "Dressed-QNN", N_("Dressed-QNN"), "Separable", N_("Separable-Dressed-QNN")),
         *[("H1 same change in classical twin / net", x, a, z, b) for x, a, z, b in (("Q2 twin + amplitude", F_("Q2 twin"), "Q2 twin invariant", F_("Q2 twin inv")), ("Q4b twin", F_("Q4b twin"), "Q4b twin SNV", F_("Q4b twin SNV")), *[(m + ", amplitude", N_(m), "derivative", N_(m, "derivative")) for m in ("Exchange-QNN", "Separable-Dressed-QNN", "PM-Fourier-MLP", "PM-MLP")])]]
    show("SECONDARY cross-year", save(compare(P, S), "secondary_year")); show("H1, H2 over all 16 tasks", save(compare(P, H1 + H2, ALL), "primary_all16"))
    rp = []                                                            # four disjoint LODO targets, ROPE +-0.02
    for f, na, a, nb, b in H2:
        e = []
        for t in [t for t in KIND if KIND[t] == "LODO"]: l, h = ci(P[a], P[b], {t: 1.}); e.append((sum([roc_auc_score(P[a][t].y, P[a][t].score), -roc_auc_score(P[b][t].y, P[b][t].score)]), (h - l) / 3.92))
        q = hier_rope(*zip(*e), .02); rp.append(dict(a=na, b=nb, mean=q["mean"], sd=q["sd"], P_quantum_better=q["p_a_better"], P_rope=q["p_rope"], P_classical_better=q["p_b_better"]))
    show("ROPE +-0.02 on 4 LODO targets", save(pd.DataFrame(rp), "rope_lodo"))
    g = pd.read_csv(RUN4 / "clover_geometry.csv"); g["kind"] = g.task.map(KIND); show("geometry, cross-year", save(g.groupby(["kind", "map"]).mean(numeric_only=True).reset_index(), "geometry").query("kind=='year'").merge(M[M["mode"] == "A"][["map", "year"]], on="map"))
    n = pd.read_csv(RUN4 / "nets_geometry.csv"); n["kind"] = n.task.map(KIND); n = n.groupby(["mode", "kind", "input", "map"]).mean(numeric_only=True).drop(columns="seed").reset_index(); save(n, "geometry_nets"); show("nets: single seeds", n[(n.kind == "year")])


ML, DL = ["PLS-DA", "SVM-RBF", "Random Forest", "XGBoost", "Gaussian process", "TabPFN-v2"], ["ResNet1D", "SpectralFormer"]


def strong():
    P = load(); H1 = [("S-H1", m + ", amplitude", N_(m), "derivative", N_(m, "derivative")) for m in ML + DL]
    H2 = [("S-H2 fixed", q, F_(q), m, N_(m, "traits")) for q in ("Q1", "Q2") for m in ML] + [("S-H2 trained", q, N_(q), m, N_(m)) for q in ("Exchange-QNN", "Dressed-QNN") for m in ML + DL]
    show("cross-year, Mode A", save(compare(P, H1 + H2), "strong_h1_h2")); show("H3", save(h3(P, [(m, m, "amplitude") for m in ML + DL]), "strong_h3"))
    o = []                                                             # above chance? labels permuted within domain, shared by tasks
    from data_and_splits import load_all, G
    _, y, meta, _ = load_all(); dom = meta.group.to_numpy(); rg = np.random.default_rng(0); L = np.tile(y, (2000, 1))
    for g in G: i = np.flatnonzero(dom == g); L[:, i] = rg.permuted(L[:, i], axis=1)
    for k in [F_(m) for m in ("traits", "raw", "Q1", "Q2", "Q4b", "PQK")] + [N_(m, i) for m in ("Exchange-QNN", "Dressed-QNN", "PM-MLP", *ML, *DL) for i in ("amplitude", "derivative")] + [N_(m, "traits") for m in ML]:
        nu = np.mean([[((l * r).sum(1) - l.sum(1) * (l.sum(1) + 1) / 2) / (l.sum(1) * (l.shape[1] - l.sum(1)))] for x in [P[k][t] for t in YEAR] for l, r in [(L[:, x.i], rankdata(x.score))]], 0)[0]; ob = np.mean([roc_auc_score(P[k][t].y, P[k][t].score) for t in YEAR]); o.append(dict(map=k[0], input=k[1], year=ob, p=(1 + (nu >= ob).sum()) / 2001))
    o = pd.DataFrame(o); o["p_holm"] = holm(o.p.to_numpy()); show("vs chance, cross-year Mode A", save(o, "vs_chance"))


def drought():
    R = pd.read_csv(RUN4 / "drought.csv"); show("mean AUC", save(R.groupby(["kind", "map"]).auc.mean().unstack("kind").reset_index(), "drought_auc").sort_values("species")); W = R[R.kind == "species"].groupby(["target_species", "map"]).auc.mean().unstack(); rows = []
    PR = [("H1", a, b) for a, b in (("traits", "first derivative"), ("raw", "first derivative"), ("Q2", "Q2 inv"), ("Q4a", "Q4a no norm"), ("Q4b", "Q4b SNV"))] + [("H2", q, q + " twin") for q in ("Q1", "Q2", "Q4b")] + [("mechanism", "Q1", "PQK"), ("mechanism", "Q2", "PQK"), ("vs input", "Q1", "traits"), ("vs input", "Q2", "traits"), ("vs input", "Q4b", "windows")]
    S = np.array(list(itertools.product((1, -1), repeat=len(W))))
    for f, a, b in PR: d = (W[a] - W[b]).to_numpy(); q = np.abs(S @ d / len(d)); rows.append(dict(family=f, a=a, b=b, auc_a=W[a].mean(), auc_b=W[b].mean(), diff=d.mean(), species_positive=int((d > 0).sum()), n_species=len(d), p=(q >= abs(d.mean()) - 1e-12).mean()))
    o = pd.DataFrame(rows); o["p_holm"] = o.groupby("family").p.transform(lambda q: holm(q.to_numpy())); show("species-level sign flip", save(o, "drought_tests"))


def mechanism():
    s = pd.read_csv(RUN4 / "synthetic.csv").groupby(["map", "shift"]).auc.mean().unstack(); show("synthetic shifts, real domains", save(s.reset_index(), "synthetic"))
    a = pd.read_csv(RUN4 / "anchor.csv"); a["kind"] = a.task.map(KIND); show("healthy anchor", save(a.groupby(["kind", "map"])[["auc", "bal_acc", "brier"]].mean().reset_index(), "anchor"))
    h = pd.read_csv(RUN4 / "shots.csv"); h["kind"] = h.task.map(KIND); show("shots", save(h.groupby(["shots", "kind"]).auc.mean().unstack().reset_index(), "shots"))
    q = pd.read_csv(RUN4 / "sensitivity.csv"); q["kind"] = q.task.map(KIND); show("sensitivity, year", save(q.groupby(["map", "alpha", "beta", "kind"], dropna=False).auc.mean().unstack().reset_index(), "sensitivity")); print(pd.read_csv(RUN4 / "geometric_difference.csv").round(3).to_string())


def audit():
    """Post-hoc: is the cross-year gain of Q4b quantum?"""
    P = load(); q = pd.read_csv(RUN4 / "audit_pred.csv.gz"); P.update({(k, "audit", "A"): {t: x.sort_values("i") for t, x in g.groupby("task")} for k, g in q.groupby("map")}); r = auc_table({k: v for k, v in P.items() if k[1] == "audit"}); r["map"] = r["map"].str.replace(r" #\d+", "", regex=True); show("AUC", save(r.groupby(["map", "kind"]).auc.mean().unstack().reset_index(), "audit_auc"))
    r2 = pd.concat([x.assign(map=k[0]) for k, v in P.items() if "Fourier #" in k[0] for x in v.values()]); s = r2.groupby(["map", "task"]).apply(lambda x: roc_auc_score(x.y, x.score)).reset_index(name="auc"); s = s[s.task.map(KIND) == "year"].groupby("map").auc.mean(); print("random Fourier maps, year AUC: min %.3f median %.3f max %.3f" % (s.min(), s.median(), s.max()))
    A = lambda m: (m, "audit", "A"); show("cross-year", save(compare(P, [("audit", "Q4b", A("Q4b"), m, A(m)) for m in ("Q4b no coupling (classical)", "Q4b no coupling, single-qubit only", "polynomial degree 2")] + [("audit", "Q4b", A("Q4b"), "SVM on 8 windows", F_("windows [SVM]")), ("audit", "Q4b no coupling (classical)", A("Q4b no coupling (classical)"), "windows", A("windows"))]), "audit_tests"))
    d = pd.read_csv(RUN4 / "drought.csv"); d["map"] = d["map"].str.replace(r" #\d+", "", regex=True); print(d[(d.kind == "species") & d["map"].isin(set(r["map"]))].groupby("map").auc.mean().round(3).to_string())
    f = pd.read_csv(RUN4 / "sfseeds.csv"); show("SpectralFormer + derivative, 10 seeds", save(f.groupby(["mode", "kind", "seed"]).auc.mean().unstack().reset_index(), "sf_seeds")); show("per task", f.groupby(["mode", "task"]).auc.agg(["mean", "std", "min", "max"]))
    N = [(m, m, "derivative") for m in ("Dressed-QNN", "Exchange-QNN", "Separable-Dressed-QNN", "PM-Fourier-MLP", "PM-MLP", *ML, *DL)]; show("H3 with derivative input (post-hoc)", save(h3(P, N), "h3_derivative"))


if __name__ == "__main__": globals()[sys.argv[1]]()
