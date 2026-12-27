"""Pipeline 03.1, protocol in REVISION_03_1.md:  python refine_p03.py run | analyze | prevalence | test"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import base
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from base import RUNS, TABLES as T
from data_and_splits import *
from run_pipeline03 import _b2, build_data, fewshot_jobs

REPS = {"8 ratios": "sig", "PROSPECT 7": "trait", "PROSPECT + EMSC 11": "phys11", "EMSC": "emsc", "paper_d1": "paper_d1", "SG d1": "d1", "CWT": "cwt", "raw": "raw"}
ENS3, N0 = ["raw", "PROSPECT 7", "CWT"], (0, 1, 2, 4, 8, 16)
KIND = {t[0]: "year" if is_cross_year(t[0]) else "LODO" if t[1] == "1C" else "env" for t in TASKS}


def centre(X, dom, ref=None):
    """Subtract each group's mean, taken over the rows marked in ref (default: all rows of the group)."""
    X = X.copy(); ref = np.ones(len(X), bool) if ref is None else ref
    for g in np.unique(dom):
        X[dom == g] -= X[(dom == g) & ref].mean(0)
    return X


def scaled(X, tr):
    """Source scaling; rows have squared norm of about 10 whatever the number of bands."""
    p = X.shape[1]
    return (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-12) / (np.sqrt(p / 10) if p > 60 else 1)


def pooled_ridge(Zs, ts, Zk, yk, Ze, n0, lam=1.0):
    """Ridge on k shots plus group-centred source rows whose TOTAL weight is n0 leaves (dual form)."""
    tk = 2.0 * yk - 1; A, b = Zk - Zk.mean(0), tk - tk.mean()
    if n0:
        w = np.sqrt(n0 / len(Zs)); A, b = np.vstack([A, w * Zs]), np.r_[b, w * ts]
    return (Ze - Zk.mean(0)) @ (A.T @ np.linalg.solve(A @ A.T + lam * np.eye(len(A)), b))


def nested_pick(d, y, dom, tr):
    """Representation with the best mean AUC on source-only splits (leave-one-group-out if >= 2 groups)."""
    sp = inner_splits(y[tr], dom[tr])
    return max(REPS, key=lambda r: np.mean([roc_auc_score(y[tr[b]], _b2(d[REPS[r]], y, dom, tr[a], tr[b], "LR")) for a, b in sp]))


def _shift(t, d, y, meta):
    dom = meta.group.to_numpy(); tr, te = task_indices(t, meta); out = []
    for md in "AB":
        S = {r: _b2(d[k] if md == "A" else centre(d[k], dom), y, dom, tr, te, "LR") for r, k in REPS.items()}
        S["ENS8"] = np.mean([S[r] for r in REPS], 0); S["ENS3"] = np.mean([S[r] for r in ENS3], 0)
        pick = nested_pick(d, y, dom, tr) if md == "A" else None
        if pick: S["NEST"] = S[pick]
        out += [pd.DataFrame(dict(task=t[0], mode=md, model=m, i=te, y=y[te], score=s, prob=1 / (1 + np.exp(-s)), pick=pick if m == "NEST" else "")) for m, s in S.items()]
    return pd.concat(out)


def _few(j, d, y, dom):
    tr, sh, ev = j["tr"], j["shots"], j["ev"]; out = []; ts = centre((2.0 * y - 1)[:, None], dom)[tr, 0]; S = {}
    for r, k in REPS.items():
        Z = scaled(d[k], tr); Zs = centre(Z[tr], dom[tr])
        for n0 in N0: S[r, n0] = pooled_ridge(Zs, ts, Z[sh], y[sh], Z[ev], n0)
    for n0 in N0: S["ENS8", n0] = np.mean([S[r, n0] for r in REPS], 0)
    return pd.concat([pd.DataFrame(dict(task=j["task"], k=j["k"], rep=j["rep"], model=m, n0=n0, i=ev, y=y[ev], score=s)) for (m, n0), s in S.items()])


def _anchor(t, d, y, meta):
    """5 healthy target leaves replace the target mean. The threshold comes from source leaves only."""
    dom = meta.group.to_numpy(); tr, te = task_indices(t, meta); out = []; H = y == 0
    C = {r: centre(d[k][tr], dom[tr], H[tr]) for r, k in REPS.items()}; oof = np.zeros(len(tr)); al = np.arange(len(tr))
    for a, b in oof_splits(y[tr], dom[tr]):              # healthy centre of the held-out leaves from the fold's training leaves
        for r, k in REPS.items():
            m = np.isin(al, a) & H[tr]; oof[b] += _b2(centre(d[k][tr], dom[tr], m), y[tr], dom[tr], a, b, "LR") / len(REPS)
    thr = np.quantile(oof[H[tr]], .95)
    for q in range(10):
        ev, s = [], []
        an = np.concatenate([np.random.default_rng(q).choice(te[(dom[te] == g) & H[te]], 5, replace=False) for g in np.unique(dom[te])]); e = np.setdiff1d(te, an)
        s = 0
        for r, k in REPS.items():
            Xt = d[k][e].copy()
            for g in np.unique(dom[te]): Xt[dom[e] == g] -= d[k][an[dom[an] == g]].mean(0)
            A = np.vstack([C[r], Xt]); s = s + _b2(A, np.r_[y[tr], y[e]], None, al, np.arange(len(tr), len(A)), "LR") / len(REPS)
        out.append(pd.DataFrame(dict(task=t[0], rep=q, i=e, y=y[e], score=s, thr=thr)))
    return pd.concat(out)


def run():
    d, y, meta = build_data(); dom = meta.group.to_numpy(); d = {k: d[k] for k in REPS.values()}; P = Parallel(12)
    pd.concat(P(delayed(_shift)(t, d, y, meta) for t in TASKS)).to_csv(RUNS / "r31_shift.csv", index=False)
    pd.concat(P(delayed(_few)(j, d, y, dom) for j in fewshot_jobs(y, meta))).to_csv(RUNS / "r31_fewshot.csv.gz", index=False)
    pd.concat(P(delayed(_anchor)(t, d, y, meta) for t in TASKS)).to_csv(RUNS / "r31_anchor.csv", index=False)


def prevalence():
    """Added AFTER the protocol's results: group centring implicitly assumes a balanced target. Same ENS8 / raw model
    with the target centre computed at the stated prevalence (exact weights), fixed threshold 0."""
    d, y, meta = build_data(); dom = meta.group.to_numpy(); rows = []
    for t in TASKS:
        tr, te = task_indices(t, meta); al = np.arange(len(tr) + len(te)); L = y[te]
        for pi in (.05, .1, .2, .5):
            S = {("A", r): _b2(d[k], y, dom, tr, te, "LR") for r, k in REPS.items()}
            for r, k in REPS.items():
                Xt = d[k][te].copy()
                for g in np.unique(dom[te]):
                    i = dom[te] == g; Xt[i] -= pi * Xt[i & (L == 1)].mean(0) + (1 - pi) * Xt[i & (L == 0)].mean(0)
                S["B", r] = _b2(np.vstack([centre(d[k][tr], dom[tr]), Xt]), np.r_[y[tr], L], None, al[:len(tr)], al[len(tr):], "LR")
            for md in "AB":
                for m, s in (("raw", S[md, "raw"]), ("ENS8", np.mean([S[md, r] for r in REPS], 0))):
                    a, b = (s[L == 1] > 0).mean(), (s[L == 0] > 0).mean(); rows.append(dict(task=t[0], prev=pi, mode=md, model=m, recall=a, fpr=b, bal_acc=(a + 1 - b) / 2, flagged=pi * a + (1 - pi) * b))
    q = pd.DataFrame(rows).groupby(["model", "mode", "prev"])[["recall", "fpr", "bal_acc", "flagged"]].mean().reset_index(); q["precision"] = q.prev * q.recall / q.flagged
    q.to_csv(T / "r31_prevalence.csv", index=False); print(q.round(3).to_string())


def analyze():
    from analyze_p03 import _swap
    from metrics_stats import holm
    show = lambda t, x: print(f"\n== {t}\n{x.round(3).to_string()}"); save = lambda x, n: (x.to_csv(T / f"{n}.csv", index=False), x)[1]
    D = pd.read_csv(RUNS / "r31_shift.csv")
    M = D.groupby(["mode", "model", "task"]).apply(lambda g: pd.Series(dict(auc=roc_auc_score(g.y, g.score), acc=((g.score > 0) == g.y).mean(), brier=((g.prob - g.y) ** 2).mean()))).reset_index(); M["kind"] = M.task.map(KIND); save(M, "r31_shift")
    show("AUC", M.pivot_table(index=["mode", "model"], columns="kind", values="auc").assign(all=M.groupby(["mode", "model"]).auc.mean(), acc=M.groupby(["mode", "model"]).acc.mean(), brier=M.groupby(["mode", "model"]).brier.mean()))
    show("AUC per task", M[M.model.isin(["ENS8", "ENS3", "NEST", "raw", "PROSPECT 7"])].pivot_table(index="task", columns=["mode", "model"], values="auc")); print(D[D.model == "NEST"].groupby("task").pick.first().to_dict())
    A5 = pd.read_csv(RUNS / "domain__DI-SpectralFormer-v3.csv"); A5 = A5[(A5.role == "test") & (A5.fold == -1) & (A5["mode"] == "A")]
    g = {(m, md): {t: x for t, x in q.groupby("task")} for (md, m), q in D.groupby(["mode", "model"])}; g["DI-SpectralFormer-v3", "A"] = {t: x for t, x in A5.groupby("task")}
    R = []
    for a, b in [(("ENS8", "A"), ("raw", "A")), (("ENS3", "A"), ("raw", "A")), (("NEST", "A"), ("raw", "A")), (("ENS8", "A"), ("PROSPECT 7", "A")), (("ENS8", "A"), ("DI-SpectralFormer-v3", "A")), (("ENS8", "B"), ("ENS8", "A")), (("raw", "B"), ("raw", "A"))]:
        for kd in ("all", "year"):
            K = [t for t in KIND if kd == "all" or KIND[t] == "year"]; (ob, p) = _swap({t: g[a][t] for t in K}, {t: g[b][t] for t in K}); R.append(dict(a="/".join(a), b="/".join(b), tasks=kd, d_auc=ob[0], p_auc=p[0], d_brier=ob[1], p_brier=p[1]))
    R = pd.DataFrame(R); R["p_auc_holm"] = R.groupby("tasks").p_auc.transform(lambda p: holm(p.to_numpy())); R["p_brier_holm"] = R.groupby("tasks").p_brier.transform(lambda p: holm(p.to_numpy())); show("a - b", save(R, "r31_comparisons"))

    F = pd.read_csv(RUNS / "r31_fewshot.csv.gz"); F["ok"] = ((F.score > 0) == F.y) * 1.
    r = F.groupby(["model", "n0", "task", "k", "rep"]).agg(acc=("ok", "mean")).reset_index(); S = r.groupby(["model", "n0", "task", "k"]).acc.mean().reset_index(); S["year"] = S.task.isin(FEWSHOT_TASKS)
    old = pd.read_csv(T / "fewshot.csv"); old = old[old.model == "target-only-spectrum"][["task", "k", "acc"]].assign(model="03.0 target-only-spectrum", n0=0, year=lambda x: x.task.isin(FEWSHOT_TASKS)); save(pd.concat([S, old]), "r31_fewshot")
    show("few-shot acc, mean over tasks", S.pivot_table(index="model", columns=["year", "n0"], values="acc")); show("ENS8 cells", S[S.model == "ENS8"].pivot_table(index=["task", "k"], columns="n0", values="acc").join(old.set_index(["task", "k"]).acc.rename("03.0")))
    rg = np.random.default_rng(0); O = []
    for m in ["ENS8", *REPS]:
        for yr in (True, False):
            q = F[(F.model == m) & (F.task.isin(FEWSHOT_TASKS) == yr)].groupby(["task", "k", "i", "n0"]).ok.mean().unstack("n0"); c = S[(S.model == m) & (S.year == yr)].pivot_table(index=["task", "k"], columns="n0", values="acc")
            for n0 in N0[1:]:
                e = (q[n0] - q[0]).groupby("i").mean().to_numpy(); nu = (rg.choice([-1, 1], (4000, len(e))) * e).mean(1); w = c[n0] - c[0]
                O.append(dict(model=m, tasks="year" if yr else "LODO", n0=n0, gain=w.mean(), worst=w.min(), cells_below=(w < -.01).sum(), cells=len(w), p=(1 + (abs(nu) >= abs(e.mean()) - 1e-12).sum()) / 4001))
    O = save(pd.DataFrame(O), "r31_fewshot_gain"); show("gain over n0 = 0", O[(O.model == "ENS8") | (O.n0 == 4)])

    L = pd.read_csv(RUNS / "r31_anchor.csv"); rows = []
    for (t, q), x in L.groupby(["task", "rep"]):
        h = x.score > x.thr; y = x.y.to_numpy()
        for pi in (.05, .1, .2):
            a, b = h[y == 1].mean(), h[y == 0].mean(); w = np.where(y == 1, pi / (y == 1).sum(), (1 - pi) / (y == 0).sum()); o = np.argsort(-x.score.to_numpy()); cw = np.cumsum(w[o]); tk = np.zeros(len(x), bool); tk[o[:np.searchsorted(cw, pi) + 1]] = True
            for nm, z in (("anchor q95", h.to_numpy()), ("top pi", tk)):
                a, b = z[y == 1].mean(), z[y == 0].mean(); rows.append(dict(task=t, kind=KIND[t], prev=pi, rule=nm, recall=a, fpr=b, flagged=pi * a + (1 - pi) * b, auc=roc_auc_score(y, x.score), **{f"cost{c}": c * pi * (1 - a) + (1 - pi) * b for c in (2, 5, 10)}))
    q = pd.DataFrame(rows); f = lambda q: q.assign(precision=q.prev * q.recall / q.flagged); c = ["auc", "recall", "fpr", "flagged", "cost2", "cost5", "cost10"]
    show("5 healthy anchors", save(f(q.groupby(["prev", "rule"])[c].mean().reset_index()), "r31_anchor")); show("by kind, 10 %", f(q[q.prev == .1].groupby(["kind", "rule", "prev"])[c].mean().reset_index()))

    X, C = pd.read_csv(RUNS / "external_gate.csv"), pd.read_csv(T / "gate_v2.csv"); s = ["domain_AUC", "nuclear"]; X = X.dropna(subset=s + ["auc"]); mu, sd = X[s].mean(), X[s].std()
    m = LogisticRegression().fit((X[s] - mu) / sd, X.auc < .7); C["risk"] = m.decision_function((C[s] - mu) / sd); fl = (C.auc < .7).to_numpy(); o = roc_auc_score(fl, C.risk)
    pv = C.pivot(index="task", columns="model", values="risk"); fp = C.pivot(index="task", columns="model", values="auc") < .7; nu = [roc_auc_score(fp.to_numpy().ravel(), pv.to_numpy()[rg.permutation(16)].ravel()) for _ in range(2000)]
    show("gate trained on drought only", save(pd.DataFrame([dict(coef_domain_AUC=m.coef_[0, 0], coef_nuclear=m.coef_[0, 1], failure_AUC_train=roc_auc_score(X.auc < .7, m.decision_function((X[s] - mu) / sd)), failure_AUC_clover=o, p=(1 + sum(n >= o for n in nu)) / 2001)]), "r31_gate"))


def test():
    rng = np.random.default_rng(0); d, y, meta = build_data(); dom = meta.group.to_numpy(); d = {k: d[k] for k in REPS.values()}
    ok = lambda n, c: (print("PASS" if c else "FAIL", n), None if c else sys.exit(1))
    B = pd.read_csv(RUNS / "ablation_B2.csv"); B = B[(B.rep == "raw") & (B.clf == "LR") & (B.task == TASKS[0][0])].set_index("i").score
    Q = _shift(TASKS[0], d, y, meta); q = Q[(Q.model == "raw") & (Q["mode"] == "A")].set_index("i").score; ok("raw LR reproduces 03.0", np.abs(q - B.loc[q.index]).max() < 1e-6)
    for t in (TASKS[0], TASKS[8], TASKS[12]):
        te = task_indices(t, meta)[1]; y2 = y.copy(); y2[te] = 1 - y2[te]; ok(f"{t[0]}: target labels never used in A/B", np.allclose(_shift(t, d, y, meta).score, _shift(t, d, y2, meta).score))
    J = fewshot_jobs(y, meta)
    for j in (J[0], J[59], J[-1]): y2 = y.copy(); y2[j["ev"]] = 1 - y2[j["ev"]]; ok(f"few-shot {j['task']} k={j['k']}: only the k labels used", np.allclose(_few(j, d, y, dom).score, _few(j, d, y2, dom).score))
    t = TASKS[8]; te = task_indices(t, meta)[1]; a = _anchor(t, d, y, meta); d2 = {k: v.copy() for k, v in d.items()}
    for v in d2.values(): v[te[y[te] == 1]] += 5 * v[te].std(0)
    b = _anchor(t, d2, y, meta); ok("anchor: infected target leaves affect neither the threshold nor the healthy scores", np.allclose(a.thr, b.thr) and np.allclose(a[a.y == 0].score, b[b.y == 0].score))
    Zs, Zk, Ze = rng.normal(size=(9, 5)), rng.normal(size=(4, 5)), rng.normal(size=(3, 5)); yk = np.array([0, 1, 0, 1]); ts = rng.choice([-1., 1], 9); A = Zk - Zk.mean(0); W = 4 / 9
    ok("pooled ridge == primal weighted ridge", np.allclose(pooled_ridge(Zs, ts, Zk, yk, Ze, 4), (Ze - Zk.mean(0)) @ np.linalg.solve(A.T @ A + W * Zs.T @ Zs + np.eye(5), A.T @ (2. * yk - 1) + W * Zs.T @ ts)))


if __name__ == "__main__":
    for a in sys.argv[1:]: globals()[a]()
