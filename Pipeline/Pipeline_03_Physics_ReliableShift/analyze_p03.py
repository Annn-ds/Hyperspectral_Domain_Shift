"""results/runs -> results/tables. Parts can run in parallel:
  python analyze_p03.py domain | compare | gate | extgate | conformal | fewshot | lowprev | ablation"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import base
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from base import P02, RUNS, TABLES as T
from bayesian_stats import *
from data_and_splits import *
from domain_adapt import threshold_transport
from domain_gate_v2 import *
from metrics_stats import all_metrics, fast_auc, holm
from prevalence_uda import *
from run_pipeline03 import CORE, EXTRA, FS_TASKS, build_data, fname
ORDER = [t[0] for t in TASKS]; TIER = {t[0]: t[1] for t in TASKS}
KIND = {t: "year" if is_cross_year(t) else "env" if TIER[t] == "1B" or t in ("GH->Field", "Field->GH") else "LODO" for t in ORDER}
LODO = [t for t in ORDER if t.startswith("LODO")]
P2 = ["PQK-SVM", "DR-VQC", "Spectral-QCNN", "di-PLS-DA", "CORAL-SVM-RBF", "MixStyle-ResNet1D", "DI-SpectralFormer", "Dressed-QNN", "Physics-QKA-SVM"]
save = lambda d, n: (d.to_csv(T / f"{n}.csv", index=False), d)[1]
show = lambda ti, d: print(f"\n== {ti}\n{d.round(3).to_string()}")
load, meta = None, None
YA, META = load_all()[1:3]


def runs(stage="domain", ms=None):
    return pd.concat([pd.read_csv(fname(stage, m)) for m in (ms or CORE + EXTRA)], ignore_index=True)


def p02_runs(ms=None):
    return pd.concat([pd.read_csv(P02 / f"results/runs/domain__{m}.csv") for m in (ms or P2 + ["PM-MLP"])], ignore_index=True)


full = lambda D: D[(D.role == "test") & (D.fold == -1)]


def calib(D):
    """BCTS parameters per (model, task) from source out-of-fold scores."""
    return {k: bcts_fit(g.score.to_numpy(), g.y.to_numpy()) for k, g in D[D.role == "oof"].groupby(["model", "task"])}


def domain():
    D = runs(); cal = calib(D); rows = []
    for (m, md, t), g in full(D).groupby(["model", "mode", "task"]):
        s, L = g.score.to_numpy(), g.y.to_numpy(); a, b = cal[m, t]; b0 = dict(model=m, task=t, tier=TIER[t], kind=KIND[t])
        rows.append({**b0, "variant": md, **all_metrics(L, s, g.prob.to_numpy())})
        p = sig(a * s + b); q, pi = mlls(p); lg = np.log(q.clip(1e-9) / (1 - q).clip(1e-9)); rows.append({**b0, "variant": md + "+MLLS", "est_prev": pi, **all_metrics(L, lg, q)})
        th = threshold_transport(s); rows.append({**b0, "variant": md + "+T", **all_metrics(L, s, sig(a * (s - th)), th)})
    M = save(pd.DataFrame(rows), "domain_metrics")
    show("mean over 16 tasks", M.groupby(["variant", "model"])[["auc", "acc", "bal_acc", "mcc", "sens", "spec", "brier", "ece"]].mean())
    show("AUC by kind", M[M.variant.isin(["A", "B"])].pivot_table(index="model", columns=["variant", "kind"], values="auc"))
    show("by kind and variant (7 core)", M[M.model.isin(CORE)].groupby(["kind", "variant"])[["auc", "acc", "brier", "ece"]].mean())
    # chance: labels shuffled inside each group, shared by all tasks
    rng = np.random.default_rng(0); B = 2000; dom = META.group.to_numpy(); perm = np.tile(YA, (B, 1)); rows = []
    for g in G: i = np.flatnonzero(dom == g); perm[:, i] = rng.permuted(perm[:, i], axis=1)
    def ap(R, L): n1 = L.sum(1); return ((L * rankdata(R)).sum(1) - n1 * (n1 + 1) / 2) / (n1 * (L.shape[1] - n1))
    for (m, md), g in full(D).groupby(["model", "mode"]):
        for kd in ("all", "year", "env", "LODO"):
            S = [x for t, x in g.groupby("task") if kd in ("all", KIND[t])]; ob = np.mean([roc_auc_score(x.y, x.score) for x in S]); nu = np.mean([ap(x.score.to_numpy(), perm[:, x.i]) for x in S], 0)
            rows.append(dict(model=m, mode=md, kind=kd, mean_auc=ob, p=(1 + (nu >= ob).sum()) / (B + 1)))
    C = pd.DataFrame(rows); C["p_holm"] = C.groupby(["mode", "kind"]).p.transform(lambda p: holm(p.to_numpy())); save(C, "vs_chance")
    show("vs chance", C.pivot_table(index="model", columns=["mode", "kind"], values=["mean_auc", "p_holm"]))
    save(pd.DataFrame([dict(n=n, auc_vs_chance=mdd(n)[0], delta_auc=mdd(n)[1]) for n in (20, 24, 44, 46, 48, 66, 70, 114)]), "mdd")


def _swap(A_, B_, n=4000, seed=0):
    """Plant-level swap test on the mean AUC and Brier difference over tasks."""
    rg = np.random.default_rng(seed); pre = []
    for t in A_: x, z = A_[t].sort_values("i"), B_[t].sort_values("i"); L = x.y.to_numpy(); pre.append((x.i.to_numpy(), L, rankdata(x.score), rankdata(z.score), ((x.prob - L) ** 2).to_numpy(), ((z.prob - L) ** 2).to_numpy()))
    def st(sw):
        o = np.zeros((2, len(sw)))
        for i, L, r1, r2, b1, b2 in pre:
            s = sw[:, i]; o[0] += (fast_auc(L, np.where(s, r2, r1)) - fast_auc(L, np.where(s, r1, r2))) / len(pre); o[1] += ((b1 - b2) * np.where(s, -1, 1)).mean(1) / len(pre)
        return o
    ob = st(np.zeros((1, 114), bool))[:, 0]; nu = np.concatenate([st(rg.random((1000, 114)) < .5) for _ in range(n // 1000)], 1)
    return ob, (1 + (np.abs(nu) >= np.abs(ob)[:, None] - 1e-12).sum(1)) / (n + 1)


def _boot(x, z, f, B=1000):
    rg = np.random.default_rng(0); L = x.y.to_numpy(); a, b = x.score.to_numpy(), z.score.to_numpy(); pa, pb = x.prob.to_numpy(), z.prob.to_numpy(); c0, c1 = np.flatnonzero(L == 0), np.flatnonzero(L == 1)
    ix = np.concatenate([rg.choice(c0, (B, len(c0))), rg.choice(c1, (B, len(c1)))], 1); y_ = np.r_[np.zeros(len(c0), int), np.ones(len(c1), int)]
    if f == "auc": return roc_auc_score(L, a) - roc_auc_score(L, b), (fast_auc(y_, a[ix]) - fast_auc(y_, b[ix])).std()
    d = (pa - L) ** 2 - (pb - L) ** 2; return d.mean(), d[ix].mean(1).std()


def compare():
    D = full(pd.concat([runs(), runs("quantum", ["Dressed-QNN", "Separable-Dressed-QNN", "PM-Fourier-MLP", "PM-MLP"]).assign(model=lambda d: "QA:" + d.model), p02_runs().assign(model=lambda d: "P02:" + d.model)]))
    g = {(m, md): {t: x for t, x in q.groupby("task")} for (m, md), q in D.groupby(["model", "mode"])}
    PR = [("EPO/di-PLS-v3", "P02:di-PLS-DA"), ("SPORT/PORTO-PLS", "P02:di-PLS-DA"), ("UOT-GP-ARD", "P02:CORAL-SVM-RBF"), ("UOT-GP-ARD", "P02:PQK-SVM"), ("DI-SpectralFormer-v3", "P02:DI-SpectralFormer"), ("DI-SpectralFormer-v3", "SpectralFormer-scratch"),
          ("Phys-ResNet1D", "P02:MixStyle-ResNet1D"), ("MPS-TensorNet", "P02:DR-VQC"), ("MPS-TensorNet", "P02:Spectral-QCNN"), ("TabPFN-v2", "UOT-GP-ARD"),
          ("QA:Dressed-QNN", "P02:Dressed-QNN"), ("QA:Dressed-QNN", "QA:Separable-Dressed-QNN"), ("QA:Dressed-QNN", "QA:PM-Fourier-MLP"), ("QA:Dressed-QNN", "QA:PM-MLP")]
    rows = []
    for md in "AB":
        for a, b in PR:
            ob, p = _swap(g[a, md], g[b, md])
            for f, rp, k in (("auc", .02, 0), ("brier", .01, 1)):
                e = [_boot(g[a, md][t].sort_values("i"), g[b, md][t].sort_values("i"), f) for t in LODO]; h = hier_rope(*zip(*e), rp, tau_scale=.1 if f == "auc" else .05)
                rows.append(dict(mode=md, a=a, b=b, metric=f, diff16=ob[k], p_swap=p[k], lodo_mean=np.mean([x[0] for x in e]), post_mean=h["mean"], post_sd=h["sd"], p_above=h["p_a_better"], p_rope=h["p_rope"], p_below=h["p_b_better"]))
    R = pd.DataFrame(rows); R["p_holm"] = R.groupby(["mode", "metric"]).p_swap.transform(lambda p: holm(p.to_numpy())); save(R, "comparisons"); show("a - b", R)


SIGS = ["domain_AUC", "MMD2_rbf", "DI_med", "out_AOA", "LPD_med", "simca_out", "ESS", "RMSE_RTM_ratio"]; MSIG = ["ATC", "nuclear", "disagreement"]


def gate():
    d, y, meta = build_data(); dom = meta.group.to_numpy(); D = runs(ms=CORE); te = full(D)[full(D)["mode"] == "A"]; rows, S = [], {}
    for t in TASKS:
        tr, ts = task_indices(t, meta); fo = oof_splits(y[tr], dom[tr]); S[t[0]] = gate_signals(d["trait"][tr], y[tr], d["trait"][ts], fo, d["rmse"][tr], d["rmse"][ts])
    piv = {t: q.pivot(index="i", columns="model", values="score") for t, q in te.groupby("task")}
    for t in ORDER:
        dis = ((piv[t]["UOT-GP-ARD"] > 0) != (piv[t]["DI-SpectralFormer-v3"] > 0)).mean()
        for m in CORE:
            o = D[(D.role == "oof") & (D.model == m) & (D.task == t)]; x = te[(te.model == m) & (te.task == t)]; xb = full(D)[(full(D)["mode"] == "B") & (full(D).model == m) & (full(D).task == t)]
            nr = nuclear_norm(x.prob.to_numpy()) / nuclear_norm(o.prob.to_numpy())
            rows.append(dict(task=t, kind=KIND[t], model=m, auc_src=roc_auc_score(o.y, o.score), auc=roc_auc_score(x.y, x.score), acc=((x.score > 0) == x.y).mean(), auc_B=roc_auc_score(xb.y, xb.score), ATC=atc(o.prob.to_numpy(), o.y.to_numpy(), x.prob.to_numpy()), nuclear=nr, disagreement=dis, decision=route(S[t], dis, nr), **S[t]))
    R = save(pd.DataFrame(rows), "gate_v2"); g2 = pd.read_csv(P02 / "results/tables/gate.csv").set_index("task").decision
    q = R.groupby("task").agg(kind=("kind", "first"), auc=("auc", "mean"), auc_B=("auc_B", "mean"), fail=("auc", lambda a: (a < .7).mean()), decision=("decision", lambda a: "/".join(sorted(set(a)))), **{s: (s, "first") for s in SIGS + ["disagreement"]}).loc[ORDER]; q["decision_P02"] = g2; q0 = q.copy(); save(q.reset_index(), "gate_v2_tasks"); show("gate v2", q)
    show("by decision", R.groupby("decision").agg(auc=("auc", "mean"), auc_B=("auc_B", "mean"), fail=("auc", lambda a: (a < .7).mean()), n=("auc", "size")))
    good = R.groupby("task").auc.mean() >= .7; op = R.groupby("task").decision.apply(lambda a: (a != "RED").mean()); print("tasks with mean AUC>=.70 opened:", (op[good] > .5).sum(), "/", good.sum(), "| cross-year RED:", (q[q.kind == "year"].decision == "RED").sum(), "/ 6")
    # task-level permutation, Holm over all signals
    rg = np.random.default_rng(0); A = R.pivot(index="task", columns="model", values="auc").loc[ORDER].to_numpy(); F = A < .7; rows = []
    for s in SIGS + MSIG + ["gate_red"]:
        V = (R.assign(gate_red=(R.decision == "RED") * 1.).pivot(index="task", columns="model", values=s).loc[ORDER].to_numpy(float)); sg_ = -1 if s in ("LPD_med", "ESS", "ATC", "nuclear") else 1
        rho = lambda V: spearmanr(V.mean(1), A.mean(1))[0]; fa = lambda V: roc_auc_score(F.ravel(), sg_ * V.ravel()); o, f = rho(V), fa(V)
        nu = [(rho(V[p]), fa(V[p])) for p in (rg.permutation(16) for _ in range(2000))]
        rows.append(dict(signal=s, rho_target_auc=o, p=(1 + sum(abs(a) >= abs(o) - 1e-12 for a, _ in nu)) / 2001, failure_AUC=f, p_failure=(1 + sum(b >= f - 1e-12 for _, b in nu)) / 2001))
    q = pd.DataFrame(rows); q["p_holm"], q["p_failure_holm"] = holm(q.p), holm(q.p_failure); save(q, "gate_v2_meta"); show("meta (16 tasks)", q)
    O = pd.read_csv(P02 / "results/tables/gate.csv").set_index("task").loc[ORDER]; p2 = pd.read_csv(P02 / "results/tables/domain_metrics.csv"); p2 = p2[(p2.variant == "A") & p2.model.isin(P2)].groupby("task").auc.mean().loc[ORDER]
    c = []                                                               # does the finding that motivated the gate survive a change of features / models?
    for s in ("domain_AUC", "MMD2_rbf", "DI_med"):
        for fn, V in (("8 ratios (P02)", O[s]), ("7 PROSPECT traits", q0[s])):
            for mn, a in (("P02 models", p2.to_numpy()), ("P03 models", A.mean(1))): c.append(dict(signal=s, features=fn, models=mn, rho=spearmanr(V, a)[0], p=spearmanr(V, a)[1], rho_without_year=spearmanr(V[q0.kind != "year"], a[(q0.kind != "year").to_numpy()])[0]))
    show("replication of P02's gate correlations", save(pd.DataFrame(c), "gate_replication"))
    print("ATC mean abs error of predicted accuracy", (R.ATC - R.acc).abs().mean().round(3)); save(R.groupby("kind").apply(lambda g: pd.Series(dict(acc=g.acc.mean(), ATC=g.ATC.mean(), mae=(g.ATC - g.acc).abs().mean()))).reset_index(), "atc")


def extgate():
    R = pd.read_csv(RUNS / "external_gate.csv"); Dm = sorted(R.source.unique()); n = len(Dm); rows = []
    for sub, Q in (("all pairs", R), ("source AUC >= .70", R[R.auc_src >= .7])):
        show(sub + " by decision", Q.groupby("decision").agg(auc=("auc", "mean"), acc=("acc", "mean"), n=("auc", "size"))); rg = np.random.default_rng(0)
        cube = lambda s: Q.groupby(["source", "target"])[s].mean().unstack().reindex(index=Dm, columns=Dm).to_numpy()
        A = cube("auc")
        for s in SIGS + MSIG:
            V = R.groupby(["source", "target"])[s].mean().unstack().reindex(index=Dm, columns=Dm).to_numpy()
            def st(V): k = np.isfinite(A) & np.isfinite(V); return spearmanr(V[k], A[k])[0]
            o = st(V); nu = [st(V[np.ix_(p, p)]) for p in (rg.permutation(n) for _ in range(1000))]        # domains relabelled jointly (QAP)
            fl = (Q.auc < .7); v = Q[s] * (-1 if s in ("LPD_med", "ESS", "ATC", "nuclear") else 1); rows.append(dict(subset=sub, signal=s, pairs=int(np.isfinite(A).sum()), rho=o, p=(1 + sum(abs(a) >= abs(o) for a in nu)) / 1001, failure_AUC=roc_auc_score(fl, v)))
        nn = Q[Q.kind != "phase"]; print("without same-plant (phase) pairs:", nn.groupby("decision").auc.agg(["mean", "size"]).round(3).to_dict())
    q = pd.DataFrame(rows); q["p_holm"] = q.groupby("subset").p.transform(lambda p: holm(p.to_numpy())); save(q, "gate_external"); show("external gate", q); save(R.groupby(["kind", "decision"]).agg(auc=("auc", "mean"), n=("auc", "size")).reset_index(), "gate_external_decisions")


def conformal():
    from chemometrics_ortho import pls_fit
    d, y, meta = build_data(); dom = meta.group.to_numpy(); D = runs(ms=CORE); rows, rc = [], []
    for t in TASKS:
        tr, ts = task_indices(t, meta); X = d["phys11"]; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; Z = (X - mu) / sd; F = Z @ pls_fit(Z[tr], y[tr] - y[tr].mean(), 3)
        ws, wt = density_ratio(F[tr], F[ts], C=1.0); W = pd.Series(ws, tr); e = ess(ws)
        for m in CORE:
            q = D[(D.model == m) & (D.task == t[0]) & (D["mode"] == "A")]; o = q[q.role == "oof"]; x = q[(q.fold == -1)].set_index("i").loc[ts]
            sc = np.where(o.y == 1, 1 - o.prob, o.prob); St = np.column_stack([x.prob, 1 - x.prob])
            for nm, wc, wv in (("unweighted", np.ones(len(o)), np.ones(len(ts))), ("WCP", W.loc[o.i].to_numpy(), wt)):
                C = wcp_sets(sc, wc, wv, St); sz = C.sum(1); cv = C[np.arange(len(ts)), y[ts]]; rows.append(dict(method=nm, model=m, task=t[0], kind=KIND[t[0]], ESS=e, coverage=cv.mean(), abstain=(sz != 1).mean(), acc_singleton=cv[sz == 1].mean() if (sz == 1).any() else np.nan))
            a, r = aurc(np.abs(x.prob - .5).to_numpy(), (x.score > 0) == x.y); rc.append(dict(model=m, task=t[0], kind=KIND[t[0]], aurc=a, risk=r))
    R = save(pd.DataFrame(rows), "conformal"); show("coverage, nominal .80", R.groupby(["kind", "method"])[["coverage", "abstain", "acc_singleton", "ESS"]].mean()); show("ESS per task", R.groupby("task").ESS.first().loc[ORDER])
    Q = save(pd.DataFrame(rc), "aurc"); show("AURC vs error rate", Q.groupby("kind")[["aurc", "risk"]].mean()); show("AURC", Q.groupby("model")[["aurc", "risk"]].mean())


FS = ["target-only", "target-only-spectrum", "HTL-phys11", "HTL-spectrum", "Trans-GLM"] + CORE


def fewshot():
    F = runs("fewshot", FS); F["ok"] = (F.score > 0) == F.y; q = [pd.read_csv(P02 / f"results/runs/fewshot__{m}.csv").assign(model="P02:" + m) for m in ("target-only_sig", "di-PLS-DA", "PQK-SVM", "DI-SpectralFormer", "CORAL-SVM-RBF", "MixStyle-ResNet1D")]
    q = pd.concat(q); q["ok"] = (q.prob > .5) == q.y; F = pd.concat([F, q])
    r = F.groupby(["model", "task", "k", "rep"]).apply(lambda g: pd.Series(dict(acc=g.ok.mean(), auc=roc_auc_score(g.y, g.score)))).reset_index(); S = r.groupby(["model", "task", "k"])[["acc", "auc"]].mean().reset_index()
    base_ = r[r.model == "target-only"].set_index(["task", "k", "rep"]).acc; r["d"] = r.acc - r.set_index(["task", "k", "rep"]).index.map(base_); g = r.groupby(["model", "task", "k"]).d.agg(["mean", "std"]).reset_index(); S["delta_target_only"], S["sd_delta"] = g["mean"], g["std"]
    rs = r.set_index(["task", "k", "rep"]); sp = []                        # same features with and without the source hypothesis
    for a, c in (("HTL-spectrum", "target-only-spectrum"), ("HTL-phys11", "target-only")):
        for sub, tt in (("cross-year", FEWSHOT_TASKS), ("LODO", LODO)):
            u, v = (rs[rs.model == z].acc.unstack("rep").loc[tt] for z in (a, c)); df = (u - v).mean(1); sp.append(dict(transfer=a, control=c, tasks=sub, mean_gain=df.mean(), worst_cell=df.min(), best_cell=df.max(), cells_below_minus_01=(df < -.01).sum(), cells=len(df)))
    show("value of transfer on identical features", save(pd.DataFrame(sp), "fewshot_same_features"))
    b = F[F.model.isin(FS) & (F.model != "target-only")].drop_duplicates(["model", "task", "k", "rep"]).groupby(["model", "task", "k"]).beta.mean().reset_index(); S = S.merge(b, how="left"); save(S, "fewshot")
    show("acc", S.pivot_table(index="model", columns=["task", "k"], values="acc")); show("delta vs target-only, k=6", S[S.k == 6].pivot(index="model", columns="task", values="delta_target_only")); show("mean beta, HTL", S[S.model.str.contains("HTL")].pivot_table(index="model", columns=["k", "task"], values="beta"))
    w = S[S.task.isin(FEWSHOT_TASKS)].groupby("model").delta_target_only.agg(mean="mean", worst="min", cells_below_minus_01=lambda a: (a < -.01).sum()); w["n"] = 12; save(w.reset_index(), "fewshot_negative_transfer"); show("cross-year: change vs target-only over 12 cells", w.sort_values("mean"))


def lowprev():
    L = pd.concat([pd.read_csv(RUNS / "lowprev.csv"), pd.read_csv(RUNS / "lowprev_nnpu.csv")]); D = runs(); cal = calib(D); te = full(D); te = te[(te["mode"] == "A") & te.model.isin(CORE)]; PV = (.05, .1, .2, .5); RT = (2, 5, 10); rows = []
    def ev(task, pi, model, thr, h, y, w, s=None, **k):
        h = np.asarray(h, bool); tpr, fpr = h[y == 1].mean(), h[y == 0].mean(); al = pi * tpr + (1 - pi) * fpr
        rows.append(dict(task=task, kind=KIND[task], prev=pi, model=model, threshold=thr, precision=pi * tpr / al if al > 0 else np.nan, recall=tpr, fpr=fpr, flagged=al, bal_acc=(tpr + 1 - fpr) / 2, **{f"cost{r}": r * pi * (1 - tpr) + (1 - pi) * fpr for r in RT}, **k))
    def rules(task, pi, model, s, y, w, ab=None, oof=None, **k):
        ev(task, pi, model, "fixed 0", s > 0, y, w, **k); ev(task, pi, model, "median (P02)", s > wquantile(s, .5, w), y, w, **k); z = healthy_anchor_z(s, w); ev(task, pi, model, "healthy-anchor z>1.645", z > 1.645, y, w, **k); ev(task, pi, model, "healthy-anchor z>1", z > 1, y, w, **k)
        for f in (.1, .2): ev(task, pi, model, f"top {int(f * 100)}%", s >= wquantile(s, 1 - f, w), y, w, **k)
        if ab:
            p = sig(ab[0] * s + ab[1]); q, e = mlls(p, .5, w); ev(task, pi, model, "BCTS+MLLS", q > .5, y, w, est=e, **k)
            for r in RT: ev(task, pi, model, f"BCTS+MLLS, cost {r}:1", q > 1 / (1 + r), y, w, est=e, **k)
            e2 = rlls((oof.score > 0).astype(int).to_numpy(), oof.y.to_numpy(), (s > 0).astype(int), w); q2 = p * e2 / (p * e2 + (1 - p) * (1 - e2)); ev(task, pi, model, "BCTS+RLLS", q2 > .5, y, w, est=e2, **k); q3, e3 = mlls(sig(s), .5, w); ev(task, pi, model, "EM uncalibrated (P02)", q3 > .5, y, w, est=e3, **k)
    for pi in PV:
        for (m, t), g in te.groupby(["model", "task"]):
            y, s = g.y.to_numpy(), g.score.to_numpy(); w = np.where(y == 1, pi / (y == 1).sum(), (1 - pi) / (y == 0).sum()); rules(t, pi, m, s, y, w, cal[m, t], D[(D.role == "oof") & (D.model == m) & (D.task == t)], src="arena")
    for (t, pi, m, r), g in L.groupby(["task", "prev", "method", "rep"]):
        y, s, w = g.y.to_numpy(), g.score.to_numpy(), g.w.to_numpy()
        if m.startswith("DD-SIMCA"): ev(t, pi, m, "chi2 p<0.05", g.p.to_numpy() < .05, y, w, src="align"); [ev(t, pi, m, f"top {int(f * 100)}%", s >= wquantile(s, 1 - f, w), y, w, src="align") for f in (.1, .2)]
        else: rules(t, pi, m, s, y, w, src="align")
        rows[-1]["wauc"] = roc_auc_score(y, s)
    R = pd.DataFrame(rows); c = ["precision", "recall", "fpr", "flagged", "bal_acc", "est"] + [f"cost{r}" for r in RT]
    pool = lambda q: q.assign(precision_pooled=q.prev * q.recall / q.flagged)          # total true alarms / total alarms; the mean of ratios is inflated by near-empty alarm lists
    A = save(pool(R[R.src == "arena"].groupby(["prev", "threshold"])[c].mean().reset_index()), "lowprev_thresholds"); show("thresholds, 7 arena models, Mode A", A[A.prev < .5].set_index(["prev", "threshold"])); show("cross-environment + LODO only, prev .1", R[(R.src == "arena") & (R.prev == .1) & (R.kind != "year")].groupby("threshold")[c].mean())
    B = save(pool(R[R.src == "align"].groupby(["prev", "model", "threshold"])[c].mean().reset_index()), "lowprev_alignment"); show("alignment / one-class at prev .1", B[(B.prev == .1) & B.threshold.isin(["fixed 0", "median (P02)", "healthy-anchor z>1.645", "chi2 p<0.05", "top 10%", "top 20%"])].set_index(["model", "threshold"]))
    show("ranking AUC by alignment method and prevalence", save(L.groupby(["method", "prev", "task", "rep"]).apply(lambda g: roc_auc_score(g.y, g.score)).rename("auc").reset_index().assign(kind=lambda d: d.task.map(KIND)).groupby(["method", "prev", "kind"]).auc.mean().reset_index(), "lowprev_auc").pivot_table(index="method", columns=["kind", "prev"], values="auc"))
    print("reference costs: treat nothing = r*prev, treat all = 1-prev:", {pi: ({r: r * pi for r in RT}, 1 - pi) for pi in PV[:3]})


def ablation():
    a = pd.read_csv(RUNS / "ablation_B1.csv"); q = a.groupby(["model", "splice", "mode", "variant", "task"]).apply(lambda g: roc_auc_score(g.y, g.score)).rename("auc").reset_index(); q["kind"] = q.task.map(KIND); save(q, "ablation_B1")
    show("B1", q.pivot_table(index=["model", "splice", "mode", "variant"], columns="kind", values="auc").assign(all=q.groupby(["model", "splice", "mode", "variant"]).auc.mean()))
    a = pd.read_csv(RUNS / "ablation_B2.csv"); L = a[a.tier == "LOO"]; q = a[a.tier != "LOO"].groupby(["rep", "clf", "task"]).apply(lambda g: roc_auc_score(g.y, g.score)).rename("value").reset_index(); q["kind"] = q.task.map(KIND)
    l = L.assign(ok=(L.score > 0) == L.y).groupby(["rep", "clf", "task"]).ok.mean().rename("value").reset_index(); l["kind"] = l.task; q = save(pd.concat([q, l]), "ablation_B2"); show("B2 (AUC by shift kind; LOO accuracy inside each group)", q.pivot_table(index=["rep", "clf"], columns="kind", values="value"))
    rng = np.random.default_rng(0); B = 2000; dm = META.group.to_numpy(); perm = np.tile(YA, (B, 1)); rows = []     # is any representation better than chance across years / overall?
    for g in G: i = np.flatnonzero(dm == g); perm[:, i] = rng.permuted(perm[:, i], axis=1)
    def ap(R, L): n1 = L.sum(1); return ((L * rankdata(R)).sum(1) - n1 * (n1 + 1) / 2) / (n1 * (L.shape[1] - n1))
    for (rp, cl), g in a[(a.tier != "LOO") & ~a.rep.str.contains("EPO|GLSW")].groupby(["rep", "clf"]):
        for kd in ("all", "year"):
            S = [x for t, x in g.groupby("task") if kd == "all" or KIND[t] == "year"]; ob = np.mean([roc_auc_score(x.y, x.score) for x in S]); nu = np.mean([ap(x.score.to_numpy(), perm[:, x.i]) for x in S], 0); rows.append(dict(rep=rp, clf=cl, kind=kd, mean_auc=ob, p=(1 + (nu >= ob).sum()) / (B + 1)))
    z = pd.DataFrame(rows); z["p_holm"] = z.groupby("kind").p.transform(lambda p: holm(p.to_numpy())); show("B2 vs chance (Holm over 16)", save(z, "ablation_B2_vs_chance").pivot_table(index=["rep", "clf"], columns="kind", values=["mean_auc", "p_holm"]))
    m = q[~q.kind.str.startswith("LOO")]; n2 = m[m.rep.str.contains("EPO|GLSW")].task.unique(); show("EPO/GLSW on multi-source tasks only", m[m.task.isin(n2) & m.rep.isin(["paper_d1", "EPO + paper_d1", "GLSW + paper_d1"])].pivot_table(index=["rep", "clf"], columns="kind", values="value"))
    d, y, meta = build_data(); from splice_and_prospect import TRAITS; dom = meta.group.to_numpy(); co = lambda f, g: (lambda a, b: (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2))(f[(dom == g) & (y == 1)], f[(dom == g) & (y == 0)])
    nm = TRAITS + ["EMSC_a", "EMSC_b", "EMSC_d1", "EMSC_d2"]; E = pd.DataFrame({g: co(np.column_stack([d["phys11"], d["mps8"][:, -1], d["rmse"]]), g) for g in G}, index=nm + ["NIR 800-1100", "RMSE_RTM"]); E["same_sign"] = [len(set(np.sign(r))) == 1 for r in E[G].to_numpy()]
    save(E.reset_index(names="feature"), "effect_sizes"); show("Cohen d (infected - healthy)", E)


if __name__ == "__main__":
    for a in sys.argv[1:]: globals()[a]()
