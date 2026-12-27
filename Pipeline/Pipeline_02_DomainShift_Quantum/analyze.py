"""Turn results/runs into the result tables (results/tables/*.csv). No model is trained here except
the small quantum diagnostics (kernel concentration, geometric difference, gradient variance)."""
import os
os.environ["OMP_NUM_THREADS"] = "4"
import sys, json, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT / "src")); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from data_and_splits import *
from domain_adapt import em_label_shift, threshold_transport
from domain_gate import *
from metrics_stats import *
from models_quantum import *
from run_pipeline02 import ALL, CORE, build_data
RUNS, T = ROOT / "results/runs", ROOT / "results/tables"; T.mkdir(exist_ok=True)
data, y, meta = build_data(); dom = meta.group.to_numpy()
TIER = {t[0]: t[1] for t in TASKS}; ORDER = [t[0] for t in TASKS]
KIND = {t: "year" if is_cross_year(t) else "env" if TIER[t] == "1B" or t in ("GH->Field", "Field->GH") else "LODO" for t in ORDER}
rd = lambda s: pd.concat([pd.read_csv(RUNS / f"{s}__{m}.csv") for m in ALL], ignore_index=True)
save = lambda d, n: (d.to_csv(T / f"{n}.csv", index=False), d)[1]
show = lambda ti, d: print(f"\n== {ti}\n{d.round(3).to_string()}")

# ---------------------------------------------------------------- 1. domain metrics
D = rd("domain"); te = D[(D.role == "test") & (D.fold == -1)]
rows = []
for (m, md, t), g in te.groupby(["model", "mode", "task"]):
    b = dict(model=m, task=t, tier=TIER[t], kind=KIND[t])
    rows.append({**b, "variant": md, **all_metrics(g.y, g.score, g.prob)})
    th = threshold_transport(g.score); lg = np.log(g.prob / (1 - g.prob)); lt = threshold_transport(lg)
    rows.append({**b, "variant": md + "+T", **all_metrics(g.y, g.score, 1 / (1 + np.exp(-(lg - lt))), th)})
    fp = np.unique(g.score); c = np.r_[fp[0] - 1, (fp[1:] + fp[:-1]) / 2, fp[-1] + 1]
    rows[-2]["acc_oracle"] = max(((g.score > k) == g.y).mean() for k in c)
M = save(pd.DataFrame(rows), "domain_metrics")
show("mean over 16 tasks", M.groupby(["variant", "model"])[["auc", "pr_auc", "acc", "mcc", "sens", "spec", "brier", "ece", "sig"]].mean())
show("AUC by shift kind (core models)", M[M.model.isin(CORE) & M.variant.isin(["A", "B"])].pivot_table(index="model", columns=["variant", "kind"], values="auc"))
show("by kind & variant: auc / acc / mcc", M[M.model.isin(CORE)].groupby(["kind", "variant"])[["auc", "acc", "mcc", "brier", "ece", "acc_oracle"]].mean())

# is AUC - Acc a threshold shift? equal-variance binormal reference: best acc = Phi(Phi^-1(AUC)/sqrt2)
P1 = pd.concat([pd.read_csv(f) for f in sorted((ROOT.parent / "Pipeline_01_Spectral_Baselines/results/folds").glob("logo__*.csv"))])
P1["gap"] = P1.auc - P1.acc; P1["gap_expected"] = P1.auc - norm.cdf(np.abs(norm.ppf(P1.auc.clip(.01, .99))) / np.sqrt(2)) * 1.0
P1["gap_excess"] = P1.gap - P1.gap_expected
q = P1.groupby("split")[["auc", "acc", "gap", "gap_expected", "gap_excess"]].mean().reset_index(); save(q, "p01_gap_audit"); show("Pipeline 01 AUC-Acc gap vs the gap a perfect threshold would leave", q)

# ---------------------------------------------------------------- 2. is each model better than chance over the 16 tasks?
rng = np.random.default_rng(0); B = 2000
perm = np.tile(y, (B, 1))
for g in G:
    i = np.flatnonzero(dom == g)
    perm[:, i] = rng.permuted(perm[:, i], axis=1)            # labels shuffled inside each group, shared by all tasks
def auc_perm(R, L):
    n1 = L.sum(1); r = rankdata(R); return ((L * r).sum(1) - n1 * (n1 + 1) / 2) / (n1 * (L.shape[1] - n1))
rows = []
for (m, md), g in te.groupby(["model", "mode"]):
    for kd in ("all", "year", "env", "LODO"):
        S = [x for t, x in g.groupby("task") if kd in ("all", KIND[t])]
        ob = np.mean([roc_auc_score(x.y, x.score) for x in S]); nu = np.mean([auc_perm(x.score.to_numpy(), perm[:, x.i]) for x in S], 0)
        rows.append(dict(model=m, mode=md, kind=kd, mean_auc=ob, p=(1 + (nu >= ob).sum()) / (B + 1), null_95=np.quantile(nu, .95)))
C = pd.DataFrame(rows); C["p_holm"] = np.nan
for _, ix in C.groupby(["mode", "kind"]).groups.items(): C.loc[ix, "p_holm"] = holm(C.loc[ix, "p"])
save(C, "vs_chance"); show("mean AUC vs chance (label permutation)", C.pivot_table(index="model", columns=["mode", "kind"], values=["mean_auc", "p_holm"]))

# ---------------------------------------------------------------- 3. paired comparisons, plant-level swaps shared by all tasks
def paired(a, b, src, n=10000, seed=0, chunk=1000):
    A_, B_ = src(a), src(b); rg = np.random.default_rng(seed)
    ts = [(x.sort_values("i"), B_[t].sort_values("i")) for t, x in A_.items()]
    pre = []
    for x, z in ts:
        L = x.y.to_numpy(); r1, r2 = rankdata(x.score), rankdata(z.score)
        pre.append((x.i.to_numpy(), L, r1, r2, ((x.score > 0) == L).to_numpy(float), ((z.score > 0) == L).to_numpy(float), ((x.prob - L) ** 2).to_numpy(), ((z.prob - L) ** 2).to_numpy()))
    w = np.array([len(p[0]) for p in pre], float); w /= w.sum()
    def stat(sw):
        o = np.zeros((3, len(sw)))
        for wi, (i, L, r1, r2, c1, c2, b1, b2) in zip(w, pre):
            s = sw[:, i]
            o[0] += (fast_auc(L, np.where(s, r2, r1)) - fast_auc(L, np.where(s, r1, r2))) / len(pre)
            o[1] += wi * ((c1 - c2) * np.where(s, -1, 1)).mean(1); o[2] += wi * ((b1 - b2) * np.where(s, -1, 1)).mean(1)
        return o
    ob = stat(np.zeros((1, len(y)), bool))[:, 0]
    nu = np.concatenate([stat(rg.random((chunk, len(y))) < .5) for _ in range(n // chunk)], 1)
    p = (1 + (np.abs(nu) >= np.abs(ob)[:, None] - 1e-12).sum(1)) / (n + 1)
    return dict(d_auc=ob[0], p_auc=p[0], d_acc=ob[1], p_acc=p[1], d_brier=ob[2], p_brier=p[2])
PAIRS = [("PQK-SVM", "CORAL-SVM-RBF"), ("Dressed-QNN", "PM-MLP"), ("DR-VQC", "di-PLS-DA"), ("Spectral-QCNN", "di-PLS-DA"), ("Physics-QKA-SVM", "di-PLS-DA")]
rows, dl = [], []
for md in "AB":
    src = lambda m: {t: x for t, x in te[(te.model == m) & (te["mode"] == md)].groupby("task")}
    for a, b in PAIRS:
        rows.append(dict(mode=md, a=a, b=b, **paired(a, b, src)))
        for t in ORDER:
            u, v = src(a)[t].sort_values("i"), src(b)[t].sort_values("i"); x = delong(u.y, u.score, v.score); dl.append(dict(mode=md, a=a, b=b, task=t, auc_a=x[0], auc_b=x[1], p=x[2]))
Q = pd.DataFrame(rows)
for md in "AB":
    for c in ("p_auc", "p_acc", "p_brier"): Q.loc[Q["mode"] == md, c + "_holm"] = holm(Q.loc[Q["mode"] == md, c])
save(Q, "quantum_audit"); dl = pd.DataFrame(dl); dl["p_holm"] = dl.groupby(["mode", "a"]).p.transform(lambda p: holm(p.to_numpy())); save(dl, "delong"); show("paired: a - b", Q)
show("DeLong Holm-significant tasks", dl[dl.p_holm < .05])

# ---------------------------------------------------------------- 4. gate
rows = []
src_auc = D[(D.role == "oof")].groupby(["model", "task"]).apply(lambda g: roc_auc_score(g.y, g.prob)).rename("auc_src")
src_mcc = D[(D.role == "oof")].groupby(["model", "task"]).apply(lambda g: matthews_corrcoef(g.y, g.score > 0)).rename("mcc_src")
for t in TASKS:
    tr, ts = task_indices(t, meta); fo = oof_splits(y[tr], dom[tr])
    a = aoa(data["sig"][tr], y[tr], data["sig"][ts], fo); h = t2_q(data["d1"][tr], data["d1"][ts], fo); s = shift_tests(data["sig"][tr], data["sig"][ts])
    r = dict(task=t[0], kind=KIND[t[0]], DI_med=np.median(a["DI"]), DI_tau=a["tau"], out_AOA=a["out"].mean(), T2_ratio=np.median(h["T2"]) / h["T2_lim"], T2_exc=(h["T2"] > h["T2_lim"]).mean(),
             Q_ratio=np.median(h["Q"]) / h["Q_lim"], Q_exc=(h["Q"] > h["Q_lim"]).mean(), **s)
    r["decision"] = gate_decision(r["out_AOA"], r["T2_exc"], r["Q_exc"], r["domain_AUC"]); rows.append(r)
GT = pd.DataFrame(rows); mA = M[(M.variant == "A") & M.model.isin(CORE)]
GT["target_auc_mean9"] = GT.task.map(mA.groupby("task").auc.mean()); GT["fail_rate9"] = GT.task.map(mA.groupby("task").auc.apply(lambda a: (a < .7).mean()))
save(GT, "gate"); show("gate per task", GT.drop(columns=["DI_tau", "MMD2_rbf", "MMD2_rbf_p", "MMD2_Q_p"]))
X = mA.merge(src_auc.reset_index()).merge(src_mcc.reset_index()).merge(GT.drop(columns="kind"), on="task")
X["dAUC"], X["dMCC"], X["fail"] = X.auc_src - X.auc, X.mcc_src - X.mcc, (X.auc < .7).astype(int); save(X, "gate_meta_144")
SIG = ["DI_med", "out_AOA", "T2_ratio", "Q_ratio", "MMD2_Q", "MMD2_rbf", "domain_AUC"]
rg = np.random.default_rng(1); rows = []; Tm = X.groupby("task")[["dAUC", "dMCC", "fail"]].mean().loc[ORDER]; Gs = GT.set_index("task").loc[ORDER]; Xi = X.set_index("task")
fail = X.pivot(index="task", columns="model", values="fail").loc[ORDER].to_numpy()
fa = lambda s: roc_auc_score(fail.ravel(), np.repeat(s, fail.shape[1]))
for s in SIG:
    v = Gs[s].to_numpy(); rho = spearmanr(v, Tm.dAUC)[0]; o = fa(v)
    nr, nf = zip(*[(spearmanr(p, Tm.dAUC)[0], fa(p)) for p in (rg.permutation(v) for _ in range(2000))])   # whole tasks are permuted
    rows.append(dict(signal=s, rho144_dAUC=spearmanr(X[s], X.dAUC)[0], p144_naive=spearmanr(X[s], X.dAUC)[1], rho16_dAUC=rho, p16=(1 + (np.abs(nr) >= abs(rho)).sum()) / 2001,
                     rho16_dMCC=spearmanr(v, Tm.dMCC)[0], failure_AUC=o, p_failure=(1 + (np.array(nf) >= o).sum()) / 2001))
GM = save(pd.DataFrame(rows), "gate_meta"); show("gate meta-evaluation", GM); show("by decision", X.groupby("decision")[["auc", "auc_src", "dAUC", "fail"]].mean().join(GT.decision.value_counts()))

# conformal CV+ (alpha 0.2)
rows = []
for (m, t), g in D[(D["mode"] == "A") & (D.fold >= 0)].groupby(["model", "task"]):
    o = g[g.role == "oof"]; P = g[g.role == "test"].pivot(index="fold", columns="i", values="prob"); yt = y[P.columns]
    st = cvplus_sets(o.prob.to_numpy(), o.y.to_numpy(), o.fold.to_numpy(), P.to_numpy(), .2); sz = st.sum(1); cov = st[np.arange(len(yt)), yt]
    sg = sz == 1; rows.append(dict(model=m, task=t, kind=KIND[t], coverage=cov.mean(), abstain=(sz != 1).mean(), acc_singleton=cov[sg].mean() if sg.any() else np.nan))
cf = save(pd.DataFrame(rows), "conformal"); show("CV+ conformal, nominal 0.80", cf.groupby("kind")[["coverage", "abstain", "acc_singleton"]].mean())
j = cf[cf.model.isin(CORE)].merge(X[["model", "task", "fail"]]); print("abstention -> failure AUC", round(roc_auc_score(j.fail, j.abstain), 3))

# ---------------------------------------------------------------- 5. prevalence sensitivity of threshold transport
rows = []; rg = np.random.default_rng(2)
for pr in (.5, .2, .1):
    for (m, t), g in te[te["mode"] == "A"].groupby(["model", "task"]):
        s, p, L = g.score.to_numpy(), g.prob.to_numpy(), g.y.to_numpy(); i0, i1 = np.flatnonzero(L == 0), np.flatnonzero(L == 1)
        for _ in range(1 if pr == .5 else 30):
            k = np.r_[i0, rg.choice(i1, max(1, round(len(i0) * pr / (1 - pr))), replace=False)] if pr < .5 else np.arange(len(L))
            ba = lambda h: (h[L[k] == 1].mean() + 1 - h[L[k] == 0].mean()) / 2
            qe, pi = em_label_shift(p[k])
            rows.append(dict(prev=pr, fixed=ba(s[k] > 0), median=ba(s[k] > np.median(s[k])), known_prior=ba(s[k] > threshold_transport(s[k], L[k].mean())), EM=ba(qe > .5), EM_prior=pi, true_prior=L[k].mean(),
                             prec_median=L[k][s[k] > np.median(s[k])].mean(), kind=KIND[t]))
pv = pd.DataFrame(rows); show("balanced acc vs prevalence (Mode A scores)", save(pv.groupby("prev").mean(numeric_only=True).reset_index(), "prevalence"))

# ---------------------------------------------------------------- 6. few-shot
FN = ALL + ["target-only_sig", "target-only_d1"]
F = pd.concat([pd.read_csv(RUNS / f"fewshot__{m}.csv") for m in FN]); F["ok"] = (F.prob > .5) == F.y
r = F.groupby(["model", "task", "k", "rep"]).apply(lambda g: pd.Series(dict(acc=g.ok.mean(), auc=roc_auc_score(g.y, g.score), mcc=matthews_corrcoef(g.y, g.prob > .5)))).reset_index()
z = te[te["mode"] == "A"]; zs = []
ev = F[F.model == ALL[0]].groupby(["task", "k", "rep"]).i.apply(np.array)
for m in ALL:                                                # zero-shot on exactly the same remaining leaves
    zz = z[z.model == m].set_index(["task", "i"])
    for (t, k, rp), ix in ev.items():
        q = zz.loc[t].loc[ix]; zs.append((m, t, k, rp, ((q.prob > .5) == q.y).mean(), roc_auc_score(q.y, q.score)))
zs = pd.DataFrame(zs, columns=["model", "task", "k", "rep", "acc0", "auc0"]); r = r.merge(zs, how="left")
fs = save(r.groupby(["model", "task", "k"]).agg(acc=("acc", "mean"), sd=("acc", "std"), auc=("auc", "mean"), mcc=("mcc", "mean"), acc0=("acc0", "mean"), auc0=("auc0", "mean"), p85=("acc", lambda a: (a >= .85).mean())).reset_index(), "fewshot")
show("few-shot acc (acc0 = zero-shot, same leaves)", fs.pivot_table(index="model", columns=["task", "k"], values="acc")); show("zero-shot acc", fs[fs.k == 2].pivot_table(index="model", columns="task", values="acc0"))
ks = [(m, t, next((int(k) for k in (2, 4, 6) if g.set_index("k").acc[k] >= .85), None)) for (m, t), g in fs.groupby(["model", "task"])]
show("k* (mean acc >= .85)", save(pd.DataFrame(ks, columns=["model", "task", "k_star"]), "fewshot_kstar").pivot(index="model", columns="task", values="k_star"))

# ---------------------------------------------------------------- 7. random vs blocked CV
W = rd("within"); W["ok"] = (W.prob > .5) == W.y
pf = W.groupby(["model", "scheme", "group", "rep", "fold"]).ok.mean().reset_index()
rows = []
for (m, g), x in pf.groupby(["model", "group"]):
    a, b = (x[x.scheme == s].sort_values(["rep", "fold"]).ok.to_numpy() for s in ("random", "blocked")); t, p = nadeau_bengio(a - b, 1 / 3)
    rows.append(dict(model=m, group=g, random=a.mean(), blocked=b.mean(), drop=a.mean() - b.mean(), p=p))
wt = save(pd.DataFrame(rows), "within"); show("random vs blocked", wt.pivot(index="model", columns="group", values=["random", "blocked"]).assign(R=wt.groupby("model").random.mean(), B=wt.groupby("model").blocked.mean()))
print("groups x models with NB p<.05:", (wt.p < .05).sum(), "/", len(wt))

# ---------------------------------------------------------------- 8. ablations
A1 = pd.read_csv(RUNS / "ablation__A1_pls.csv"); lo = A1[A1.tier == "LOO"]; l = lo.assign(ok=(lo.prob > .5) == lo.y).groupby(["task", "variant"]).ok.mean().unstack()
au = A1[A1.tier != "LOO"].groupby(["task", "variant"]).apply(lambda g: roc_auc_score(g.y, g.score)).unstack().loc[ORDER]; a1 = pd.concat([l, au]); a1.index.name = "case"; save(a1.reset_index(), "ablation_A1")
show("A1 LOO acc", l); show("A1 AUC by kind", au.groupby(KIND).mean())
A2 = pd.read_csv(RUNS / "ablation__A2_features.csv"); s2 = A2.groupby(["model", "variant", "task"]).apply(lambda g: roc_auc_score(g.y, g.score)).rename("auc").reset_index(); s2["kind"] = s2.task.map(KIND); save(s2, "ablation_A2")
show("A2 mean AUC", s2.pivot_table(index=["model", "variant"], columns="kind", values="auc").assign(all=s2.groupby(["model", "variant"]).auc.mean()))
rows = []
for m in ("PQK-SVM", "CORAL-SVM-RBF", "DR-VQC"):
    sr = lambda v: {t: x for t, x in A2[(A2.model == m) & (A2.variant == v)].groupby("task")}
    for v in ("pca8_d1", "stab", "pca8_raw"): rows.append(dict(model=m, a="sig", b=v, **paired("sig", v, sr, 2000)))
show("A2 paired sig - other", save(pd.DataFrame(rows), "ablation_A2_tests"))

# ---------------------------------------------------------------- 9. quantum diagnostics
from spectral_physics import RobustScale
hq = json.load(open(RUNS / "hp__PQK-SVM.json"))["A"]; hk = json.load(open(RUNS / "hp__Physics-QKA-SVM.json"))["A"]; rows = []; u = lambda K: K[np.triu_indices(len(K), 1)]
def rbf(F, g=1.0): d = sqdist(F, F); return np.exp(-g * d / np.median(u(d)))
for t in TASKS:
    tr, _ = task_indices(t, meta); Z = RobustScale().fit(data["sig"][tr]).transform(data["sig"][tr]); h = hq[t[0]]; K = rbf(pqk_features(Z, *h["emb"]), h["g"]); KC = rbf(Z)
    g = geometric_difference(KC, K, 1e-2); rows.append(dict(task=t[0], n=len(tr), alpha=h["emb"][0], reps=h["emb"][1], g_CQ=g, g_over_sqrtN=g / np.sqrt(len(tr)), offdiag_var=u(K).var(), offdiag_mean=u(K).mean(),
        kernel_corr=np.corrcoef(u(K), u(KC))[0, 1], kta_before=hk[t[0]]["kta0"], kta_after=hk[t[0]]["kta1"]))
show("quantum kernels", save(pd.DataFrame(rows), "quantum_kernel"))
Z = torch.tensor(RobustScale().fit(data["sig"]).transform(data["sig"]), dtype=torch.float32); rows = []
for nm, N in (("DR-VQC", DRVQC), ("Spectral-QCNN", SpectralQCNN)):
    gs = []
    for s in range(50):
        torch.manual_seed(s); n = N(); n.th.data.uniform_(0, 2 * np.pi); n(Z)[1][:, 0].mean().backward(); gs.append(n.th.grad.flatten().numpy())
    gs = np.array(gs); rows.append(dict(model=nm, grad_var_mean=gs.var(0).mean(), grad_abs_mean=np.abs(gs).mean(), frac_params_var_below_1e_4=(gs.var(0) < 1e-4).mean()))
show("gradient of <Z0> at random angles", save(pd.DataFrame(rows), "gradients"))
nt = pd.DataFrame([dict(n=n, k=min_correct(n), acc=min_correct(n) / n) for n in (20, 24, 44, 46, 48, 66, 70, 114)]); save(nt, "binomial_thresholds"); show("exact thresholds", nt)
