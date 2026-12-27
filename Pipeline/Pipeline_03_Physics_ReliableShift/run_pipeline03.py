"""Run one stage; finished files are skipped unless --overwrite.

  python run_pipeline03.py --stage domain  [--models a,b]   16 tasks, Mode A (+4 OOF folds) and Mode B
  python run_pipeline03.py --stage fewshot [--models a,b]   Mode C on 4 cross-year + 4 LODO tasks (needs domain)
  python run_pipeline03.py --stage lowprev                  5/10/20 % infection (needs domain)
  python run_pipeline03.py --stage nnpu                     nnPU ResNet at the same prevalences, cross-fitted
  python run_pipeline03.py --stage ablation                 B1 bug-fix/splice, B2 representation
  python run_pipeline03.py --stage quantum                  480-parameter entanglement audit (optional route)
"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import base
import argparse, json, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from base import EXT, ROOT, RUNS
from chemometrics_ortho import cwt_maps, cwt_summary, emsc
from data_and_splits import *
from domain_adapt import fewshot_draw
from spectral_physics import SEGMENTS, binned, clean, clean_wl, continuum_depth, paper_d1, signatures

CPU = ["EPO/di-PLS-v3", "SPORT/PORTO-PLS", "UOT-GP-ARD"]
NET = ["DI-SpectralFormer-v3", "Phys-ResNet1D", "MPS-TensorNet"]
CORE = CPU + ["TabPFN-v2"] + NET
EXTRA = ["SpectralFormer-scratch"]
FS_TASKS = FEWSHOT_TASKS + [t[0] for t in TASKS if t[1] == "1C"]
N_JOBS = 12
fname = lambda s, m: RUNS / f"{s}__{m.replace('/', '-')}.csv"


def features(X, wl, P, B):
    """All stateless representations of raw spectra X (n, 2151). P: 7 traits, B: B_spec."""
    cwl = clean_wl(wl)
    raw = clean(X, wl, 0, smooth=False)
    Ec, Ep = emsc(raw)
    W = cwt_maps(raw)
    d = dict(raw=raw, sg0=clean(X, wl), d1=clean(X, wl, 1), paper_d1=paper_d1(X, wl), emsc=Ec, sig=signatures(X, wl), trait=np.log(P), emsc_par=Ep)
    d["phys11"] = np.hstack([d["trait"], Ep])
    d["phys16"] = np.hstack([d["phys11"], cwt_summary(W)])
    d["mps8"] = np.hstack([d["trait"], X[:, (wl >= 800) & (wl <= 1100)].mean(1, keepdims=True)])
    d["c1"] = np.hstack([d["paper_d1"], Ec])
    d["cwt"] = np.hstack([binned(W[:, s], cwl) for s in range(W.shape[1])])
    full_d1 = np.gradient(raw, axis=1)
    for a, b in SEGMENTS:                                     # one-sided at segment ends
        k = np.flatnonzero((cwl >= a) & (cwl <= b))
        full_d1[:, k[1:]] = np.diff(raw[:, k], axis=1); full_d1[:, k[0]] = full_d1[:, k[1]]
    T9 = np.pad(d["trait"], ((0, 0), (0, 2))).reshape(-1, 3, 3)
    d["cubeF"] = np.concatenate([np.stack([binned(d["sg0"], cwl), binned(d["d1"], cwl), binned(continuum_depth(d["sg0"], cwl), cwl)], 1), T9], 2)
    d["cubeR"] = np.stack([binned(Ec, cwl), binned(full_d1, cwl), binned(W[:, 2], cwl)], 1)
    e = np.linspace(0, d["d1"].shape[1], 60).round().astype(int)
    d["hyb"] = np.hstack([np.column_stack([d["d1"][:, a:b].mean(1) for a, b in zip(e[:-1], e[1:])]), d["sig"]])
    return d


def build_data(splice="parabolic"):
    from splice_and_prospect import TRAITS, invert, splice_correct
    X, y, meta, wl = load_all()
    if splice:
        X, _ = splice_correct(X, wl, splice)
    f = EXT / f"clover_prospect_{splice or 'none'}.csv"
    if not f.exists():
        P, B, r = invert(X, wl, SEGMENTS)
        pd.DataFrame(np.column_stack([P, B, r]), columns=TRAITS + ["B_spec", "RMSE_RTM"]).assign(uid=meta.uid, group=meta.group, y=y).to_csv(f, index=False)
    q = pd.read_csv(f)
    assert (q.uid == meta.uid).all()
    d = features(X, wl, q[TRAITS].to_numpy(), q.B_spec.to_numpy())
    d["rmse"] = q.RMSE_RTM.to_numpy()
    return d, y, meta


INPUT = {"EPO/di-PLS-v3": "c1", "UOT-GP-ARD": "phys11", "TabPFN-v2": "phys16", "DI-SpectralFormer-v3": "cubeF",
         "SpectralFormer-scratch": "cubeF", "Phys-ResNet1D": "cubeR", "MPS-TensorNet": "mps8"}
blocks = lambda d: [d["trait"], d["emsc"], d["paper_d1"], d["cwt"]]


def _one(model, X, y, dom, job):
    from threadpoolctl import threadpool_limits
    import models_p03 as M
    with threadpool_limits(1):
        return {"EPO/di-PLS-v3": M.run_dipls3, "SPORT/PORTO-PLS": M.run_sport, "UOT-GP-ARD": M.run_gp}[model](X, y, dom, job)


def masks(jobs, N):
    W, T = np.zeros((len(jobs), N)), np.zeros((len(jobs), N))
    for i, j in enumerate(jobs):
        W[i, j["tr"]] = 1
        if j.get("tgt") is not None:
            T[i, j["tgt"]] = 1
    return W, T


def onehot(dom):
    return np.array([(dom == g).astype(float) for g in G])


def predict(model, jobs, d, y, dom, want_params=False):
    if model in CPU:
        X = blocks(d) if model == "SPORT/PORTO-PLS" else d[INPUT[model]]
        r = Parallel(N_JOBS)(delayed(_one)(model, X, y, dom, j) for j in jobs)
        return [a for a, _ in r], [h for _, h in r], None
    if model == "TabPFN-v2":
        from models_p03 import run_tabpfn
        r = [run_tabpfn(d["phys16"], y, dom, j) for j in jobs]
        return [a for a, _ in r], [h for _, h in r], None
    import torch
    from nets_p03 import fit_nets
    W, T = masks(jobs, len(y))
    pre = torch.load(RUNS / "mae_backbone.pt") if model == "DI-SpectralFormer-v3" else None
    lg, _, par = fit_nets(model, d[INPUT.get(model, "hyb")], y, onehot(dom), W, T, pretrained=pre, want_params=want_params)
    return [lg[i][j["ev"]] for i, j in enumerate(jobs)], [None] * len(jobs), par


def frame(jobs, S, y, cols, **kw):
    out = []
    for j, s in zip(jobs, S):
        q = pd.DataFrame({"i": j["ev"], "y": y[j["ev"]], "score": s, "prob": 1 / (1 + np.exp(-np.clip(s, -50, 50)))})
        for c in cols:
            q[c] = j[c]
        if "oof" in j:
            q["role"] = np.where(np.isin(j["ev"], j["oof"]), "oof", "test")
        out.append(q)
    return pd.concat(out, ignore_index=True).assign(**kw)


def domain_jobs(y, dom, meta, folds=True):
    A, B = [], []
    for t in TASKS:
        tr, te = task_indices(t, meta)
        b_ = dict(task=t[0], tier=t[1])
        A.append(dict(b_, mode="A", fold=-1, tr=tr, ev=te, oof=[]))
        if folds:
            for f, (a, b) in enumerate(oof_splits(y[tr], dom[tr])):
                A.append(dict(b_, mode="A", fold=f, tr=tr[a], ev=np.r_[tr[b], te], oof=tr[b]))
        B.append(dict(b_, mode="B", fold=-1, tr=tr, ev=te, tgt=te, oof=[]))
    return A, B


def stage_domain(model, d, y, meta):
    dom = meta.group.to_numpy()
    A, B = domain_jobs(y, dom, meta)
    J = A + B
    S, hp, par = predict(model, J, d, y, dom, want_params=model in NET)
    if par is not None:
        import torch
        sel = [i * 3 + s for i, j in enumerate(J) if j["mode"] == "A" and j["fold"] == -1 for s in range(3)]
        torch.save({k: v[sel].clone() for k, v in par.items()}, RUNS / f"params__{model}.pt")
    elif hp[0] is not None:
        json.dump([dict(task=j["task"], mode=j["mode"], **h) for j, h in zip(J, hp) if j["fold"] == -1], open(RUNS / f"hp__{model.replace('/', '-')}.json", "w"), indent=1, default=float)
    return frame(J, S, y, ["task", "tier", "mode", "fold"])


# ------------------------------------------------------------------ Mode C
def fewshot_jobs(y, meta, reps=20):
    out = []
    for t in TASKS:
        if t[0] in FS_TASKS:
            tr, te = task_indices(t, meta)
            for k in (2, 4, 6):
                for r in range(reps):
                    sh = fewshot_draw(te, y, k, r)            # the same draws as Pipeline 02
                    out.append(dict(task=t[0], k=k, rep=r, tr=tr, shots=sh, ev=np.setdiff1d(te, sh)))
    return out


FS_CTRL = ["target-only", "target-only-spectrum", "HTL-phys11", "HTL-spectrum", "Trans-GLM"]


def stage_fewshot(model, d, y, meta):
    from fewshot_anti_neg import AdaptiveHTL, ridge_dir, target_only, trans_glm
    from models_p03 import dop_pls
    dom, J = meta.group.to_numpy(), fewshot_jobs(y, meta)
    cols, F = ["task", "k", "rep"], d["phys11"]
    sc = lambda X, j: (X - X[j["tr"]].mean(0)) / (X[j["tr"]].std(0) + 1e-9)      # source scale; centres come from the shots
    beta = [np.nan] * len(J)
    if model in ("target-only", "target-only-spectrum", "Trans-GLM", "HTL-phys11", "HTL-spectrum"):
        S = []
        if model == "Trans-GLM":
            J = [j for j in J if j["task"].startswith("LODO")]; beta = []
        for i, j in enumerate(J):
            Z = sc(d["c1"] if model.endswith("spectrum") else F, j)
            if model.endswith("spectrum"):
                Z = Z / np.sqrt(Z.shape[1] / 11)
            sh, ev, tr = j["shots"], j["ev"], j["tr"]
            if model.startswith("target-only"):
                S.append(target_only(Z[sh], y[sh], Z[ev]))
            elif model == "Trans-GLM":
                s, keep = trans_glm(Z[tr], y[tr], dom[tr], Z[sh], y[sh], Z[ev]); S.append(s); beta.append(len(keep))
            else:
                Xc = np.vstack([Z[tr[dom[tr] == g]] - Z[tr[dom[tr] == g]].mean(0) for g in np.unique(dom[tr])])
                yc = np.concatenate([y[tr[dom[tr] == g]] for g in np.unique(dom[tr])])
                fs = Z @ ridge_dir(Xc, yc)
                m = AdaptiveHTL().fit(Z[sh], y[sh], fs[sh]); S.append(m.decision(Z[ev], fs[ev])); beta[i] = m.beta
    elif model == "EPO/di-PLS-v3":
        hp = {h["task"]: h for h in json.load(open(RUNS / "hp__EPO-di-PLS-v3.json")) if h["mode"] == "A"}
        S = Parallel(N_JOBS)(delayed(dop_pls)(d["c1"], y, dom, j["tr"], j["shots"], j["ev"], hp[j["task"]]["A"], 1 if j["k"] == 2 else 2) for j in J)
    elif model == "TabPFN-v2":
        from models_p03 import run_tabpfn
        S = [run_tabpfn(d["phys16"], y, dom, j)[0] for j in J]
    elif model == "DI-SpectralFormer-v3":                     # AdaBN + fine-tuning anchored at theta_S
        import torch
        from nets_p03 import fit_nets
        from train_torch import standardise
        P, ti = torch.load(RUNS / f"params__{model}.pt"), {t[0]: i for i, t in enumerate(TASKS)}
        W = np.zeros((len(J), len(y))); Xp = []
        for i, j in enumerate(J):
            W[i, j["shots"]] = 1
            a, b = np.zeros(len(y)), np.zeros(len(y)); a[j["tr"]] = 1; b[np.r_[j["shots"], j["ev"]]] = 1
            Xp.append(standardise(d["cubeF"], a, b, onehot(dom)))
        lg, _, _ = fit_nets(model, None, y, onehot(dom), W, init={k: v[[ti[j["task"]] * 3 + s for j in J for s in range(3)]] for k, v in P.items()},
                            epochs=60, lr=.003, Xpre=Xp, anchor=0.1)
        S = [lg[i][j["ev"]] for i, j in enumerate(J)]
    else:                                                     # generic: HTL on the model's own Mode-A score
        D = pd.read_csv(fname("domain", model)); D = D[(D["mode"] == "A") & (D.fold == -1)].set_index(["task", "i"]).score
        S = []
        for i, j in enumerate(J):
            Z, fs = sc(F, j), D.loc[j["task"]]
            fs = fs / (np.std(fs) + 1e-9)
            m = AdaptiveHTL().fit(Z[j["shots"]], y[j["shots"]], fs.loc[j["shots"]].to_numpy())
            S.append(m.decision(Z[j["ev"]], fs.loc[j["ev"]].to_numpy())); beta[i] = m.beta
    for j, b in zip(J, beta):
        j["beta"] = b
    return frame(J, S, y, cols + ["beta"])


# ------------------------------------------------------------------ low prevalence (exact re-weighting)
def stage_lowprev(d, y, meta):
    """Batches with prevalence pi are represented by weights: infected leaves share mass pi. Rows are
    scores per (task, pi, method); thresholds are applied in analyze_p03.py."""
    from models_p03 import _lr, uot_align
    from prevalence_uda import DDSimca, coral_w, fix_scale, uot_map
    dom, X, rows = meta.group.to_numpy(), d["phys11"], []
    w_of = lambda te, pi: np.where(y[te] == 1, pi / (y[te] == 1).sum(), (1 - pi) / (y[te] == 0).sum())
    for t in TASKS:
        tr, te = task_indices(t, meta)
        for pi in (.05, .1, .2, .5):
            v = w_of(te, pi)
            Zs, Zt = fix_scale(X[tr], X[te])
            for nm, M in (("LR", Zs), ("LR+CORAL", coral_w(Zs, Zt, dom[tr], v)), ("LR+OT", uot_map(Zs, Zt, dom[tr], v, balanced=True)[0]),
                          ("LR+UOT", uot_align(X, y, dom, dict(tr=tr, ev=te, tgt=te, v=v))[0])):
                s = _lr(M, y[tr]).decision_function(Zt)
                rows.append(pd.DataFrame(dict(task=t[0], prev=pi, method=nm, rep=0, i=te, y=y[te], w=v, score=s)))
            # one-class: healthy covariance from the source (centred per domain), centre from n0 target anchors
            H = [i for i in tr if y[i] == 0]
            Zh = np.vstack([Zs[(dom[tr] == g) & (y[tr] == 0)] - Zs[(dom[tr] == g) & (y[tr] == 0)].mean(0) for g in np.unique(dom[tr])])
            for r in range(10):
                an = np.random.default_rng(r).choice(np.flatnonzero(y[te] == 0), 5, replace=False)
                ev = np.setdiff1d(np.arange(len(te)), an)
                m = DDSimca(3).fit(Zh, center=Zt[an].mean(0)); vv = w_of(te[ev], pi)
                rows.append(pd.DataFrame(dict(task=t[0], prev=pi, method="DD-SIMCA (5 anchors)", rep=r, i=te[ev], y=y[te[ev]], w=vv, score=m.distance(Zt[ev]), p=m.pvalue(Zt[ev]))))
                # anchored classifier: source and target both relative to their healthy leaves
                Zr = np.vstack([Zs[dom[tr] == g] - Zs[(dom[tr] == g) & (y[tr] == 0)].mean(0) for g in np.unique(dom[tr])])
                yr = np.concatenate([y[tr][dom[tr] == g] for g in np.unique(dom[tr])])
                rows.append(pd.DataFrame(dict(task=t[0], prev=pi, method="LR (5 anchors)", rep=r, i=te[ev], y=y[te[ev]], w=vv, score=_lr(Zr, yr).decision_function(Zt[ev] - Zt[an].mean(0)))))
    pd.concat(rows).to_csv(RUNS / "lowprev.csv", index=False)


def stage_nnpu(d, y, meta):
    """nnPU ResNet, CROSS-FITTED on the target. The prevalence is encoded in per-leaf weights, so a network
    trained on a target leaf sees (through its weight) which class it belongs to; scoring the training
    leaves gave a spurious AUC of 0.92. Here every target leaf is scored by a model that never saw it."""
    from nets_p03 import fit_nets
    from sklearn.model_selection import StratifiedKFold
    dom, C, Xp, Wp, Tp, keys = meta.group.to_numpy(), d["cubeR"].astype(np.float32), [], [], [], []
    for t in TASKS:
        tr, te = task_indices(t, meta)
        for pi in (.05, .1, .2, .5):
            w = lambda ix: np.where(y[ix] == 1, pi / (y[ix] == 1).sum(), (1 - pi) / (y[ix] == 0).sum())
            for a, b in StratifiedKFold(4, shuffle=True, random_state=0).split(te, y[te]):
                u, ev = te[a], te[b]; v = w(u); Z = np.zeros_like(C)
                for g in np.unique(dom[tr]):                       # source relative to its healthy leaves
                    i = tr[dom[tr] == g]; h = i[y[i] == 0]; Z[i] = np.clip((C[i] - C[h].mean(0)) / (C[h].std(0) + 1e-8), -4, 4)
                f = C[u].reshape(len(u), -1); o = np.argsort(f, 0, kind="stable"); k = (np.cumsum(v[o], 0) >= .5).argmax(0)
                med = f[o[k, np.arange(f.shape[1])], np.arange(f.shape[1])].reshape(C.shape[1:])     # weighted median: mostly healthy bulk
                sd = np.sqrt(np.tensordot(v, (C[u] - med) ** 2, 1)) + 1e-8
                Z[te] = np.clip((C[te] - med) / sd, -4, 4)
                p, q = np.zeros(len(y)), np.zeros(len(y)); p[tr[y[tr] == 1]] = 1; q[u] = v * len(u)
                Xp.append(Z); Wp.append(p); Tp.append(q); keys.append((t[0], pi, ev))
    lg, _, _ = fit_nets("Phys-ResNet1D", None, y, onehot(dom), np.array(Wp), np.array(Tp), seeds=1, Xpre=Xp, pu_prior=0.2)
    q = pd.concat([pd.DataFrame(dict(task=t, prev=pi, method="nnPU-ResNet (cross-fitted)", rep=0, i=ev, y=y[ev], score=lg[i][ev])) for i, (t, pi, ev) in enumerate(keys)])
    n1 = q.groupby(["task", "prev"]).y.transform("sum"); n = q.groupby(["task", "prev"]).y.transform("size")
    q["w"] = np.where(q.y == 1, q.prev / n1, (1 - q.prev) / (n - n1)); q.to_csv(RUNS / "lowprev_nnpu.csv", index=False)


# ------------------------------------------------------------------ ablations
def _b1(kind, X, y, dom, job, how):
    from threadpoolctl import threadpool_limits
    from sklearn.svm import SVC
    from models_ml import run_kernel, _svm, _embed
    import models_ml, models_p03 as M
    from prevalence_uda import coral_w, fix_scale
    with threadpool_limits(1):
        if kind == "dipls":
            return M.run_dipls3(X, y, dom, job, epo=False, lam_rule=how)[0]
        if how == "p02":
            return run_kernel(X, y, dom, job, "rbf")[0]
        hp = run_kernel(X, y, dom, dict(job, tgt=None), "rbf")[2]      # C, gamma from labelled source CV
        tr, ev, tgt = job["tr"], job["ev"], job["tgt"]
        if how == "uot":
            Zs, Ze, _ = M.uot_align(X, y, dom, job)
        else:
            Zs, Ze = fix_scale(X[tr], X[ev]); Zs = coral_w(Zs, fix_scale(X[tr], X[tgt])[1], dom[tr])
        if how == "coral+clip-after":                                  # clip on the target's own scale
            q = fix_scale(X[tr], X[tgt])[1]; mu, sd = q.mean(0), q.std(0) + 1e-9
            Zs, Ze = np.clip((Zs - mu) / sd, -3, 3), np.clip((Ze - mu) / sd, -3, 3)
        return _svm(Zs, y[tr], None, Ze, hp["C"], hp["g"])


def _b2(X, y, dom, tr, ev, clf):
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        Zs, Ze = (X[tr] - mu) / sd, (X[ev] - mu) / sd
        if X.shape[1] > 60:
            V = np.linalg.svd(Zs, full_matrices=False)[2]; q = np.sqrt(X.shape[1] / 10)
            Zs, Ze = Zs @ V.T / q, Ze @ V.T / q
        m = LogisticRegression(C=1.0, max_iter=3000) if clf == "LR" else SVC(C=1.0, gamma=1 / (Zs.var() * 10 if X.shape[1] > 60 else X.shape[1]))
        return m.fit(Zs, y[tr]).decision_function(Ze)


def stage_ablation(d, y, meta):
    from chemometrics_ortho import epo_dirs, glsw, project_out
    dom = meta.group.to_numpy()
    d0, _, _ = build_data(splice=None)
    A, B = domain_jobs(y, dom, meta, folds=False)
    c = ["task", "tier", "mode"]
    out = []
    for sp, D in (("no", d0), ("yes", d)):
        for md, J in (("A", A), ("B", B)):
            for how in (("p02",) if md == "A" else ("p02", "coral-fixed", "coral+clip-after", "uot")):
                S = Parallel(N_JOBS)(delayed(_b1)("svm", D["sig"], y, dom, j, how) for j in J)
                out.append(frame(J, S, y, c, model="SVM-RBF (8 ratios)", variant=how, splice=sp))
            for how in (("dev",) if md == "A" else ("1se", "dev")):
                for nm, X in (("d1", D["d1"]), ("paper_d1", D["paper_d1"])):
                    S = Parallel(N_JOBS)(delayed(_b1)("dipls", X, y, dom, j, how) for j in J)
                    out.append(frame(J, S, y, c, model=f"di-PLS ({nm})", variant="lam " + how if md == "B" else "none", splice=sp))
    pd.concat(out).to_csv(RUNS / "ablation_B1.csv", index=False)
    out = []
    loo = [dict(task=f"LOO {g}", tier="LOO", mode="A", tr=np.setdiff1d(np.flatnonzero(dom == g), i), ev=np.array([i])) for g in G for i in np.flatnonzero(dom == g)]
    reps = {"8 ratios (P02)": "sig", "PROSPECT 7": "trait", "PROSPECT + EMSC 11": "phys11", "EMSC spectrum": "emsc", "paper_d1": "paper_d1", "SG d1 (P02)": "d1", "CWT": "cwt", "raw": "raw"}
    for nm, k in reps.items():
        for clf in ("LR", "SVM"):
            S = Parallel(N_JOBS)(delayed(_b2)(d[k], y, dom, j["tr"], j["ev"], clf) for j in A + loo)
            out.append(frame([{a: b for a, b in j.items() if a != "oof"} for j in A + loo], S, y, c, rep=nm, clf=clf))
    for nm in ("EPO + paper_d1", "GLSW + paper_d1"):                       # needs >= 2 source domains
        J = [j for j in A if len(np.unique(dom[j["tr"]])) > 1]
        X0 = d["paper_d1"]; Xs = []
        for j in J:
            tr = j["tr"]; X = X0 / (X0[tr].std(0) + 1e-12)
            Xs.append(project_out(X, epo_dirs(X[tr], y[tr], dom[tr], 2)) if nm[0] == "E" else glsw(X[tr], y[tr], dom[tr], 0.05)(X))
        for clf in ("LR", "SVM"):
            S = Parallel(N_JOBS)(delayed(_b2)(X, y, dom, j["tr"], j["ev"], clf) for X, j in zip(Xs, J))
            out.append(frame([{a: b for a, b in j.items() if a != "oof"} for j in J], S, y, c, rep=nm, clf=clf))
    pd.concat(out).to_csv(RUNS / "ablation_B2.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["domain", "fewshot", "lowprev", "nnpu", "ablation", "quantum"])
    ap.add_argument("--models"); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    d, y, meta = build_data()
    if a.stage in ("lowprev", "nnpu", "ablation"):
        t0 = time.time(); globals()["stage_" + a.stage](d, y, meta); print(a.stage, f"{time.time() - t0:.0f}s"); sys.exit()
    QA = ["Dressed-QNN", "Separable-Dressed-QNN", "PM-Fourier-MLP", "PM-MLP"]
    ms = a.models.split(",") if a.models else {"domain": CORE + EXTRA, "fewshot": FS_CTRL + CORE, "quantum": QA}[a.stage]
    if a.stage == "quantum":                                    # identical input and splice setting to Pipeline 02
        d, y, meta = build_data(splice=None)
    for m in ms:
        f = fname(a.stage, m)
        if f.exists() and not a.overwrite:
            print("skip", f.name); continue
        t0 = time.time()
        r = (stage_fewshot if a.stage == "fewshot" else stage_domain)(m, d, y, meta).assign(model=m)
        r.to_csv(f, index=False)
        msg = ""
        if a.stage != "fewshot":
            o = r[r.role == "oof"]; msg = "source OOF AUC %.3f" % np.mean([roc_auc_score(g.y, g.score) for _, g in o.groupby("task")])
        print(f"{a.stage:8s} {m:24s} {time.time() - t0:6.1f}s  {msg}", flush=True)
