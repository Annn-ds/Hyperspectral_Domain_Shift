"""Run one stage for one or more models. Existing result files are skipped unless --overwrite.

  python run_pipeline02.py --stage domain  --models all        # 16 tasks, Mode A (+ OOF folds) and Mode B
  python run_pipeline02.py --stage within  --models all        # random vs spectral-cluster blocked CV
  python run_pipeline02.py --stage fewshot --models all        # Mode C, needs 'domain' first
  python run_pipeline02.py --stage ablation                    # A1, A2
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse, json, sys, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data_and_splits import *
from domain_adapt import fewshot_draw
from spectral_physics import *

RUNS = ROOT / "results" / "runs"
CORE = ["PQK-SVM", "DR-VQC", "Spectral-QCNN", "di-PLS-DA", "CORAL-SVM-RBF", "MixStyle-ResNet1D", "DI-SpectralFormer",
        "Dressed-QNN", "Physics-QKA-SVM"]
ALL = CORE + ["PM-MLP"]
KERNEL = {"PQK-SVM": "pqk", "CORAL-SVM-RBF": "rbf"}
N_JOBS = 14


def build_data():
    X, y, meta, wl = load_all()
    cwl = clean_wl(wl)
    d = dict(sig=signatures(X, wl), raw=clean(X, wl), d1=clean(X, wl, 1), p01_d1=p01_d1(X, wl), paper_d1=paper_d1(X, wl))
    d["bank"], d["bank_names"] = candidate_bank(X, wl)
    # block scaling: the 8 signatures jointly weigh as much as the 1,641 derivative bands. di-PLS
    # autoscales columns, so the weight is applied by repeating each signature round(1641/8) times.
    d["d1sig"] = np.hstack([d["d1"], np.repeat(d["sig"], 205, 1)])
    e = np.linspace(0, d["d1"].shape[1], 60).round().astype(int)
    d["hyb"] = np.hstack([np.column_stack([d["d1"][:, a:b].mean(1) for a, b in zip(e[:-1], e[1:])]), d["sig"]])
    d["cube"] = np.stack([binned(d["raw"], cwl), binned(d["d1"], cwl), binned(continuum_depth(d["raw"], cwl), cwl)], 1)
    return d, y, meta


NET_INPUT = {"DR-VQC": "sig", "Spectral-QCNN": "sig", "Dressed-QNN": "hyb", "PM-MLP": "hyb",
             "MixStyle-ResNet1D": "cube", "DI-SpectralFormer": "cube"}


def masks(jobs, N):
    W, T = np.zeros((len(jobs), N)), np.zeros((len(jobs), N))
    for i, j in enumerate(jobs):
        W[i, j["tr"]] = 1 if j.get("w") is None else j["w"]
        if j.get("tgt") is not None:
            T[i, j["tgt"]] = 1
    return W, T


def _one(model, data, y, dom, job, hp):
    from threadpoolctl import threadpool_limits
    import torch
    torch.set_num_threads(1)
    from models_ml import run_dipls, run_kernel
    with threadpool_limits(1):
        if model == "di-PLS-DA":
            return run_dipls(data, y, dom, job, hp)
        return run_kernel(data[job.get("feat", "sig")], y, dom, job, KERNEL[model], hp)


def _qka_scores(X, y, dom, job, hp):
    """di-PLS to 6 latent variables, standardised with training statistics, for every sample."""
    from threadpoolctl import threadpool_limits
    from models_ml import _repl, dipls_fit, dipls_select
    with threadpool_limits(1):
        hp = hp or dipls_select(X, y, dom, job, A=6, fixed_A=6)
        tr = _repl(job["tr"], job.get("w"))
        f = dipls_fit(X[tr], y[tr], dom[tr], None if job.get("tgt") is None else X[job["tgt"]], hp["lam"], 6)
        S = f(X)[0]
        ref = S[tr]
        if job.get("tgt") is not None:                  # source rows were centred per source domain
            for d in np.unique(dom[job["tr"]]):
                r = job["tr"][dom[job["tr"]] == d]
                S[r] -= S[r].mean(0)
            ref = S[tr]
        return np.clip((S - ref.mean(0)) / (ref.std(0) + 1e-9), -3, 3), hp


def predict_jobs(model, jobs, data, y, dom, hps=None, want_params=False, init=None):
    """Returns per job (score, prob) on job['ev'], the chosen hyper-parameters, and torch params."""
    N, hps = len(y), hps or [None] * len(jobs)
    if model in KERNEL or model == "di-PLS-DA":
        keep = {k: data[k] for k in ({"d1sig"} if model == "di-PLS-DA" else {j.get("feat", "sig") for j in jobs})}
        r = Parallel(N_JOBS)(delayed(_one)(model, keep, y, dom, j, h) for j, h in zip(jobs, hps))
        return [(a, b) for a, b, _ in r], [h for *_, h in r], None
    from train_torch import fit_predict, fit_qka
    W, T = masks(jobs, N)
    if model == "Physics-QKA-SVM":
        from sklearn.svm import SVC
        from models_quantum import sqdist
        r = Parallel(N_JOBS)(delayed(_qka_scores)(data["d1sig"], y, dom, j, h) for j, h in zip(jobs, hps))
        E, cur = fit_qka(np.stack([a for a, _ in r]), y, W)
        out = []
        for i, j in enumerate(jobs):                    # gamma = 1 as in the KTA objective, C = 1
            F, Fe = E[i][j["tr"]], E[i][j["ev"]]
            m = SVC(C=1.0, kernel="precomputed").fit(np.exp(-sqdist(F, F)), y[j["tr"]], sample_weight=j.get("w"))
            d = m.decision_function(np.exp(-sqdist(Fe, F)))
            out.append((d, 1 / (1 + np.exp(-2 * d))))
        return out, [dict(h, kta0=float(cur[0, i]), kta1=float(cur[-1, i])) for i, (_, h) in enumerate(r)], None
    D = np.array([(dom == g).astype(float) for g in G])
    kw = dict(epochs=60, lr=0.01) if init is not None else {}
    Xpre = None
    if jobs[0].get("X") is not None:
        Xpre = np.stack([j["X"] for j in jobs])
    r = fit_predict(model, data[NET_INPUT[model]], y, D, W, T, seeds=3, init=init, return_params=want_params, Xpre=Xpre, **kw)
    lg, params = r if want_params else (r, None)
    return [(lg[i][j["ev"]], 1 / (1 + np.exp(-lg[i][j["ev"]]))) for i, j in enumerate(jobs)], [None] * len(jobs), params


def frame(jobs, preds, y, meta, cols):
    out = []
    for j, (s, p) in zip(jobs, preds):
        d = pd.DataFrame({"i": j["ev"], "uid": meta.uid.to_numpy()[j["ev"]], "y": y[j["ev"]], "score": s, "prob": p})
        for c in cols:
            d[c] = j[c]
        if "oof" in j:
            d["role"] = np.where(np.isin(j["ev"], j["oof"]), "oof", "test")
        out.append(d)
    return pd.concat(out, ignore_index=True)


def domain_jobs(y, dom, meta):
    A, B = [], []
    for t in TASKS:
        tr, te = task_indices(t, meta)
        base = dict(task=t[0], tier=t[1])
        A.append(dict(base, mode="A", fold=-1, tr=tr, ev=te, oof=[]))
        for f, (a, b) in enumerate(oof_splits(y[tr], dom[tr])):
            A.append(dict(base, mode="A", fold=f, tr=tr[a], ev=np.r_[tr[b], te], oof=tr[b]))
        B.append(dict(base, mode="B", fold=-1, tr=tr, ev=te, tgt=te, oof=[]))
    return A, B


def stage_domain(model, data, y, meta):
    dom = meta.group.to_numpy()
    A, B = domain_jobs(y, dom, meta)
    is_net = model in NET_INPUT
    pa, ha, par = predict_jobs(model, A, data, y, dom, want_params=is_net)
    pb, hb, _ = predict_jobs(model, B, data, y, dom)
    cols = ["task", "tier", "mode", "fold"]
    df = pd.concat([frame(A, pa, y, meta, cols), frame(B, pb, y, meta, cols)], ignore_index=True)
    full = [i for i, j in enumerate(A) if j["fold"] == -1]
    if is_net:
        import torch
        S = 3
        sel = [i * S + s for i in full for s in range(S)]
        torch.save({k: v[sel].clone() for k, v in par.items()}, RUNS / f"params__{model}.pt")
    else:
        json.dump({"A": {A[i]["task"]: ha[i] for i in full}, "B": {j["task"]: h for j, h in zip(B, hb)}},
                  open(RUNS / f"hp__{model}.json", "w"), indent=1, default=float)
    return df


def stage_within(model, data, y, meta, repeats=3):
    dom, jobs = meta.group.to_numpy(), []
    nir = data["raw"][:, clean_wl(np.arange(350, 2501)) >= 730]
    for g in G:
        ix = np.flatnonzero(dom == g)
        cl = spectral_clusters(nir[ix], y[ix])
        for sch in ("random", "blocked"):
            for r in range(repeats):
                for f, (a, b) in enumerate(within_splits(sch, y[ix], cl, r)):
                    jobs.append(dict(group=g, scheme=sch, rep=r, fold=f, tr=ix[a], ev=ix[b]))
    p, _, _ = predict_jobs(model, jobs, data, y, dom)
    return frame(jobs, p, y, meta, ["group", "scheme", "rep", "fold"])


def fewshot_jobs(y, meta, reps=20):
    jobs = []
    for t in TASKS:
        if t[0] in FEWSHOT_TASKS:
            tr, te = task_indices(t, meta)
            for k in (2, 4, 6):
                for r in range(reps):
                    sh = fewshot_draw(te, y, k, r)
                    w = np.r_[np.ones(len(tr), int), np.full(k, round(len(tr) / k))]   # shots weigh as much as the source
                    jobs.append(dict(task=t[0], k=k, rep=r, tr=np.r_[tr, sh], ev=np.setdiff1d(te, sh), w=w))
    return jobs


def stage_fewshot(model, data, y, meta):
    dom, jobs = meta.group.to_numpy(), fewshot_jobs(y, meta)
    if model.startswith("target-only"):
        out = []
        for j in jobs:                                  # nearest class mean on the k target leaves only
            src = j["tr"][j["w"] == 1] if (j["w"] == 1).any() else j["tr"][:-j["k"]]
            sh = j["tr"][-j["k"]:]
            Z = RobustScale().fit(data[model.split(":")[1]][src]).transform(data[model.split(":")[1]])
            m1, m0 = Z[sh][y[sh] == 1].mean(0), Z[sh][y[sh] == 0].mean(0)
            s = (Z[j["ev"]] - (m1 + m0) / 2) @ (m1 - m0) / np.linalg.norm(m1 - m0)
            out.append((s, 1 / (1 + np.exp(-s))))
        return frame(jobs, out, y, meta, ["task", "k", "rep"])
    if model in NET_INPUT:
        import torch
        P = torch.load(RUNS / f"params__{model}.pt")
        ti = {t[0]: i for i, t in enumerate(TASKS)}
        sel = [ti[j["task"]] * 3 + s for j in jobs for s in range(3)]
        # inputs are standardised with source statistics only: identical to what the frozen layers saw
        from train_torch import standardise
        for j in jobs:
            w = np.zeros(len(y)); w[j["tr"][:-j["k"]]] = 1
            j["X"] = standardise(data[NET_INPUT[model]], w)
        p, _, _ = predict_jobs(model, jobs, data, y, dom, init={k: v[sel] for k, v in P.items()})
    else:
        hp = json.load(open(RUNS / f"hp__{model}.json"))["A"]
        p, _, _ = predict_jobs(model, jobs, data, y, dom, hps=[hp[j["task"]] for j in jobs])
    return frame(jobs, p, y, meta, ["task", "k", "rep"])


# ------------------------------------------------------------------------------- ablations A1, A2
def _pls_ab(X, y, dom, job):
    from threadpoolctl import threadpool_limits
    from models_ml import dipls_fit
    with threadpool_limits(1):
        tr = job["tr"]
        P = np.array([dipls_fit(X[np.delete(tr, i)], y[np.delete(tr, i)], dom[np.delete(tr, i)], A=10)(X[tr[i:i + 1]])[1][0]
                      for i in range(len(tr))])
        k = int(np.argmin(((P - y[tr][:, None]) ** 2).mean(0))) + 1   # paper's rule: LOO RMSECV
        s = dipls_fit(X[job["tr"]], y[job["tr"]], dom[job["tr"]], A=k)(X[job["ev"]])[1][:, -1] - 0.5
    return s, 1 / (1 + np.exp(-4 * s))


def _pca8(X, tr, k=8):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    Z = (X - mu) / sd
    T = Z @ np.linalg.svd(Z[tr], full_matrices=False)[2][:k].T
    return RobustScale().fit(T[tr]).transform(T)


def _feat(name, data, y, dom, tr):
    if name == "sig":
        return RobustScale().fit(data["sig"][tr]).transform(data["sig"]), None
    if name == "stab":
        s = NestedStabilitySelector().fit(data["bank"][tr], y[tr], dom[tr])
        F = s.transform(data["bank"])
        return RobustScale().fit(F[tr]).transform(F), s.freq_
    return _pca8(data[name[5:]], tr), None              # 'pca8_<d1|raw|p01_d1>'


def stage_ablation(data, y, meta, overwrite):
    dom = meta.group.to_numpy()
    A, _ = domain_jobs(y, dom, meta)
    A = [j for j in A if j["fold"] == -1]
    f = RUNS / "ablation__A1_pls.csv"
    if overwrite or not f.exists():
        loo = [dict(task=f"LOO {g}", tier="LOO", mode="A", fold=int(i), tr=np.setdiff1d(np.flatnonzero(dom == g), i), ev=np.array([i]))
               for g in G for i in np.flatnonzero(dom == g)]
        out = []
        for v in ("p01_d1", "d1", "paper_d1", "raw"):
            p = Parallel(N_JOBS)(delayed(_pls_ab)(data[v], y, dom, j) for j in A + loo)
            js = [{k: x for k, x in j.items() if k != "oof"} for j in A + loo]
            out.append(frame(js, p, y, meta, ["task", "tier", "mode", "fold"]).assign(model="PLS-DA", variant=v))
        pd.concat(out).to_csv(f, index=False)
    f = RUNS / "ablation__A2_features.csv"
    if overwrite or not f.exists():
        out, fr = [], []
        for v in ("sig", "stab", "pca8_d1", "pca8_raw", "pca8_p01_d1"):
            r = Parallel(N_JOBS)(delayed(_feat)(v, data, y, dom, j["tr"]) for j in A)
            if v == "stab":
                pd.DataFrame([q for _, q in r], index=[j["task"] for j in A], columns=data["bank_names"]).to_csv(ROOT / "results" / "stability_freq.csv")
            for m in ("PQK-SVM", "CORAL-SVM-RBF", "DR-VQC"):
                if m == "DR-VQC":
                    js = [dict(j, X=x.astype(np.float32)) for j, (x, _) in zip(A, r)]
                    p, _, _ = predict_jobs(m, js, data, y, dom)
                else:
                    js = [dict(j, feat=str(i)) for i, j in enumerate(A)]
                    p, _, _ = predict_jobs(m, js, {str(i): x for i, (x, _) in enumerate(r)}, y, dom)
                out.append(frame(A, p, y, meta, ["task", "tier", "mode", "fold"]).assign(model=m, variant=v))
                print("ablation", v, m, flush=True)
        pd.concat(out).to_csv(f, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["domain", "within", "fewshot", "ablation"])
    ap.add_argument("--models", default="all")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    data, y, meta = build_data()
    RUNS.mkdir(parents=True, exist_ok=True)
    if a.stage == "ablation":
        t0 = time.time(); stage_ablation(data, y, meta, a.overwrite); print(f"ablation {time.time() - t0:.0f}s"); sys.exit()
    ms = ALL if a.models == "all" else a.models.split(",")
    if a.stage == "fewshot" and a.models == "all":
        ms = ms + ["target-only:sig", "target-only:d1"]
    from sklearn.metrics import roc_auc_score
    for m in ms:
        f = RUNS / f"{a.stage}__{m.replace(':', '_')}.csv"
        if f.exists() and not a.overwrite:
            print("skip", f.name); continue
        t0 = time.time()
        df = globals()[f"stage_{a.stage}"](m, data, y, meta).assign(model=m)
        df.to_csv(f, index=False)
        msg = ""
        if a.stage == "domain":                          # source-only sanity check, no target metric printed
            o = df[df.role == "oof"]
            msg = f"source OOF AUC {np.mean([roc_auc_score(g.y, g.prob) for _, g in o.groupby('task')]):.3f}"
        print(f"{a.stage:8s} {m:20s} {time.time() - t0:6.1f}s  {msg}", flush=True)
