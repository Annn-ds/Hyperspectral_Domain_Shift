"""Pipeline 04. Stages are independent and can run in parallel:
  python run_pipeline04.py clover | sens | synth | anchor | shots | nets | drought | ml | tabpfn | dl | audit | sfseeds | sfcheck | leak
Predictions and diagnostics go to results/runs/, tables are made by analyze_p04.py."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import common04
from common04 import RUN4
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from data_and_splits import *
from qmaps import *
CWL = None
sg = lambda s: 1 / (1 + np.exp(-np.clip(s, -50, 50)))


def readout(F, L, E, clf="LR"):
    """The draft's readout: standardise on the training rows, scale by sqrt(p / 8), C = 1."""
    mu, sd = F.mean(0), F.std(0) + 1e-9; k = np.sqrt(max(F.shape[1] / 8, 1)); a, b = (F - mu) / sd, (E - mu) / sd
    if clf == "SVM": return SVC(C=1.).fit(a, L).decision_function(b)
    return LogisticRegression(C=1., max_iter=3000).fit(a / k, L).decision_function(b / k)


def ceiling(F, L, rep=5):
    return np.mean([roc_auc_score(L[b], readout(F[a], L[a], F[b])) for a, b in RepeatedStratifiedKFold(n_splits=4, n_repeats=rep, random_state=0).split(F, L)])


def geometry(F, y, tr, te):
    """Sign agreement (strongest half of the source features), CKA of the correlation matrices, principal
    angle of the rank-4 subspaces, disparity 1 - cos of the class-mean directions."""
    F = F[:, F[tr].std(0) > 1e-9]; a = lambda i: np.array([roc_auc_score(y[i], F[i, j]) for j in range(F.shape[1])]) - .5
    u, v = a(tr), a(te); st = np.abs(u) >= np.sort(np.abs(u))[len(u) // 2]
    s = lambda i: (F[i] - F[i].mean(0)) / (F[i].std(0) + 1e-9); A, B = s(tr), s(te); K, M = A.T @ A / len(A), B.T @ B / len(B)
    V = [np.linalg.svd(q, full_matrices=False)[2][:4] for q in (A, B)]; d = [(q[y[i] == 1].mean(0) - q[y[i] == 0].mean(0)) for q, i in ((A, tr), (B, te))]
    return dict(sign=(u * v > 0)[st].mean(), cka=(K * M).sum() / np.linalg.norm(K) / np.linalg.norm(M), angle=np.degrees(np.arccos(np.clip(np.linalg.svd(V[0] @ V[1].T)[1], 0, 1))).mean(), disparity=1 - d[0] @ d[1] / np.linalg.norm(d[0]) / np.linalg.norm(d[1]))


def zscore(X, tr, per=None, clip=3.):
    """Source statistics; with `per` (batch labels) every source domain and the target batch by its own."""
    if per is None: return np.clip((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-12), -clip, clip)
    Z = X.astype(float).copy()
    for g in np.unique(per): i = per == g; Z[i] = np.clip((X[i] - X[i].mean(0)) / (X[i].std(0) + 1e-12), -clip, clip)
    return Z


def maps(d, y, dom, tr, per=None, core=False):
    """All fixed feature sets for one task. d: trait (n, 7), raw, paper_d1, optional sg d1 and ratios."""
    f = lambda X: zscore(X, tr, per); x7 = f(d["trait"]); x = x7[:, ORDER]; w, ws = f(d["win"]), f(d["win_snv"])
    o = {"traits": x, "PQK": legacy(x7), "Product": legacy(x7, ent=False),
         "Q1": q1(x), "Q1 separable": q1(x, be=0.)[:, :7], "Q1 twin": q1_twin(x),
         "Q2 inv": q2(x, amp=False), "Q2": q2(x), "Q2 twin inv": q2_twin(x, amp=False), "Q2 twin": q2_twin(x),
         "windows": w, "windows SNV": ws, "Q4b": spin(w), "Q4b SNV": spin(ws), "Q4b twin": spin_twin(w), "Q4b twin SNV": spin_twin(ws),
         "Q4a": f(d["wav"]), "Q4a no norm": f(d["wav"][:, 1:])}
    if not core:
        o.update({"raw": f(d["raw"]), "first derivative": f(d["paper_d1"]), "L1 mono, products": mono_product_pairs(x7), "L2 mono, differences": q1(x, rdm1=True), "Q1 aniso": q1_aniso(x, y, dom, tr)[0]})
    return o


def spectral(d, cwl):
    d["win"], d["win_snv"], d["wav"] = windows(d["raw"], cwl), windows(snv(d["raw"]), cwl), qndwt(d["raw"], cwl)
    return d


def clover():
    global CWL
    from run_pipeline03 import build_data
    from spectral_physics import clean_wl
    d, y, meta = build_data(); return spectral(d, clean_wl(np.arange(350, 2501))), y, meta.group.to_numpy(), meta


def pred(te, y, s, **kw): return pd.DataFrame(dict(i=te, y=y[te], score=s, prob=sg(s))).assign(**kw)


def _clover_task(t, d, y, dom, meta):
    tr, te = task_indices(t, meta); per = dom.copy().astype(object); per[te] = "target"; P, R = [], []
    A, S = maps(d, y, dom, tr), maps(d, y, dom, tr, per)
    for m, F in A.items():
        big = F.shape[1] > 100
        for clf in ("LR", "SVM"): P.append(pred(te, y, readout(F[tr], y[tr], F[te], clf), task=t[0], map=m, clf=clf, mode="A")); P.append(pred(te, y, readout(S[m][tr], y[tr], S[m][te], clf), task=t[0], map=m, clf=clf, mode="B-std"))
        if not big:
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9; Z = (F - mu) / sd
            for g in np.unique(dom[tr]): i = tr[dom[tr] == g]; Z[i] -= Z[i].mean(0)
            P.append(pred(te, y, readout(Z[tr], y[tr], bw_align(Z[te], Z[tr])), task=t[0], map=m, clf="LR", mode="B"))
        R.append(dict(task=t[0], map=m, dim=F.shape[1], refit=ceiling(F[te], y[te]), **({} if big else geometry(F, y, tr, te))))
    return P, R


def stage_clover():
    d, y, dom, meta = clover(); r = Parallel(12)(delayed(_clover_task)(t, d, y, dom, meta) for t in TASKS)
    pd.concat([p for a, _ in r for p in a]).to_csv(RUN4 / "clover_pred.csv.gz", index=False); pd.DataFrame([q for _, b in r for q in b]).to_csv(RUN4 / "clover_geometry.csv", index=False)


def stage_sens():
    d, y, dom, meta = clover(); rows = []
    for t in TASKS:
        tr, te = task_indices(t, meta); x = zscore(d["trait"], tr)[:, ORDER]; w = zscore(d["win"], tr); a_ = lambda F: roc_auc_score(y[te], readout(F[tr], y[tr], F[te]))
        for al in (.25, .5, 1.):
            rows += [dict(task=t[0], map=m, alpha=al, beta=np.nan, auc=a_(F)) for m, F in (("Q1 twin", q1_twin(x, al)), ("Q2 twin", q2_twin(x, al)), ("Q4b twin", spin_twin(w, al)))]
            for be in (.25, .5, 1.): rows += [dict(task=t[0], map=m, alpha=al, beta=be, auc=a_(F)) for m, F in (("Q1", q1(x, al, be)), ("Q2", q2(x, al, be)), ("Q4b", spin(w, al, be)))]
    pd.DataFrame(rows).to_csv(RUN4 / "sensitivity.csv", index=False)


def stage_synth():
    """Known shifts applied to the held-out quarter of every real domain, on the standardised traits."""
    d, y, dom, meta = clover(); X = d["trait"][:, ORDER]; inv = np.argsort(ORDER); rows = []; rng = np.random.default_rng(0)
    M = {"traits": lambda x: x, "PQK": lambda x: legacy(x[:, inv]), "Product": lambda x: legacy(x[:, inv], ent=False), "L1 mono, products": lambda x: mono_product_pairs(x[:, inv]), "L2 mono, differences": lambda x: q1(x, rdm1=True), "Q1": q1, "Q1 twin": q1_twin, "Q2 inv": lambda x: q2(x, amp=False), "Q2": q2, "Q2 twin": q2_twin}
    for g in G:
        i = np.flatnonzero(dom == g)
        for r, (a, b) in enumerate(RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=0).split(i, y[i])):
            tr, te = i[a], i[b]; mu, sd = X[tr].mean(0), X[tr].std(0); Z, E = np.clip((X[tr] - mu) / sd, -3, 3), (X[te] - mu) / sd
            v = rng.normal(size=7); w = Z[y[tr] == 1].mean(0) - Z[y[tr] == 0].mean(0); w /= np.linalg.norm(w); p = rng.normal(size=7); p -= p @ w * w; p /= np.linalg.norm(p); th = np.pi / 3
            Rm = np.eye(7) + (np.cos(th) - 1) * (np.outer(w, w) + np.outer(p, p)) + np.sin(th) * (np.outer(p, w) - np.outer(w, p))
            for s, Q in {"none": E, "S1 common +2": E + 2, "S2 random mean, SD 1": E + v, "S3 scale x1.8": E * 1.8, "S4 tilt -1..+1": E + np.linspace(-1, 1, 7), "S5 rotation 60 deg": E @ Rm.T}.items():
                for m, f in M.items():
                    A, B = f(Z), f(Q); s_ = readout(A, y[tr], B); rows += [dict(domain=g, rep=r // 4, shift=s, map=m, i=k, y=y[k], score=c) for k, c in zip(te, s_)]
    q = pd.DataFrame(rows); q = q.groupby(["domain", "rep", "shift", "map"]).apply(lambda z: roc_auc_score(z.y, z.score)).rename("auc").reset_index(); q.to_csv(RUN4 / "synthetic.csv", index=False)


def stage_anchor(k=5, reps=30):
    """k healthy target leaves are known: traits are measured from the healthy mean of each domain."""
    d, y, dom, meta = clover(); X = d["trait"][:, ORDER]; rows = []
    for t in TASKS:
        if t[1] == "1D": continue
        tr, te = task_indices(t, meta); D = X.copy()
        for g in np.unique(dom[tr]): i = tr[dom[tr] == g]; D[i] -= X[i[y[i] == 0]].mean(0)
        sd = D[tr].std(0); h = te[y[te] == 0]; Z0 = zscore(X, tr); s0 = readout(Z0[tr], y[tr], Z0)
        for r in range(reps):
            a = np.random.default_rng(r).choice(h, k, replace=False); ev = np.setdiff1d(te, a); E = D.copy(); E[te] = X[te] - X[a].mean(0); Z = np.clip(E / sd, -3, 3)
            for m, s in {"traits, no anchor": s0[ev], **{n: readout(f(Z)[tr], y[tr], f(Z)[ev]) for n, f in (("traits", lambda x: x), ("Q3", q3), ("Q3 twin", q3_twin))}}.items():
                p = s > 0; rows.append(dict(task=t[0], rep=r, map=m, auc=roc_auc_score(y[ev], s), bal_acc=(p[y[ev] == 1].mean() + (~p[y[ev] == 0]).mean()) / 2, brier=((sg(s) - y[ev]) ** 2).mean()))
    pd.DataFrame(rows).to_csv(RUN4 / "anchor.csv", index=False)


def stage_shots():
    """Finite measurement budget (source and target features are both noisy) and distance from RBF kernels."""
    from models_quantum import geometric_difference, sqdist
    d, y, dom, meta = clover(); rows = []; rng = np.random.default_rng(0)
    pm = lambda e, n: 2 * rng.binomial(n, np.clip((1 + e) / 2, 0, 1)) / n - 1
    for t in TASKS:
        tr, te = task_indices(t, meta); x = zscore(d["trait"], tr)[:, ORDER]; s = q1_state(x); F = q1(x); n = 7
        # <X_i Y_j> and <Y_i X_j> are separate +-1 measurements; their exact values come from the state
        def two(i, j):
            u = 2 ** (n - 1 - i) | 2 ** (n - 1 - j); z = torch.arange(2 ** n); f = lambda q: 1j * (1 - 2 * bit(q, n)).to(C)     # Y|b> = i(-1)^b |1-b>
            return [(s[:, z ^ u].conj() * f(q) * s).sum(1).real.numpy() for q in (j, i)]
        E2 = [two(i, j) for i, j in EDGES]; assert max(np.abs((a - b) / 2 - F[:, 7 + e]).max() for e, (a, b) in enumerate(E2)) < 1e-10
        for sh in (100, 1000, 10000, None):
            for r in range(1 if sh is None else 10):
                N = F if sh is None else np.hstack([pm(F[:, :7], sh), np.stack([(pm(a, sh) - pm(b, sh)) / 2 for a, b in E2], 1)])
                rows.append(dict(task=t[0], shots=sh or "exact", rep=r, auc=roc_auc_score(y[te], readout(N[tr], y[tr], N[te]))))
    pd.DataFrame(rows).to_csv(RUN4 / "shots.csv", index=False)
    x7 = zscore(d["trait"], np.arange(114)); x = x7[:, ORDER]; w = zscore(d["win"], np.arange(114)); o = []
    rbf = lambda F: (lambda D: np.exp(-D / np.median(D[D > 0])))(sqdist(F, F)); iu = np.triu_indices(114, 1)
    for m, F, b in (("PQK", legacy(x7), x), ("Q1", q1(x), x), ("Q1 twin", q1_twin(x), x), ("Q2", q2(x), x), ("Q2 twin", q2_twin(x), x), ("Q4b", spin(w), w), ("Q4b twin", spin_twin(w), w)):
        K, KC = rbf((F - F.mean(0)) / (F.std(0) + 1e-9)), rbf(b); o.append(dict(map=m, r_rbf=np.corrcoef(K[iu], KC[iu])[0, 1], g_over_sqrtN=geometric_difference(KC, K, 1e-2) / 114 ** .5))
    pd.DataFrame(o).to_csv(RUN4 / "geometric_difference.csv", index=False)


def amplitude67(d):
    """59 reflectance bins + 7 PROSPECT traits + mean NIR reflectance: same size as the draft's 59 derivative bins + 8 ratios."""
    e = np.linspace(0, d["raw"].shape[1], 60).round().astype(int)
    amp = np.hstack([np.column_stack([d["raw"][:, a:b].mean(1) for a, b in zip(e[:-1], e[1:])]), d["trait"], d["mps8"][:, 7:8]]); assert amp.shape == d["hyb"].shape == (114, 67)
    return amp


# ------------------------------------------------------------------ strong classical models on the same inputs
def _grid():
    from itertools import product
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    from xgboost import XGBClassifier
    lo = lambda m, E: (lambda p: np.log(p / (1 - p)))(m.predict_proba(E)[:, 1].astype(float).clip(1e-4, 1 - 1e-4))
    fit = lambda mk: (lambda A, b, E: lo(mk().fit(A, b), E))
    return {"PLS-DA": [lambda A, b, E, k=k: PLSRegression(k, scale=False).fit(A, 2. * b - 1).predict(E).ravel() for k in (1, 2, 3, 4, 6)],
            "SVM-RBF": [lambda A, b, E, c=c, g=g: SVC(C=c, gamma=g / A.shape[1]).fit(A, b).decision_function(E) for c, g in product((.1, 1, 10, 100), (.1, .3, 1, 3))],
            "Random Forest": [fit(lambda f=f, l=l: RandomForestClassifier(500, max_features=f, min_samples_leaf=l, random_state=0, n_jobs=1)) for f, l in product(("sqrt", .5), (1, 3))],
            "XGBoost": [fit(lambda q=q, r=r, n=n: XGBClassifier(n_estimators=n, max_depth=q, learning_rate=r, subsample=.8, colsample_bytree=.5, min_child_weight=1, reg_lambda=1., n_jobs=1, random_state=0, verbosity=0)) for q, r, n in product((1, 3), (.05, .2), (100, 300))],
            "Gaussian process": [fit(lambda: GaussianProcessClassifier(ConstantKernel(4., (.1, 100)) * RBF(3., (.3, 100)), n_restarts_optimizer=1, random_state=0))]}


def ml_inputs(d): return {"traits": d["trait"], "amplitude": amplitude67(d), "derivative": d["hyb"]}


def _ml_job(t, inp, X, y, dom, meta, mode, model):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        tr, te = task_indices(t, meta); per = None
        if mode == "B": per = dom.copy().astype(object); per[te] = "target"
        Z, g = zscore(X, tr, per), _grid()[model]; best, src = 0, np.nan
        if len(g) > 1:                                             # source-only selection; scalers refitted inside
            sp, a = inner_splits(y[tr], dom[tr]), np.zeros(len(g))
            for u, v in sp:
                Q = zscore(X[tr], u, dom[tr] if mode == "B" else None)
                for k, f in enumerate(g): a[k] += roc_auc_score(y[tr][v], f(Q[u], y[tr][u], Q[v])) / len(sp)
            best, src = int(a.argmax()), a.max()
        s = g[best](Z[tr], y[tr], Z[te]); return pred(te, y, s, task=t[0], map=model, input=inp, mode=mode), dict(task=t[0], map=model, input=inp, mode=mode, config=best, source_cv=src)


def stage_ml():
    d, y, dom, meta = clover(); r = Parallel(12)(delayed(_ml_job)(t, i, X, y, dom, meta, md, m) for i, X in ml_inputs(d).items() for m in _grid() for t in TASKS for md in "AB")
    pd.concat([a for a, _ in r]).to_csv(RUN4 / "ml_pred.csv.gz", index=False); pd.DataFrame([b for _, b in r]).to_csv(RUN4 / "ml_config.csv", index=False)


def stage_tabpfn():
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    M = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda", n_estimators=8, random_state=0); d, y, dom, meta = clover(); P = []
    for i, X in ml_inputs(d).items():
        for t in TASKS:
            tr, te = task_indices(t, meta)
            for md in "AB":
                per = None
                if md == "B": per = dom.copy().astype(object); per[te] = "target"
                Z = zscore(X, tr, per); p = M.fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1].astype(float).clip(1e-6, 1 - 1e-6); P.append(pred(te, y, np.log(p / (1 - p)), task=t[0], map="TabPFN-v2", input=i, mode=md))
    pd.concat(P).to_csv(RUN4 / "tabpfn_pred.csv.gz", index=False)


def stage_dl():
    from nets_p03 import fit_nets
    from run_pipeline03 import domain_jobs, masks, onehot
    from spectral_physics import binned
    d, y, dom, meta = clover(); cwl = clean_wl_(); A, B = domain_jobs(y, dom, meta, folds=False); J = A + B; W, T_ = masks(J, len(y)); P = []; z9 = np.zeros((114, 3, 3)); tk = np.pad(d["trait"], ((0, 0), (0, 2))).reshape(-1, 3, 3)
    for i, S, q in (("amplitude", d["raw"], tk), ("derivative", d["d1"], z9)):
        X = np.repeat(binned(S, cwl)[:, None], 3, 1)
        for m, nm in (("Phys-ResNet1D", "ResNet1D"), ("SpectralFormer-scratch", "SpectralFormer")):
            lg = fit_nets(m, X if nm == "ResNet1D" else np.concatenate([X, q], 2), y, onehot(dom), W, T_, seeds=3)[0]
            P += [pred(j["ev"], y, lg[k][j["ev"]], task=j["task"], map=nm, input=i, mode=j["mode"]) for k, j in enumerate(J)]; print(i, nm, flush=True)
    pd.concat(P).to_csv(RUN4 / "dl_pred.csv.gz", index=False)


def clean_wl_():
    from spectral_physics import clean_wl
    return clean_wl(np.arange(350, 2501))


NETL = ["Dressed-QNN", "Exchange-QNN", "Separable-Dressed-QNN", "PM-Fourier-MLP", "PM-MLP"]


def stage_nets(seeds=5):
    from torch.func import functional_call
    import nets_p03 as N
    from train_torch import DEV, standardise
    from run_pipeline03 import domain_jobs, masks, onehot
    from spectral_physics import binned
    from models_quantum import EDGES as _

    class ExchangeQNN(N.DressedQNN):
        """Dressed-QNN with the CNOT ring replaced by exchange gates driven by angle differences (no new parameters)."""
        def forward(self, x, train=False):
            h, n = self.enc(x, train), 6; s = N.Q.zero_state(len(h), n, h.device); z = torch.arange(64, device=h.device); b = lambda q: (z >> (5 - q)) & 1
            for l in range(2):
                for q in range(n): s = N.Q.ry(s, self.a[q] * h[:, q] + self.b[q], q, n); s = N.Q.ry(N.Q.rz(s, self.th[l, q, 0], q, n), self.th[l, q, 1], q, n)
                for q in range(n):
                    j = (q + 1) % n; t = (np.pi / 2 * torch.tanh(h[:, q] - h[:, j]))[:, None]
                    s = torch.where(b(q) != b(j), torch.cos(t) * s - 1j * torch.sin(t) * s[:, z ^ (1 << (5 - q)) ^ (1 << (5 - j))], s)
            e = N.Q.expval(s, n, "ZX"); return self.head(e), e
    N.NETS["Exchange-QNN"], N.CFG["Exchange-QNN"] = ExchangeQNN, N.CFG["Dressed-QNN"]
    d, y, dom, meta = clover(); amp = amplitude67(d)
    A, B = domain_jobs(y, dom, meta, folds=False); J = A + B; W, T_ = masks(J, len(y)); P, R = [], []
    for inp, X in (("amplitude", amp), ("derivative", d["hyb"])):
        for m in NETL:
            lg, _, par = N.fit_nets(m, X, y, onehot(dom), W, T_, seeds=seeds, want_params=True); net = N.NETS[m]().to(DEV); assert sum(p.numel() for p in net.parameters()) == 480
            for i, j in enumerate(J):
                tr, te = j["tr"], j["ev"]; P.append(pred(te, y, lg[i][te], task=j["task"], map=m, input=inp, mode=j["mode"]))
                x = torch.tensor(standardise(X, W[i] > 0, T_[i] if T_[i].any() else None, onehot(dom)), device=DEV).float()
                for s in range(seeds):
                    with torch.no_grad(): lo, z = functional_call(net, {k: v[i * seeds + s].to(DEV) for k, v in par.items()}, (x,), {"train": False})
                    z = z.cpu().numpy().astype(float); R.append(dict(task=j["task"], map=m, input=inp, mode=j["mode"], seed=s, head=roc_auc_score(y[te], lo.cpu().numpy()[te]), refit=ceiling(z[te], y[te], 2), **geometry(z, y, tr, te)))
            print(inp, m, flush=True)
    pd.concat(P).to_csv(RUN4 / "nets_pred.csv.gz", index=False); pd.DataFrame(R).to_csv(RUN4 / "nets_geometry.csv", index=False)


def _drought_source(g, d, y, m, ix):
    from threadpoolctl import threadpool_limits
    dom, tr, rows = m.dom.to_numpy(), ix[g], []
    with threadpool_limits(1):
        o = maps(d, y, dom, tr); o.pop("Q1 aniso"); w = audit_maps(o["windows"]); o.update({k: v for k, v in w.items() if k not in o})
        for k, F in o.items():
            s = readout(F[tr], y[tr], F)
            for h in ix:
                if h != g: rows.append(dict(source=g, target=h, map=k, auc=roc_auc_score(y[ix[h]], s[ix[h]])))
    return rows


def stage_drought():
    from external_eval import load, feats
    from spectral_physics import clean_wl
    X, m = load("drought"); k = (m.Days_Into_Treatment >= 7).to_numpy(); X, m = X[k], m[k].reset_index(drop=True)
    m["phase"] = np.where(m.Days_Into_Treatment <= m.groupby(["Species", "Location"]).Days_Into_Treatment.transform("median"), "early", "late"); m["dom"] = m.Species + "|" + m.Location.str[:5] + "|" + m.phase
    y = (m.Treatment == "droughted").astype(int).to_numpy(); rng = np.random.default_rng(0); keep = []
    for g, i in m.groupby("dom").groups.items():                  # the balanced subsets of Pipeline 03
        c = [np.asarray(i)[y[i] == v] for v in (0, 1)]; n = min(40, *map(len, c))
        if n >= 12: keep += [*rng.choice(c[0], n, replace=False), *rng.choice(c[1], n, replace=False)]
    keep = np.sort(keep); m, y, X = m.loc[keep].reset_index(drop=True), y[keep], X[keep]
    F = feats(X, m); d = spectral(dict(trait=F["trait"], raw=X, paper_d1=F["paper_d1"]), clean_wl(np.arange(350, 2501))); ix = {g: np.flatnonzero(m.dom == g) for g in sorted(m.dom.unique())}
    r = Parallel(8)(delayed(_drought_source)(g, d, y, m, ix) for g in ix); R = pd.DataFrame([q for a in r for q in a]); a, b = R.source.str.split("|", expand=True), R.target.str.split("|", expand=True)
    R["kind"] = np.where(a[0] != b[0], "species", np.where(a[1] != b[1], "site", "phase")); R["target_species"] = b[0]; R["source_species"] = a[0]; R.to_csv(RUN4 / "drought.csv", index=False); print(len(ix), "domains", len(y), "leaves")


# ------------------------------------------------------------------ post-hoc attempts to refute surprising results
def spin_classical(z, al=.5, om=1., t=1., steps=4):
    """beta = 0 in Q4b: independent spins. Pair features are products of one-qubit expectations; no state vector of 8 qubits."""
    z = np.asarray(z); r = np.zeros((*z.shape, 3)); r[..., 2] = 1.; dt = t / steps
    def rot(r, a, i, j): c, s = np.cos(a), np.sin(a); o = r.copy(); o[..., i], o[..., j] = c * r[..., i] - s * r[..., j], s * r[..., i] + c * r[..., j]; return o
    f = np.tanh(al * z) * dt
    for _ in range(steps): r = rot(rot(rot(rot(r, f, 0, 1), dt * om, 1, 2), dt * om, 1, 2), f, 0, 1)
    X, Y, Z = r[..., 0], r[..., 1], r[..., 2]; a, b = slice(0, -1), slice(1, None)
    return np.hstack([Z, Y, (X[:, a] * Y[:, b] - Y[:, a] * X[:, b]) / 2, (X[:, a] * X[:, b] + Y[:, a] * Y[:, b]) / 2])


def audit_maps(w):
    from sklearn.preprocessing import PolynomialFeatures
    o = {"Q4b": spin(w), "Q4b no coupling (classical)": spin_classical(w), "Q4b no coupling, single-qubit only": spin_classical(w)[:, :16], "windows": w, "polynomial degree 2": PolynomialFeatures(2, include_bias=False).fit_transform(np.tanh(.5 * w))}
    for r in range(20): g = np.random.default_rng(r); o[f"random Fourier #{r}"] = np.cos(w @ g.normal(size=(8, 30)) * .5 / 8 ** .5 * 2 + g.uniform(0, 2 * np.pi, 30))
    return o


def stage_audit():
    d, y, dom, meta = clover(); P = []; z = np.random.default_rng(0).normal(size=(9, 8)); assert np.abs(spin(z, be=0.) - spin_classical(z)).max() < 1e-10
    for t in TASKS:
        tr, te = task_indices(t, meta)
        for m, F in audit_maps(zscore(d["win"], tr)).items(): P.append(pred(te, y, readout(F[tr], y[tr], F[te]), task=t[0], map=m, input="audit", mode="A"))
    pd.concat(P).to_csv(RUN4 / "audit_pred.csv.gz", index=False)


def stage_sfseeds(seeds=10):
    from torch.func import functional_call
    import nets_p03 as N
    from train_torch import DEV, standardise
    from run_pipeline03 import domain_jobs, masks, onehot
    from spectral_physics import binned
    d, y, dom, meta = clover(); A, B = domain_jobs(y, dom, meta, folds=False); J = [j for j in A + B if is_cross_year(j["task"]) or "Field" in j["task"] and "GH" in j["task"] and "LODO" not in j["task"]]; W, T_ = masks(J, len(y)); nm = "SpectralFormer-scratch"
    X = np.concatenate([np.repeat(binned(d["d1"], clean_wl_())[:, None], 3, 1), np.zeros((114, 3, 3))], 2); par = N.fit_nets(nm, X, y, onehot(dom), W, T_, seeds=seeds, want_params=True)[2]; net = N.NETS[nm]().to(DEV); R = []
    for i, j in enumerate(J):
        x = torch.tensor(standardise(X, W[i] > 0, T_[i] if T_[i].any() else None, onehot(dom)), device=DEV).float()
        for s in range(seeds):
            with torch.no_grad(): lo = functional_call(net, ({k: v[i * seeds + s].to(DEV) for k, v in par.items()}, dict(net.named_buffers())), (x,), {"train": False})[0].cpu().numpy()
            R.append(dict(task=j["task"], mode=j["mode"], seed=s, kind="year" if is_cross_year(j["task"]) else "env", auc=roc_auc_score(y[j["ev"]], lo[j["ev"]])))
    pd.DataFrame(R).to_csv(RUN4 / "sfseeds.csv", index=False)


def stage_leak():
    """Same job, same random numbers, target labels true or flipped: the target logits must be identical."""
    import nets_p03 as N
    from run_pipeline03 import domain_jobs, masks, onehot
    from spectral_physics import binned
    d, y, dom, meta = clover(); X = np.concatenate([np.repeat(binned(d["d1"], clean_wl_())[:, None], 3, 1), np.zeros((114, 3, 3))], 2)
    for j in domain_jobs(y, dom, meta, folds=False)[1]:
        if not is_cross_year(j["task"]) or len(sys.argv) > 2 and j["task"] != sys.argv[2]: continue
        W, T_ = masks([j], len(y)); y2 = y.copy(); y2[j["ev"]] = 1 - y2[j["ev"]]; a, b, c = (N.fit_nets("SpectralFormer-scratch", X, q, onehot(dom), W, T_, seeds=3)[0][0][j["ev"]] for q in (y, y, y2)); print(j["task"], "same run repeated: %.2e | labels flipped: %.2e" % (np.abs(a - b).max(), np.abs(a - c).max()), "| AUC %.3f" % roc_auc_score(y[j["ev"]], a), flush=True)


def stage_sfcheck(seeds=5):
    """Where does the cross-year gain of SpectralFormer in Mode B come from, and does any target label leak?"""
    import nets_p03 as N
    from train_torch import standardise
    from run_pipeline03 import domain_jobs, masks, onehot
    from spectral_physics import binned
    d, y, dom, meta = clover(); B = [j for j in domain_jobs(y, dom, meta, folds=False)[1] if is_cross_year(j["task"])]; D = onehot(dom); W, T_ = masks(B, len(y)); nm = "SpectralFormer-scratch"; R = []
    X = np.concatenate([np.repeat(binned(d["d1"], clean_wl_())[:, None], 3, 1), np.zeros((114, 3, 3))], 2); f = lambda W, T, y_=y, **k: N.fit_nets(nm, X, y_, D, W, T, seeds=seeds, **k)[0]
    add = lambda v, lg, ev=None: R.extend(dict(variant=v, task=j["task"], auc=roc_auc_score(y[e], lg[i][e])) for i, j in enumerate(B) for e in [j["ev"] if ev is None else ev[i]])
    full = f(W, T_); add("B", full)
    Xp = np.stack([standardise(X, W[i] > 0, T_[i], D) for i in range(len(B))]); add("per-domain standardisation only", f(W, None, Xpre=Xp))
    Xa = np.stack([standardise(X, W[i] > 0, None, D) for i in range(len(B))]); add("alignment losses only", f(W, T_, Xpre=Xa)); add("A", f(W, None))
    for r in range(3):                                                 # unlabelled batch with 20 % parasitised plants; evaluation on all target plants
        rg = np.random.default_rng(r); T2 = T_.copy()
        for i, j in enumerate(B): p, h = j["ev"][y[j["ev"]] == 1], j["ev"][y[j["ev"]] == 0]; T2[i, rg.choice(p, len(p) - max(2, len(h) // 4), replace=False)] = 0
        Xq = np.stack([standardise(X, W[i] > 0, T2[i], D) for i in range(len(B))])
        for i, j in enumerate(B): e, a = j["ev"], T2[i] > 0; Xq[i][e] = np.clip((X[e] - X[a].mean(0)) / (X[a].std(0) + 1e-8), -3, 3)
        add("B, unlabelled batch 20 % parasitised", f(W, T2, Xpre=Xq))
    pd.DataFrame(R).to_csv(RUN4 / "sfcheck.csv", index=False); r = pd.DataFrame(R); print(r.groupby(["variant", "task"]).auc.mean().unstack().assign(mean=r.groupby(["variant", "task"]).auc.mean().unstack().mean(1)).round(3).to_string())


if __name__ == "__main__":
    import time; t0 = time.time(); globals()["stage_" + sys.argv[1]](); print(sys.argv[1], "done in %.0f s" % (time.time() - t0))
