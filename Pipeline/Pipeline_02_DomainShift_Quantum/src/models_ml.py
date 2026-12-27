"""ML1 di-PLS-DA, ML2 CORAL-SVM-RBF, Q1 PQK-SVM: per-job fits with nested, domain-aware selection.

A job is dict(tr, ev, tgt=None, w=None): training rows, rows to score, unlabelled target rows
(Mode B only) and optional integer sample weights (few-shot)."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from data_and_splits import inner_splits
from domain_adapt import coral_align
from models_quantum import pqk_features, sqdist
from spectral_physics import RobustScale

LAMS = [0, 1, 10, 100, 1000]


# ------------------------------------------------------------------ di-PLS
def _absm(M):
    w, V = np.linalg.eigh(M)
    return (V * np.abs(w)) @ V.T


def dipls_fit(X, y, dom, Xt=None, lam=0.0, A=8):
    """Domain-invariant PLS (Nikzad-Langerodi et al. 2018), solved in the row space of the data.

    w ~ (I + lam/(2 y'y) |dC|)^-1 X'y. dC = source - target covariance when Xt is given (every
    source domain and the target are centred separately); otherwise the mean over source domains of
    |C_d - C_mean| (zero for one source domain, i.e. plain PLS).
    Returns a function mapping rows to (scores, cumulative predictions for 1..A components).
    """
    mu, sd = X.mean(0), X.std(0, ddof=1)
    sd = np.where(sd > 0, sd, 1)
    Z = (X - mu) / sd
    doms = np.unique(dom)
    if Xt is not None:
        for d in doms:
            Z[dom == d] -= Z[dom == d].mean(0)
        mt = ((Xt - mu) / sd).mean(0)
        Zt = (Xt - mu) / sd - mt
    else:
        mt, Zt = 0.0, None
    V = np.linalg.svd(Z if Zt is None else np.vstack([Z, Zt]), full_matrices=False)[2]
    S, T = Z @ V.T, None if Zt is None else Zt @ V.T
    ym = y.mean()
    r, yy = y - ym, ((y - ym) ** 2).sum()
    A = min(A, len(y) - 2, S.shape[1])
    Ws, Ps, cs = [], [], []
    n1 = np.eye(S.shape[1])
    for _ in range(A):
        b = S.T @ r
        if lam > 0 and (T is not None or len(doms) > 1):
            if T is not None:
                D = _absm(S.T @ S / (len(S) - 1) - T.T @ T / (len(T) - 1))
            else:
                Cs = [np.cov(S[dom == d].T) for d in doms]
                D = sum(_absm(C - sum(Cs) / len(Cs)) for C in Cs) / len(Cs)
            b = np.linalg.solve(n1 + lam / (2 * yy) * D, b)
        w = b / (np.linalg.norm(b) + 1e-12)
        t = S @ w
        tt = t @ t + 1e-12
        p, c = S.T @ t / tt, (t @ r) / tt
        S = S - np.outer(t, p)
        r = r - c * t
        if T is not None:
            u = T @ w
            T = T - np.outer(u, T.T @ u / (u @ u + 1e-12))
        Ws.append(w), Ps.append(p), cs.append(c)
    W, P = np.array(Ws).T, np.array(Ps).T
    R = V.T @ (W @ np.linalg.inv(P.T @ W))

    def apply(Xe):
        s = ((Xe - mu) / sd - mt) @ R
        return s, ym + np.cumsum(s * np.array(cs), 1)
    return apply


def _auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else 0.5


def _slope(d, y):
    """p = sigmoid(a d) with a > 0 fitted on inner out-of-fold scores: keeps the 0.5 threshold."""
    grid = np.geomspace(0.1, 20, 60)
    z = np.outer(grid, d)
    return grid[np.argmin((np.logaddexp(0, z) - y * z).mean(1))]


def _repl(tr, w):
    return tr if w is None else np.repeat(tr, w)


def inner_jobs(job, y, dom):
    """Inner folds; in Mode B with >= 2 sources the held-out source domain plays the unlabelled
    target, with 1 source the real unlabelled target batch is used."""
    tr = job["tr"]
    multi = len(np.unique(dom[tr])) > 1
    for a, b in inner_splits(y[tr], dom[tr]):
        tgt = None if job.get("tgt") is None else (tr[b] if multi else job["tgt"])
        yield tr[a], tr[b], tgt


def dipls_select(X, y, dom, job, A=8, fixed_A=None):
    single = len(np.unique(dom[job["tr"]])) == 1
    lams = [0] if (single and job.get("tgt") is None) else LAMS
    au, oof = [], {l: [] for l in lams}
    yo = []
    for a, b, tgt in inner_jobs(job, y, dom):
        row = []
        for l in lams:
            f = dipls_fit(X[a], y[a], dom[a], None if tgt is None else X[tgt], l, A)
            if tgt is not None and single:   # validation rows are source rows: undo the target centring
                f0 = f(X[a])[1].mean(0) - y[a].mean()
                P = f(X[b])[1] - f0
            else:
                P = f(X[b])[1]
            P = np.pad(P, ((0, 0), (0, A - P.shape[1])), "edge")
            row.append([_auc(y[b], P[:, k]) for k in range(A)])
            oof[l].append(P)
        au.append(row), yo.append(y[b])
    au = np.array(au)
    m = au.mean(0)
    if fixed_A:
        m = np.where(np.arange(A) == fixed_A - 1, m, -1)
    if single and len(lams) > 1:             # labels cannot score the target: largest lam within 1 SE
        i, k = np.unravel_index(m.argmax(), m.shape)
        se = au[:, i, k].std(ddof=1) / np.sqrt(len(au))
        i = max(j for j in range(len(lams)) if m[j, k] >= m[i, k] - se)
    else:
        i, k = np.unravel_index(m.argmax(), m.shape)
    a = _slope(np.concatenate(oof[lams[i]])[:, k] - 0.5, np.concatenate(yo))
    return dict(lam=lams[i], A=int(k) + 1, slope=float(a))


def run_dipls(data, y, dom, job, hp=None):
    X = data["d1sig"]
    hp = hp or dipls_select(X, y, dom, job)
    tr = _repl(job["tr"], job.get("w"))
    f = dipls_fit(X[tr], y[tr], dom[tr], None if job.get("tgt") is None else X[job["tgt"]], hp["lam"], hp["A"])
    d = f(X[job["ev"]])[1][:, -1] - 0.5
    return d, 1 / (1 + np.exp(-hp["slope"] * d)), hp


# ------------------------------------------------------------------ kernel SVMs
CS, GS = [0.1, 1, 10, 100], [0.3, 1, 3]
ALPHAS, REPS = [0.1, 0.25, 0.5, 1.0, 1.5], [1, 2]


def _embed(kind, Z, e):
    return Z if kind == "rbf" else pqk_features(Z, *e)


def _svm(F, y, w, Fe, C, g):
    D = sqdist(F, F)
    s = g / np.median(D[np.triu_indices(len(F), 1)] + 1e-12)     # median heuristic x multiplier
    m = SVC(C=C, kernel="precomputed").fit(np.exp(-s * D), y, sample_weight=w)
    return m.decision_function(np.exp(-s * sqdist(Fe, F)))


def _prep(X, dom, tr, ev, tgt, how):
    sc = RobustScale().fit(X[tr])
    return coral_align(sc.transform(X[tr]), dom[tr], None if tgt is None else sc.transform(X[tgt]), how), sc.transform(X[ev])


def run_kernel(X, y, dom, job, kind, hp=None):
    tr, tgt = job["tr"], job.get("tgt")
    if hp is None:
        single = len(np.unique(dom[tr])) == 1
        hows = (["coral"] if tgt is not None else ["none"]) if single else (["none", "mean", "coral"] if tgt is not None else ["none", "coral"])
        embs = [None] if kind == "rbf" else [(a, r) for r in REPS for a in ALPHAS]
        grid = [(h, e, C, g) for h in hows for e in embs for C in CS for g in GS]
        au, oof, yo = [], [], []
        for a, b, t in inner_jobs(job, y, dom):
            # single-source Mode B: labels only exist in the source, so C/gamma/alpha are chosen unaligned
            row, sc = [], []
            for h in hows:
                Za, Zb = _prep(X, dom, a, b, None if single else t, "none" if single else h)
                for e in embs:
                    Fa, Fb = _embed(kind, Za, e), _embed(kind, Zb, e)
                    for C in CS:
                        for g in GS:
                            s = _svm(Fa, y[a], None, Fb, C, g)
                            sc.append(s), row.append(_auc(y[b], s))
            au.append(row), oof.append(sc), yo.append(y[b])
        i = int(np.argmax(np.mean(au, 0).round(6)))
        h, e, C, g = grid[i]
        hp = dict(how=h, emb=e, C=C, g=g, slope=float(_slope(np.concatenate([o[i] for o in oof]), np.concatenate(yo))))
    Z, Ze = _prep(X, dom, tr, job["ev"], tgt, hp["how"])
    d = _svm(_embed(kind, Z, hp["emb"]), y[tr], job.get("w"), _embed(kind, Ze, hp["emb"]), hp["C"], hp["g"])
    return d, 1 / (1 + np.exp(-hp["slope"] * d)), hp
