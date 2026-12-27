"""Shift-risk gate v2. Layers: (1) distribution distance on the 7 PROSPECT traits, (2) OPLS + DD-SIMCA and
RMSE_RTM, (3) model-specific label-free signals, (4) weighted conformal prediction and ESS/n.
Thresholds are the plan's; they were written down before anything here was run on the new features, but the
plan's author had seen Pipeline 02's results on the same 16 tasks, so only the drought tasks are prospective."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from domain_gate import mmd2_u
from models_quantum import sqdist
from prevalence_uda import DDSimca, density_ratio


def distribution_signals(Fs, Ft, folds):
    """domain_AUC, MMD2_rbf, DI median, AOA (outlier-removed MAXIMUM of the CV DI, Meyer & Pebesma) and LPD."""
    mu, sd = Fs.mean(0), Fs.std(0) + 1e-9
    Zs, Zt = (Fs - mu) / sd, (Ft - mu) / sd
    Z, n = np.clip(np.vstack([Zs, Zt]), -6, 6), len(Zs)
    D2 = sqdist(Z, Z)
    mmd = mmd2_u(np.exp(-D2 / np.median(D2[np.triu_indices(len(Z), 1)])), n)
    lab = np.r_[np.zeros(n), np.ones(len(Zt))]
    k = min(5, np.bincount(lab.astype(int)).min())
    pr = cross_val_predict(LogisticRegression(class_weight="balanced", max_iter=1000), Z, lab,
                           cv=StratifiedKFold(k, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    D = np.sqrt(sqdist(Zs, Zs))
    dbar = D[np.triu_indices(n, 1)].mean()
    di_tr = np.empty(n)
    for tr, te in folds:
        di_tr[te] = D[np.ix_(te, tr)].min(1) / dbar
    q1, q3 = np.percentile(di_tr, [25, 75])
    tau = di_tr[di_tr <= q3 + 1.5 * (q3 - q1)].max()
    E = np.sqrt(sqdist(Zt, Zs)) / dbar
    return dict(domain_AUC=float(roc_auc_score(lab, pr)), MMD2_rbf=mmd, DI_med=float(np.median(E.min(1))), out_AOA=float((E.min(1) > tau).mean()),
                LPD_med=float(np.median((E <= tau).sum(1))), LPD0=float(((E <= tau).sum(1) == 0).mean()))


def _opls_f(Fs, ys, Ft, n_orth):
    """Full DD-SIMCA distance of the rows Ft from the OPLS model (1 predictive + n_orth scores) of Fs."""
    mu, sd = Fs.mean(0), Fs.std(0) + 1e-9
    X, Xt, r = (Fs - mu) / sd, (Ft - mu) / sd, ys - ys.mean()
    Ts, Tt = [], []
    w = X.T @ r; w /= np.linalg.norm(w)
    for _ in range(n_orth):
        t = X @ w; p = X.T @ t / (t @ t)
        o = p - (w @ p) * w; o /= np.linalg.norm(o) + 1e-12
        a, at = X @ o, Xt @ o
        po = X.T @ a / (a @ a + 1e-12)
        X, Xt = X - np.outer(a, po), Xt - np.outer(at, po)
        Ts.append(a), Tt.append(at)
    Ts.append(X @ w), Tt.append(Xt @ w)
    p = X.T @ Ts[-1] / (Ts[-1] @ Ts[-1])
    q = lambda Z, t: np.sqrt(((Z - np.outer(t, p)) ** 2).sum(1))
    m = DDSimca(3).fit(np.column_stack(Ts + [q(X, Ts[-1])]))
    return m.distance(np.column_stack(Tt + [q(Xt, Tt[-1])])) / (m.Nh + m.Nq)


def opls_simca(Fs, ys, Ft, folds, n_orth=2, level=95):
    """OPLS (Trygg & Wold 2002) + DD-SIMCA. The chi2 limit on in-sample distances gave 16 % false alarms
    on Gaussian data, so the limit is the 95th percentile of HELD-OUT source distances instead."""
    h = np.concatenate([_opls_f(Fs[tr], ys[tr], Fs[te], n_orth) for tr, te in folds])
    return float((_opls_f(Fs, ys, Ft, n_orth) > np.percentile(h, level)).mean())


# ------------------------------------------------------------------ layer 3
def atc(p_oof, y_oof, p_t):
    """Average thresholded confidence (Garg 2022): predicted target accuracy."""
    c, ct = np.maximum(p_oof, 1 - p_oof), np.maximum(p_t, 1 - p_t)
    err = ((p_oof > .5) != y_oof).mean()
    return float((ct >= np.quantile(c, err)).mean()) if err > 0 else float((ct >= c.min()).mean())


def nuclear_norm(p):
    """Normalised nuclear norm of the prediction matrix (Deng 2023): 1 = confident and dispersed,
    1/sqrt(2) = confident collapse on one class or total uncertainty."""
    P = np.column_stack([1 - p, p])
    return float(np.linalg.svd(P, compute_uv=False).sum() / np.sqrt(2 * len(p)))


# ------------------------------------------------------------------ layer 4
def ess(w):
    return float(w.sum() ** 2 / (len(w) * (w ** 2).sum()))


def wcp_sets(s_cal, w_cal, w_test, S_test, alpha=0.2):
    """Weighted split conformal (Tibshirani 2019). S_test (n, 2): score 1 - p_y for labels 0, 1."""
    o = np.argsort(s_cal)
    s, cw = s_cal[o], np.cumsum(w_cal[o])
    out = np.zeros(S_test.shape, bool)
    for i, wt in enumerate(w_test):
        k = np.searchsorted(cw / (cw[-1] + wt), 1 - alpha - 1e-12)
        out[i] = S_test[i] <= (s[k] if k < len(s) else np.inf)
    return out


def route(g, disagreement, nn_ratio):
    """Three states. The plan's table leaves holes (e.g. domain_AUC >= .96 with a small MMD); every case
    that is neither green nor red is treated as ADAPT."""
    if g["domain_AUC"] >= .96 and (g["MMD2_rbf"] >= .45 or g["ESS"] < .25 or g["LPD0"] > .5 or disagreement > .35):
        return "RED"
    if g["domain_AUC"] < .80 and g["MMD2_rbf"] < .25 and g["ESS"] >= .5 and nn_ratio > .9:
        return "TRUST"
    return "ADAPT"


def gate_signals(Fs, ys, Ft, folds, rm_s=None, rm_t=None):
    ws, _ = density_ratio(Fs, Ft)
    r = distribution_signals(Fs, Ft, folds)
    r.update(simca_out=opls_simca(Fs, ys, Ft, folds), ESS=ess(ws))
    if rm_s is not None:
        r["RMSE_RTM_ratio"] = float(np.median(rm_t) / np.median(rm_s))
    return r
