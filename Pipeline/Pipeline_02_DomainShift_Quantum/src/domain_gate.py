"""Label-free applicability-domain gate: DI/AOA, Hotelling T2 & Q-residual, MMD / domain AUC, CV+."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier

from models_quantum import pqk_features, sqdist
from spectral_physics import RobustScale


def aoa(F_s, y_s, F_t, folds):
    """Dissimilarity index of Meyer & Pebesma 2021 on importance-weighted standardised features."""
    mu, sd = F_s.mean(0), F_s.std(0) + 1e-9
    imp = RandomForestClassifier(300, random_state=0, n_jobs=1).fit(F_s, y_s).feature_importances_
    Zs, Zt = (F_s - mu) / sd * imp, (F_t - mu) / sd * imp
    D = np.sqrt(sqdist(Zs, Zs))
    dbar = D[np.triu_indices(len(D), 1)].mean()
    di_tr = np.empty(len(Zs))
    for tr, te in folds:                       # nearest training point in the *other* folds
        di_tr[te] = D[np.ix_(te, tr)].min(1) / dbar
    q1, q3 = np.percentile(di_tr, [25, 75])
    tau = q3 + 1.5 * (q3 - q1)
    di = np.sqrt(sqdist(Zt, Zs)).min(1) / dbar
    return dict(DI=di, tau=tau, out=di > tau)


def t2_q(X_s, X_t, folds, var=0.95, level=95):
    """PCA on source spectra. Limits are percentiles of *held-out* source samples, because with
    p >> n the in-sample Q residual is far too small."""
    def fit(X):
        mu, sd = X.mean(0), X.std(0) + 1e-12
        U, S, V = np.linalg.svd((X - mu) / sd, full_matrices=False)
        k = int(np.searchsorted(np.cumsum(S ** 2) / (S ** 2).sum(), var)) + 1
        k = min(k, len(X) // 3)
        return mu, sd, V[:k], S[:k] ** 2 / (len(X) - 1)

    def ap(m, X):
        Z = (X - m[0]) / m[1]
        T = Z @ m[2].T
        return (T ** 2 / m[3]).sum(1), ((Z - T @ m[2]) ** 2).mean(1)
    h = [np.array(ap(fit(X_s[tr]), X_s[te])) for tr, te in folds]
    cv = np.concatenate(h, 1)
    lim = np.percentile(cv, level, axis=1)
    T2, Qr = ap(fit(X_s), X_t)
    return dict(T2=T2, Q=Qr, T2_lim=lim[0], Q_lim=lim[1])


def mmd2_u(K, n):
    a, b, c = K[:n, :n], K[n:, n:], K[:n, n:]
    m = len(K) - n
    return float((a.sum() - np.trace(a)) / (n * (n - 1)) + (b.sum() - np.trace(b)) / (m * (m - 1)) - 2 * c.mean())


def mmd_test(F, n, n_perm=500, seed=0):
    D = sqdist(F, F)
    K = np.exp(-D / np.median(D[np.triu_indices(len(D), 1)]))
    rng, obs = np.random.default_rng(seed), mmd2_u(K, n)
    ge = 0
    for _ in range(n_perm):
        p = rng.permutation(len(K))
        ge += mmd2_u(K[np.ix_(p, p)], n) >= obs
    return obs, (ge + 1) / (n_perm + 1)


def shift_tests(F_s, F_t):
    sc = RobustScale().fit(F_s)
    Z = np.vstack([sc.transform(F_s), sc.transform(F_t)])
    n = len(F_s)
    q, qp = mmd_test(pqk_features(Z, 0.5, 1), n)
    c, cp = mmd_test(Z, n)
    d = np.r_[np.zeros(n), np.ones(len(F_t))]
    pr = cross_val_predict(LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000), Z, d,
                           cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return dict(MMD2_Q=q, MMD2_Q_p=qp, MMD2_rbf=c, MMD2_rbf_p=cp, domain_AUC=float(roc_auc_score(d, pr)))


def cvplus_sets(p_oof, y_oof, fold_oof, p_test_by_fold, alpha=0.2):
    """CV+ prediction sets (K-fold form of jackknife+; Barber 2021, Romano 2020). Score 1 - p_y.
    Coverage >= 1 - 2*alpha approximately, *under exchangeability only*, i.e. not across domains.
    Returns (n_test, 2) booleans: labels 0/1 in the set."""
    n = len(y_oof)
    s = np.where(y_oof == 1, 1 - p_oof, p_oof)
    P = np.asarray(p_test_by_fold)[fold_oof]                     # (n, n_test): model that left i out
    return np.stack([(s[:, None] < e).sum(0) < (1 - alpha) * (n + 1) for e in (P, 1 - P)], 1)


def gate_decision(out_frac, t2_exc, q_exc, dom_auc):
    """The plan's rule table. *_exc: fraction of target rows above the 95 % source limit."""
    if q_exc > 0.5 or (out_frac > 0.4 and dom_auc > 0.85):
        return "RED"
    if t2_exc > 0.5 or out_frac > 0.4 or dom_auc > 0.85:
        return "ADAPT"
    return "TRUST"
