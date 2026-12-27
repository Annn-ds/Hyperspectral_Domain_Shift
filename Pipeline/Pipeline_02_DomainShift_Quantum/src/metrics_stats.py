"""Metrics and small-sample statistics."""
import numpy as np
from scipy.stats import beta, binom, norm, t as tdist
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


def clopper_pearson(k, n, a=0.05):
    return (0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)), (1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k))


def min_correct(n, a=0.05):
    """Smallest number correct whose exact two-sided binomial p against 0.5 is < a."""
    return next(k for k in range(n // 2, n + 1) if 2 * binom.sf(k - 1, n, 0.5) < a)


def ece(y, p, bins=5):
    e = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(i) * abs(y[i].mean() - p[i].mean()) for i in e if len(i)) / len(y))


def all_metrics(y, score, prob, thr=0.0):
    """thr: threshold on `score` (0 is the source threshold for every model)."""
    y, h = np.asarray(y), (np.asarray(score) > thr).astype(int)
    n, k = len(y), int((h == y).sum())
    se, sp = h[y == 1].mean(), 1 - h[y == 0].mean()
    lo, hi = clopper_pearson(k, n)
    return dict(n=n, auc=roc_auc_score(y, score), pr_auc=average_precision_score(y, score), acc=k / n, acc_lo=lo, acc_hi=hi,
                sig=k >= min_correct(n), bal_acc=(se + sp) / 2, mcc=matthews_corrcoef(y, h), sens=se, spec=sp,
                brier=float(((prob - y) ** 2).mean()), ece=ece(y, np.asarray(prob)))


def delong(y, a, b):
    """Two-sided DeLong p-value for correlated AUCs; returns (auc_a, auc_b, p)."""
    y = np.asarray(y)
    V10, V01, A = [], [], []
    for s in (np.asarray(a), np.asarray(b)):
        d = s[y == 1][:, None] - s[y == 0][None]
        psi = (d > 0) + 0.5 * (d == 0)
        V10.append(psi.mean(1)), V01.append(psi.mean(0)), A.append(psi.mean())
    S = np.cov(V10) / (y == 1).sum() + np.cov(V01) / (y == 0).sum()
    v = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    return A[0], A[1], 1.0 if v <= 1e-12 else float(2 * norm.sf(abs(A[0] - A[1]) / np.sqrt(v)))


def fast_auc(y, R):
    """AUC for each row of scores R (perm, n), ties handled."""
    d = R[:, y == 1][:, :, None] - R[:, y == 0][:, None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean((1, 2))


def nadeau_bengio(diff, test_frac):
    """Corrected resampled t-test on per-(repeat, fold) differences. test_frac = n_test / n_train."""
    d = np.asarray(diff, float)
    J = len(d)
    t = d.mean() / np.sqrt(d.var(ddof=1) * (1 / J + test_frac) + 1e-12)
    return float(t), float(2 * tdist.sf(abs(t), J - 1))


def holm(p):
    p = np.asarray(p)
    o, out, m = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        m = max(m, (len(p) - r) * p[i])
        out[i] = min(1, m)
    return out
