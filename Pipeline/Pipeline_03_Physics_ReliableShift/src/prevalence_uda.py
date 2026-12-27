"""Label-free adaptation that does not assume a balanced target.

All target-side functions accept sample weights v (sum 1), so a field with 5 % infection can be
represented exactly by re-weighting the healthy / infected leaves of a group (no sub-sampling noise).
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from models_quantum import sqdist


def _v(v, n):
    return np.full(n, 1 / n) if v is None else np.asarray(v, float) / np.sum(v)


def wquantile(s, q, v=None):
    o = np.argsort(s, kind="stable")
    c = np.cumsum(_v(v, len(s))[o])
    i = min(int(np.searchsorted(c, q - 1e-12)), len(s) - 1)
    j = min(i + 1, len(s) - 1)
    return (s[o[i]] + s[o[j]]) / 2 if abs(c[i] - q) < 1e-9 else s[o[i]]


# ------------------------------------------------------------------ alignment
def fix_scale(Xs, Xt, dom=None):
    """Pipeline 02 bug fix: z-score with source statistics WITHOUT clipping, so that a shifted target
    is not flattened on the +-3 boundary before its covariance is estimated."""
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-9
    return (Xs - mu) / sd, (Xt - mu) / sd


def _uot_plan(a, b, C, reg, tau, n_iter=500):
    """Entropic unbalanced OT (KL marginal penalty tau on both sides), log-domain Sinkhorn."""
    la, lb = np.log(a), np.log(b + 1e-300)
    M = la[:, None] + lb[None] - C / reg                    # KL(P | a b^T) as in POT (reg_type="kl")
    f, g, k = np.zeros(len(a)), np.zeros(len(b)), tau / (tau + reg)
    lse = lambda X, ax: (lambda m: (m + np.log(np.exp(X - m).sum(ax, keepdims=True))).squeeze(ax))(X.max(ax, keepdims=True))
    for _ in range(n_iter):
        f0 = f
        f = k * (la - lse(M + g[None], 1))
        g = k * (lb - lse(M + f[:, None], 0))
        if np.abs(f - f0).max() < 1e-7:
            break
    return np.exp(M + f[:, None] + g[None])


def uot_map(Xs, Xt, dom, v=None, reg=0.05, tau=1.0, balanced=False):
    """Move every source domain onto the target by barycentric projection of the (un)balanced plan.
    Returns mapped source rows and the row mass (how much of each source leaf found a partner)."""
    out, mass, b = Xs.copy(), np.ones(len(Xs)), _v(v, len(Xt))
    for d in np.unique(dom):
        i = np.flatnonzero(dom == d)
        # remove the mean shift inside the cost only: plans are otherwise driven by the global offset
        C = sqdist(Xs[i] - np.median(Xs[i], 0), Xt - np.array([wquantile(c, .5, v) for c in Xt.T]))
        C /= np.median(C) + 1e-12
        P = _uot_plan(np.full(len(i), 1 / len(i)), b, C, reg, 1e6 if balanced else tau)
        m = P.sum(1)
        out[i] = P @ Xt / (m[:, None] + 1e-300)
        mass[i] = m * len(i)
    return out, mass


def coral_w(Xs, Xt, dom, v=None, lam=1.0):
    from domain_adapt import coral_map
    v = _v(v, len(Xt))
    mu = v @ Xt
    C = (Xt - mu).T @ ((Xt - mu) * v[:, None])
    out = Xs.copy()
    for d in np.unique(dom):
        out[dom == d] = coral_map(Xs[dom == d], mu, C, lam)
    return out


# ------------------------------------------------------------------ calibration and label shift
def bcts_fit(logit, y):
    """Bias-corrected temperature scaling, binary: p = sigmoid(a logit + b), a > 0."""
    f = lambda t: (lambda z: np.mean(np.logaddexp(0, z) - y * z))(np.exp(t[0]) * logit + t[1]) + 1e-3 * (t ** 2).sum()
    t = minimize(f, [0.0, 0.0], method="Nelder-Mead").x
    return float(np.exp(t[0])), float(t[1])


sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def mlls(p, prior_s=0.5, v=None, n_iter=1000):
    """EM of Saerens et al. on calibrated posteriors (= maximum-likelihood label shift)."""
    v, pi = _v(v, len(p)), prior_s
    for _ in range(n_iter):
        a, b = p * pi / prior_s, (1 - p) * (1 - pi) / (1 - prior_s)
        q = a / (a + b)
        new = float(np.clip(v @ q, 1e-4, 1 - 1e-4))
        if abs(new - pi) < 1e-8:
            break
        pi = new
    return q, pi


def rlls(h_src, y_src, h_tgt, v=None, reg=0.1):
    """Black-box / regularised label shift (Lipton 2018, Azizzadenesheli 2019), binary: solve
    C w = q with a ridge pulling the weights to 1. Returns the target prior."""
    v = _v(v, len(h_tgt))
    C = np.array([[np.mean((h_src == i) & (y_src == j)) for j in (0, 1)] for i in (0, 1)])
    q = np.array([v @ (h_tgt == 0), v @ (h_tgt == 1)])
    t = np.linalg.solve(C.T @ C + reg ** 2 * np.eye(2), C.T @ (q - C.sum(1)))
    w = np.clip(1 + t, 0, None)
    p = w * np.array([1 - y_src.mean(), y_src.mean()])
    return float(np.clip(p[1] / p.sum(), 1e-3, 1 - 1e-3))


# ------------------------------------------------------------------ healthy anchor, one-class
def healthy_anchor_z(s, v=None):
    """z-score against the healthy bulk: median and lower-half MAD of the target's own scores. Valid
    only if clearly more than half of the leaves are healthy."""
    m = wquantile(s, .5, v)
    lo = s <= m
    mad = wquantile(m - s[lo], .5, None if v is None else np.asarray(v)[lo])
    return (s - m) / (1.4826 * mad + 1e-9)


class DDSimca:
    """One-class DD-SIMCA (Pomerantsev & Rodionova 2014): h and q with data-driven degrees of freedom,
    full distance f = Nh h/h0 + Nq q/q0 ~ chi2(Nh + Nq)."""

    def __init__(self, k=2):
        self.k = k

    def fit(self, X, center=None):
        self.mu = X.mean(0) if center is None else center
        self.sd = X.std(0) + 1e-9
        Z = (X - X.mean(0)) / self.sd
        U, S, V = np.linalg.svd(Z, full_matrices=False)
        k = min(self.k, len(X) - 2, X.shape[1] - 1)
        self.V, self.l = V[:k], S[:k] ** 2 / (len(X) - 1)
        h, q = self._hq(Z)
        dof = lambda u: int(np.clip(round(2 * (u.mean() / (u.std(ddof=1) + 1e-12)) ** 2), 1, 250))
        self.h0, self.q0, self.Nh, self.Nq = h.mean(), q.mean() + 1e-12, dof(h), dof(q)
        return self

    def _hq(self, Z):
        T = Z @ self.V.T
        return (T ** 2 / self.l).sum(1), ((Z - T @ self.V) ** 2).sum(1)

    def distance(self, X):
        h, q = self._hq((X - self.mu) / self.sd)
        return self.Nh * h / self.h0 + self.Nq * q / self.q0

    def pvalue(self, X):
        from scipy.stats import chi2
        return chi2.sf(self.distance(X), self.Nh + self.Nq)


# ------------------------------------------------------------------ unsupervised model selection
def density_ratio(Fs, Ft, C=0.1, v=None):
    """w(x) = p_T / p_S from a regularised logistic domain classifier, normalised to mean 1."""
    mu, sd = Fs.mean(0), Fs.std(0) + 1e-9
    Zs, Zt = (Fs - mu) / sd, (Ft - mu) / sd
    w = np.r_[np.full(len(Zs), .5 / len(Zs)), .5 * _v(v, len(Zt))] * (len(Zs) + len(Zt))
    m = LogisticRegression(C=C, max_iter=2000).fit(np.vstack([Zs, Zt]), np.r_[np.zeros(len(Zs)), np.ones(len(Zt))], w)
    ws, wt = np.exp(np.clip(m.decision_function(Zs), -20, 20)), np.exp(np.clip(m.decision_function(Zt), -20, 20))
    return ws / ws.mean(), wt / ws.mean()


def dev_risk(loss, w):
    """Deep Embedded Validation (You et al. 2019): importance-weighted validation risk with the
    control variate eta = -cov(wl, w)/var(w)."""
    wl = w * loss
    eta = -np.cov(wl, w)[0, 1] / (w.var(ddof=1) + 1e-12)
    return float(wl.mean() + eta * w.mean() - eta)


def snd(F, tau=0.05):
    """Soft neighbourhood density (Saito et al. 2021): mean entropy of the softmax-similarity rows;
    larger = denser target neighbourhoods."""
    Z = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    S = Z @ Z.T / tau
    np.fill_diagonal(S, -np.inf)
    P = np.exp(S - S.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    return float(-(P * np.log(P + 1e-12)).sum(1).mean())
