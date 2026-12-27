"""Hierarchical Bayes comparison with a ROPE, risk-coverage, minimum detectable differences."""
import numpy as np
from scipy.stats import norm


def hier_rope(d, se, rope, tau_scale=0.1, mu_sd=0.5):
    """Random-effects model d_i ~ N(delta_i, se_i^2), delta_i ~ N(mu, tau^2), tau ~ HalfNormal(tau_scale),
    mu ~ N(0, mu_sd^2). mu is integrated analytically, tau on a grid.
    Returns the posterior mean and sd of mu and P(mu < -rope), P(|mu| <= rope), P(mu > rope)."""
    d, se = np.asarray(d, float), np.maximum(np.asarray(se, float), 1e-4)
    t = np.linspace(1e-4, 5 * tau_scale, 400)
    v = se[None] ** 2 + t[:, None] ** 2
    prec = (1 / v).sum(1) + 1 / mu_sd ** 2
    m = (d / v).sum(1) / prec
    ll = -.5 * np.log(v).sum(1) - .5 * (d ** 2 / v).sum(1) + .5 * m ** 2 * prec - .5 * np.log(prec) - .5 * (t / tau_scale) ** 2
    w = np.exp(ll - ll.max()); w /= w.sum()
    s = 1 / np.sqrt(prec)
    lo, hi = w @ norm.cdf((-rope - m) / s), w @ norm.sf((rope - m) / s)
    mean = w @ m
    return dict(mean=mean, sd=float(np.sqrt(w @ (s ** 2 + m ** 2) - mean ** 2)), p_b_better=float(lo), p_rope=float(1 - lo - hi), p_a_better=float(hi))


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better) and the random-ordering reference."""
    o = np.argsort(-conf, kind="stable")
    e = 1 - np.asarray(correct, float)[o]
    return float((np.cumsum(e) / np.arange(1, len(e) + 1)).mean()), float(e.mean())


def hanley_se(a, n1, n0):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))


def mdd(n, base=0.70, r=0.70, alpha=.05, power=.8):
    """Smallest AUC better than chance and smallest AUC difference detectable (Hanley-McNeil)."""
    z, k = norm.ppf(1 - alpha / 2) , norm.ppf(power)
    n1 = n // 2
    A = np.linspace(.5, .999, 5000)
    a = A[np.argmax(A - .5 >= z * hanley_se(.5, n1, n - n1) + k * hanley_se(A, n1, n - n1))]
    B = np.linspace(base, .999, 5000); s0, s1 = hanley_se(base, n1, n - n1), hanley_se(B, n1, n - n1)
    sd = np.sqrt(s0 ** 2 + s1 ** 2 - 2 * r * s0 * s1)
    ok = B - base >= (z + k) * sd
    return float(a), float(B[np.argmax(ok & (B > base))] - base)
