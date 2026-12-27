"""Label-free adaptation pieces (Mode B) and few-shot sampling (Mode C)."""
import numpy as np


def _msqrt(C, inv=False):
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-9, None)
    return (V * (w ** (-0.5 if inv else 0.5))) @ V.T


def coral_map(Xs, mu_t, C_t, lam=1.0):
    """Whiten a source batch and re-colour it with the reference mean/covariance (Sun et al. 2016).
    C + lam*I regularisation, lam = 1 as in the original paper (inputs are standardised)."""
    I = np.eye(Xs.shape[1])
    A = _msqrt(np.cov(Xs.T) + lam * I, True) @ _msqrt(C_t + lam * I)
    return (Xs - Xs.mean(0)) @ A + mu_t


def coral_align(Xs, dom, Xt=None, how="coral"):
    """Align every source domain to the target batch, or (Xt None) to the mean source domain."""
    if how == "none":
        return Xs
    out, doms = Xs.copy(), np.unique(dom)
    if Xt is None:
        if len(doms) < 2:
            return Xs
        mu, C = Xs.mean(0), np.mean([np.cov(Xs[dom == d].T) for d in doms], 0)
    else:
        mu, C = Xt.mean(0), np.cov(Xt.T)
    for d in doms:
        s = Xs[dom == d]
        out[dom == d] = s - s.mean(0) + mu if how == "mean" else coral_map(s, mu, C)
    return out


def threshold_transport(score_t, prior=0.5):
    """Label-free threshold: the (1 - prior) quantile of the target scores. Only valid if `prior`
    (positive rate) is right for the target batch."""
    return np.quantile(score_t, 1 - prior)


def em_label_shift(p_t, prior_s=0.5, n_iter=200):
    """Saerens et al. 2002: re-estimate the target prior from posteriors. Returns (adjusted p, prior)."""
    pi = prior_s
    q = p_t
    for _ in range(n_iter):
        a, b = p_t * pi / prior_s, (1 - p_t) * (1 - pi) / (1 - prior_s)
        q = a / (a + b)
        new = np.clip(q.mean(), 1e-4, 1 - 1e-4)
        if abs(new - pi) < 1e-7:
            break
        pi = new
    return q, pi


def fewshot_draw(idx, y, k, rep):
    """k/2 labelled plants per class from the target group; the seed depends only on (k, rep)."""
    rng = np.random.default_rng(1000 * k + rep)
    return np.concatenate([rng.choice(idx[y[idx] == c], k // 2, replace=False) for c in (0, 1)])
