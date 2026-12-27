"""EMSC, CWT (stateless) and EPO / GLSW / DOP / SPORT / PORTO (fitted on outer-train only)."""
import numpy as np
import pywt

from spectral_physics import SEGMENTS, seg_masks

_CW = np.concatenate([np.arange(a, b + 1) for a, b in SEGMENTS])


def reference_leaf():
    """Fixed physical reference for EMSC: PROSPECT-PRO at the prior centre. Using a constant instead
    of the training mean keeps EMSC stateless."""
    import torch
    from splice_and_prospect import Prospect, X0
    return Prospect(_CW)(torch.tensor(X0[None]))[0].numpy()


def emsc(Xc, ref=None):
    """x = a + b ref + d1 v + d2 v^2 + e. Returns (corrected spectrum, [a, b, d1, d2]); b is the
    scattering / amplitude term that SNV-type corrections throw away."""
    ref = reference_leaf() if ref is None else ref
    v = 2 * (_CW - _CW[0]) / (_CW[-1] - _CW[0]) - 1
    M = np.column_stack([np.ones_like(v), ref, v, v ** 2])
    C = np.linalg.lstsq(M, Xc.T, rcond=None)[0].T
    return (Xc - C[:, :1] - C[:, 2:3] * v - C[:, 3:4] * v ** 2) / C[:, 1:2], C


SCALES = (4, 8, 16, 32)


def cwt_maps(Xc, scales=SCALES):
    """Mexican-hat CWT inside each clean segment (reflect-padded). (n, len(scales), 1641)."""
    out, p = [], 0
    for a, b in SEGMENTS:
        L = b - a + 1
        s = Xc[:, p:p + L]
        q = min(L - 1, 5 * max(scales))
        c = pywt.cwt(np.pad(s, ((0, 0), (q, q)), "reflect"), scales, "mexh", axis=1)[0]
        out.append(c[:, :, q:q + L].transpose(1, 0, 2))
        p += L
    return np.concatenate(out, 2)


def cwt_summary(C):
    """Five fixed positions chosen a priori from general absorption features, not from VIP tables."""
    at = lambda s, w: C[:, SCALES.index(s), np.searchsorted(_CW, w)]
    return np.column_stack([at(16, 550), at(16, 680), at(16, 720), at(32, 1200), at(16, 1700)])


# ------------------------------------------------------------------ orthogonal projections
def epo_dirs(X, y, dom, r):
    """External Parameter Orthogonalisation (Roger 2003). Clutter = between-domain differences of the
    HEALTHY class means, so nothing associated with infection is removed by construction."""
    doms = np.unique(dom)
    if len(doms) < 2 or r == 0:
        return np.zeros((0, X.shape[1]))
    M = np.stack([X[(dom == d) & (y == 0)].mean(0) for d in doms])
    return np.linalg.svd(M - M.mean(0), full_matrices=False)[2][:min(r, len(doms) - 1)]


def project_out(X, V):
    return X - (X @ V.T) @ V


def glsw(X, y, dom, alpha):
    """Soft version: down-weights clutter directions by 1/sqrt(s^2/alpha + 1). Returns a function."""
    doms = np.unique(dom)
    if len(doms) < 2:
        return lambda Z: Z
    D = np.vstack([X[(dom == d) & (y == 0)] - X[(dom == d) & (y == 0)].mean(0) for d in doms])
    M = np.stack([X[(dom == d) & (y == 0)].mean(0) for d in doms])
    _, S, V = np.linalg.svd(np.vstack([D / np.sqrt(len(D)), M - M.mean(0)]), full_matrices=False)
    w = 1 / np.sqrt(S ** 2 / (alpha * S[0] ** 2) + 1)
    return lambda Z: Z + ((Z @ V.T) * (w - 1)) @ V


def dop_dirs(Xs, ys, Xk, yk, r):
    """Dynamic Orthogonal Projection (Zeaiter 2006): each target standard minus its 'virtual
    standard' (source mean of the same class); the leading r directions are projected out."""
    D = np.stack([x - Xs[ys == c].mean(0) for x, c in zip(Xk, yk)])
    return np.linalg.svd(D, full_matrices=False)[2][:min(r, len(D))]


# ------------------------------------------------------------------ PLS and multi-block fusion
def pls_fit(X, r, A):
    """PLS1 on centred X, residual r. Returns R (p, A) with scores T = X R."""
    X, r = X.copy(), r.copy()
    W, P = [], []
    for _ in range(A):
        w = X.T @ r
        n = np.linalg.norm(w)
        if n < 1e-10:
            break
        w /= n
        t = X @ w
        tt = t @ t + 1e-12
        p = X.T @ t / tt
        r = r - t * (t @ r) / tt
        X = X - np.outer(t, p)
        W.append(w), P.append(p)
    if not W:
        return np.zeros((X.shape[1], 0))
    W, P = np.array(W).T, np.array(P).T
    return W @ np.linalg.pinv(P.T @ W)


class SPORT:
    """Sequential preprocessing through orthogonalisation (Roger 2020; SO-PLS on the blocks)."""

    def __init__(self, ncomp):
        self.nc = ncomp

    def fit(self, blocks, y):
        self.ym, self.steps = y.mean(), []
        T, r = np.zeros((len(y), 0)), y - y.mean()
        for X, a in zip(blocks, self.nc):
            if a == 0:
                self.steps.append(None)
                continue
            B = np.linalg.lstsq(T, X, rcond=None)[0] if T.shape[1] else np.zeros((0, X.shape[1]))
            R = pls_fit(X - T @ B, r, a)
            self.steps.append((B, R))
            T = np.hstack([T, (X - T @ B) @ R])
            r = (y - self.ym) - T @ np.linalg.lstsq(T, y - self.ym, rcond=None)[0]
        self.b = np.linalg.lstsq(T, y - self.ym, rcond=None)[0] if T.shape[1] else np.zeros(0)
        return self

    def scores(self, blocks):
        T = np.zeros((len(blocks[0]), 0))
        for X, s in zip(blocks, self.steps):
            if s is not None:
                T = np.hstack([T, (X - T @ s[0]) @ s[1]])
        return T

    def predict(self, blocks):
        return self.scores(blocks) @ self.b + self.ym


class PORTO:
    """Parallel preprocessing through orthogonalisation (Mishra 2021), compact form: `a` PLS scores per
    block; directions shared by all blocks (generalised canonical analysis) are taken once, then one
    distinct component per block is added after orthogonalisation to them."""

    def __init__(self, a=2, common=1):
        self.a, self.common = a, common

    def fit(self, blocks, y):
        self.ym = y.mean()
        r = y - self.ym
        self.R = [pls_fit(X, r, self.a) for X in blocks]
        T = [X @ R for X, R in zip(blocks, self.R)]
        U = np.hstack([np.linalg.qr(t)[0] for t in T])
        C = np.linalg.svd(U, full_matrices=False)[0][:, :self.common]
        self.M = [np.linalg.lstsq(t, C, rcond=None)[0] / len(T) for t in T]
        Tc = sum(t @ m for t, m in zip(T, self.M))
        r2 = r - Tc @ np.linalg.lstsq(Tc, r, rcond=None)[0]
        self.D = []
        for t in T:
            B = np.linalg.lstsq(Tc, t, rcond=None)[0]
            self.D.append((B, pls_fit(t - Tc @ B, r2, 1)))
        S = self._scores(T)
        self.b = np.linalg.solve(S.T @ S + 1e-3 * np.trace(S.T @ S) / S.shape[1] * np.eye(S.shape[1]), S.T @ r)
        return self

    def _scores(self, T):
        Tc = sum(t @ m for t, m in zip(T, self.M))
        return np.hstack([Tc] + [(t - Tc @ B) @ R for t, (B, R) in zip(T, self.D)])

    def scores(self, blocks):
        return self._scores([X @ R for X, R in zip(blocks, self.R)])

    def predict(self, blocks):
        return self.scores(blocks) @ self.b + self.ym
