"""Mode C: k labelled target leaves (balanced draw). Centring uses the k leaves only, so nothing about
the target prevalence is assumed."""
import numpy as np

BETAS = (0.0, 0.3, 0.7, 1.0)
LAMS = (1.0, 10.0, 100.0)


def ridge_dir(X, y, lam=10.0):
    """Ridge weights for +-1 labels on centred rows (dual form when p > n)."""
    Z, r = X - X.mean(0), 2.0 * y - 1 - (2.0 * y - 1).mean()
    n, p = Z.shape
    if p > n:
        return Z.T @ np.linalg.solve(Z @ Z.T + lam * p / 10 * np.eye(n), r)
    return np.linalg.solve(Z.T @ Z + lam * np.eye(p), Z.T @ r)


class AdaptiveHTL:
    """Hypothesis transfer (Kuzborskij & Orabona 2013): min |y - f|^2 + lam |w - beta w_S|^2, written in
    function space f = beta f_S + ridge(residual), so f_S may be any source model. beta and lam are
    chosen by the exact closed-form leave-one-out error, r_i / (1 - H_ii). Intercept unpenalised."""

    def __init__(self, betas=BETAS, lams=LAMS):
        self.betas, self.lams = betas, lams

    def fit(self, X, y, fs):
        self.t = 2.0 * y - 1
        self.mx, self.X = X.mean(0), X - X.mean(0)
        self.mf = fs.mean()
        K, k = self.X @ self.X.T, len(y)
        best = None
        for lam in self.lams:
            G = np.linalg.inv(K + lam * np.eye(k))
            H = 1 / k + K @ G
            for b in self.betas:
                r = self.t - b * (fs - self.mf)
                e = (r - H @ r) / np.clip(1 - np.diag(H), 1e-3, None)
                L = (e ** 2).mean()
                if best is None or L < best[0] - 1e-12:
                    best = (L, b, lam, G @ (r - r.mean()), r.mean())
        self.loo, self.beta, self.lam, self.a, self.b0 = best
        return self

    def decision(self, X, fs):
        return self.beta * (fs - self.mf) + (X - self.mx) @ (self.X.T @ self.a) + self.b0


def target_only(X, y, Xe):
    m = AdaptiveHTL(betas=(0.0,)).fit(X, y, np.zeros(len(y)))
    return m.decision(Xe, np.zeros(len(Xe)))


def trans_glm(Xs, ys, dom, Xk, yk, Xe, lam=10.0):
    """Two-step Trans-GLM (Tian & Feng 2023), ridge version with detection of transferable sources:
    a source domain is kept if pooling it does not raise the target leave-one-out loss; pooled fit,
    then a debiasing ridge on the k target leaves."""
    k = len(yk)
    tk = 2.0 * yk - 1

    def pooled(keep, idx):
        rows = [(Xs[dom == d] - Xs[dom == d].mean(0), 2.0 * ys[dom == d] - 1) for d in keep]
        A = np.vstack([r[0] for r in rows] + [Xk[idx] - Xk[idx].mean(0)])
        b = np.concatenate([r[1] for r in rows] + [tk[idx] - tk[idx].mean()])
        return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)

    def loss(keep):
        e = []
        for i in range(k):
            j = np.delete(np.arange(k), i)
            w = pooled(keep, j)
            e.append((tk[i] - (Xk[i] - Xk[j].mean(0)) @ w - tk[j].mean()) ** 2)
        return np.mean(e)
    base = loss([])
    keep = [d for d in np.unique(dom) if loss([d]) <= base]
    w = pooled(keep, np.arange(k))
    Z = Xk - Xk.mean(0)
    dlt = Z.T @ np.linalg.solve(Z @ Z.T + lam * np.eye(k), tk - tk.mean() - Z @ w)
    return (Xe - Xk.mean(0)) @ (w + dlt) + tk.mean(), keep
