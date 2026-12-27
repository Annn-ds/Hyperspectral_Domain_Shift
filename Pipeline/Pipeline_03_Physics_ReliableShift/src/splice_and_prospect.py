"""ASD splice correction and PROSPECT-PRO inversion. Everything is computed per spectrum with
physical constants only, so it is stateless and cannot leak across a split.

PROSPECT-PRO coefficients come from the torchrtm package and are matched BY COLUMN NAME: the
package's docstring gives the trait order [.., Canth, Cbrown, Cw, ..] but its coefficient file is
ordered [.., Cbrown, Cw, Canth, ..].
"""
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TRAITS = ["N_struct", "Cab", "Car", "Canth", "Cw", "Cp", "CBC"]
UNITS = ["-", "ug/cm2", "ug/cm2", "ug/cm2", "cm", "g/cm2", "g/cm2"]
#          lower, upper, prior centre (Feret et al. 2021 give ranges of this order for fresh leaves)
LO = np.array([1.0, 0.5, 0.1, 0.02, 1e-3, 2e-5, 1e-4])
HI = np.array([8.0, 200., 50., 25., 0.08, 6e-3, 0.03])
X0 = np.array([1.5, 40., 9., 1.0, 0.012, 1.0e-3, 4e-3])


# ------------------------------------------------------------------ splice
def splice_correct(X, wl, how="parabolic"):
    """Remove the detector steps at 1000|1001 and 1800|1801 nm, SWIR-1 is the reference.

    The step is measured against the mean local slope (5 nm on both sides), so a spectrum without a
    step is unchanged. VNIR: 'parabolic' rescales 725-1000 nm smoothly (VIS untouched), 'additive'
    shifts the whole detector. SWIR-2: additive.
    """
    X = X.copy()
    i = {int(w): k for k, w in enumerate(wl)}

    def step(a):                 # R(a+1) - R(a) minus one nm of local slope
        s = ((X[:, i[a]] - X[:, i[a - 5]]) + (X[:, i[a + 6]] - X[:, i[a + 1]])) / 10
        return X[:, i[a + 1]] - X[:, i[a]] - s
    d1, d2 = step(1000), step(1800)
    if how == "parabolic":
        t = np.clip((wl[: i[1001]] - 725) / 275.0, 0, 1) ** 2
        X[:, : i[1001]] *= 1 + (d1 / X[:, i[1000]])[:, None] * t
    else:
        X[:, : i[1001]] += d1[:, None]
    X[:, i[1801]:] -= d2[:, None]
    return X, np.column_stack([d1, d2])


# ------------------------------------------------------------------ forward model
def _coef():
    f = Path(find_spec("torchrtm").submodule_search_locations[0]) / "data" / "data_prospectpro.csv"
    return pd.read_csv(f)


def _tav(alpha, n):
    """Transmissivity of a dielectric surface averaged over a cone of half-angle alpha (Stern 1964;
    Allen 1973), as in the PROSPECT distributions."""
    n2 = n * n
    p, m = n2 + 1, n2 - 1
    a, k = (n + 1) ** 2 / 2, -(m ** 2) / 4
    s = np.sin(np.radians(alpha)) ** 2
    b1 = np.sqrt((s - p / 2) ** 2 + k) if alpha != 90 else 0.0
    b = b1 - (s - p / 2)
    ts = (k ** 2 / (6 * b ** 3) + k / b - b / 2) - (k ** 2 / (6 * a ** 3) + k / a - a / 2)
    tp = (-2 * n2 * (b - a) / p ** 2 - 2 * n2 * p * np.log(b / a) / m ** 2 + n2 * (1 / b - 1 / a) / 2
          + 16 * n2 ** 2 * (n2 ** 2 + 1) * np.log((2 * p * b - m ** 2) / (2 * p * a - m ** 2)) / (p ** 3 * m ** 2)
          + 16 * n2 ** 3 * (1 / (2 * p * b - m ** 2) - 1 / (2 * p * a - m ** 2)) / p ** 3)
    return (ts + tp) / (2 * s)


class _E1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        s = x.clamp(max=1.0)                                       # series, x <= 1
        t, o = torch.ones_like(s), torch.zeros_like(s)
        for k in range(1, 22):
            t = -t * s / k
            o = o - t / k
        o = o - 0.5772156649015329 - torch.log(s)
        c, f = x.clamp(min=1.0), torch.zeros_like(x)               # continued fraction, x > 1
        for k in range(40, 0, -1):
            f = k / (1 + k / (c + f))
        return torch.where(x <= 1, o, torch.exp(-c) / (c + f))

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return -g * torch.exp(-x) / x


class Prospect:
    """Batched PROSPECT-PRO, double precision, on an arbitrary integer wavelength list."""

    def __init__(self, wl, device="cpu", alpha=40.0):
        c = _coef().set_index("l").loc[np.asarray(wl)]
        n = c["n"].to_numpy(float)
        tt = lambda a: torch.tensor(a, dtype=torch.float64, device=device)
        self.K = tt(c[["Cab", "Car", "Canth", "Cw", "prot", "Cbc"]].to_numpy(float).T)
        t12, t90 = _tav(alpha, n), _tav(90.0, n)
        self.t12, self.r12, self.t21 = tt(t12), tt(1 - t12), tt(t90 / n ** 2)
        self.r21, self.x = 1 - self.t21, tt(t12 / t90)
        self.y = self.x * tt(t90 - 1) + 1 - self.t12
        self.dev = device

    def __call__(self, P, both=False):
        """P (B, 7) in TRAITS order -> reflectance (B, wl)."""
        N = P[:, :1]
        k = ((P[:, 1:] / N) @ self.K).clamp(min=1e-9)
        tr = (1 - k) * torch.exp(-k) + k * k * _E1.apply(k)
        den = 1 - self.r21 ** 2 * tr ** 2
        ta = self.t12 * self.t21 * tr / den
        ra = self.r12 + self.t12 * self.t21 * self.r21 * tr ** 2 / den
        t, r = ta / self.x, (ra - self.y) / self.x
        D = torch.sqrt(((1 + r + t) * (1 + r - t) * (1 - r + t) * (1 - r - t)).clamp(min=1e-14))
        a, b = (1 + r ** 2 - t ** 2 + D) / (2 * r), (1 - r ** 2 + t ** 2 + D) / (2 * t)
        bN = b ** (N - 1)
        dd = a ** 2 * bN ** 2 - 1
        Rs, Ts = a * (bN ** 2 - 1) / dd, bN * (a ** 2 - 1) / dd
        z = 1 - Rs * r
        R = ra + ta * Rs * t / z
        return (R, ta * Ts / z) if both else R


# ------------------------------------------------------------------ inversion
def _lm(f, u, n_iter=60):
    """Batched Levenberg-Marquardt with forward-difference Jacobian; f: (B, p) -> residual (B, m)."""
    B, p = u.shape
    lam = torch.full((B, 1, 1), 1e-2, dtype=u.dtype, device=u.device)
    r = f(u)
    c = (r ** 2).sum(1)
    I, h = torch.eye(p, dtype=u.dtype, device=u.device), 1e-5
    for _ in range(n_iter):
        J = torch.stack([(f(u + h * I[k]) - r) / h for k in range(p)], 2)
        A, g = J.transpose(1, 2) @ J, J.transpose(1, 2) @ r[:, :, None]
        d = torch.linalg.solve(A + lam * (I + torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2))), g)[:, :, 0]
        un = u - d
        rn = f(un)
        cn = (rn ** 2).sum(1)
        ok = torch.isfinite(cn) & (cn < c)
        u, r, c = torch.where(ok[:, None], un, u), torch.where(ok[:, None], rn, r), torch.where(ok, cn, c)
        lam = torch.where(ok[:, None, None], lam * 0.3, lam * 4).clamp(1e-9, 1e9)
    return u, c


def _nprior_fit(kind_wl=1131):
    """N as a quadratic function of R(1131 nm), a band with little absorption, regressed on 4,000
    simulated leaves. This is the idea of Spafford et al. 2021 re-derived here, not their equation."""
    rng = np.random.default_rng(0)
    P = np.exp(rng.uniform(np.log(np.maximum(LO, X0 / 3)), np.log(np.minimum(HI, X0 * 3)), (4000, 7)))
    P[:, 0] = rng.uniform(1.0, 7.0, 4000)
    r = Prospect([kind_wl])(torch.tensor(P)).numpy()[:, 0]
    return np.polyfit(r, P[:, 0], 4)


def invert(X, wl, segments, step=5, spec=True, n_prior=0.05, deriv=0.5, device=None, n_iter=60, chunk=1500):
    """PROSDM-type inversion from reflectance only: R = PROSPECT(p) + B_spec.

    Residuals are the reflectance and `deriv` x 20-nm difference spectra on the clean segments every
    `step` nm, under a smooth L1 (pseudo-Huber) weight, plus a weak log-normal prior on all traits
    (sd 1) and the R(1131) prior on N (sd `n_prior` in N / 0.1).
    Returns DataFrame-ready arrays: traits (n, 7), B_spec, RMSE of the reflectance fit.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seg = [np.arange(a, b + 1, step) for a, b in segments]
    w = np.concatenate(seg)
    ix = np.searchsorted(wl, w)
    # 5-nm running mean before sub-sampling
    c = np.cumsum(np.pad(X, ((0, 0), (3, 2)), "edge"), 1)
    Y = ((c[:, 5:] - c[:, :-5]) / 5)[:, ix]
    lag = 20 // step
    pos = np.cumsum([0] + [len(s) for s in seg])
    d_i = np.concatenate([np.arange(pos[k], pos[k + 1] - lag) for k in range(len(seg))])
    m = Prospect(w, device)
    t = lambda a: torch.tensor(a, dtype=torch.float64, device=device)
    llo, lhi, l0 = t(np.log(LO)), t(np.log(HI)), t(np.log(X0))
    r1131 = X[:, np.searchsorted(wl, 1131)]
    cf = _nprior_fit()
    out = []
    for s in range(0, len(X), chunk):
        y, Np = t(Y[s:s + chunk]), t(np.clip(np.polyval(cf, r1131[s:s + chunk]), 1.0, 6.5))
        dec = lambda u: torch.exp(llo + (lhi - llo) * torch.sigmoid(u[:, :7]))

        def model(u):
            return m(dec(u)) + (0.05 * u[:, 7:8] if spec else 0.0)

        def res(u):
            R = model(u)
            e = torch.cat([y - R, deriv * ((y[:, d_i + lag] - y[:, d_i]) - (R[:, d_i + lag] - R[:, d_i]))], 1) / 0.01
            e = e * torch.sqrt(2 * (torch.sqrt(1 + e ** 2) - 1) / (e ** 2 + 1e-12) + 1e-12)      # pseudo-Huber
            P = dec(u)
            pr = [(torch.log(P) - l0) * 1.0, (P[:, :1] - Np[:, None]) / 0.1 * n_prior * len(w) ** 0.5]
            return torch.cat([e] + pr + ([u[:, 7:8]] if spec else []), 1)
        best = None
        for k, f in enumerate((1.0, 0.6, 1.6)):                    # three starts
            p0 = torch.tensor(np.clip(X0 * np.r_[1, np.full(6, f)], LO * 1.01, HI * 0.99), device=device).repeat(len(y), 1)
            p0[:, 0] = Np.clamp(1.02, 7.8)
            q = (torch.log(p0) - llo) / (lhi - llo)
            u0 = torch.cat([torch.logit(q), torch.zeros(len(y), 1, dtype=torch.float64, device=device)], 1)
            u, c_ = _lm(res, u0, n_iter)
            best = (u, c_) if best is None else (torch.where((c_ < best[1])[:, None], u, best[0]), torch.minimum(c_, best[1]))
        u = best[0]
        out.append(np.column_stack([dec(u).cpu().numpy(), (0.05 * u[:, 7]).cpu().numpy(),
                                    ((y - model(u)) ** 2).mean(1).sqrt().cpu().numpy()]))
    o = np.vstack(out)
    return o[:, :7], o[:, 7], o[:, 8]
