"""Clean spectral preprocessing and affine-invariant signatures. Everything except
NestedStabilitySelector is stateless (computed per spectrum), so nothing can leak across a split."""
import numpy as np
from scipy.signal import savgol_filter

SEGMENTS = [(400, 1355), (1481, 1790), (2022, 2396)]  # 1,641 bands kept by the source paper
SG_W, SG_P = 15, 2


def seg_masks(wl):
    return [(wl >= a) & (wl <= b) for a, b in SEGMENTS]


def clean_wl(wl):
    return np.concatenate([wl[m] for m in seg_masks(wl)])


def clean(X, wl, deriv=0, smooth=True):
    """Piecewise Savitzky-Golay on each clean segment separately."""
    parts = []
    for m in seg_masks(wl):
        s = X[:, m]
        parts.append(savgol_filter(s, SG_W, SG_P, deriv=deriv, axis=1) if smooth or deriv else s)
    return np.hstack(parts)


def paper_d1(X, wl):
    """Unsmoothed adjacent 1-nm difference, never taken across an excluded region."""
    return np.hstack([np.diff(X[:, m], axis=1) for m in seg_masks(wl)])


def p01_d1(X, wl):
    """Pipeline 01 'd1': SG over the full range incl. water bands, 400-2400 nm, 5-nm bins."""
    D = savgol_filter(X, 15, 2, deriv=1, axis=1)[:, (wl >= 400) & (wl <= 2400)]
    n = D.shape[1] // 5
    return D[:, :5 * n].reshape(len(D), n, 5).mean(2)


def binned(Xc, cwl, width=5):
    """Bin the clean spectrum without mixing segments."""
    out = []
    for a, b in SEGMENTS:
        s = Xc[:, (cwl >= a) & (cwl <= b)]
        n = s.shape[1] // width
        out.append(s[:, :n * width].reshape(len(s), n, width).mean(2))
    return np.hstack(out)


def binned_wl(cwl, width=5):
    return binned(cwl[None].astype(float), cwl, width)[0]


def continuum_depth(Xc, cwl):
    """Local continuum removal per segment: chord between the segment's ends minus the spectrum."""
    out = []
    for a, b in SEGMENTS:
        m = (cwl >= a) & (cwl <= b)
        s, t = Xc[:, m], np.linspace(0, 1, m.sum())
        out.append(s[:, :1] * (1 - t) + s[:, -1:] * t - s)
    return np.hstack(out)


FEATURES = ["VIS_Chl_SlopeRatio", "REIP_Guyot", "RE_D1_Asym", "NIR_RE_StepRatio",
            "NIR_Water_CR_Ratio", "NIR_1265_SlopeRatio", "SWIR1_Lignin_CR_Ratio", "SWIR1_Cellulose_Ratio"]
TILT_INVARIANT = ["VIS_Chl_SlopeRatio", "NIR_Water_CR_Ratio", "NIR_1265_SlopeRatio", "SWIR1_Lignin_CR_Ratio"]


class _Bands:
    def __init__(self, X, wl):
        self.cwl = clean_wl(wl)
        self.R_, self.D_ = clean(X, wl, 0), clean(X, wl, 1)
        self.ix = {int(w): i for i, w in enumerate(self.cwl)}

    def R(self, w):
        return self.R_[:, self.ix[w]]

    def D(self, w):
        return self.D_[:, self.ix[w]]

    def CR(self, w, a, b):
        t = (w - a) / (b - a)
        return self.R(a) * (1 - t) + self.R(b) * t - self.R(w)


def _num_den(b):
    """(numerator, denominator) of each of the 8 signatures."""
    R, D, CR = b.R, b.D, b.CR
    return [
        (D(635) - D(580), D(715) - D(580)),
        ((R(670) + R(780)) / 2 - R(700), R(740) - R(700)),
        (D(716), D(703) + D(730)),
        (R(781) - R(715), R(850) - R(670)),
        (CR(970, 920, 1040), CR(1200, 1110, 1280)),
        (D(1265) - D(1150), D(1220) - D(1150)),
        (CR(1696, 1620, 1750), CR(1200, 1110, 1280)),
        (R(1788) - R(1660), R(1621) - R(1520)),
    ]


def signatures(X, wl):
    f = np.column_stack([n / d for n, d in _num_den(_Bands(X, wl))])
    f[:, 1] = 700 + 40 * f[:, 1]
    return f


def denominators(X, wl):
    return np.column_stack([d for _, d in _num_den(_Bands(X, wl))])


def candidate_bank(X, wl):
    """48 affine-invariant ratio candidates spread over all clean segments, chosen from general
    absorption/shoulder positions rather than from the paper's VIP table. Returns (F, names)."""
    b = _Bands(X, wl)
    F, names = [], []

    def add(n, num, den):
        names.append(n), F.append(num / den)
    # reflectance steps / NIR-red contrast (15)
    ref = b.R(850) - b.R(670)
    for p, q in [(550, 670), (550, 450), (500, 450), (600, 550), (650, 550), (700, 670), (710, 670), (720, 670),
                 (730, 670), (740, 670), (750, 710), (780, 740), (900, 780), (1080, 850), (1300, 1080)]:
        add(f"R{p}-{q}/NIRred", b.R(p) - b.R(q), ref)
    # slope / red-edge peak slope (13)
    pk = b.D(715)
    for w in (480, 520, 570, 600, 640, 690, 700, 705, 725, 735, 750, 1150, 1320):
        add(f"D{w}/D715", b.D(w), pk)
    # continuum depths / 1200-nm water depth (12)
    wd = b.CR(1200, 1110, 1280)
    for w, a, c in [(970, 920, 1040), (1160, 1110, 1280), (1240, 1110, 1280), (1580, 1500, 1660), (1690, 1650, 1740),
                    (1730, 1680, 1780), (1760, 1700, 1789), (2060, 2025, 2130), (2100, 2030, 2210), (2180, 2130, 2220),
                    (2300, 2210, 2390), (2340, 2270, 2390)]:
        add(f"CR{w}/CR1200", b.CR(w, a, c), wd)
    # SWIR steps / SWIR contrasts (8)
    s1, s2 = b.R(1660) - b.R(1490), b.R(2210) - b.R(2030)
    for p, q in [(1550, 1490), (1600, 1550), (1700, 1660), (1780, 1660)]:
        add(f"R{p}-{q}/SWIR1", b.R(p) - b.R(q), s1)
    for p, q in [(2100, 2030), (2150, 2100), (2280, 2210), (2380, 2210)]:
        add(f"R{p}-{q}/SWIR2", b.R(p) - b.R(q), s2)
    return np.column_stack(F), names


class RobustScale:
    """Standardise with outer-train statistics and clip (ratio features can have heavy tails)."""

    def __init__(self, clip=3.0):
        self.clip = clip

    def fit(self, X, y=None):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        return self

    def transform(self, X):
        return np.clip((X - self.mu) / self.sd, -self.clip, self.clip)


class NestedStabilitySelector:
    """Stability selection (Meinshausen & Buhlmann 2010) fitted on outer-train only.

    Each of `n_iter` half-samples (stratified by domain x label): randomized elastic-net top-k and
    PLS VIP top-k; a feature's score is its mean selection frequency over the two selectors.
    """

    def __init__(self, k=8, n_iter=100, seed=0):
        self.k, self.n_iter, self.seed = k, n_iter, seed

    def fit(self, F, y, dom):
        from sklearn.linear_model import SGDClassifier
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import StratifiedShuffleSplit
        rng = np.random.default_rng(self.seed)
        strata = np.array([f"{d}|{l}" for d, l in zip(dom, y)])
        cnt = np.zeros(F.shape[1])
        for tr, _ in StratifiedShuffleSplit(self.n_iter, train_size=0.5, random_state=self.seed).split(F, strata):
            Z = RobustScale().fit(F[tr]).transform(F[tr])
            w = rng.uniform(0.5, 1, Z.shape[1])
            en = SGDClassifier("log_loss", penalty="elasticnet", alpha=0.02, l1_ratio=0.5, max_iter=300, tol=1e-3,
                               random_state=int(rng.integers(1 << 30))).fit(Z * w, y[tr])
            c = np.abs(en.coef_[0])
            top = np.argsort(-c)[:self.k]
            cnt[top[c[top] > 0]] += 0.5
            pls = PLSRegression(2, scale=False).fit(Z, y[tr].astype(float))
            ss = (pls.y_loadings_ ** 2).ravel() * (pls.x_scores_ ** 2).sum(0)
            cnt[np.argsort(-((pls.x_weights_ ** 2) @ ss))[:self.k]] += 0.5
        self.freq_ = cnt / self.n_iter
        self.idx_ = np.sort(np.argsort(-self.freq_, kind="stable")[:self.k])
        return self

    def transform(self, F):
        return F[:, self.idx_]
