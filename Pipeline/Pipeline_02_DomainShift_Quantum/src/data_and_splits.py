"""Data loading, the 16 domain-shift tasks and the within-group splitters."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

RAW_DIR = Path(__file__).resolve().parents[3] / "Data" / "raw"
GROUPS = {
    "2024_GH": ("2024 GH.xlsx", "GH", 2024),
    "2024_Field": ("2024 Field.xlsx", "Field", 2024),
    "2025_GH": ("2025 GH.xlsx", "GH", 2025),
    "2025_Field": ("2025 Field.xlsx", "Field", 2025),
}
G = list(GROUPS)


def load_all(raw_dir=RAW_DIR):
    """X (114, 2151) float64, y, meta(uid, group, env, year, ...), wl (2151,)."""
    Xs, metas, wl = [], [], None
    for g, (fname, env, year) in GROUPS.items():
        df = pd.read_excel(Path(raw_dir) / fname)
        cols = [c for c in df.columns if str(c).isdigit()]
        cur = np.array([int(c) for c in cols])
        assert wl is None or np.array_equal(wl, cur), f"wavelength grid differs in {fname}"
        wl = cur
        Xs.append(df[cols].to_numpy(np.float64))
        metas.append(pd.DataFrame({
            "group": g, "env": env, "year": year, "sample_id": df["sample_id"].astype(str),
            "treatment": df["treatment"], "y": df["treatment_code"].astype(int)}))
    X, meta = np.vstack(Xs), pd.concat(metas, ignore_index=True)
    meta.insert(0, "uid", meta.group + "|" + meta.treatment + "|" + meta.sample_id)
    assert meta.uid.is_unique and np.isfinite(X).all()
    assert len(np.unique(X.round(8), axis=0)) == len(X), "duplicated spectra"
    return X, meta.y.to_numpy(), meta, wl


# (task id, tier, source groups, target groups)
def _tasks():
    t = []
    for e in ("GH", "Field"):
        t += [("1A", (f"2024_{e}",), (f"2025_{e}",)), ("1A", (f"2025_{e}",), (f"2024_{e}",))]
    for yr in (2024, 2025):
        t += [("1B", (f"{yr}_GH",), (f"{yr}_Field",)), ("1B", (f"{yr}_Field",), (f"{yr}_GH",))]
    t += [("1C", tuple(x for x in G if x != g), (g,)) for g in G]
    names = [f"{s[0]}->{d[0]}" if tier != "1C" else f"LODO->{d[0]}" for tier, s, d in t]
    out = [(n, *x) for n, x in zip(names, t)]
    for n, f in (("2024->2025", "2024"), ("2025->2024", "2025"), ("GH->Field", "GH"), ("Field->GH", "Field")):
        s = tuple(g for g in G if f in g)
        out.append((n, "1D", s, tuple(g for g in G if g not in s)))
    return out


TASKS = _tasks()
FEWSHOT_TASKS = [t[0] for t in TASKS if t[1] == "1A"]


def task_indices(task, meta):
    name, tier, src, dst = task
    tr = np.flatnonzero(meta.group.isin(src))
    te = np.flatnonzero(meta.group.isin(dst))
    assert not set(meta.uid.iloc[tr]) & set(meta.uid.iloc[te])
    assert not set(meta.group.iloc[tr]) & set(meta.group.iloc[te])
    return tr, te


def is_cross_year(name):
    return name in ("2024->2025", "2025->2024") or name in FEWSHOT_TASKS


def inner_splits(y, dom, seed=0):
    """Model-selection splits inside an outer-train set.

    >=2 source domains: leave-one-source-domain-out; otherwise stratified 4-fold.
    """
    doms = np.unique(dom)
    if len(doms) >= 2:
        return [(np.flatnonzero(dom != d), np.flatnonzero(dom == d)) for d in doms]
    k = min(4, np.bincount(y).min())
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def oof_splits(y, dom, k=4, seed=0):
    """In-domain K-fold (stratified by domain x label), for source OOF scores and CV+ conformal."""
    s = np.array([f"{d}|{l}" for d, l in zip(dom, y)])
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), s))


def spectral_clusters(S, y, n_clusters=4):
    """Equal-size spectral clusters inside each class (recursive median split along the first PC of
    the SNV spectra, i.e. cosine-type similarity). Returns a group id per sample.

    A *proxy* for micro-site blocks: the dataset has no plant coordinates. Plain hierarchical
    clustering (as first planned) gives sizes such as 9/1/1/1, so whole-cluster folds become class
    imbalanced and accuracy falls far below 0.5 for that reason alone.
    """
    Z = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    out = np.empty(len(y), int)

    def rec(ix, k, base):
        if k == 1:
            out[ix] = base
            return
        C = Z[ix] - Z[ix].mean(0)
        o = ix[np.argsort(C @ np.linalg.svd(C, full_matrices=False)[2][0], kind="stable")]
        h = (len(o) + 1) // 2
        rec(o[:h], k // 2, base), rec(o[h:], k // 2, base + k // 2)
    for c in np.unique(y):
        rec(np.flatnonzero(y == c), n_clusters, 100 * c)
    return out


def within_splits(scheme, y, clusters, repeat, k=4):
    """'random' and 'blocked' use the same k so the training-set sizes match."""
    z = np.zeros(len(y))
    if scheme == "random":
        return list(StratifiedKFold(k, shuffle=True, random_state=repeat).split(z, y))
    # one whole cluster per class in every test fold (random pairing per repeat): always balanced
    rng = np.random.default_rng(repeat)
    pair = [rng.permutation(np.unique(clusters[y == c])) for c in (0, 1)]
    out = []
    for a, b in zip(*pair):
        te = np.isin(clusters, (a, b))
        out.append((np.flatnonzero(~te), np.flatnonzero(te)))
        assert not set(clusters[~te]) & set(clusters[te]) and len(np.unique(y[te])) == 2
    return out


class SpatialBlockSplitter:
    """For future data with coordinates or plot ids: whole blocks are held out, and training points
    closer than `buffer` to any test point are dropped."""

    def __init__(self, n_splits=5, block_size=None, buffer=0.0, seed=0):
        self.n_splits, self.block_size, self.buffer, self.seed = n_splits, block_size, buffer, seed

    def split(self, y, coords=None, plot_id=None):
        if plot_id is None:
            assert coords is not None and self.block_size, "need plot_id, or coords + block_size"
            plot_id = [f"{a}_{b}" for a, b in np.floor(np.asarray(coords) / self.block_size).astype(int)]
        plot_id = np.asarray(plot_id)
        cv = StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=self.seed)
        for tr, te in cv.split(np.zeros(len(y)), y, plot_id):
            if coords is not None and self.buffer > 0:
                c = np.asarray(coords, float)
                d = np.linalg.norm(c[tr, None] - c[None, te], axis=-1).min(1)
                tr = tr[d > self.buffer]
            yield tr, te
