"""Verification Gate 0: reproduce the paper's PLS-DA (Tables 3-4), test invariance on the real
spectra, check the direction of class effects per group and the 16 splits."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys
from pathlib import Path
SRC = str(Path(__file__).resolve().parent / "src"); sys.path.insert(0, SRC); os.environ["PYTHONPATH"] = SRC
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score
from data_and_splits import *
from spectral_physics import *
import warnings; warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "results" / "tables"; OUT.mkdir(parents=True, exist_ok=True)
X, y, meta, wl = load_all()

def pls_path(Xt, yt, Xv, kmax=10):
    """Predictions for 1..kmax components from one fit (NIPALS components are nested)."""
    mu, sd = Xt.mean(0), Xt.std(0, ddof=1); sd[sd == 0] = 1
    k = min(kmax, len(Xt) - 1)
    m = PLSRegression(k, scale=False, max_iter=2000).fit((Xt - mu) / sd, yt.astype(float))
    T = ((Xv - mu) / sd) @ m.x_rotations_
    return yt.mean() + np.cumsum(T * m.y_loadings_[0], axis=1)

def choose_k(Xt, yt):
    P = np.vstack([pls_path(np.delete(Xt, i, 0), np.delete(yt, i), Xt[i:i+1]) for i in range(len(yt))])
    return int(np.argmin(((P - yt[:, None]) ** 2).mean(0))) + 1

def loo_one(Z, t, a):
    A, b = np.delete(Z, a, 0), np.delete(t, a)
    return pls_path(A, b, Z[a:a+1])[0, choose_k(A, b) - 1]

sm, d1 = clean(X, wl, smooth=False), paper_d1(X, wl)
assert sm.shape[1] == 1641
PAPER3 = {"2024_GH": (95.8, 100.0), "2025_GH": (80.4, 91.3), "2024_Field": (83.3, 95.8), "2025_Field": (70.0, 95.0)}
rows = []
for g in G:
    ix = np.flatnonzero(meta.group == g)
    for j, (nm, S) in enumerate((("raw", sm), ("d1", d1))):
        p = np.array(Parallel(14)(delayed(loo_one)(S[ix], y[ix], a) for a in range(len(ix))))
        rows.append(dict(table="T3 nested LOOCV", case=g, spec=nm, acc=100*((p > .5) == y[ix]).mean(), paper_acc=PAPER3[g][j],
                         auc=roc_auc_score(y[ix], p)))
PAPER4 = {("2024_GH", "2025_GH"): ((50, .40), (43.5, .47)), ("2025_GH", "2024_GH"): ((37.5, .22), (45.8, .19)),
          ("2024_Field", "2025_Field"): ((50, .75), (50, .60)), ("2025_Field", "2024_Field"): ((50, .55), (62.5, .71))}
for (s, d), pv in PAPER4.items():
    tr, te = np.flatnonzero(meta.group == s), np.flatnonzero(meta.group == d)
    for j, (nm, S) in enumerate((("raw", sm), ("d1", d1))):
        k = choose_k(S[tr], y[tr]); p = pls_path(S[tr], y[tr], S[te])[:, k-1]
        rows.append(dict(table="T4 cross-year", case=f"{s}->{d}", spec=nm, acc=100*((p > .5) == y[te]).mean(), paper_acc=pv[j][0],
                         auc=roc_auc_score(y[te], p), paper_auc=pv[j][1], k=k))
t = pd.DataFrame(rows)
assert (abs(t.acc - t.paper_acc) < 0.06).all(), "paper not reproduced"
t.to_csv(OUT / "gate0_paper_reproduction.csv", index=False); print(t.round(3).to_string())

# invariance on the real spectra
rng = np.random.default_rng(0); f0 = signatures(X, wl); B0, names = candidate_bank(X, wl)
eff = np.abs(np.array([[f0[(meta.group == g) & (y == 1), j].mean() - f0[(meta.group == g) & (y == 0), j].mean() for g in G] for j in range(8)])).mean(1)
lam = (wl - wl.mean()) / 1000.
rows = []
for nm, Z in {"gain": 1.25*X, "offset": X+.06, "affine": .82*X+.05, "affine+tilt": .82*X+.05+.03*lam, "affine+noise": .82*X+.05+rng.normal(0, 8e-4, X.shape)}.items():
    rows.append([nm, *(np.abs(signatures(Z, wl) - f0).mean(0) / eff)])
ssr = pd.DataFrame(rows, columns=["shift", *FEATURES]); ssr.to_csv(OUT / "gate0_ssr_real.csv", index=False); print(ssr.set_index("shift").T.round(4).to_string())
assert ssr.iloc[:3, 1:].to_numpy().max() < 1e-6
assert np.abs(candidate_bank(.82*X+.05, wl)[0] - B0).max() / np.abs(B0).max() < 1e-6 and B0.shape[1] == 48
dn = denominators(X, wl)
dsum = pd.DataFrame({"min": dn.min(0), "median": np.median(dn, 0), "max": dn.max(0), "min|d|/med|d|": np.abs(dn).min(0)/np.median(np.abs(dn), 0), "sign_change": (dn.min(0) < 0) & (dn.max(0) > 0)}, index=FEATURES)
print(dsum.to_string()); dsum.to_csv(OUT / "gate0_denominators.csv")
bd = pd.DataFrame(B0, columns=names); print("bank extreme z:", ((bd - bd.mean()) / bd.std()).abs().max().sort_values().tail(6).round(1).to_dict())

# is the class effect direction stable across the 4 groups? (diagnostic only; uses all labels)
def dcoh(F): 
    o = []
    for g in G:
        a, b = F[(meta.group == g) & (y == 1)], F[(meta.group == g) & (y == 0)]
        o.append((a.mean(0) - b.mean(0)) / np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2))
    return np.array(o).T
d = pd.DataFrame(dcoh(f0), index=FEATURES, columns=G); d["same_sign"] = (np.sign(d[G]).abs().sum(1) == np.sign(d[G]).sum(1).abs())
print("Cohen d (parasitized - healthy)\n", d.round(2).to_string()); d.to_csv(OUT / "diag_effect_direction.csv")
db = pd.DataFrame(dcoh(B0), index=names, columns=G); db["same"] = np.sign(db[G]).sum(1).abs() == 4; print("bank same sign:", db.same.sum(), "/48"); db.to_csv(OUT / "diag_effect_direction_bank.csv")
rows=[]
for nm,S in (("raw",clean(X,wl)),("d1",clean(X,wl,1))):
    Dm = dcoh(S); print(nm, "corr of per-band effect profile between groups\n", pd.DataFrame(np.corrcoef(Dm.T), G, G).round(2).to_string())

# splits
for tk in TASKS: tr, te = task_indices(tk, meta); print(f"{tk[1]} {tk[0]:26s} n_train={len(tr):3d} n_test={len(te)}")
