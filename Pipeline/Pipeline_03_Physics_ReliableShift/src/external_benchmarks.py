"""Open leaf-spectra collections -> compact files in external/ on the clean 1,641-band grid.

  python src/external_benchmarks.py <folder with the raw downloads> <drought|cabo|montesinho|greenhyper>

Raw files (not redistributed here; sources in README): eco/drought_spectra.csv, eco/drought_meta.csv,
cabo/ref_spec.csv, mont/Spectrum.zip, ghs/prox.csv, ghs/all.csv.
"""
import base
import io, re, sys, zipfile
import numpy as np
import pandas as pd
from base import EXT
from spectral_physics import SEGMENTS, clean_wl

WL = np.arange(350, 2501)
CWL = clean_wl(WL)
KEEP = np.unique(np.r_[CWL, 1131])


def _save(name, X, wl, meta, trait_step=5):
    """X on integer wavelengths wl. Stores clean bands as float32 and the PROSPECT-PRO inversion."""
    from splice_and_prospect import TRAITS, invert
    ok = np.isfinite(X).all(1) & (X.min(1) > -0.02) & (X.max(1) < 1.1)
    X, meta = X[ok], meta[ok].reset_index(drop=True)
    P, b, r = invert(X, wl, SEGMENTS, step=trait_step, n_iter=40)
    for k, t in enumerate(TRAITS):
        meta["P_" + t] = P[:, k]
    meta["P_B_spec"], meta["P_RMSE"] = b, r
    np.savez_compressed(EXT / f"{name}.npz", X=X[:, np.searchsorted(wl, CWL)].astype(np.float32))
    meta.to_csv(EXT / f"{name}.csv", index=False)
    print(name, X.shape, "dropped", int((~ok).sum()), "RMSE_RTM mean %.4f" % r.mean(), flush=True)


def drought(src):
    s = pd.read_csv(src / "eco/drought_spectra.csv", encoding="latin1")
    m = pd.read_csv(src / "eco/drought_meta.csv", encoding="latin1").drop_duplicates("uniquefield").set_index("uniquefield")
    m = m.loc[s.uniquefield].reset_index()
    k = ((m.Paired_Spectra == "leaf") & (m.Pre_or_Post_Treatment == "post")).to_numpy()
    _save("drought", s[[str(w) for w in WL]].to_numpy(float)[k], WL, m[k])


def cabo(src):
    d = pd.read_csv(src / "cabo/ref_spec.csv")
    w = np.array([int(c) for c in d.columns if c.isdigit()])
    _save("cabo", d[[str(v) for v in w]].to_numpy(float), w,
          d[["sample_id", "species", "project", "site", "functional.group", "chlA_area", "chlB_area", "car_area", "EWT", "LMA", "Narea"]])


def montesinho(src):
    z, X, M = zipfile.ZipFile(src / "mont/Spectrum.zip"), [], []
    for n in sorted(z.namelist()):
        if n.endswith(".csv"):
            v = np.array([[float(a) for a in l.split()[:2]] for l in z.read(n).decode("latin1").splitlines() if re.match(r"\s*\d", l)])
            X.append(np.interp(WL, v[:, 0], v[:, 1]))
            M.append(dict(file=n, species=n.split("_")[0], cell=re.search(r"_G(\d+)", n).group(1), plant=re.sub(r"_L\d+", "", n[:-4])))
    from splice_and_prospect import splice_correct
    _save("montesinho", splice_correct(np.array(X), WL)[0], WL, pd.DataFrame(M))


def greenhyper(src):
    """Unlabelled proximal spectra for the masked auto-encoder; no inversion needed."""
    out = []
    for f in ("prox", "all"):
        d = pd.read_csv(src / f"ghs/{f}.csv", usecols=lambda c: c.isdigit(), dtype=np.float32)
        w = d.columns.astype(int).to_numpy()
        A = d.to_numpy()
        A = np.stack([np.interp(CWL, w[np.isfinite(r)], r[np.isfinite(r)]) if np.isfinite(r).sum() > 1000 else np.full(len(CWL), np.nan) for r in A])
        i = lambda v: np.searchsorted(CWL, v)
        g = np.isfinite(A).all(1) & (A.min(1) >= 0) & (A.max(1) < 1) & (A[:, i(850)] > 0.2) & (A[:, i(850)] > 2.5 * A[:, i(670)])
        print(f, A.shape, "green leaf-like", int(g.sum()), "bands present in clean grid", np.isin(CWL, w).mean().round(3))
        out.append(A[g].astype(np.float32))
    X = np.unique(np.vstack(out), axis=0)
    np.savez_compressed(EXT / "greenhyper.npz", X=X)
    print("greenhyper", X.shape)


if __name__ == "__main__":
    from pathlib import Path
    globals()[sys.argv[2]](Path(sys.argv[1]))
