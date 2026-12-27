"""Evaluation on open leaf collections (needs external/*.npz, see src/external_benchmarks.py).

  python external_eval.py prospect     PROSPECT-PRO inversion against measured traits (CABO)
  python external_eval.py stress       clover models applied to droughted / watered crops
  python external_eval.py gate         drought classification across species x site: prospective gate test
  python external_eval.py spatial      Montesinho: random vs plant- vs grid-cell-blocked CV
"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import base
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from base import EXT, RUNS, TABLES
from chemometrics_ortho import cwt_maps, cwt_summary, emsc
from domain_gate_v2 import atc, gate_signals, nuclear_norm, route
from spectral_physics import SEGMENTS, clean_wl, binned
from splice_and_prospect import TRAITS

CWL = clean_wl(np.arange(350, 2501)); N_JOBS = 12
sg = lambda s: 1 / (1 + np.exp(-np.clip(s, -50, 50)))


def load(name):
    m = pd.read_csv(EXT / f"{name}.csv", low_memory=False)
    return np.load(EXT / f"{name}.npz")["X"].astype(float), m


def feats(X, m):
    """The arena's inputs rebuilt from clean-band spectra only."""
    Ec, Ep = emsc(X); W = cwt_maps(X)
    T = np.log(m[["P_" + t for t in TRAITS]].to_numpy())
    pd1 = np.hstack([np.diff(X[:, (CWL >= a) & (CWL <= b)], axis=1) for a, b in SEGMENTS])
    p = np.hstack([T, Ep])
    return dict(trait=T, phys11=p, phys16=np.hstack([p, cwt_summary(W)]), c1=np.hstack([pd1, Ec]), paper_d1=pd1, emsc=Ec,
                cwt=np.hstack([binned(W[:, s], CWL) for s in range(4)]), rmse=m.P_RMSE.to_numpy())


def prospect():
    X, m = load("cabo")
    # CABO area-based units, identified from their magnitude: pigments and N g/cm2, EWT mm, LMA kg/m2
    T = dict(Cab=(m.chlA_area + m.chlB_area) * 1e6, Car=m.car_area * 1e6, Cw=m.EWT / 10, LMA=m.LMA / 10, Cp=m.Narea * 4.43)
    P = dict(Cab=m.P_Cab, Car=m.P_Car, Cw=m.P_Cw, LMA=m.P_Cp + m.P_CBC, Cp=m.P_Cp)
    r = []
    for k in T:
        a, b = np.asarray(T[k], float), np.asarray(P[k], float); g = np.isfinite(a) & np.isfinite(b)
        sl = np.polyfit(a[g], b[g], 1)
        r.append(dict(trait=k, n=int(g.sum()), measured_median=np.median(a[g]), inverted_median=np.median(b[g]), spearman=spearmanr(a[g], b[g])[0], r2=np.corrcoef(a[g], b[g])[0, 1] ** 2, slope=sl[0], nrmse=np.sqrt(((a - b)[g] ** 2).mean()) / a[g].mean()))
    r = pd.DataFrame(r); r.to_csv(TABLES / "prospect_validation.csv", index=False); print(r.round(3).to_string())
    print("RMSE_RTM", m.P_RMSE.describe().round(4).to_dict())


# ------------------------------------------------------------------ models shared by the external tests
def _fit(model, F, y, dom, job):
    from threadpoolctl import threadpool_limits
    import models_p03 as M
    with threadpool_limits(1):
        if model == "LR-phys11":
            from prevalence_uda import fix_scale
            a, b = fix_scale(F["phys11"][job["tr"]], F["phys11"][job["ev"]]); return M._lr(a, y[job["tr"]]).decision_function(b)
        if model == "EPO/di-PLS-v3": return M.run_dipls3(F["c1"], y, dom, job)[0]
        if model == "SPORT/PORTO-PLS": return M.run_sport([F["trait"], F["emsc"], F["paper_d1"], F["cwt"]], y, dom, job)[0]
        if model == "UOT-GP-ARD": return M.run_gp(F["phys11"], y, dom, job)[0]
        return M.run_tabpfn(F["phys16"], y, dom, job)[0]


MODELS = ["LR-phys11", "EPO/di-PLS-v3", "SPORT/PORTO-PLS", "UOT-GP-ARD", "TabPFN-v2"]


def fit_all(F, y, dom, jobs):
    out = {}
    for m in MODELS:
        out[m] = [_fit(m, F, y, dom, j) for j in jobs] if m == "TabPFN-v2" else Parallel(N_JOBS)(delayed(_fit)(m, F, y, dom, j) for j in jobs)
    return out


def stress():
    """Train on all 114 clover leaves, score the drought collection. Positive = 'infected'."""
    from data_and_splits import load_all, oof_splits
    from run_pipeline03 import build_data
    d, yc, meta = build_data()
    X, m = load("drought"); m["dom"] = m.Species + "|" + m.Location
    m = m[(m.Days_Into_Treatment >= 7)]; X = X[m.index]; m = m.reset_index(drop=True)
    F2 = feats(X, m); n = len(yc)
    F = {k: np.vstack([d[k], F2[k]]) for k in ("trait", "phys11", "phys16", "c1", "paper_d1", "emsc", "cwt")}
    y = np.r_[yc, (m.Treatment == "droughted").astype(int)]; dom = np.r_[meta.group.to_numpy(), m.dom.to_numpy()]
    S = fit_all(F, y, dom, [dict(tr=np.arange(n), ev=np.arange(n, len(y)))])
    fo, rows = oof_splits(yc, dom[:n]), []
    for g, ix in m.groupby("dom").groups.items():
        ix = np.asarray(ix); q = gate_signals(d["trait"], yc, F2["trait"][ix], fo, d["rmse"], F2["rmse"][ix]); t = m.Treatment[ix].to_numpy() == "droughted"
        dis = ((S["UOT-GP-ARD"][0][ix] > 0) != (S["EPO/di-PLS-v3"][0][ix] > 0)).mean()
        for k in MODELS:
            s = S[k][0][ix]; a = np.median(s[~t]); z = (s - a) / (1.4826 * np.median(np.abs(s[~t] - a)) + 1e-9)     # anchored on watered plants
            rows.append(dict(domain=g, model=k, n=len(ix), fpr_watered=(s[~t] > 0).mean(), fpr_droughted=(s[t] > 0).mean(), auc_drought_vs_watered=roc_auc_score(t, s),
                             fpr_droughted_anchored=(z[t] > 1.645).mean(), gate=route(q, dis, 1.0), **{c: q[c] for c in ("domain_AUC", "MMD2_rbf", "ESS", "LPD0", "simca_out", "RMSE_RTM_ratio")}))
    r = pd.DataFrame(rows); r.to_csv(TABLES / "stress_specificity.csv", index=False)
    print(r.groupby("model")[["fpr_watered", "fpr_droughted", "auc_drought_vs_watered", "fpr_droughted_anchored"]].mean().round(3).to_string())
    print(r.drop_duplicates("domain")[["domain", "n", "gate", "domain_AUC", "MMD2_rbf", "ESS", "LPD0", "RMSE_RTM_ratio"]].round(3).to_string())



def gate():
    """Domains = species x site (x early / late treatment phase); label = droughted. Every ordered pair is
    a transfer task. The gate thresholds are the frozen ones of domain_gate_v2.route."""
    X, m = load("drought")
    m = m[m.Days_Into_Treatment >= 7]; X = X[m.index]; m = m.reset_index(drop=True)
    m["phase"] = np.where(m.Days_Into_Treatment <= m.groupby(["Species", "Location"]).Days_Into_Treatment.transform("median"), "early", "late")
    m["dom"] = m.Species + "|" + m.Location.str[:5] + "|" + m.phase
    m["plant"] = m.Location + m.Plant.astype(str) + "|" + m.Plot.astype(str) + "|" + m.Rep.astype(str)
    y = (m.Treatment == "droughted").astype(int).to_numpy(); rng = np.random.default_rng(0); keep = []
    for g, ix in m.groupby("dom").groups.items():                  # balanced, at most 40 leaves per class
        c = [np.asarray(ix)[y[ix] == k] for k in (0, 1)]; n = min(40, *map(len, c))
        if n >= 12: keep += [*rng.choice(c[0], n, replace=False), *rng.choice(c[1], n, replace=False)]
    keep = np.sort(keep); m, y, X = m.loc[keep].reset_index(drop=True), y[keep], X[keep]
    F, dom, pl = feats(X, m), m.dom.to_numpy(), m.plant.to_numpy(); D = list(np.unique(dom)); ix = {g: np.flatnonzero(dom == g) for g in D}
    folds = {g: list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(ix[g], y[ix[g]], pl[ix[g]])) for g in D}
    jobs = [dict(tr=ix[g], ev=np.setdiff1d(np.arange(len(y)), ix[g]), g=g, f=-1) for g in D] + [dict(tr=ix[g][a], ev=ix[g][b], g=g, f=f) for g in D for f, (a, b) in enumerate(folds[g])]
    S = fit_all(F, y, dom, jobs); rows = []
    for a, g in enumerate(D):
        o = np.concatenate([jobs[i]["ev"] for i in range(len(jobs)) if jobs[i]["g"] == g and jobs[i]["f"] >= 0])
        for h in D:
            if h == g: continue
            t = ix[h]; same = np.isin(pl[t], pl[ix[g]]); pos = np.searchsorted(jobs[a]["ev"], t)
            q = gate_signals(F["trait"][ix[g]], y[ix[g]], F["trait"][t], folds[g], F["rmse"][ix[g]], F["rmse"][t])
            dis = ((S["UOT-GP-ARD"][a][pos] > 0) != (S["EPO/di-PLS-v3"][a][pos] > 0)).mean()
            for k in MODELS:
                so = np.concatenate([S[k][i] for i in range(len(jobs)) if jobs[i]["g"] == g and jobs[i]["f"] >= 0]); st = S[k][a][pos]
                nr = nuclear_norm(sg(st)) / nuclear_norm(sg(so))
                rows.append(dict(source=g, target=h, kind="phase" if g.rsplit("|", 1)[0] == h.rsplit("|", 1)[0] else "site" if g.split("|")[0] == h.split("|")[0] else "species", model=k, auc_src=roc_auc_score(y[o], so),
                                 auc=roc_auc_score(y[t], st), acc=((st > 0) == y[t]).mean(), ATC=atc(sg(so), y[o], sg(st)), nuclear=nr, disagreement=dis, decision=route(q, dis, nr), shared_plants=same.mean(), **q))
    r = pd.DataFrame(rows); r.to_csv(RUNS / "external_gate.csv", index=False)
    print(len(D), "domains", {g: len(ix[g]) for g in D}); print(r.groupby("model")[["auc_src", "auc", "acc"]].mean().round(3).to_string())
    print(r.groupby("kind")[["auc", "acc"]].mean().round(3)); print(r.groupby("decision").auc.agg(["mean", "size"]).round(3))


def spatial():
    """15 species, 6 grid cells of 1 km: which CV looks optimistic? LR on the 11 physical features and on
    the EMSC spectrum (30 principal components). Uses Pipeline 02's SpatialBlockSplitter with the cell as plot id."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from data_and_splits import SpatialBlockSplitter
    X, m = load("montesinho"); F = feats(X, m)
    nc = m.groupby("species").cell.nunique(); k = m.species.isin(nc[nc >= 3].index).to_numpy()
    m = m[k].reset_index(drop=True); y = m.species.astype("category").cat.codes.to_numpy(); rows = []
    for nm, Z in (("physical 11", F["phys11"][k]), ("EMSC spectrum", F["emsc"][k])):
        clf = lambda: make_pipeline(StandardScaler(), *([PCA(30, random_state=0)] if Z.shape[1] > 60 else []), LogisticRegression(max_iter=3000))
        for sch in ("random", "plant-blocked", "cell-blocked"):
            for r in range(10):
                cv = StratifiedKFold(5, shuffle=True, random_state=r).split(Z, y) if sch == "random" else SpatialBlockSplitter(5, seed=r).split(y, plot_id=(m.plant if sch[0] == "p" else m.cell).to_numpy())
                p = np.full(len(y), -1)
                for tr, te in cv: p[te] = clf().fit(Z[tr], y[tr]).predict(Z[te])
                rows.append(dict(features=nm, scheme=sch, rep=r, bal_acc=balanced_accuracy_score(y, p)))
    r = pd.DataFrame(rows); q = r.groupby(["features", "scheme"]).bal_acc.agg(["mean", "std"]).reset_index(); q["n"], q["species"], q["cells"] = len(y), len(np.unique(y)), m.cell.nunique()
    q.to_csv(TABLES / "spatial_montesinho.csv", index=False); print(q.round(3).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
