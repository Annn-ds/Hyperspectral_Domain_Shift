"""CPU / tabular models of the arena. Job dict: tr, ev, tgt (unlabelled target rows, Mode B), v (their weights)."""
import base
import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from chemometrics_ortho import PORTO, SPORT, dop_dirs, epo_dirs, project_out
from data_and_splits import inner_splits
from models_ml import _auc, dipls_fit
from prevalence_uda import dev_risk, density_ratio, fix_scale, sig, uot_map

LAMS, TAUS = (0, 1, 10, 100, 1000), (0.1, 1.0, 10.0)
logl = lambda y, s: np.logaddexp(0, s) - y * s


def _lr(X, y, C=1.0):
    return LogisticRegression(C=C, max_iter=2000).fit(X, y)


# ------------------------------------------------------------------ C1 EPO / di-PLS-DA v3
def run_dipls3(X, y, dom, job, epo=True, lam_rule="dev", A=8):
    """lam_rule for one labelled source domain: 'dev' (label-free target risk) or '1se' (P02's rule)."""
    tr, tgt = job["tr"], job.get("tgt")
    nd = len(np.unique(dom[tr]))
    single = nd == 1
    lams = LAMS if (tgt is not None or not single) else (0,)
    best = None
    for r in (range(0, nd) if epo and nd > 1 else (0,)):
        au = np.zeros((len(lams), A))
        ri, sp = np.zeros((len(lams), A)), inner_splits(y[tr], dom[tr])
        for a, b in sp:
            a, b = tr[a], tr[b]
            V = epo_dirs(X[a], y[a], dom[a], r)
            t = None if tgt is None else (tgt if single else b)
            Xa, Xb, Xt = project_out(X[a], V), project_out(X[b], V), None if t is None else project_out(X[t], V)
            for i, l in enumerate(lams):
                f = dipls_fit(Xa, y[a], dom[a], Xt, l, A)
                Sb, P = f(Xb)
                if tgt is not None and single:      # validation rows are source rows: undo target centring
                    Sa, Pa = f(Xa)
                    P = P - Pa.mean(0) + y[a].mean()
                    w = density_ratio((Sb - Sa.mean(0))[:, :3], f(Xt)[0][:, :3])[0]
                P = np.pad(P, ((0, 0), (0, A - P.shape[1])), "edge")
                for k in range(A):
                    au[i, k] += _auc(y[b], P[:, k]) / len(sp)
                    if tgt is not None and single:
                        ri[i, k] += dev_risk(logl(y[b], 4 * (P[:, k] - .5)), w) / len(sp)
        if tgt is not None and single:
            k = int(au[0].argmax())
            if lam_rule == "dev":
                i = int(ri[:, k].argmin())
            else:
                i = max(j for j in range(len(lams)) if au[j, k] >= au[:, k].max() - .05)
            sc = au[i, k]
        else:
            i, k = np.unravel_index(au.argmax(), au.shape)
            sc = au[i, k]
        if best is None or sc > best[0] + 1e-9:
            best = (sc, r, int(i), int(k))
    _, r, i, k = best
    V = epo_dirs(X[tr], y[tr], dom[tr], r)
    f = dipls_fit(project_out(X[tr], V), y[tr], dom[tr], None if tgt is None else project_out(X[tgt], V), lams[i], k + 1)
    return 4 * (f(project_out(X[job["ev"]], V))[1][:, -1] - .5), dict(epo_r=r, lam=lams[i], A=k + 1)


def dop_pls(X, y, dom, tr, sh, ev, A, r):
    """Mode C for C1: remove the r leading (target standard - virtual standard) directions, refit PLS on
    the source, set the offset at the centre of the k target leaves."""
    V = dop_dirs(X[tr], y[tr], X[sh], y[sh], r)
    f = dipls_fit(project_out(X[tr], V), y[tr], dom[tr], None, 0, A)
    P = lambda i: f(project_out(X[i], V))[1][:, -1]
    return 4 * (P(ev) - P(sh).mean())


# ------------------------------------------------------------------ C2 SPORT / PORTO
def _blocks(B, dom, tr, rows, per_domain, tgt=None, v=None):
    """Column z-score, then unit block norm. Mode B: every domain by its own statistics."""
    out = []
    for X in B:
        Z = np.empty((len(rows), X.shape[1]))
        if per_domain:
            for d in np.unique(dom[rows]):
                m = dom[rows] == d
                ref = X[tr[dom[tr] == d]] if d in dom[tr] else X[tgt]
                Z[m] = (X[rows[m]] - ref.mean(0)) / (ref.std(0) + 1e-12)
        else:
            Z = (X[rows] - X[tr].mean(0)) / (X[tr].std(0) + 1e-12)
        out.append(np.clip(Z, -6, 6) / np.sqrt(X.shape[1]))
    return out


def run_sport(B, y, dom, job):
    tr, tgt = job["tr"], job.get("tgt")
    pd_ = tgt is not None
    sp = [(tr[a], tr[b]) for a, b in inner_splits(y[tr], dom[tr])]
    multi = len(np.unique(dom[tr])) > 1
    F = []
    for a, b in sp:             # with >= 2 sources the held-out source plays the unlabelled target
        r = np.r_[a, b]
        Z = _blocks(B, dom, a, r, pd_ and multi, b)
        F.append(([z[:len(a)] for z in Z], y[a], [z[len(a):] for z in Z], y[b]))
    cv = lambda mk: np.mean([_auc(yb, mk().fit(Za, ya).predict(Zb)) for Za, ya, Zb, yb in F])
    nc, cur = [0] * len(B), 0.5
    for i in range(len(B)):     # sequential choice of 0-3 components per block
        s = [cur] + [cv(lambda: SPORT(nc[:i] + [q] + [0] * (len(B) - i - 1))) for q in (1, 2, 3)]
        q = int(np.argmax(np.array(s) - 0.005 * np.arange(4)))
        nc[i], cur = q, s[q]
    if not any(nc):
        nc[0] = 1
    p = [cv(lambda: PORTO(a)) for a in (1, 2, 3)]
    m = PORTO(int(np.argmax(p)) + 1) if max(p) > cur + 0.005 else SPORT(nc)
    ev = job["ev"]
    Z = _blocks(B, dom, tr, np.r_[tr, ev], pd_, tgt)
    m.fit([z[:len(tr)] for z in Z], y[tr])
    s = m.predict([z[len(tr):] for z in Z])
    return 4 * (s - .5), dict(kind=type(m).__name__, nc=str(getattr(m, "nc", getattr(m, "a", None))))


# ------------------------------------------------------------------ UOT-aligned physical features
def uot_align(X, y, dom, job, balanced=False):
    """z-score without clipping; in Mode B map the sources by unbalanced OT. tau is chosen label-free by
    DEV with a logistic probe. Returns source rows, eval rows and the chosen tau."""
    tr, tgt = job["tr"], job.get("tgt")
    Zs, Ze = fix_scale(X[tr], X[job["ev"]])
    if tgt is None:
        return Zs, Ze, None
    Zt, v = fix_scale(X[tr], X[tgt])[1], job.get("v")
    if balanced:
        return uot_map(Zs, Zt, dom[tr], v, balanced=True)[0], Ze, np.inf
    best = None
    for tau in TAUS:
        M, _ = uot_map(Zs, Zt, dom[tr], v, tau=tau)
        w = density_ratio(M, Zt, v=v)[0]
        ls = np.empty(len(tr))
        from sklearn.model_selection import StratifiedKFold
        for a, b in StratifiedKFold(min(4, np.bincount(y[tr]).min()), shuffle=True, random_state=0).split(M, y[tr]):
            ls[b] = logl(y[tr][b], _lr(M[a], y[tr][a]).decision_function(M[b]))
        r = dev_risk(ls, w)
        if best is None or r < best[0]:
            best = (r, tau, M)
    return best[2], Ze, best[1]


def run_gp(X, y, dom, job):
    Zs, Ze, tau = uot_align(X, y, dom, job)
    k = ConstantKernel(4, (.1, 100)) * Matern(np.full(X.shape[1], 3.0), (.5, 50), nu=2.5)
    p = GaussianProcessClassifier(k, random_state=0).fit(Zs, y[job["tr"]]).predict_proba(Ze)[:, 1].clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)), dict(tau=tau)


_TAB = None


def run_tabpfn(X, y, dom, job):
    """TabPFN v2 (open weights; v2.5 is behind a licence gate). Context = source leaves with a domain
    index; the target gets its own index."""
    global _TAB
    if _TAB is None:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        _TAB = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda", n_estimators=4, random_state=0)
    sh = job.get("shots")
    Zs, Ze, tau = uot_align(X, y, dom, job)
    names = list(np.unique(dom))
    col = lambda i: np.array([names.index(d) for d in dom[i]], float)[:, None]
    A, b = np.hstack([Zs, col(job["tr"])]), y[job["tr"]]
    if sh is not None:
        A, b = np.vstack([A, np.hstack([fix_scale(X[job["tr"]], X[sh])[1], col(sh)])]), np.r_[b, y[sh]]
    p = _TAB.fit(A, b).predict_proba(np.hstack([Ze, col(job["ev"])]))[:, 1].astype(float).clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)), dict(tau=tau)
