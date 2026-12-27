"""Evaluation protocols and metrics."""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

DOMAIN_SPLITS = {
    "GH->Field": (lambda m: m.domain == "GH", lambda m: m.domain == "Field"),
    "Field->GH": (lambda m: m.domain == "Field", lambda m: m.domain == "GH"),
    "2024->2025": (lambda m: m.year == 2024, lambda m: m.year == 2025),
    "2025->2024": (lambda m: m.year == 2025, lambda m: m.year == 2024),
}


def make_splits(meta, protocol, n_folds=5, n_repeats=10, seed=0):
    """Yield (split_name, fold_id, train_idx, test_idx)."""
    y = meta["y"].to_numpy()
    if protocol == "within":
        for g in meta["group"].unique():
            idx = np.flatnonzero(meta["group"].to_numpy() == g)
            cv = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed)
            for k, (tr, te) in enumerate(cv.split(idx, y[idx])):
                yield g, k, idx[tr], idx[te]
    elif protocol == "within_loo":
        for g in meta["group"].unique():
            idx = np.flatnonzero(meta["group"].to_numpy() == g)
            for k, i in enumerate(idx):
                yield g, k, idx[idx != i], np.array([i])
    elif protocol == "pooled":
        strat = meta["group"].astype(str) + "_" + meta["y"].astype(str)
        cv = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), strat)):
            yield "pooled", k, tr, te
    elif protocol == "logo":
        for g in meta["group"].unique():
            te = meta["group"].to_numpy() == g
            yield f"test={g}", 0, np.flatnonzero(~te), np.flatnonzero(te)
        for name, (ftr, fte) in DOMAIN_SPLITS.items():
            yield name, 0, np.flatnonzero(ftr(meta).to_numpy()), np.flatnonzero(fte(meta).to_numpy())
    else:
        raise ValueError(protocol)


def _score(est, X):
    if hasattr(est, "predict_proba"):
        try:
            return est.predict_proba(X)[:, 1]
        except AttributeError:  # e.g. SVC without probability
            pass
    return est.decision_function(X)


def fit_predict(est, grid, Xtr, ytr, Xte, seed=0):
    """Fit (with inner-CV grid search if grid is given) and return (pred, score, best_params)."""
    if grid:
        n_inner = int(min(5, np.bincount(ytr).min()))
        inner = StratifiedKFold(n_inner, shuffle=True, random_state=seed)
        gs = GridSearchCV(clone(est), grid, cv=inner, scoring="accuracy", n_jobs=-1, refit=True)
        gs.fit(Xtr, ytr)
        model, params = gs.best_estimator_, gs.best_params_
    else:
        model, params = clone(est).fit(Xtr, ytr), {}
    return model.predict(Xte), _score(model, Xte), params, model


def metrics(y, pred, score):
    out = {
        "acc": accuracy_score(y, pred),
        "bal_acc": balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
    }
    out["auc"] = roc_auc_score(y, score) if len(np.unique(y)) > 1 else np.nan
    return out
