"""Classical baselines. Each entry: (estimator, param_grid or None). Grids are searched in inner CV."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class PLSDA(BaseEstimator, ClassifierMixin):
    """PLS-DA: PLS regression on the 0/1 label, threshold 0.5 (as in the dataset paper)."""

    def __init__(self, n_components=2, scale=True):
        self.n_components = n_components
        self.scale = scale

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        k = min(self.n_components, X.shape[0] - 1, X.shape[1])
        self.pls_ = PLSRegression(n_components=k, scale=self.scale).fit(X, y.astype(float))
        return self

    def decision_function(self, X):
        return self.pls_.predict(X).ravel() - 0.5

    def predict_proba(self, X):
        p = np.clip(self.pls_.predict(X).ravel(), 0, 1)
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def vip_scores(pls: PLSRegression):
    """Variable Importance in Projection for a fitted PLSRegression (single response)."""
    t, w, q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
    p = w.shape[0]
    ss = (q ** 2).ravel() * (t ** 2).sum(0)
    wn = w / np.linalg.norm(w, axis=0, keepdims=True)
    return np.sqrt(p * (wn ** 2 @ ss) / ss.sum())


def get_classic_models(seed=0):
    sc = StandardScaler
    return {
        "plsda": (PLSDA(), {"n_components": list(range(1, 11))}),
        "svm_rbf": (
            Pipeline([("sc", sc()), ("clf", SVC(kernel="rbf"))]),
            {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 1e-3, 1e-4]},
        ),
        "logreg_en": (
            Pipeline([("sc", sc()), ("clf", LogisticRegression(
                penalty="elasticnet", solver="saga", max_iter=5000, random_state=seed))]),
            {"clf__C": [0.01, 0.1, 1], "clf__l1_ratio": [0.2, 0.8]},
        ),
        "pca_lda": (
            Pipeline([("sc", sc()), ("pca", PCA()), ("clf", LinearDiscriminantAnalysis())]),
            {"pca__n_components": [2, 5, 10]},
        ),
        "knn": (
            Pipeline([("sc", sc()), ("pca", PCA(n_components=10)), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [1, 3, 5]},
        ),
        "rf": (RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=-1,
                                      random_state=seed), None),
        "lgbm": (LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=7,
                                min_child_samples=3, colsample_bytree=0.3, subsample=0.8,
                                subsample_freq=1, random_state=seed, verbose=-1), None),
    }
