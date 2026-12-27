"""Stateless spectral preprocessing (no fitted state -> no leakage across folds).

Order: [SNV] -> [Savitzky-Golay derivative on full 350-2500 range] -> crop -> [bin].
Derivative is taken before cropping to avoid SG edge effects inside the kept range.
"""
import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin

PREPROCS = {
    # name: (snv, deriv)
    "raw": (False, 0),
    "d1": (False, 1),
    "snv": (True, 0),
    "snv_d1": (True, 1),
}


class SpectralPreproc(BaseEstimator, TransformerMixin):
    def __init__(self, wl, snv=False, deriv=0, sg_window=15, sg_poly=2,
                 wl_min=400, wl_max=2400, bin_nm=1):
        self.wl = wl
        self.snv = snv
        self.deriv = deriv
        self.sg_window = sg_window
        self.sg_poly = sg_poly
        self.wl_min = wl_min
        self.wl_max = wl_max
        self.bin_nm = bin_nm

    def fit(self, X, y=None):
        return self

    def out_wavelengths(self):
        wl = np.asarray(self.wl)
        wl = wl[(wl >= self.wl_min) & (wl <= self.wl_max)]
        if self.bin_nm > 1:
            n = len(wl) // self.bin_nm
            wl = wl[: n * self.bin_nm].reshape(n, self.bin_nm).mean(1)
        return wl

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.snv:
            X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
        if self.deriv:
            X = savgol_filter(X, self.sg_window, self.sg_poly, deriv=self.deriv, axis=1)
        wl = np.asarray(self.wl)
        X = X[:, (wl >= self.wl_min) & (wl <= self.wl_max)]
        if self.bin_nm > 1:
            n = X.shape[1] // self.bin_nm
            X = X[:, : n * self.bin_nm].reshape(len(X), n, self.bin_nm).mean(2)
        return X.astype(np.float32)


def make_preproc(name, wl, bin_nm=1):
    snv, deriv = PREPROCS[name]
    return SpectralPreproc(wl, snv=snv, deriv=deriv, bin_nm=bin_nm)
