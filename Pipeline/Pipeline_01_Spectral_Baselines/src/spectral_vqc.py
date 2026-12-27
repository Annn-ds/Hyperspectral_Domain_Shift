"""P4 — Spectral-Sequence Re-uploading VQC, adapted to the Orobanche ASD point spectra.

Adapted from `spectral_vqc_benchmark.py` (17-class, 270-band VNIR UAV pixels, plot-wise split).
Changes for this dataset:
  * Input: ASD reflectance 350-2500 nm @1 nm -> 2-channel preprocessing (SG smooth, SG 1st deriv,
    each row-wise SNV), SG window 25 nm, crop 400-2400 nm, 5 nm bins -> (2, 400).
  * Tokenizer: T = 10 spectral windows of 200 nm (400-600, 600-800 ... 2200-2400 nm).
  * Binary task (healthy / parasitized), 2-class cosine head.
  * Evaluated with the shared protocols of run_baselines.py (within / pooled / logo) instead of
    plot-wise CV; the classical and 1D-DL baselines of the original script are already covered by
    P1-P3, so only the VQC ablation (reup 0/1/2) and the ParamMatched-MLP control are kept.
  * FIX: the original picked the epoch with the best macro-F1 *on the test fold* (test-set
    selection). Here a fixed epoch budget is trained and the final model is evaluated.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

try:
    import pennylane as qml
    HAS_PENNYLANE = True
except ImportError:  # pragma: no cover
    HAS_PENNYLANE = False

N_WINDOWS = 10
N_QUBITS = 6


# ----------------------------------------------------------------------------- preprocessing
class SG2ChannelPreproc(BaseEstimator, TransformerMixin):
    """Stateless: [SNV(SG smooth), SNV(SG d1)] per spectrum, cropped + binned, flattened to (N, 2*B)."""

    def __init__(self, wl, sg_window=25, sg_poly=2, wl_min=400, wl_max=2400, bin_nm=5):
        self.wl = wl
        self.sg_window = sg_window
        self.sg_poly = sg_poly
        self.wl_min = wl_min
        self.wl_max = wl_max
        self.bin_nm = bin_nm

    def fit(self, X, y=None):
        return self

    def _crop_bin(self, X):
        wl = np.asarray(self.wl)
        X = X[:, (wl >= self.wl_min) & (wl <= self.wl_max)]
        if self.bin_nm > 1:
            n = X.shape[1] // self.bin_nm
            X = X[:, : n * self.bin_nm].reshape(len(X), n, self.bin_nm).mean(2)
        return X

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        chans = []
        for d in (0, 1):
            c = self._crop_bin(savgol_filter(X, self.sg_window, self.sg_poly, deriv=d, axis=1))
            c = (c - c.mean(1, keepdims=True)) / (c.std(1, keepdims=True) + 1e-6)
            chans.append(c)
        return np.concatenate(chans, axis=1).astype(np.float32)


# ----------------------------------------------------------------------------- models
class CosineHead(nn.Module):
    def __init__(self, in_dim, n_classes, init_scale=12.0):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(n_classes, in_dim) * 0.1)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, feat):
        return self.scale * F.normalize(feat, dim=-1) @ F.normalize(self.prototypes, dim=-1).t()


class SpectralWindowTokenizer(nn.Module):
    """Depthwise conv over the 2 channels -> n_qubits features -> average pool into T windows.

    With 400 bands (400-2400 nm, 5 nm) and T = 10, each token covers 200 nm:
      W0 400-600 blue/green   W1 600-800 red + red edge   W2 800-1000 NIR   W3 1000-1200 NIR
      W4 1200-1400 NIR/water  W5 1400-1600 water/SWIR1    W6 1600-1800 SWIR1
      W7 1800-2000 water 1.9  W8 2000-2200 SWIR2          W9 2200-2400 SWIR2 (cellulose/protein)
    """

    def __init__(self, n_bands, n_windows, n_qubits):
        super().__init__()
        self.pool = (nn.AvgPool1d(n_bands // n_windows) if n_bands % n_windows == 0
                     else nn.AdaptiveAvgPool1d(n_windows))
        self.conv = nn.Sequential(nn.Conv1d(2, 12, 7, padding=3, groups=2),
                                  nn.Conv1d(12, n_qubits, 1), nn.GELU())
        self.norm = nn.LayerNorm(n_qubits)

    def forward(self, x):
        return torch.tanh(self.norm(self.pool(self.conv(x)).permute(0, 2, 1)))  # (B, T, Q)


class ParamMatchedMLP(nn.Module):
    """Control: same tokenizer + head as the VQC, quantum circuit replaced by a small MLP."""

    def __init__(self, n_bands, n_classes=2, n_windows=N_WINDOWS, n_qubits=N_QUBITS):
        super().__init__()
        self.tokenizer = SpectralWindowTokenizer(n_bands, n_windows, n_qubits)
        d = 2 * n_qubits
        self.core = nn.Sequential(nn.Flatten(), nn.Linear(n_windows * n_qubits, d), nn.Tanh(),
                                  nn.Linear(d, d), nn.Tanh())
        self.head = CosineHead(d, n_classes)

    def forward(self, x):
        return self.head(self.core(self.tokenizer(x)))


class SpectralSequenceVQC(nn.Module):
    """Re-uploading VQC over the T spectral tokens (unchanged circuit from the original script).

    reup = 0: tokens compressed to one (2, Q) encoding, uploaded once, then T variational layers.
    reup = k >= 1: k passes over the T windows (even pass 400->2400 nm, odd pass reversed),
                   each window = RY/RZ upload + variational RY/RZ + ring CNOT; depth k*T.
    Readout: <Z_i>, <X_i> for i < Q -> 2Q features -> cosine head.
    """

    def __init__(self, n_bands, n_classes=2, n_windows=N_WINDOWS, n_qubits=N_QUBITS, n_reuploads=1,
                 q_device="default.qubit"):
        super().__init__()
        if not HAS_PENNYLANE:
            raise ImportError("pip install pennylane")
        self.n_qubits, self.n_reuploads = n_qubits, n_reuploads
        self.tokenizer = SpectralWindowTokenizer(n_bands, n_windows, n_qubits)
        if n_reuploads == 0:
            self.single_shot_proj = nn.Linear(n_windows * n_qubits, 2 * n_qubits)
            n_layers = n_windows
            self.enc_scale = nn.Parameter(torch.ones(2, n_qubits) * 0.5)
        else:
            self.single_shot_proj = None
            n_layers = n_reuploads * n_windows
            self.enc_scale = nn.Parameter(torch.ones(n_reuploads, n_windows, n_qubits) * 0.5)
        self.var_weights = nn.Parameter(torch.randn(n_layers, n_qubits, 2) * 0.05)
        dev = qml.device(q_device, wires=n_qubits)
        Q, T = n_qubits, n_windows

        def readout():
            return [qml.expval(qml.PauliZ(i)) for i in range(Q)] + [qml.expval(qml.PauliX(i)) for i in range(Q)]

        if n_reuploads == 0:
            @qml.qnode(dev, interface="torch", diff_method="backprop")
            def circuit(enc, enc_scale, w):
                for i in range(Q):
                    qml.RY(torch.pi * enc_scale[0, i] * enc[:, 0, i], wires=i)
                    qml.RZ(torch.pi * enc_scale[1, i] * enc[:, 1, i], wires=i)
                for layer in range(n_layers):
                    for i in range(Q):
                        qml.RY(w[layer, i, 0], wires=i)
                        qml.RZ(w[layer, i, 1], wires=i)
                    s = 1 if layer % 2 == 0 else -1
                    for i in range(Q):
                        qml.CNOT(wires=[i, (i + s) % Q])
                return readout()
        else:
            @qml.qnode(dev, interface="torch", diff_method="backprop")
            def circuit(tok, enc_scale, w):
                layer = 0
                for r in range(n_reuploads):
                    for t in (range(T) if r % 2 == 0 else range(T - 1, -1, -1)):
                        for i in range(Q):
                            a = torch.pi * enc_scale[r, t, i] * tok[:, t, i]
                            qml.RY(a, wires=i)
                            qml.RZ(0.5 * a, wires=i)
                        for i in range(Q):
                            qml.RY(w[layer, i, 0], wires=i)
                            qml.RZ(w[layer, i, 1], wires=i)
                        s = 1 if layer % 2 == 0 else -1
                        for i in range(Q):
                            qml.CNOT(wires=[i, (i + s) % Q])
                        layer += 1
                return readout()
        self.circuit = circuit
        self.head = CosineHead(2 * n_qubits, n_classes)

    def count_quantum_params(self):
        return self.enc_scale.numel() + self.var_weights.numel()

    def forward(self, x):
        tok = self.tokenizer(x)
        if self.n_reuploads == 0:
            enc = torch.tanh(self.single_shot_proj(tok.reshape(len(tok), -1))).reshape(-1, 2, self.n_qubits)
            out = self.circuit(enc, self.enc_scale, self.var_weights)
        else:
            out = self.circuit(tok, self.enc_scale, self.var_weights)
        return self.head(torch.stack([o.reshape(-1) for o in out], -1).float())


P4_MODELS = {
    "vqc_reup0": lambda nb: SpectralSequenceVQC(nb, n_reuploads=0),
    "vqc_reup1": lambda nb: SpectralSequenceVQC(nb, n_reuploads=1),
    "vqc_reup2": lambda nb: SpectralSequenceVQC(nb, n_reuploads=2),
    "pm_mlp": lambda nb: ParamMatchedMLP(nb),
}


# ----------------------------------------------------------------------------- sklearn wrapper
class VQCClassifier(BaseEstimator, ClassifierMixin):
    """Fixed-epoch training (AdamW + cosine LR, class-weighted CE with label smoothing 0.05, grad clip 2),
    as in the original script, but WITHOUT selecting the epoch on the test fold."""

    def __init__(self, arch="vqc_reup1", epochs=60, lr=3e-3, weight_decay=1e-4, batch_size=16,
                 seed=0, device="cpu"):
        self.arch = arch
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.seed = seed
        self.device = device

    def _to3d(self, X):
        X = np.asarray(X, np.float32)
        return torch.tensor(X.reshape(len(X), 2, -1), device=self.device)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.classes_ = np.unique(y)
        Xt = self._to3d(X)
        yt = torch.tensor(np.asarray(y), dtype=torch.long, device=self.device)
        self.model_ = P4_MODELS[self.arch](Xt.shape[2]).to(self.device)
        counts = np.bincount(np.asarray(y), minlength=2).astype(np.float32)
        w = counts.sum() / (2 * np.maximum(counts, 1))
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), device=self.device), label_smoothing=0.05)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs, eta_min=self.lr * 0.05)
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self.losses_ = []
        for _ in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(len(Xt), generator=gen).to(self.device)
            tot = 0.0
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                loss = crit(self.model_(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 2.0)
                opt.step()
                tot += loss.item() * len(idx)
            sched.step()
            self.losses_.append(tot / len(Xt))
        self.model_.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        return F.softmax(self.model_(self._to3d(X)), 1).cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
