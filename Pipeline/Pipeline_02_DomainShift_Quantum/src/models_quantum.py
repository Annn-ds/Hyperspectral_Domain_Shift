"""Q1 PQK feature map, Q2 DR-VQC, Q3 Spectral-QCNN. Inputs are the 8 signatures, standardised."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import qsim as Q

EDGES = [(i, i + 1) for i in range(7)] + [(1, 6), (2, 7)]  # wavelength chain + red-edge<->SWIR bridges


@torch.no_grad()
def pqk_features(X, alpha=0.5, reps=1):
    """24 one-qubit Pauli expectations of an IQP-like embedding (no trainable gates)."""
    x = torch.as_tensor(np.asarray(X), dtype=torch.float32) * alpha
    n = x.shape[1]
    s = Q.zero_state(len(x), n, x.device)
    for _ in range(reps):
        for k in range(n):
            s = Q.rx(Q.ry(s, x[:, k], k, n), x[:, k], k, n)
        for i, j in EDGES:
            if j < n:
                s = Q.rzz(s, 2 * x[:, i] * x[:, j], i, j, n)  # exp(-i x_i x_j Z Z)
    return Q.expval(s, n).numpy().astype(float)


def sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)


def geometric_difference(KC, KQ, lam=1e-3):
    """g(C->Q) of Huang et al. 2021, both kernels scaled to trace N; compare with sqrt(N)."""
    N = len(KC)
    KC, KQ = KC * N / np.trace(KC), KQ * N / np.trace(KQ)
    w, V = np.linalg.eigh(KQ)
    r = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    return float(np.sqrt(np.linalg.eigvalsh(r @ np.linalg.solve(KC + lam * np.eye(N), r)).max()))


class CosHead1(nn.Module):
    """One prototype + scale: logit = scale * cos(z, p). d + 1 parameters."""

    def __init__(self, d):
        super().__init__()
        self.p, self.scale = nn.Parameter(torch.randn(d) * 0.3), nn.Parameter(torch.tensor(4.0))

    def forward(self, z):
        return self.scale * F.normalize(z, dim=-1, eps=1e-6) @ F.normalize(self.p, dim=0, eps=1e-6)


def reup_circuit(x_layers, a, b, th):
    """x_layers: list of (B, 6); a, b: (6,) shared encoding scale/offset; th: (L, 6, 2)."""
    n = 6
    s = Q.zero_state(len(x_layers[0]), n, x_layers[0].device)
    for l, x in enumerate(x_layers):
        for q in range(n):
            s = Q.ry(s, a[q] * x[:, q] + b[q], q, n)
            s = Q.ry(Q.rz(s, th[l, q, 0], q, n), th[l, q, 1], q, n)
        for q in range(n):
            s = Q.cnot(s, q, (q + 1) % n, n)
    return Q.expval(s, n, "ZX")


class DRVQC(nn.Module):
    """6 qubits, 2 re-uploads; upload 1 carries f1-f6, upload 2 carries f3-f8.
    36 circuit parameters (12 encoding + 24 rotations) + 13 head = 49."""
    n_gates, max_share = 36, 1
    tune = ("th", "head.p", "head.scale")

    def __init__(self, d=8):
        super().__init__()
        self.a, self.b = nn.Parameter(torch.ones(6) * 0.8), nn.Parameter(torch.zeros(6))
        self.th = nn.Parameter(torch.randn(2, 6, 2) * 0.3)
        self.head = CosHead1(12)

    def forward(self, x, train=False):
        z = reup_circuit([x[:, :6], x[:, -6:]], self.a, self.b, self.th)
        return self.head(z), z


class SpectralQCNN(nn.Module):
    """8->4->2->1 tree in wavelength order; one shared 13-angle block (10 conv + 3 controlled
    pooling) per level. 39 circuit angles + 4 axis-wise input scales + scale + bias = 45."""
    n_gates, max_share = 39, 4
    tune = ("th", "scale", "bias")
    AXIS = [0, 1, 1, 2, 2, 2, 3, 3]  # VIS, RE, RE, NIR, NIR, NIR, SWIR, SWIR

    def __init__(self, d=8):
        super().__init__()
        self.ax = nn.Parameter(torch.ones(4) * 0.8)
        self.th = nn.Parameter(torch.randn(3, 13) * 0.3)
        self.scale, self.bias = nn.Parameter(torch.tensor(4.0)), nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def block(t, device):
        """The 13-angle block as one 4x4 unitary (columns = images of the basis states)."""
        s = torch.eye(4, dtype=torch.complex64, device=device)
        s = Q.rz(Q.ry(s, t[0], 0, 2), t[1], 0, 2)
        s = Q.rz(Q.ry(s, t[2], 1, 2), t[3], 1, 2)
        s = Q.cnot(s, 0, 1, 2)
        s = Q.rz(Q.ry(s, t[4], 0, 2), t[5], 0, 2)
        s = Q.rz(Q.ry(s, t[6], 1, 2), t[7], 1, 2)
        s = Q.cnot(s, 1, 0, 2)
        s = Q.ry(Q.ry(s, t[8], 0, 2), t[9], 1, 2)
        for g, i in ((Q.rz, 10), (Q.rx, 11), (Q.ry, 12)):
            s = Q.controlled(g, s, t[i], 1, 0, 2)
        return s.T

    def forward(self, x, train=False):
        n = 8
        s = Q.zero_state(len(x), n, x.device)
        for q in range(n):
            s = Q.ry(s, self.ax[self.AXIS[q]] * x[:, q] + math.pi / 2, q, n)
        act = list(range(n))
        for l in range(3):
            U = self.block(self.th[l], x.device)
            for a, b in zip(act[::2], act[1::2]):       # b is discarded after its controlled pooling
                s = Q.apply_2q(s, U, a, b, n)
            act = act[::2]
        z = Q.expval(s, n, "ZXY", [0])
        return self.scale * z[:, 0] + self.bias, z
