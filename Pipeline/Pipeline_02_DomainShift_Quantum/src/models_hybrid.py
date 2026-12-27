"""H1 Dressed-QNN, its parameter-matched classical control PM-MLP, and the H2 trainable embedding."""
import torch
import torch.nn as nn

import qsim as Q
from models_quantum import reup_circuit

N_SPEC = 59  # equal-width bins of the clean d1 spectrum; 59 + 8 signatures = 67 inputs


class Encoder(nn.Module):
    """67 -> 6: 408 + 12 (LayerNorm) = 420 parameters."""

    def __init__(self):
        super().__init__()
        self.lin, self.norm = nn.Linear(N_SPEC + 8, 6), nn.LayerNorm(6)

    def forward(self, x, train):
        h = nn.functional.gelu(self.norm(self.lin(x)))
        return torch.tanh(nn.functional.dropout(h, 0.3, train))


class CosHead2(nn.Module):
    """Two 12-d prototypes (24 parameters), fixed scale 4."""

    def __init__(self, d=12):
        super().__init__()
        self.p = nn.Parameter(torch.randn(2, d) * 0.3)

    def forward(self, z):
        l = 4 * nn.functional.normalize(z, dim=-1, eps=1e-6) @ nn.functional.normalize(self.p, dim=-1, eps=1e-6).T
        return l[:, 1] - l[:, 0]


class DressedQNN(nn.Module):
    n_gates, max_share = 36, 1
    tune = ("th", "head.p")

    def __init__(self):
        super().__init__()
        self.enc, self.head = Encoder(), CosHead2()
        self.a, self.b = nn.Parameter(torch.ones(6) * 1.5), nn.Parameter(torch.zeros(6))
        self.th = nn.Parameter(torch.randn(2, 6, 2) * 0.3)

    def forward(self, x, train=False):
        h = self.enc(x, train)
        z = reup_circuit([h, h], self.a, self.b, self.th)
        return self.head(z), z


class PMMLP(nn.Module):
    """Same encoder and head; the 36-parameter circuit is replaced by a 36-weight two-layer MLP
    (3 groups with a channel shuffle, so the width stays 6 -> 6 -> 12)."""
    n_gates, max_share = 0, 0
    tune = ("w1", "w2", "head.p")

    def __init__(self):
        super().__init__()
        self.enc, self.head = Encoder(), CosHead2()
        self.w1 = nn.Parameter(torch.randn(3, 2, 2) * 0.7)
        self.w2 = nn.Parameter(torch.randn(3, 2, 4) * 0.7)

    def forward(self, x, train=False):
        h = self.enc(x, train) * 1.5
        h = torch.tanh(torch.einsum("bgi,gij->bgj", h.reshape(-1, 3, 2), self.w1))
        h = h.transpose(1, 2).reshape(-1, 3, 2)
        z = torch.tanh(torch.einsum("bgi,gij->bgj", h, self.w2)).flatten(1)
        return self.head(z), z


class QKAEmbed(nn.Module):
    """6 di-PLS scores -> 18 one-qubit Paulis; 24 rotations + 12 scales + 6 offsets = 42."""
    n_gates, max_share = 24, 1

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.ones(2, 6) * 0.5)
        self.b = nn.Parameter(torch.zeros(6))
        self.th = nn.Parameter(torch.randn(2, 6, 2) * 0.3)

    def forward(self, x, train=False):
        n = 6
        s = Q.zero_state(len(x), n, x.device)
        for l in range(2):
            for q in range(n):
                s = Q.ry(s, self.a[l, q] * x[:, q] + self.b[q], q, n)
                s = Q.ry(Q.rz(s, self.th[l, q, 0], q, n), self.th[l, q, 1], q, n)
            for q in range(n):
                s = Q.cnot(s, q, (q + 1) % n, n)
        z = Q.expval(s, n)
        return z[:, 0], z
