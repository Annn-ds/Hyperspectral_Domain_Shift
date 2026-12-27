"""DL1 MixStyle-ResNet1D-Lite and DL2 DI-SpectralFormer-Lite. Input (B, 3, 328):
reflectance, SG first derivative and local continuum depth on the clean 5-nm grid."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_physics import SEGMENTS

BIN_WL = [a + 5 * i + 2 for a, b in SEGMENTS for i in range((b - a + 1) // 5)]
TOKENS = [(400, 599), (600, 699), (700, 729), (730, 1100), (1101, 1355), (1481, 1790), (2022, 2396)]


class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(i, o, 7, stride, 3), nn.Conv1d(o, o, 7, 1, 3)
        self.n1, self.n2 = nn.GroupNorm(4, o), nn.GroupNorm(4, o)
        self.sc = nn.Conv1d(i, o, 1, stride)

    def forward(self, x):
        h = F.relu(self.n1(self.c1(x)))
        return F.relu(self.n2(self.c2(h)) + self.sc(x))


def mixstyle(h, w):
    """Mix channel mean/std with a random *training* sample (Zhou et al. 2021), Beta(0.1, 0.1),
    applied to half of the samples. w: training weights; other samples are never a style source."""
    B = len(h)
    mu, sd = h.mean(-1, keepdim=True), h.std(-1, keepdim=True) + 1e-5
    # Gumbel draw of a partner index among samples with w > 0
    g = -torch.log(-torch.log(torch.rand(B, B, device=h.device).clamp(1e-6, 1 - 1e-6)))
    j = (g + torch.where(w > 0, 0.0, -1e9)[None]).argmax(1)
    # Beta(0.1,0.1) is close to a coin flip between ~0 and ~1: inverse-CDF approximation
    u = torch.rand(B, 1, 1, device=h.device)
    lam = torch.where(u < 0.5, 0.5 * (2 * u) ** 10, 1 - 0.5 * (2 * (1 - u)) ** 10)
    lam = torch.where(torch.rand(B, 1, 1, device=h.device) < 0.5, torch.ones_like(lam), lam)
    m2, s2 = mu[j].detach(), sd[j].detach()
    return (h - mu) / sd * (lam * sd + (1 - lam) * s2) + lam * mu + (1 - lam) * m2


class MixStyleResNet1DLite(nn.Module):
    n_gates = max_share = 0
    tune = ("out.weight", "out.bias", "b3.c2.weight", "b3.c2.bias")
    uses_w = True

    def __init__(self, w=12):
        super().__init__()
        self.stem, self.ns = nn.Conv1d(3, w, 7, 2, 3), nn.GroupNorm(4, w)
        self.b1, self.b2, self.b3 = Block(w, w, 1), Block(w, 16, 2), Block(16, 28, 2)
        self.out = nn.Linear(28, 1)

    def forward(self, x, train=False, w=None):
        h = self.b1(F.relu(self.ns(self.stem(x))))
        h = mixstyle(h, w) if train else h
        h = self.b2(h)
        h = mixstyle(h, w) if train else h
        z = self.b3(h).mean(-1)
        return self.out(F.dropout(z, 0.3, train))[:, 0], z


class Attn(nn.Module):
    def __init__(self, d, heads=4, mlp=52):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, mlp), nn.Linear(mlp, d)

    def forward(self, x, train):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-1, -2) / (d // self.h) ** 0.5, -1)
        x = x + F.dropout(self.o((a @ v).transpose(1, 2).reshape(B, T, d)), 0.1, train)
        return x + F.dropout(self.f2(F.gelu(self.f1(self.n2(x)))), 0.1, train)


class DISpectralFormerLite(nn.Module):
    """7 physiological-region tokens -> 2 transformer layers with a cross-layer (CAF) fusion."""
    n_gates = max_share = 0
    tune = ("out.weight", "out.bias", "l2.f2.weight", "l2.f2.bias")
    uses_supcon = True

    def __init__(self, d=32, m=8):
        super().__init__()
        self.m = m
        # fixed pooling matrix: each token region -> m sub-bins
        P = torch.zeros(7 * m, len(BIN_WL))
        for t, (a, b) in enumerate(TOKENS):
            ix = [i for i, w in enumerate(BIN_WL) if a <= w <= b]
            for k in range(m):
                lo, hi = k * len(ix) // m, max((k + 1) * len(ix) // m, k * len(ix) // m + 1)
                for i in ix[lo:hi]:
                    P[t * m + k, i] = 1 / len(ix[lo:hi])
        self.register_buffer("P", P)
        self.emb = nn.Linear(3 * m, d)
        self.cls, self.pos = nn.Parameter(torch.zeros(1, 1, d)), nn.Parameter(torch.randn(1, 8, d) * 0.02)
        self.l1, self.l2, self.norm = Attn(d), Attn(d), nn.LayerNorm(d)
        self.caf = nn.Linear(2 * d, d // 2)
        self.caf2 = nn.Linear(d // 2, d)
        self.out = nn.Linear(d, 1)

    def forward(self, x, train=False):
        B = x.shape[0]
        t = (x @ self.P.T).reshape(B, 3, 7, self.m).transpose(1, 2).reshape(B, 7, -1)
        h0 = torch.cat([self.cls.expand(B, -1, -1), self.emb(t)], 1) + self.pos
        h1 = self.l1(h0, train)
        h1 = h1 + self.caf2(F.gelu(self.caf(torch.cat([h0, h1], -1))))
        z = self.norm(self.l2(h1, train)[:, 0])
        return self.out(F.dropout(z, 0.2, train))[:, 0], z
