"""Torch models of Pipeline 03 and their vmapped trainer (extends Pipeline 02's zero-weight design:
held-out samples have weight 0 in every loss and scaler)."""
import base
import zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, stack_module_state, vmap

import qsim as Q
from base import EXT, RUNS
from models_dl import BIN_WL, TOKENS, Attn, MixStyleResNet1DLite
from models_hybrid import CosHead2, DressedQNN, Encoder, PMMLP
from train_torch import DEV, coral_loss, standardise, supcon


class SpectralFormerV3(nn.Module):
    """P02's DI-SpectralFormer plus one PROSPECT token. Input (B, 3, 331): 328 clean 5-nm bins x
    (reflectance, d1, continuum depth); the last 3 columns hold the 7 traits (padded to 9)."""
    tune = ("out.weight", "out.bias", "l2.f2.weight", "l2.f2.bias")
    uses_supcon, uot = True, 0.1

    def __init__(self, d=32, m=8):
        super().__init__()
        self.m = m
        P = torch.zeros(7 * m, len(BIN_WL))
        for t, (a, b) in enumerate(TOKENS):
            ix = [i for i, w in enumerate(BIN_WL) if a <= w <= b]
            for k in range(m):
                lo, hi = k * len(ix) // m, max((k + 1) * len(ix) // m, k * len(ix) // m + 1)
                P[t * m + k, ix[lo:hi]] = 1 / len(ix[lo:hi])
        self.register_buffer("P", P)
        self.emb, self.phys = nn.Linear(3 * m, d), nn.Linear(9, d)
        self.cls, self.pos = nn.Parameter(torch.zeros(1, 1, d)), nn.Parameter(torch.randn(1, 9, d) * 0.02)
        self.l1, self.l2, self.norm = Attn(d), Attn(d), nn.LayerNorm(d)
        self.caf, self.caf2 = nn.Linear(2 * d, d // 2), nn.Linear(d // 2, d)
        self.out = nn.Linear(d, 1)

    def tokens(self, x):
        return (x[:, :, :328] @ self.P.T).reshape(len(x), 3, 7, self.m).transpose(1, 2).reshape(len(x), 7, -1)

    def body(self, h0, train):
        h1 = self.l1(h0, train)
        h1 = h1 + self.caf2(F.gelu(self.caf(torch.cat([h0, h1], -1))))
        return self.norm(self.l2(h1, train))

    def forward(self, x, train=False):
        B = len(x)
        h = torch.cat([self.cls.expand(B, -1, -1), self.emb(self.tokens(x)), self.phys(x[:, :, 328:].reshape(B, 9))[:, None]], 1) + self.pos
        z = self.body(h, train)[:, 0]
        return self.out(F.dropout(z, 0.2, train))[:, 0], z


class SpectralFormerScratch(SpectralFormerV3):
    pass


class PhysResNet(MixStyleResNet1DLite):
    uot = 0.0


class MPSNet(nn.Module):
    """Matrix product state classifier (Stoudenmire & Schwab 2016): 8 sites, bond 3, local map
    [cos(pi x/2), sin(pi x/2)], label tensor in the middle. 138 parameters."""
    tune = ("L",)
    uot = 0.1

    def __init__(self, n=8, chi=3):
        super().__init__()
        e = lambda a, b: (torch.eye(a, b)[:, None].repeat(1, 2, 1) + 0.1 * torch.randn(a, 2, b)) * 0.75
        self.first, self.last = nn.Parameter(torch.randn(2, chi) * 0.1 + 0.6), nn.Parameter(torch.randn(chi, 2) * 0.1 + 0.6)
        self.A = nn.Parameter(torch.stack([e(chi, chi) for _ in range(n - 2)]))
        self.L = nn.Parameter(torch.randn(chi, chi, 2) * 0.1)

    def forward(self, x, train=False):
        x = (x.clamp(-3, 3) + 3) / 6
        f = torch.stack([torch.cos(np.pi / 2 * x), torch.sin(np.pi / 2 * x)], -1)            # (B, 8, 2)
        l, r = f[:, 0] @ self.first, f[:, -1] @ self.last.T
        for k in range(3):
            l = torch.einsum("bi,bs,isj->bj", l, f[:, k + 1], self.A[k])
            r = torch.einsum("bj,bs,isj->bi", r, f[:, 6 - k], self.A[5 - k])
        l, r = F.normalize(l, dim=1, eps=1e-6), F.normalize(r, dim=1, eps=1e-6)              # keeps the scale bounded
        o = torch.einsum("bi,bj,ijc->bc", l, r, self.L) * 4
        return o[:, 1] - o[:, 0], torch.cat([l, r], 1)


# ------------------------------------------------ entanglement audit (all four have 480 parameters)
class SeparableDressedQNN(DressedQNN):
    """Same encoder, angles and head, CNOT ring removed: six independent qubits."""

    def forward(self, x, train=False):
        h, n = self.enc(x, train), 6
        s = Q.zero_state(len(h), n, h.device)
        for l in range(2):
            for q in range(n):
                s = Q.ry(s, self.a[q] * h[:, q] + self.b[q], q, n)
                s = Q.ry(Q.rz(s, self.th[l, q, 0], q, n), self.th[l, q, 1], q, n)
        e = Q.expval(s, n)                     # <X> (0-5), <Y>, <Z> of all qubits
        z = torch.cat([e[:, 12:18], e[:, :6]], 1)
        return self.head(z), z


class PMFourierMLP(nn.Module):
    """Classical bounded trigonometric layer [cos, sin](a h + b) and a 2x2 mixing per channel."""
    tune = ("M", "head.p")

    def __init__(self):
        super().__init__()
        self.enc, self.head = Encoder(), CosHead2()
        self.a, self.b = nn.Parameter(torch.ones(6) * 1.5), nn.Parameter(torch.zeros(6))
        self.M = nn.Parameter(torch.randn(6, 2, 2) * 0.3 + torch.eye(2))

    def forward(self, x, train=False):
        u = self.a * self.enc(x, train) + self.b
        z = torch.einsum("bqi,qij->bqj", torch.stack([torch.cos(u), torch.sin(u)], -1), self.M)
        z = z.transpose(1, 2).flatten(1)
        return self.head(z), z


NETS = {"DI-SpectralFormer-v3": SpectralFormerV3, "SpectralFormer-scratch": SpectralFormerScratch, "Phys-ResNet1D": PhysResNet,
        "MPS-TensorNet": MPSNet, "Dressed-QNN": DressedQNN, "Separable-Dressed-QNN": SeparableDressedQNN,
        "PM-Fourier-MLP": PMFourierMLP, "PM-MLP": PMMLP}
#      epochs, lr, weight decay, members per chunk (P02's settings for the same architectures)
CFG = {"DI-SpectralFormer-v3": (150, 1e-3, 1e-2, 96), "SpectralFormer-scratch": (150, 1e-3, 1e-2, 96), "Phys-ResNet1D": (150, 2e-3, 1e-2, 24),
       "MPS-TensorNet": (150, .02, 1e-3, 200), "Dressed-QNN": (150, .01, 1e-2, 96), "Separable-Dressed-QNN": (150, .01, 1e-2, 96),
       "PM-Fourier-MLP": (150, .01, 1e-2, 400), "PM-MLP": (150, .01, 1e-2, 400)}


def uot_loss(z, w, t, reg=0.1, tau=1.0, it=20):
    """<C, P> with P the detached unbalanced plan between weighted source and target latents."""
    C = ((z[:, None] - z[None]) ** 2).sum(-1)
    a, b = w / w.sum().clamp(min=1e-6), t / t.sum().clamp(min=1e-6)
    C = C / ((a[:, None] * b[None] * C).sum().detach() + 1e-6)
    la, lb, k = torch.log(a + 1e-12), torch.log(b + 1e-12), tau / (tau + reg)
    M = la[:, None] + lb[None] - C.detach() / reg
    g = torch.zeros_like(b)
    for _ in range(it):
        f = k * (la - torch.logsumexp(M + g[None], 1))
        g = k * (lb - torch.logsumexp(M + f[:, None], 0))
    return (torch.exp(M + f[:, None] + g[None]) * C).sum()


def nnpu_loss(lo, w_pos, u, prior):
    """Non-negative PU risk with the sigmoid loss (Kiryo et al. 2017). u: weights of unlabelled rows."""
    p, q = w_pos / w_pos.sum(), u / u.sum()
    rp, rn_p, rn_u = (p * torch.sigmoid(-lo)).sum(), (p * torch.sigmoid(lo)).sum(), (q * torch.sigmoid(lo)).sum()
    return prior * rp + F.relu(rn_u - prior * rn_p)


def fit_nets(name, X, y, D, W, T=None, seeds=3, init=None, epochs=None, lr=None, Xpre=None, anchor=0.0, pu_prior=None,
             want_params=False, pretrained=None):
    """Returns logits (J, N) averaged over seeds, latents of seed 0, and optional parameters.
    init + anchor: fine-tuning of net.tune with |theta - theta_S|^2 (few-shot)."""
    ep, lr0, wd, chunk = CFG[name]
    ep, lr = epochs or ep, lr or lr0
    J, N = W.shape
    T = np.zeros_like(W) if T is None else T
    ys, Ds = torch.tensor(y, device=DEV).float(), torch.tensor(D, device=DEV).float()
    mem_all, P_out, lat, allp = [(j, s) for j in range(J) for s in range(seeds)], np.zeros((J, N)), [None] * J, []
    for c in range(0, len(mem_all), chunk):
        mem = mem_all[c:c + chunk]
        Xb = torch.tensor(np.stack([Xpre[j] if Xpre is not None else standardise(X, W[j] > 0, T[j] if T[j].any() else None, D) for j, _ in mem]), device=DEV).float()
        w = torch.tensor(np.stack([W[j] for j, _ in mem]), device=DEV).float()
        t = torch.tensor(np.stack([T[j] for j, _ in mem]), device=DEV).float()
        nets = []
        for j, s in mem:
            torch.manual_seed(1000 * s + zlib.crc32(name.encode()) % 997)
            n = NETS[name]().to(DEV)
            if pretrained is not None:
                n.load_state_dict({**n.state_dict(), **{k: v.to(DEV) for k, v in pretrained.items()}})
            nets.append(n)
        params, bufs = stack_module_state(nets)
        params, net = {k: v.detach() for k, v in params.items()}, nets[0].to("meta")
        free = set(params)
        if init is not None:
            params, free = {k: init[k][c:c + chunk].to(DEV) for k in params}, set(net.tune)
        uw, um = getattr(net, "uses_w", False), getattr(net, "uot", 0.0)

        def loss(pf, px, p0, b, x, w, t):
            lo, z = functional_call(net, ({**px, **pf}, b), (x,), {"train": True, **({"w": (w > 0).float()} if uw else {})})
            if pu_prior is not None:
                return nnpu_loss(lo, w * ys, t, pu_prior)
            ce = F.binary_cross_entropy_with_logits(lo, ys * 0.95 + 0.025, reduction="none")
            L = (w * ce).sum() / w.sum()
            if init is None:
                L = L + coral_loss(z, w, Ds, t)
                if um:
                    L = L + torch.where(t.sum() > 0, um * uot_loss(z, w, t), 0.0)
                if getattr(net, "uses_supcon", False):
                    L = L + 0.1 * supcon(z, ys, w)
            else:
                L = L + anchor * sum(((pf[k] - p0[k]) ** 2).sum() for k in pf)
            return L
        g = vmap(grad(loss), (0,) * 7, randomness="different")
        pf, px = {k: params[k].clone() for k in params if k in free}, {k: params[k] for k in params if k not in free}
        p0 = {k: a.clone() for k, a in pf.items()}
        m, v = {k: torch.zeros_like(a) for k, a in pf.items()}, {k: torch.zeros_like(a) for k, a in pf.items()}
        torch.manual_seed(7)
        for e in range(ep):
            xb = Xb
            if Xb.dim() == 4 and init is None:
                sh = (*Xb.shape[:2], 1, 1)
                xb = (Xb + .05 * torch.randn_like(Xb)) * (1 + .1 * (torch.rand(sh, device=DEV) - .5)) + .2 * (torch.rand(sh, device=DEV) - .5)
            G = g(pf, px, p0, bufs, xb, w, t)
            r = 0.5 * lr * (1 + np.cos(np.pi * e / ep))
            for k in pf:
                m[k], v[k] = .9 * m[k] + .1 * G[k], .999 * v[k] + .001 * G[k] ** 2
                pf[k] = pf[k] * (1 - r * wd) - r * (m[k] / (1 - .9 ** (e + 1))) / ((v[k] / (1 - .999 ** (e + 1))).sqrt() + 1e-8)
        params = {**px, **pf}
        with torch.no_grad():
            lo, z = vmap(lambda p, b, x: functional_call(net, (p, b), (x,), {"train": False}))(params, bufs, Xb)
            pr, z = torch.sigmoid(lo).cpu().numpy(), z.cpu().numpy()
        for i, (j, s) in enumerate(mem):
            P_out[j] += pr[i] / seeds
            if s == 0:
                lat[j] = z[i]
        if want_params:
            allp.append({k: a.cpu() for k, a in params.items()})
    P_out = np.clip(P_out, 1e-6, 1 - 1e-6)
    return np.log(P_out / (1 - P_out)), lat, ({k: torch.cat([a[k] for a in allp]) for k in allp[0]} if want_params else None)


def pretrain_mae(steps=3000, batch=512, n_mask=3, seed=0):
    """Masked token modelling on GreenHyperSpectra (no clover spectra). Saves the backbone weights."""
    from spectral_physics import binned, clean_wl, continuum_depth
    from scipy.signal import savgol_filter
    from spectral_physics import SEGMENTS
    cwl = clean_wl(np.arange(350, 2501))
    X = np.load(EXT / "greenhyper.npz")["X"].astype(np.float64)
    d1 = np.hstack([savgol_filter(X[:, (cwl >= a) & (cwl <= b)], 15, 2, deriv=1, axis=1) for a, b in SEGMENTS])
    C = np.stack([binned(X, cwl), binned(d1, cwl), binned(continuum_depth(X, cwl), cwl)], 1)
    C = np.clip((C - C.mean(0)) / (C.std(0) + 1e-8), -3, 3)
    C = torch.tensor(np.concatenate([C, np.zeros((len(C), 3, 3))], 2), device=DEV).float()
    torch.manual_seed(seed)
    n_val = len(C) // 10
    perm = torch.randperm(len(C), device=DEV)
    val, tr = C[perm[:n_val]], C[perm[n_val:]]
    net = SpectralFormerV3().to(DEV)
    dec, mask = nn.Linear(32, 24).to(DEV), nn.Parameter(torch.zeros(1, 1, 32, device=DEV))
    ps = [*net.parameters(), *dec.parameters(), mask]
    opt = torch.optim.AdamW(ps, 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)

    def run(x, train):
        tk = net.tokens(x)
        mk = torch.rand(len(x), 7, device=DEV).argsort(1) < n_mask
        h = torch.where(mk[..., None], mask, net.emb(tk))
        h = torch.cat([net.cls.expand(len(x), -1, -1), h], 1) + net.pos[:, :8]
        e = (dec(net.body(h, train)[:, 1:]) - tk) ** 2
        return (e.mean(-1) * mk).sum() / mk.sum(), ((tk - tk.mean(0)) ** 2).mean(-1)[mk].mean()
    for s in range(steps):
        l, _ = run(tr[torch.randint(len(tr), (batch,), device=DEV)], True)
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
    with torch.no_grad():
        l, base_ = run(val, False)
    keep = ("emb.", "l1.", "l2.", "norm.", "caf.", "caf2.", "cls")
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items() if k.startswith(keep)}
    torch.save(sd, RUNS / "mae_backbone.pt")
    return float(l), float(base_), len(C)


if __name__ == "__main__":
    import time
    t = time.time(); print("MAE val masked MSE %.4f, mean-prediction baseline %.4f, n=%d" % pretrain_mae(), "%.0fs" % (time.time() - t))
