"""Vectorised trainer: every (task, fold, seed) is one member of a vmapped ensemble over the same
114-sample tensor, with 0/1 training weights. A held-out sample has weight 0 in the loss and in all
scaler statistics; the unlabelled target mask is only non-zero in Mode B.

No epoch selection: the schedule is fixed for every model, so no test fold is ever consulted.
"""
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, stack_module_state, vmap

from models_dl import DISpectralFormerLite, MixStyleResNet1DLite
from models_hybrid import DressedQNN, PMMLP, QKAEmbed
from models_quantum import DRVQC, SpectralQCNN

NETS = {"DR-VQC": DRVQC, "Spectral-QCNN": SpectralQCNN, "Dressed-QNN": DressedQNN, "PM-MLP": PMMLP,
        "MixStyle-ResNet1D": MixStyleResNet1DLite, "DI-SpectralFormer": DISpectralFormerLite}
#          epochs, lr, weight decay, max members per GPU chunk
CFG = {"DR-VQC": (150, .03, 1e-3, 96), "Spectral-QCNN": (150, .03, 1e-3, 96), "Dressed-QNN": (150, .01, 1e-2, 96),
       "PM-MLP": (150, .01, 1e-2, 400), "MixStyle-ResNet1D": (150, 2e-3, 1e-2, 24), "DI-SpectralFormer": (150, 1e-3, 1e-2, 96)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAM_CORAL, LAM_SUPCON = 1.0, 0.1


def wcov(z, w):
    n = w.sum().clamp(min=1e-6)
    c = z - (w[:, None] * z).sum(0) / n
    return (w[:, None] * c).T @ c / n


def coral_loss(z, w, D, t):
    """||C - C'||_F^2 / d. With a target batch: mean within-source covariance vs target covariance.
    Without: each source domain vs the mean over source domains (0 for a single source)."""
    W = D * w[None]                                    # (4 groups, B)
    C = vmap(wcov, (None, 0))(z, W)
    has = (W.sum(1) > 1).float()
    m = (has[:, None, None] * C).sum(0) / has.sum().clamp(min=1)
    dg = (has * ((C - m) ** 2).sum((1, 2))).sum() / has.sum().clamp(min=1)
    uda = ((m - wcov(z, t)) ** 2).sum()
    return torch.where(t.sum() > 0, uda, dg) / z.shape[1]


def supcon(z, y, w, tau=0.2):
    z = F.normalize(z, dim=1, eps=1e-6)
    n = len(z)
    off = (1 - torch.eye(n, device=z.device)) * w[None]
    logp = z @ z.T / tau
    logp = logp - torch.logsumexp(logp + torch.log(off + 1e-12), 1, keepdim=True)
    pos = off * (y[:, None] == y[None]).float()
    return -(w * (pos * logp).sum(1) / pos.sum(1).clamp(min=1e-6)).sum() / w.sum()


def standardise(X, w, t=None, D=None, clip=3.0):
    """Mode A: pooled source statistics. Mode B (t given): each source domain and the target batch
    by its own statistics (class-label free)."""
    X = np.asarray(X, np.float32)

    def z(rows, ref):
        mu, sd = X[ref].mean(0), X[ref].std(0) + 1e-8
        return np.clip((X[rows] - mu) / sd, -clip, clip)
    out = z(slice(None), w > 0)
    if t is not None and t.any():
        for d in D:
            r = (d > 0) & (w > 0)
            if r.any():
                out[r] = z(r, r)
        out[t > 0] = z(t > 0, t > 0)
    return out


def _forward(net, name, p, b, x, train, w):
    kw = {"w": w} if getattr(net, "uses_w", False) else {}
    return functional_call(net, (p, b), (x,), {"train": train, **kw})


def fit_predict(name, X, y, D, W, T=None, seeds=3, init=None, epochs=None, lr=None, Xpre=None, return_params=False,
                verbose=False):
    """W, T: (J, N) training weights / target masks for J jobs. Returns logits (J, N) averaged over
    seeds (and, optionally, stacked parameters (J*seeds, ...))."""
    ep, lr0, wd, chunk = CFG[name]
    ep, lr = epochs or ep, lr or lr0
    J, N = W.shape
    T = np.zeros_like(W) if T is None else T
    ys, Ds = torch.tensor(y, device=DEV).float(), torch.tensor(D, device=DEV).float()
    members = [(j, s) for j in range(J) for s in range(seeds)]
    P_out, allp = np.zeros((J, N)), []
    for c in range(0, len(members), chunk):
        mem = members[c:c + chunk]
        Xb = torch.tensor(np.stack([(standardise(X, W[j] > 0, T[j] if T[j].any() else None, D) if Xpre is None else Xpre[j])
                                    for j, _ in mem]), device=DEV)
        w = torch.tensor(np.stack([W[j] for j, _ in mem]), device=DEV).float()
        t = torch.tensor(np.stack([T[j] for j, _ in mem]), device=DEV).float()
        nets = []
        for j, s in mem:
            torch.manual_seed(1000 * s + zlib.crc32(name.encode()) % 997)  # same init for every job
            nets.append(NETS[name]().to(DEV))
        params, bufs = stack_module_state(nets)
        params = {k: v.detach() for k, v in params.items()}
        net = nets[0].to("meta")
        free = set(params)
        if init is not None:                             # few-shot: fine-tune the last layers only
            params = {k: init[k][c:c + chunk].to(DEV) for k in params}
            free = set(net.tune)

        def loss(pf, px, b, x, w, t):
            lo, z = _forward(net, name, {**px, **pf}, b, x, True, w)
            ce = F.binary_cross_entropy_with_logits(lo, ys * 0.95 + 0.025, reduction="none")
            L = (w * ce).sum() / w.sum()
            if init is None:
                L = L + LAM_CORAL * coral_loss(z, w, Ds, t)
                if getattr(net, "uses_supcon", False):
                    L = L + LAM_SUPCON * supcon(z, ys, w)
            return L
        g = vmap(grad(loss), (0, 0, 0, 0, 0, 0), randomness="different")
        pf, px = {k: params[k].clone() for k in params if k in free}, {k: params[k] for k in params if k not in free}
        m, v = {k: torch.zeros_like(a) for k, a in pf.items()}, {k: torch.zeros_like(a) for k, a in pf.items()}
        is_dl = Xb.dim() == 4
        torch.manual_seed(7)
        for e in range(ep):
            xb = Xb
            if is_dl and init is None:                   # noise + gain/offset augmentation
                sh = (*Xb.shape[:2], 1, 1)
                xb = (Xb + .05 * torch.randn_like(Xb)) * (1 + .1 * (torch.rand(sh, device=DEV) - .5)) + .2 * (torch.rand(sh, device=DEV) - .5)
            G = g(pf, px, bufs, xb, w, t)
            r = 0.5 * lr * (1 + np.cos(np.pi * e / ep))
            for k in pf:                                 # AdamW
                m[k] = .9 * m[k] + .1 * G[k]
                v[k] = .999 * v[k] + .001 * G[k] ** 2
                pf[k] = pf[k] * (1 - r * wd) - r * (m[k] / (1 - .9 ** (e + 1))) / ((v[k] / (1 - .999 ** (e + 1))).sqrt() + 1e-8)
        params = {**px, **pf}
        with torch.no_grad():
            lo = vmap(lambda p, b, x: _forward(net, name, p, b, x, False, None)[0])(params, bufs, Xb)
            pr = torch.sigmoid(lo).cpu().numpy()
        for (j, s), q in zip(mem, pr):
            P_out[j] += q / seeds
        if return_params:
            allp.append({k: a.cpu() for k, a in params.items()})
        if verbose:
            print(f"  {name}: {c + len(mem)}/{len(members)} members", flush=True)
    P_out = np.clip(P_out, 1e-6, 1 - 1e-6)
    lg = np.log(P_out / (1 - P_out))
    if return_params:
        return lg, {k: torch.cat([a[k] for a in allp]) for k in allp[0]}
    return lg


def fit_qka(Z, y, W, seeds=1, epochs=80, lr=.03, chunk=96):
    """Centered kernel-target alignment training of the H2 embedding. Z: (J, N, 6) di-PLS scores
    (already standardised per job); W: (J, N) training weights. Returns (J, N, 18) and KTA curve."""
    J = len(Z)
    out, curves = [], []
    ys = torch.tensor(2.0 * y - 1, device=DEV).float()
    for c in range(0, J, chunk):
        x, w = torch.tensor(Z[c:c + chunk], device=DEV).float(), torch.tensor(W[c:c + chunk], device=DEV).float()
        nets = []
        for _ in range(len(x)):
            torch.manual_seed(11)
            nets.append(QKAEmbed().to(DEV))
        p, b = stack_module_state(nets)
        p = {k: a.detach().clone() for k, a in p.items()}
        net = nets[0].to("meta")

        def kta(p, b, x, w):
            z = functional_call(net, (p, b), (x,))[1]
            K = torch.exp(-((z[:, None] - z[None]) ** 2).sum(-1))
            v = w / w.sum()
            C = torch.eye(len(z), device=z.device) - v[None]
            Kc = C @ K @ C.T
            WW = w[:, None] * w[None]
            yy = ys - (v * ys).sum()
            Y = yy[:, None] * yy[None]
            return -(WW * Kc * Y).sum() / ((WW * Kc ** 2).sum().sqrt() * (WW * Y ** 2).sum().sqrt() + 1e-9), z
        g = vmap(grad(kta, has_aux=True))
        val = vmap(lambda p, b, x, w: kta(p, b, x, w)[0])
        m, v = {k: torch.zeros_like(a) for k, a in p.items()}, {k: torch.zeros_like(a) for k, a in p.items()}
        cur = []
        for e in range(epochs):
            if e % 10 == 0:
                with torch.no_grad():
                    cur.append(-val(p, b, x, w).cpu().numpy())
            G, _ = g(p, b, x, w)
            r = 0.5 * lr * (1 + np.cos(np.pi * e / epochs))
            for k in p:
                m[k], v[k] = .9 * m[k] + .1 * G[k], .999 * v[k] + .001 * G[k] ** 2
                p[k] = p[k] - r * (m[k] / (1 - .9 ** (e + 1))) / ((v[k] / (1 - .999 ** (e + 1))).sqrt() + 1e-8)
        with torch.no_grad():
            cur.append(-val(p, b, x, w).cpu().numpy())
            out.append(vmap(lambda p, b, x: functional_call(net, (p, b), (x,))[1])(p, b, x).cpu().numpy())
        curves.append(np.array(cur))
    return np.concatenate(out).astype(float), np.concatenate(curves, 1)
