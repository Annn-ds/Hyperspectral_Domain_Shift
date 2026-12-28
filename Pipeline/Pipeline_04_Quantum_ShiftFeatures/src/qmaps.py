"""Fixed quantum feature maps of Pipeline 04 and their classical twins. Exact state vectors, double precision.
Every map takes standardised inputs x (B, n) and returns (B, features). Qubit 0 is the most significant bit."""
import math
import numpy as np
import torch

# plan's qubit order of the PROSPECT traits: N, Cab, Car, Cw, Cp, CBC, Canth  (P03 order: N Cab Car Canth Cw Cp CBC)
ORDER = [0, 1, 2, 4, 5, 6, 3]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0), (0, 3), (1, 4)]      # physiological ring + 2 bridges
PIG, STR = [1, 2, 6], [0, 3, 4, 5]                                                     # pigments | structure, water, protein
LEG = [(i, i + 1) for i in range(6)] + [(1, 6)]                                        # edges of the draft's PQK for n = 7
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)
C = torch.complex128


def zero(B, n):
    s = torch.zeros(B, 2 ** n, dtype=C); s[:, 0] = 1
    return s


def bit(q, n): return (torch.arange(2 ** n) >> (n - 1 - q)) & 1


def one(s, q, n, a, b, c, d):
    """Apply [[a, b], [c, d]] (entries scalar or (B,)) to qubit q."""
    v = s.reshape(len(s), 2 ** q, 2, -1); u, w = v[:, :, 0], v[:, :, 1]
    e = lambda t: t[:, None, None] if torch.is_tensor(t) and t.dim() else t
    return torch.stack([e(a) * u + e(b) * w, e(c) * u + e(d) * w], 2).reshape(s.shape)


def ry(s, t, q, n): return one(s, q, n, torch.cos(t / 2), -torch.sin(t / 2), torch.sin(t / 2), torch.cos(t / 2))
def rx(s, t, q, n): return one(s, q, n, torch.cos(t / 2), -1j * torch.sin(t / 2), -1j * torch.sin(t / 2), torch.cos(t / 2))
def rz(s, t, q, n): return s * torch.exp(-0.5j * t[:, None] * (1 - 2 * bit(q, n)))


def zz(s, t, i, j, n):
    """exp(-i t Z_i Z_j)"""
    return s * torch.exp(-1j * t[:, None] * (1 - 2 * bit(i, n)) * (1 - 2 * bit(j, n)))


def xy(s, t, i, j, n):
    """exp(-i t (X_i X_j + Y_i Y_j) / 2): rotates |01>, |10>, keeps the excitation number."""
    m = bit(i, n) != bit(j, n); f = torch.arange(2 ** n) ^ ((1 << (n - 1 - i)) | (1 << (n - 1 - j)))
    return torch.where(m, torch.cos(t)[:, None] * s - 1j * torch.sin(t)[:, None] * s[:, f], s)


def low(q, n):                                                      # indices with bit q = 0, and their partners
    k = torch.arange(2 ** n)[bit(q, n) == 0]; return k, k | (1 << (n - 1 - q))


def paulis(s, n, P="XYZ"):
    o = {}
    r = [(s[:, a].conj() * s[:, b]).sum(1) for a, b in (low(q, n) for q in range(n))]
    o["X"], o["Y"] = torch.stack([2 * v.real for v in r], 1), torch.stack([2 * v.imag for v in r], 1)
    p = s.abs() ** 2; o["Z"] = torch.stack([(p * (1 - 2 * bit(q, n))).sum(1) for q in range(n)], 1)
    return torch.cat([o[c] for c in P], 1)


def pair(s, E, n):
    """chiral (X_i Y_j - Y_i X_j)/2 and symmetric (X_i X_j + Y_i Y_j)/2 on every edge."""
    ch, sy = [], []
    for i, j in E:
        a = torch.arange(2 ** n)[(bit(i, n) == 1) & (bit(j, n) == 0)]; b = a ^ ((1 << (n - 1 - i)) | (1 << (n - 1 - j)))
        r = (s[:, a].conj() * s[:, b]).sum(1)                        # <sigma_i^- .. sigma_j^+>: |10><01| coherence
        sy.append(2 * r.real); ch.append(2 * r.imag)
    return torch.stack(ch, 1), torch.stack(sy, 1)


def rho(s, A, n):
    B = [q for q in range(n) if q not in A]
    m = s.reshape(len(s), *[2] * n).permute(0, *[q + 1 for q in A], *[q + 1 for q in B]).reshape(len(s), 2 ** len(A), -1)
    return m @ m.conj().transpose(1, 2)


# ------------------------------------------------------------------ the draft's map, and repairs one at a time
def legacy_state(x, al=.5, ent=True, E=LEG):
    x = T(x) * al; n = x.shape[1]; s = zero(len(x), n)
    for k in range(n): s = rx(ry(s, x[:, k], k, n), x[:, k], k, n)
    if ent:
        for i, j in E: s = zz(s, x[:, i] * x[:, j], i, j, n)
    return s


def legacy(x, al=.5, ent=True): return paulis(legacy_state(x, al, ent), x.shape[1]).numpy()


def legacy_closed(x, al=.5, E=LEG):
    """Closed form of the 3n features of the draft's Eq. (1)."""
    t = np.asarray(x) * al; n = t.shape[1]; z = np.cos(t) ** 2; w = np.sin(t) - .5j * np.sin(2 * t)
    for k in range(n):
        for j in [b if a == k else a for a, b in E if k in (a, b)]:
            f = 2 * t[:, k] * t[:, j]; w[:, k] = w[:, k] * (np.cos(f) + 1j * z[:, j] * np.sin(f))
    return np.hstack([w.real, w.imag, z])


mono = lambda x, a: math.pi / 2 * torch.tanh(a * x)
diff = lambda x, i, j: torch.tanh((x[:, i] - x[:, j]) / 2)


def mono_product_pairs(x, al=.5):
    """Repair 1 only: monotone R_Y encoding, but still the products x_i x_j."""
    x = T(x); n = x.shape[1]; s = zero(len(x), n)
    for k in range(n): s = ry(s, mono(x[:, k], al), k, n)
    for i, j in LEG: s = zz(s, al ** 2 * x[:, i] * x[:, j], i, j, n)
    return paulis(s, n).numpy()


# ------------------------------------------------------------------ Q1
def q1_state(x, al=.5, be=.5):
    x = T(x); n = x.shape[1]; s = zero(len(x), n); al = T(np.broadcast_to(al, n).copy())
    for k in range(n): s = ry(s, mono(x[:, k], al[k]), k, n)
    for g in (xy, zz):
        for i, j in EDGES: s = g(s, be * diff(x, i, j), i, j, n)
    return s


def q1(x, al=.5, be=.5, rdm1=False):
    s = q1_state(x, al, be); n = x.shape[1]
    return paulis(s, n).numpy() if rdm1 else torch.cat([paulis(s, n, "X"), pair(s, EDGES, n)[0]], 1).numpy()


def q1_twin(x, al=.5):
    x = T(x); return torch.cat([torch.sin(mono(x, al)), torch.stack([diff(x, i, j) for i, j in EDGES], 1)], 1).numpy()


def q1_aniso(X, y, dom, tr, al=.5):
    """Bandwidth and observables chosen on the source domains only (needs >= 2). Returns features, kept indices."""
    D = [tr[dom[tr] == g] for g in np.unique(dom[tr])]
    if len(D) < 2: return q1(X, al), None
    ef = lambda F: np.array([F[d][y[d] == 1].mean(0) - F[d][y[d] == 0].mean(0) for d in D])
    same = lambda e: np.abs(np.sign(e).sum(0)) == len(D)
    mu = np.array([X[d].mean(0) for d in D]); a = .1 + (al - .1) * same(ef(X)) * np.exp(-.5 * np.ptp(mu, axis=0))
    F = q1(X, a); k = np.flatnonzero(same(ef(F)))
    return (F[:, k], k) if len(k) >= 3 else (F, None)


# ------------------------------------------------------------------ Q2
def q2_state(x, al=.5, be=.5):
    x = T(x); n = x.shape[1]; s = torch.full((len(x), 2 ** n), 2 ** (-n / 2), dtype=C)
    for k in range(n): s = rz(s, al * x[:, k], k, n)
    for g, b in ((xy, be), (zz, be), (xy, be / 2)):
        for i, j in EDGES: s = g(s, b * diff(x, i, j), i, j, n)
    return s


gauge = lambda x: np.tanh(np.asarray(x).mean(1, keepdims=True))


def q2(x, al=.5, be=.5, amp=True):
    s = q2_state(x, al, be); n = x.shape[1]; ch, sy = pair(s, EDGES, n)
    S2 = -torch.log2((rho(s, PIG, n).abs() ** 2).sum((1, 2)))[:, None]
    F = torch.cat([paulis(s, n, "Z"), ch, sy, S2], 1).numpy()
    return np.hstack([gauge(x), F]) if amp else F


def q2_twin(x, al=.5, amp=True):
    x = np.asarray(x); d = np.stack([x[:, i] - x[:, j] for i, j in EDGES], 1)
    F = np.hstack([np.cos(al * d), np.sin(al * d), np.tanh(x - x.mean(1, keepdims=True))])
    return np.hstack([gauge(x), F]) if amp else F


# ------------------------------------------------------------------ Q3 (x already measured from the healthy anchor)
def q3(x, al=.5, be=.5):
    s = q1_state(x, al, be); n = x.shape[1]
    f = [torch.arccos(s[:, 0].abs().clamp(max=1))[:, None]] + [rho(s, A, n)[:, 0, 0].real[:, None] for A in (PIG, STR)]
    return torch.cat([paulis(s, n, "X")] + f, 1).numpy()


def q3_twin(x, al=.5):
    x = np.asarray(x); r = lambda A: np.linalg.norm(x[:, A], axis=1, keepdims=True)
    return np.hstack([np.sin(math.pi / 2 * np.tanh(al * x)), r(PIG + STR), r(PIG), r(STR)])


# ------------------------------------------------------------------ Q4: directly on the spectrum
WINDOWS = [(400, 500), (501, 600), (601, 690), (691, 750), (751, 1000), (1001, 1355), (1481, 1790), (2022, 2396)]
windows = lambda R, cwl: np.stack([R[:, (cwl >= a) & (cwl <= b)].mean(1) for a, b in WINDOWS], 1)
snv = lambda R: (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)


def resample64(R, cwl):
    e = np.linspace(0, R.shape[1], 65).round().astype(int)
    return np.stack([R[:, a:b].mean(1) for a, b in zip(e[:-1], e[1:])], 1), np.array([cwl[a:b].mean() for a, b in zip(e[:-1], e[1:])])


def ndwt(v, L=5):
    """Periodic non-decimated Haar transform: L detail levels and the approximation; |v|^2 = sum of all energies."""
    out, a = [], v
    for l in range(L):
        b = np.roll(a, -2 ** l, 1); out.append((a - b) / 2); a = (a + b) / 2
    return out, a


def qndwt(R, cwl, norm=True):
    """Measured probabilities of the amplitude-encoded transform = normalised classical wavelet energies."""
    v, w = resample64(R, cwl); nr = np.linalg.norm(v, axis=1, keepdims=True); d, _ = ndwt(v / nr)
    B = [w < 700, (w >= 700) & (w < 1000), (w >= 1000) & (w < 1400), w >= 1400]
    F = np.stack([(e[:, m] ** 2).sum(1) for e in d for m in [np.ones(64, bool)] + B], 1)
    F = np.log(F + 1e-10)
    return np.hstack([nr, F]) if norm else F


def spin(z, al=.5, be=.5, om=1., t=1., steps=4):
    z = T(z); n = z.shape[1]; s = zero(len(z), n); dt = t / steps; E = [(k, k + 1) for k in range(n - 1)]
    def half(s, rev):
        ops = [lambda s, k=k: rz(s, dt * torch.tanh(al * z[:, k]), k, n) for k in range(n)]
        ops += [lambda s, k=k: rx(s, torch.full((len(z),), dt * om, dtype=torch.float64), k, n) for k in range(n)]
        ops += [lambda s, i=i, j=j: xy(s, dt / 2 * be * diff(z, j, i), i, j, n) for i, j in E]
        for f in (ops[::-1] if rev else ops): s = f(s)
        return s
    for _ in range(steps): s = half(half(s, False), True)
    ch, sy = pair(s, E, n)
    return torch.cat([paulis(s, n, "ZY"), ch, sy], 1).numpy()


def spin_twin(z, al=.5):
    z = np.asarray(z); return np.hstack([np.tanh(al * z), np.tanh(np.diff(z, axis=1) / 2)])


def bw_align(Ft, Fs, lam=1.):
    """Gaussian Bures-Wasserstein (optimal transport) map of the target batch onto the source batch."""
    from domain_adapt import _msqrt
    I = np.eye(Fs.shape[1]); S, U = np.cov(Fs.T) + lam * I, np.cov(Ft.T) + lam * I
    r, ri = _msqrt(U), _msqrt(U, True)
    return (Ft - Ft.mean(0)) @ (ri @ _msqrt(r @ S @ r) @ ri) + Fs.mean(0)
