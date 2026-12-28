"""Unit tests: python tests_p04.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import common04, numpy as np, torch
from functools import reduce
from qmaps import *
rng = np.random.default_rng(0); x = rng.normal(size=(20, 7)) * 1.5
def ok(n, c, v=""): print("PASS" if c else "FAIL", n, v, flush=True); assert c, n
mx = lambda a: float(np.abs(np.asarray(a)).max())
# dense reference
I, X, Y, Z = np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
op = lambda d, n: reduce(np.kron, [d.get(q, I) for q in range(n)])
def expm(M):                                  # M = -i t H, H Hermitian (scipy.linalg.expm is wrong in this environment)
    w, V = np.linalg.eigh(1j * M); return (V * np.exp(-1j * w)) @ V.conj().T
s = q1_state(x[:2]); n = 7; ex = lambda O: np.einsum("bi,ij,bj->b", s.numpy().conj(), O, s.numpy())
u = zero(1, 7)[0].numpy()
for k in range(7): u = expm(-.5j * np.pi / 2 * np.tanh(.5 * x[0, k]) * op({k: Y}, n)) @ u
for P in ("xy", "zz"):
    for i, j in EDGES:
        H = (op({i: X, j: X}, n) + op({i: Y, j: Y}, n)) / 2 if P == "xy" else op({i: Z, j: Z}, n)
        u = expm(-.5j * np.tanh((x[0, i] - x[0, j]) / 2) * H) @ u
ok("Q1 state == dense matrix exponentials", mx(u - s[0].numpy()) < 1e-12)
c, y_ = pair(s, EDGES, n)
ok("chiral / symmetric observables == dense", mx([ex((op({i: X, j: Y}, n) - op({i: Y, j: X}, n)) / 2) - c[:, e].numpy() for e, (i, j) in enumerate(EDGES)]) < 1e-12 and mx([ex((op({i: X, j: X}, n) + op({i: Y, j: Y}, n)) / 2) - y_[:, e].numpy() for e, (i, j) in enumerate(EDGES)]) < 1e-12)
ok("legacy == Pipeline 02 PQK (single precision)", mx(legacy(x) - __import__("models_quantum").pqk_features(x)) < 1e-5)
ok("closed form of Eq. (1)", mx(legacy(x, 1.) - legacy_closed(x, 1.)) < 1e-13, mx(legacy(x, 1.) - legacy_closed(x, 1.)))
a, b = q2(x, amp=False), q2(x + 10, amp=False)
ok("Q2 invariant to a common shift of +10", mx(a - b) < 1e-12, mx(a - b)); ok("Q2 output is not trivial", a.std(0).min() > 1e-3, a.std(0).min().round(4)); ok("amplitude channel is not invariant", mx(q2(x) - q2(x + 1)) > .1)
ok("Q2 twin invariant too", mx(q2_twin(x, amp=False) - q2_twin(x + 10, amp=False)) < 1e-12)
g = np.zeros((101, 7)); g[:, 2] = np.linspace(-6, 6, 101); ok("monotone encoding: <X> increases; Eq. (1) <Z> does not", (np.diff(q1(g, be=0)[:, 2]) > 0).all() and not (np.diff(legacy(g, ent=False)[:, 16]) > 0).all())
v = rng.random((5, 64)); d, ap = ndwt(v); ok("wavelet energies sum to |v|^2 (unitary transform)", mx(sum((e ** 2).sum(1) for e in d) + (ap ** 2).sum(1) - (v ** 2).sum(1)) < 1e-10)
z8 = x[:, :7]; z8 = np.hstack([z8, z8[:, :1]]); n = 8; H = sum(np.tanh(.5 * z8[0, k]) * op({k: Z}, n) + op({k: X}, n) for k in range(8)) + sum(.5 * np.tanh((z8[0, k + 1] - z8[0, k]) / 2) * (op({k: X, k + 1: X}, n) + op({k: Y, k + 1: Y}, n)) / 2 for k in range(7))
w = expm(-1j * H)[:, 0]; f = spin(z8[:1], steps=4)[0]; f2 = spin(z8[:1], steps=64)[0]; r = np.array([(w.conj() @ op({k: Z}, 8) @ w).real for k in range(8)])
ok("spin chain converges to exp(-iH)", mx(f2[:8] - r) < 1e-3, (mx(f2[:8] - r), "4 steps:", mx(f[:8] - r)))
A, B = rng.normal(size=(4000, 3)), rng.normal(size=(4000, 3)) @ rng.normal(size=(3, 3)) + 2; q = bw_align(B, A, 0.)
ok("Bures-Wasserstein map matches source mean and covariance", mx(q.mean(0) - A.mean(0)) < 1e-9 and mx(np.cov(q.T) - np.cov(A.T)) < 1e-6)
yy, dm = rng.integers(0, 2, 20), np.repeat([0, 1], 10); tr = np.arange(14); x2 = x.copy(); x2[14:] += 5; y2 = yy.copy(); y2[14:] = 1 - y2[14:]
a, b = q1_aniso(x, yy, dm, tr), q1_aniso(x2, y2, dm, tr); ok("Aniso+ObsSel ignores target spectra and labels", (a[1] is None and b[1] is None or np.array_equal(a[1], b[1])) and np.array_equal(a[0][:14], b[0][:14]))
