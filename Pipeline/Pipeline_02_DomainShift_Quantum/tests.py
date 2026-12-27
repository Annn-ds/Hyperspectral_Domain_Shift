"""Unit tests: simulator vs PennyLane, parameter counts, zero-weight samples cannot influence a fit."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np, torch, pennylane as qml
import qsim as Q
from models_quantum import *
from models_hybrid import *
from train_torch import NETS, fit_predict, fit_qka
rng = np.random.default_rng(0); x = rng.normal(size=(3, 8)).astype(np.float32)

dev = qml.device("default.qubit", wires=8)
@qml.qnode(dev)
def pq(v):
    for _ in range(2):
        for k in range(8): qml.RY(v[k], wires=k); qml.RX(v[k], wires=k)
        for i, j in EDGES: qml.IsingZZ(2 * v[i] * v[j], wires=[i, j])
    return [qml.expval(P(k)) for P in (qml.PauliX, qml.PauliY, qml.PauliZ) for k in range(8)]
assert np.abs(pqk_features(x, .5, 2) - np.array([pq(.5 * v) for v in x])).max() < 1e-5; print("PQK == PennyLane")

m = DRVQC(); a, b, th = (t.detach().numpy() for t in (m.a, m.b, m.th)); b = b + .3; m.b.data += .3
@qml.qnode(dev)
def vq(v):
    for l, u in enumerate((v[:6], v[2:])):
        for q in range(6): qml.RY(a[q] * u[q] + b[q], wires=q); qml.RZ(th[l, q, 0], wires=q); qml.RY(th[l, q, 1], wires=q)
        for q in range(6): qml.CNOT([q, (q + 1) % 6])
    return [qml.expval(P(k)) for P in (qml.PauliZ, qml.PauliX) for k in range(6)]
b = m.b.detach().numpy()
assert np.abs(m(torch.tensor(x))[1].detach().numpy() - np.array([vq(v) for v in x])).max() < 1e-5; print("DR-VQC == PennyLane")

c = SpectralQCNN(); ax, t3 = c.ax.detach().numpy(), c.th.detach().numpy()
@qml.qnode(dev)
def qc(v):
    for q in range(8): qml.RY(ax[c.AXIS[q]] * v[q] + np.pi / 2, wires=q)
    act = list(range(8))
    for l in range(3):
        t = t3[l]
        for i, j in zip(act[::2], act[1::2]):
            qml.RY(t[0], wires=i); qml.RZ(t[1], wires=i); qml.RY(t[2], wires=j); qml.RZ(t[3], wires=j); qml.CNOT([i, j])
            qml.RY(t[4], wires=i); qml.RZ(t[5], wires=i); qml.RY(t[6], wires=j); qml.RZ(t[7], wires=j); qml.CNOT([j, i])
            qml.RY(t[8], wires=i); qml.RY(t[9], wires=j)
            qml.CRZ(t[10], wires=[j, i]); qml.CRX(t[11], wires=[j, i]); qml.CRY(t[12], wires=[j, i])
        act = act[::2]
    return [qml.expval(P(0)) for P in (qml.PauliZ, qml.PauliX, qml.PauliY)]
assert np.abs(c(torch.tensor(x))[1].detach().numpy() - np.array([qc(v) for v in x])).max() < 1e-5; print("QCNN == PennyLane")

cnt = {k: sum(p.numel() for p in N().parameters()) for k, N in NETS.items()}; cnt["QKA embed"] = sum(p.numel() for p in QKAEmbed().parameters()); print(cnt)
assert cnt["DR-VQC"] == 49 and cnt["Spectral-QCNN"] == 45 and cnt["Dressed-QNN"] == cnt["PM-MLP"] == 480 and cnt["QKA embed"] == 42

# leakage test: corrupting the features and labels of zero-weight samples must not change the others' scores
y = np.r_[np.zeros(20), np.ones(20)]; rng.shuffle(y); D = np.zeros((4, 40)); D[0, :20] = D[1, 20:] = 1
W = np.ones((1, 40)); W[0, 30:] = 0
for k in NETS:
    X = rng.normal(size=(40, 3, 328) if "R" in k and k.startswith(("Mix", "DI-")) or k.startswith("DI-") else (40, 67) if k in ("Dressed-QNN", "PM-MLP") else (40, 8)) + (y * .8).reshape(-1, *([1] * (2 if k.startswith(("Mix", "DI-")) else 1)))
    t0 = time.time(); a = fit_predict(k, X, y, D, W, seeds=2, epochs=15)
    X2, y2 = X.copy(), y.copy(); X2[30:] += 50; y2[30:] = 1 - y2[30:]
    b = fit_predict(k, X2, y2, D, W, seeds=2, epochs=15)
    d = np.abs(a[0, :30] - b[0, :30]).max(); print(f"{k:20s} leak delta {d:.1e}  {time.time() - t0:.1f}s"); assert d < 1e-2
