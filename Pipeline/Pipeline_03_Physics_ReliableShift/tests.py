"""Unit tests. Run parts in parallel:  python tests.py physics | algebra | leakage"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
import base, numpy as np, torch
part = sys.argv[1] if len(sys.argv) > 1 else "all"; rng = np.random.default_rng(0)
ok = lambda n, c, v="": (print(("PASS " if c else "FAIL ") + n, v, flush=True), (_ for _ in ()).throw(AssertionError(n)) if not c else None)

if part in ("physics", "all"):
    from scipy.special import exp1
    from splice_and_prospect import *; from splice_and_prospect import _E1
    from torchrtm.leaf.prospect import prospectpro
    from spectral_physics import SEGMENTS
    from data_and_splits import load_all
    from chemometrics_ortho import emsc, reference_leaf
    z = torch.tensor(np.geomspace(1e-6, 60, 400)); ok("E1", np.abs(_E1.apply(z).numpy() / exp1(z.numpy()) - 1).max() < 1e-8)
    w = np.arange(350, 2501); w4 = np.arange(400, 2501)
    P = np.exp(rng.uniform(np.log(np.maximum(LO, X0 / 2)), np.log(np.minimum(HI, X0 * 2)), (24, 7))); t = torch.tensor(P)
    R, T_ = Prospect(w4)(t, True)
    f = torch.stack([t[:, 1], t[:, 2], 0 * t[:, 1], t[:, 4], t[:, 3], t[:, 5], t[:, 6]], 1).float()
    r2, _ = prospectpro(f, t[:, 0].float(), with_power=True); ok("PROSPECT-PRO reflectance == torchrtm", (R - r2).abs().max() < 1e-4, float((R - r2).abs().max()))
    ok("energy: R + T <= 1", float((R + T_).max()) <= 1 + 1e-9)
    X = np.zeros((24, 2151)); X[:, 50:] = R.numpy(); X[:, :50] = X[:, 50:51]
    p, b, e = invert(X + 0.01, w, SEGMENTS, n_iter=40); q = np.abs(np.log(p / P))
    ok("inversion recovers N, Cab, Cw (median |log error|) with a 1 % specular offset", np.median(q[:, [0, 1, 4]], 0).max() < 0.1, np.median(q, 0).round(3)); ok("synthetic RMSE", e.max() < 5e-3, e.max())
    a1 = invert(X[:5], w, SEGMENTS, n_iter=30)[0]; a2 = invert(X[:2], w, SEGMENTS, n_iter=30)[0]; ok("inversion is stateless", np.abs(np.log(a1[:2] / a2)).max() < 1e-3, np.abs(np.log(a1[:2] / a2)).max())
    X, y, _, wl = load_all(); S, J = splice_correct(X, wl); S2, J2 = splice_correct(S, wl)
    ok("splice removes the steps", np.abs(J2).max() < 1e-3, f"max step {np.abs(J).max():.4f} -> {np.abs(J2).max():.5f}"); ok("splice leaves 400-725 nm untouched", np.array_equal(S[:, 50:375], X[:, 50:375]))
    ref = reference_leaf(); v = np.linspace(-1, 1, 1641)
    from spectral_physics import clean_wl; c = clean_wl(wl); v = 2 * (c - c[0]) / (c[-1] - c[0]) - 1; x0 = ref + .01 * np.sin(c / 40)
    e1, p1 = emsc(np.vstack([x0, 1.3 * x0 + .05 + .02 * v - .01 * v ** 2])); ok("EMSC removes gain, offset and tilt", np.abs(e1[0] - e1[1]).max() < 1e-9); ok("EMSC keeps amplitude", abs(p1[1, 1] / p1[0, 1] - 1.3) < 1e-9)

if part in ("algebra", "all"):
    import ot
    from prevalence_uda import *; from prevalence_uda import _uot_plan
    from fewshot_anti_neg import AdaptiveHTL
    from domain_gate_v2 import wcp_sets, ess, nuclear_norm, opls_simca
    from nets_p03 import NETS
    from bayesian_stats import hier_rope
    A, B = rng.normal(size=(20, 3)), rng.normal(size=(15, 3)) + .5; C = sqdist(A, B); C /= C.max(); a, b = np.full(20, .05), np.full(15, 1 / 15)
    ok("UOT plan == POT", np.abs(_uot_plan(a, b, C, .05, 1.0, 5000) - ot.unbalanced.sinkhorn_unbalanced(a, b, C, .05, 1.0, reg_type="kl", method="sinkhorn_stabilized", numItermax=5000, stopThr=1e-12)).max() < 1e-5)
    X, y, fs = rng.normal(size=(6, 11)), np.array([0, 0, 0, 1, 1, 1]), rng.normal(size=6)
    m = AdaptiveHTL(betas=(.7,), lams=(10.,)).fit(X, y, fs); e = []
    for i in range(6):
        j = np.delete(np.arange(6), i); r = (2. * y - 1 - .7 * fs)[j]; Z = X[j] - X[j].mean(0)
        e.append((2. * y - 1 - .7 * fs)[i] - r.mean() - (X[i] - X[j].mean(0)) @ np.linalg.solve(Z.T @ Z + 10 * np.eye(11), Z.T @ (r - r.mean())))
    ok("closed-form LOO == refitting", abs(np.mean(np.square(e)) - m.loo) < 1e-9, m.loo)
    s, L = rng.normal(size=400) + 2 * (np.arange(400) < 200), (np.arange(400) < 200).astype(int); aa, bb = bcts_fit(s, L); w = np.where(L == 1, .1 / 200, .9 / 200)
    ok("MLLS recovers a 10 % prior under pure label shift", abs(mlls(sig(aa * s + bb), .5, w)[1] - .1) < .04, mlls(sig(aa * s + bb), .5, w)[1]); h = s > 1
    ok("RLLS recovers a 10 % prior", abs(rlls(h.astype(int), L, h.astype(int), w) - .1) < .06, rlls(h.astype(int), L, h.astype(int), w))
    cov = []
    for k in range(300):
        g = np.random.default_rng(k); sc = g.random(48); st = g.random(20); cov.append(wcp_sets(sc, np.ones(48), np.ones(20), np.column_stack([st, st]))[:, 0].mean())
    ok("WCP with equal weights has nominal coverage", .78 < np.mean(cov) < .84, np.mean(cov)); ok("ESS of equal weights = 1", abs(ess(np.ones(9)) - 1) < 1e-12)
    ok("nuclear norm: confident+balanced = 1, collapse = .707", abs(nuclear_norm(np.r_[np.ones(10), np.zeros(10)]) - 1) < 1e-9 and abs(nuclear_norm(np.ones(20)) - .5 ** .5) < 1e-9)
    fa = []
    for k in range(20):
        F = np.random.default_rng(k).normal(size=(200, 7)); L = (F[:100, 0] > 0).astype(int); ix = np.arange(100); fa.append(opls_simca(F[:100], L, F[100:], [(ix[ix % 4 != q], ix[ix % 4 == q]) for q in range(4)]))
    ok("OPLS DD-SIMCA false alarms near 5 % (20 draws)", .02 < np.mean(fa) < .08, np.mean(fa))
    q = hier_rope([.2] * 4, [.02] * 4, .02); ok("ROPE posterior", q["p_a_better"] > .97 and abs(hier_rope([0] * 4, [.001] * 4, .1)["p_rope"] - 1) < .02, q["p_a_better"])
    n = {k: sum(p.numel() for p in N().parameters()) for k, N in NETS.items()}; print(n); ok("entanglement audit nets have 480 parameters", all(n[k] == 480 for k in ("Dressed-QNN", "Separable-Dressed-QNN", "PM-Fourier-MLP", "PM-MLP")))
    import pennylane as qml
    N = NETS["Separable-Dressed-QNN"](); x = torch.randn(3, 67); h = N.enc(x, False).detach().numpy(); A_, b_, th = (N.a.detach().numpy(), N.b.detach().numpy(), N.th.detach().numpy()); dev = qml.device("default.qubit", wires=6)
    @qml.qnode(dev)
    def c(v):
        for l in range(2):
            for k in range(6): qml.RY(A_[k] * v[k] + b_[k], wires=k); qml.RZ(th[l, k, 0], wires=k); qml.RY(th[l, k, 1], wires=k)
        return [qml.expval(P(k)) for P in (qml.PauliZ, qml.PauliX) for k in range(6)]
    ok("separable circuit == PennyLane", np.abs(N(x)[1].detach().numpy() - np.array([c(v) for v in h])).max() < 1e-5)

if part in ("leakage", "all"):
    import models_p03 as M
    from nets_p03 import NETS, fit_nets
    n = 48; y = np.tile([0, 1], 24); dom = np.repeat(["a", "b", "c", "t"], 12); tr, te = np.arange(36), np.arange(36, 48)
    X = rng.normal(size=(n, 200)) + y[:, None] * .5; y2, X2 = y.copy(), X.copy(); y2[te] = 1 - y2[te]
    for md, job in (("A", dict(tr=tr, ev=te)), ("B", dict(tr=tr, ev=te, tgt=te))):          # target labels must never matter
        for nm, f in (("di-PLS v3", lambda y: M.run_dipls3(X, y, dom, job)[0]), ("SPORT", lambda y: M.run_sport([X[:, :7], X, X[:, 50:]], y, dom, job)[0]), ("GP", lambda y: M.run_gp(X[:, :11], y, dom, job)[0]), ("TabPFN", lambda y: M.run_tabpfn(X[:, :16], y, dom, job)[0])):
            ok(f"{nm} mode {md}: target labels unused", np.array_equal(f(y), f(y2)))
    X2[te] += 9
    ok("Mode A selection ignores target features", M.run_dipls3(X, y, dom, dict(tr=tr, ev=te))[1] == M.run_dipls3(X2, y, dom, dict(tr=tr, ev=te))[1])
    D = np.array([(dom == g).astype(float) for g in "abct"]); W = np.zeros((1, n)); W[0, tr] = 1
    for k in NETS:
        sh = (n, 3, 331) if "Former" in k else (n, 3, 328) if "ResNet" in k else (n, 8) if "MPS" in k else (n, 67)
        Z = rng.normal(size=sh) + (y * .8).reshape(-1, *[1] * (len(sh) - 1)); Z2 = Z.copy(); Z2[te] += 50
        a = fit_nets(k, Z, y, D, W, seeds=2, epochs=12)[0][0, tr]; b = fit_nets(k, Z2, y2, D, W, seeds=2, epochs=12)[0][0, tr]; ok(f"{k}: zero-weight rows do not influence the fit", np.abs(a - b).max() < 1e-2, f"{np.abs(a - b).max():.1e}")
