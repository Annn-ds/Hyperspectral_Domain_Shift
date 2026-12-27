"""Run baseline classifiers on the Orobanche minor spectra.

Examples
  python run_baselines.py --protocol within --models plsda --preproc raw,d1 --bin 1
  python run_baselines.py --protocol within,pooled,logo --models classic --preproc raw,d1,snv_d1
  python run_baselines.py --protocol within,pooled,logo --models dl --preproc d1 --repeats 3
  python run_baselines.py --protocol within,pooled,logo --models vqc --preproc sg2ch --repeats 3 --epochs 60
  python run_baselines.py --summarize
Per-fold results go to results/folds/<protocol>__<model>__<preproc>.csv (existing files are skipped
unless --overwrite), summaries to results/summary_<protocol>.csv and results/summary.md.
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

# P4 needs PennyLane, which imports jax. With sklearn 1.4 + jax 0.6, importing sklearn.model_selection
# before jax leaves jax half-initialised ("module 'jax' has no attribute 'version'"), so load jax first.
if importlib.util.find_spec("jax") is not None:
    import jax  # noqa: F401

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_all  # noqa: E402
from evaluate import fit_predict, make_splits, metrics  # noqa: E402
from models_classic import get_classic_models  # noqa: E402
from preprocess import make_preproc  # noqa: E402

CLASSIC = ["plsda", "svm_rbf", "logreg_en", "pca_lda", "knn", "rf", "lgbm"]
DL = ["cnn1d_hu", "hybridsn", "resnet1d", "spectralformer"]
VQC = ["pm_mlp", "vqc_reup0", "vqc_reup1", "vqc_reup2"]  # P4 (src/spectral_vqc.py), use --preproc sg2ch
RES = ROOT / "results"
FOLDS = RES / "folds"


def get_model(name, seed, epochs):
    if name in CLASSIC:
        return get_classic_models(seed)[name]
    if name in VQC:
        from spectral_vqc import VQCClassifier
        return VQCClassifier(arch=name, seed=seed, epochs=epochs, device="cpu"), None
    from train_dl import DLClassifier
    return DLClassifier(arch=name, seed=seed, epochs=epochs), None


def run_one(protocol, model_name, preproc, X, meta, wl, args):
    label = preproc if args.bin == 5 else f"{preproc}_b{args.bin}"
    out = FOLDS / f"{protocol}__{model_name}__{label}.csv"
    if out.exists() and not args.overwrite:
        print(f"skip {out.name} (exists)")
        return
    if preproc == "sg2ch":  # P4 two-channel input: [SNV(SG smooth), SNV(SG d1)], 5 nm bins
        from spectral_vqc import SG2ChannelPreproc
        Xp = SG2ChannelPreproc(wl).fit_transform(X)
    else:
        Xp = make_preproc(preproc, wl, bin_nm=args.bin).fit_transform(X)
    y = meta["y"].to_numpy()
    repeats = 1 if protocol == "logo" else args.repeats
    rows, t0 = [], time.time()
    for split, k, tr, te in make_splits(meta, protocol, n_repeats=repeats, seed=args.seed):
        est, grid = get_model(model_name, args.seed + k, args.epochs)
        pred, score, params, _ = fit_predict(est, grid, Xp[tr], y[tr], Xp[te], seed=args.seed + k)
        rows.append({"protocol": protocol, "split": split, "fold": k, "model": model_name,
                     "preproc": label, "n_train": len(tr), "n_test": len(te),
                     **metrics(y[te], pred, score), "params": str(params),
                     "uids": ";".join(meta["uid"].iloc[te]),
                     "y_true": "".join(map(str, y[te])), "y_pred": "".join(map(str, pred))})
    df = pd.DataFrame(rows)
    FOLDS.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    s = df.groupby("split")["acc"].mean()
    print(f"{protocol:7s} {model_name:14s} {label:9s} {time.time() - t0:6.1f}s  "
          + "  ".join(f"{k}={v:.3f}" for k, v in s.items()), flush=True)


def to_md(df):
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def summarize():
    files = sorted(FOLDS.glob("*.csv"))
    if not files:
        print("no results yet")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    md = ["# Baseline results\n",
          "Mean ± std over folds (within/pooled: repeated stratified 5-fold; logo: single train/test split, "
          "within_loo: accuracy over all left-out samples).\n"]
    for prot, d in df.groupby("protocol", sort=False):
        if prot == "within_loo":
            agg = d.groupby(["model", "preproc", "split"])["acc"].mean().unstack("split")
            agg.to_csv(RES / f"summary_{prot}.csv")
            md += [f"\n## {prot} — accuracy\n", to_md(agg.round(3)), "\n"]
            continue
        g = d.groupby(["model", "preproc", "split"])
        agg = g[["acc", "bal_acc", "f1", "auc"]].agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg.reset_index().to_csv(RES / f"summary_{prot}.csv", index=False)
        cell = g["acc"].mean().round(3).astype(str)
        if prot != "logo":
            cell = cell + " ± " + g["acc"].std().round(3).astype(str)
        tab = cell.unstack("split")
        if prot == "logo":
            auc = g["auc"].mean().unstack("split").add_prefix("AUC ")
            tab = tab.join(auc.round(3))
        md += [f"\n## {prot} — accuracy\n", to_md(tab), "\n"]
    (RES / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="within")
    ap.add_argument("--models", default="classic")
    ap.add_argument("--preproc", default="raw,d1")
    ap.add_argument("--bin", type=int, default=5, help="band binning in nm (1 = none)")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        return summarize()
    models = []
    for m in args.models.split(","):
        models += {"classic": CLASSIC, "dl": DL, "vqc": VQC, "all": CLASSIC + DL + VQC}.get(m, [m])
    X, _, meta, wl = load_all()
    for prot in args.protocol.split(","):
        for m in models:
            for p in args.preproc.split(","):
                run_one(prot, m, p, X, meta, wl, args)
    summarize()


if __name__ == "__main__":
    main()
