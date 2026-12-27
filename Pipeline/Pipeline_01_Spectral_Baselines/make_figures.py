"""Figures: class-mean spectra (raw & 1st derivative), PLS-DA VIP per group, baseline accuracy comparison."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data import load_all  # noqa: E402
from models_classic import PLSDA, vip_scores  # noqa: E402
from preprocess import make_preproc  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402

FIG = ROOT / "results" / "figures"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CLS = {0: ("healthy", "#257de0"), 1: ("parasitized", "#f47230")}
REGIONS = [(400, 700, "VIS"), (700, 750, "red edge"), (750, 1300, "NIR"), (1300, 2400, "SWIR")]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlesize": 10, "axes.titlecolor": TEXT,
})


def shade_regions(ax):
    for i, (a, b, name) in enumerate(REGIONS):
        if i % 2:
            ax.axvspan(a, b, color="#f4f4f4", zorder=0, lw=0)


def fig_spectra(X, meta, wl):
    groups = list(meta["group"].unique())
    fig, axes = plt.subplots(2, len(groups), figsize=(14, 6), sharex=True, sharey="row")
    for row, name in enumerate(["raw", "d1"]):
        pp = make_preproc(name, wl, bin_nm=1)
        Xp, w = pp.fit_transform(X), pp.out_wavelengths()
        for j, g in enumerate(groups):
            ax = axes[row, j]
            shade_regions(ax)
            for c, (lab, col) in CLS.items():
                m = ((meta.group == g) & (meta.y == c)).to_numpy()
                mu, sd = Xp[m].mean(0), Xp[m].std(0)
                ax.fill_between(w, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
                ax.plot(w, mu, color=col, lw=1.5, label=f"{lab} (n={m.sum()})")
            if row == 0:
                ax.set_title(g.replace("_", " "))
                ax.legend(loc="upper left", fontsize=8)
            if j == 0:
                ax.set_ylabel("Reflectance" if name == "raw" else "1st derivative (SG, w=15)")
            if row == 1:
                ax.set_xlabel("Wavelength (nm)")
    fig.suptitle("Class-mean spectra ± 1 SD (400–2400 nm)", color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "spectra_mean_by_class.png", dpi=150)
    plt.close(fig)


def fig_vip(X, meta, wl):
    groups = list(meta["group"].unique())
    pp = make_preproc("d1", wl, bin_nm=1)
    Xp, w = pp.fit_transform(X), pp.out_wavelengths()
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 8), sharex=True)
    rows = []
    for ax, g in zip(axes, groups):
        m = (meta.group == g).to_numpy()
        y = meta.y.to_numpy()[m]
        gs = GridSearchCV(PLSDA(), {"n_components": list(range(1, 11))},
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="accuracy").fit(Xp[m], y)
        vip = vip_scores(gs.best_estimator_.pls_)
        shade_regions(ax)
        ax.plot(w, vip, color="#257de0", lw=1)
        ax.axhline(1, color=TEXT2, lw=0.8, ls="--")
        ax.set_ylabel("VIP")
        ax.set_title(f"{g.replace('_', ' ')} — PLS-DA on 1st derivative, {gs.best_params_['n_components']} comp.",
                     loc="left", pad=16 if g == groups[0] else 6)
        for a, b, name in REGIONS:
            sel = (w >= a) & (w < b)
            rows.append({"group": g, "region": name, "frac_VIP>1": float((vip[sel] > 1).mean()),
                         "n_VIP>1": int((vip[sel] > 1).sum())})
    for a, b, name in REGIONS:
        axes[0].text((a + b) / 2, 1.02, name, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", color=TEXT2, fontsize=8)
    axes[-1].set_xlabel("Wavelength (nm)")
    fig.tight_layout()
    fig.savefig(FIG / "vip_plsda_d1.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "vip_by_region.csv", index=False)


def fig_diff(X, meta, wl):
    """Parasitized minus healthy class-mean reflectance per group."""
    pp = make_preproc("raw", wl, bin_nm=1)
    Xp, w = pp.fit_transform(X), pp.out_wavelengths()
    cols = {"2024_GH": "#257de0", "2024_Field": "#f47230", "2025_GH": "#00b894", "2025_Field": "#6a4ce2"}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    shade_regions(ax)
    for g, col in cols.items():
        m = (meta.group == g).to_numpy()
        y = meta.y.to_numpy()[m]
        d = Xp[m][y == 1].mean(0) - Xp[m][y == 0].mean(0)
        ax.plot(w, d, color=col, lw=1.6, label=g.replace("_", " "))
    ax.axhline(0, color=TEXT2, lw=0.8)
    for a, b, name in REGIONS:
        ax.text((a + b) / 2, 1.01, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color=TEXT2, fontsize=8)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance: parasitized − healthy")
    ax.legend(loc="lower right", ncol=4, fontsize=8)
    ax.set_title("Difference of class means (raw reflectance)", loc="left", pad=16)
    fig.tight_layout()
    fig.savefig(FIG / "diff_parasitized_minus_healthy.png", dpi=150)
    plt.close(fig)


def fig_results():
    s = ROOT / "results" / "summary_within.csv"
    lg = ROOT / "results" / "summary_logo.csv"
    if not s.exists():
        return
    d = pd.read_csv(s)
    d = d[d.preproc.isin(["d1", "sg2ch"])]  # P1–P3 d1 + P4 sg2ch
    groups = sorted(d.split.unique())
    order = d.groupby("model")["acc_mean"].mean().sort_values().index.tolist()
    panels = [("within-group (5-fold CV; d1, P4: sg2ch)", d, groups)]
    if lg.exists():
        l2 = pd.read_csv(lg)
        l2 = l2[l2.preproc.isin(["d1", "sg2ch"])]
        panels.append(("cross-domain transfer", l2, ["GH->Field", "Field->GH", "2024->2025", "2025->2024"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 0.45 * len(order) + 1.8), sharey=True)
    axes = np.atleast_1d(axes)
    markers = ["o", "s", "D", "^"]
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    yy = {m: i for i, m in enumerate(order)}
    for ax, (title, df, splits) in zip(axes, panels):
        for k, sp in enumerate(splits):
            sub = df[df.split == sp]
            off = (k - (len(splits) - 1) / 2) * 0.15
            ax.scatter(sub.acc_mean, [yy[m] + off for m in sub.model], s=36, marker=markers[k], color=cols[k],
                       edgecolor="white", linewidth=1, label=sp.replace("_", " "), zorder=3)
        ax.axvline(0.5, color=TEXT2, lw=0.8, ls=":")
        ax.set_xlim(0.3, 1.02)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Accuracy")
        ax.legend(loc="lower left", fontsize=7, ncol=2)
    axes[0].set_yticks(range(len(order)), order)
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_by_model.png", dpi=150)
    plt.close(fig)


CM_MODELS = [("spectralformer", "d1", "SpectralFormer (P3)"), ("logreg_en", "d1", "LogReg-EN (P2)"),
             ("plsda", "d1", "PLS-DA (P1)"), ("resnet1d", "d1", "ResNet1D (P3)"),
             ("pm_mlp", "sg2ch", "pm_mlp (P4 control)"), ("vqc_reup1", "sg2ch", "vqc_reup1 (P4)")]
CLASSES = ["healthy", "parasitized"]


def confusion(protocol, model, preproc, split_prefix=None, split=None):
    d = pd.read_csv(ROOT / "results" / "folds" / f"{protocol}__{model}__{preproc}.csv", dtype={"y_true": str, "y_pred": str})
    if split_prefix:
        d = d[d.split.str.startswith(split_prefix)]
    if split:
        d = d[d.split == split]
    cm = np.zeros((2, 2), int)
    for t, p in zip(d.y_true, d.y_pred):
        for a, b in zip(t, p):
            cm[int(a), int(b)] += 1
    return cm


def draw_cm(ax, cm, title, show_counts=True):
    pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            txt = f"{pct[i, j]:.0%}" + (f"\n({cm[i, j]})" if show_counts else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=11,
                    color="white" if pct[i, j] > 0.55 else TEXT)
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES, rotation=90, va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_confusion():
    # 1) within (pooled over 4 groups, all folds and repeats; row-normalised) and 2) logo (4 held-out groups, each sample once)
    for protocol, prefix, fname, counts, sup in [
            ("within", None, "cm_within.png", False, "Within-group CV: row-normalised, all folds and repeats of the 4 groups"),
            ("logo", "test=", "cm_logo.png", True, "Leave-one-group-out: each of the 114 samples predicted once, by a model trained on the other 3 groups")]:
        fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
        for ax, (m, pp, lab) in zip(axes.ravel(), CM_MODELS):
            cm = confusion(protocol, m, pp, split_prefix=prefix)
            draw_cm(ax, cm, f"{lab}  acc {np.trace(cm) / cm.sum():.2f}", show_counts=counts)
        fig.suptitle(sup, x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=150)
        plt.close(fig)
    # 3) per held-out group for the best cross-domain model vs VQC
    groups = ["2024_GH", "2024_Field", "2025_GH", "2025_Field"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for r, (m, pp, lab) in enumerate([CM_MODELS[0], CM_MODELS[5]]):
        for c, g in enumerate(groups):
            cm = confusion("logo", m, pp, split=f"test={g}")
            draw_cm(axes[r, c], cm, f"{lab}\ntest = {g.replace('_', ' ')}  acc {np.trace(cm) / cm.sum():.2f}")
    fig.tight_layout()
    fig.savefig(FIG / "cm_logo_by_group.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    X, _, meta, wl = load_all()
    if "--results-only" not in sys.argv:
        fig_spectra(X, meta, wl)
        fig_vip(X, meta, wl)
        fig_diff(X, meta, wl)
    fig_results()
    fig_confusion()
    print("figures ->", FIG)
