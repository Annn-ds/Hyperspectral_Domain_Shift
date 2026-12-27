"""Architecture diagrams: end-to-end pipeline and the layer stack of the P3/P4 models."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent
ARCH_FIG = ROOT / "results" / "figures"
BLUE, ORANGE, GREEN, PURPLE, GREY = "#dbeafb", "#fde3d3", "#d3f3ea", "#e3dcfa", "#eeeeee"


def _box(ax, x, y, w, h, text, color, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=color, ec="#555555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#191919", linespacing=1.35)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.1, shrinkA=0, shrinkB=0))


def _canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.text(0.1, h - 0.3, title, fontsize=12, color="#191919", va="center")
    return fig, ax


def fig_overview():
    fig, ax = _canvas(15, 6.6, "Pipeline 01: from ASD leaf spectra to cross-domain evaluation")
    _box(ax, 0.1, 2.3, 2.2, 1.7, "Data/raw/*.xlsx\n4 groups, 114 spectra\n2151 bands\n350–2500 nm", GREY)
    _box(ax, 3.0, 3.5, 2.7, 1.5, "raw / d1 / snv_d1\n[SNV] → SG (w15, p2)\n→ crop 400–2400\n→ 5 nm bins: 400", BLUE)
    _box(ax, 3.0, 1.3, 2.7, 1.5, "sg2ch\nSG (w25, p2), d0 and d1\n→ crop, 5 nm bins\n→ SNV: 2 × 400", BLUE)
    models = [(4.95, "P1  PLS-DA (+ VIP)", ORANGE), (3.75, "P2  SVM, LogReg-EN, PCA-LDA,\nkNN, RF, LightGBM", ORANGE),
              (2.55, "P3  1D-CNN, HybridSN-spectral,\nResNet1D, SpectralFormer-lite", GREEN),
              (1.05, "P4  VQC reup 0/1/2\n+ param-matched MLP", PURPLE)]
    for y, t, c in models:
        _box(ax, 6.5, y, 3.1, 0.95, t, c)
    for y in (4.95, 3.75, 2.55):
        _arrow(ax, 5.7, 4.25, 6.5, y + 0.47)
    _arrow(ax, 5.7, 2.0, 6.5, 1.52)
    _arrow(ax, 2.3, 3.3, 3.0, 4.25)
    _arrow(ax, 2.3, 3.0, 3.0, 2.05)
    _box(ax, 10.3, 1.9, 2.3, 2.9, "Protocols\n\nwithin: 5-fold per group\nwithin_loo (PLS-DA)\npooled: 5-fold, all 114\nlogo: train 3, test 1\n+ GH/Field, 2024/2025", GREY, 8.5)
    for y, _, _ in models:
        _arrow(ax, 9.6, y + 0.47, 10.3, 3.35)
    _box(ax, 13.1, 1.9, 1.8, 2.9, "results/\n\nfolds/*.csv\nsummary_*.csv\nsummary.md\nfigures/*.png", GREY)
    _arrow(ax, 12.6, 3.35, 13.1, 3.35)
    ax.text(0.1, 0.35, "Preprocessing has no fitted state. Scaling, PCA and hyperparameter search (P1–P2) are fitted on the training fold only.",
            fontsize=9, color="#666666")
    fig.savefig(ARCH_FIG / "architecture_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_models():
    rows = [
        ("1D-CNN (Hu)\nP3", GREEN, ["x: 1 × 400", "Conv1d 20, k=44\ntanh", "MaxPool k=11", "FC 100, tanh\ndropout 0.5", "FC 2"]),
        ("HybridSN-spectral\nP3", GREEN, ["x: 1×400×1×1", "Conv3d 8/16/32\nk = 7/5/3", "reshape to\nmap × band", "Conv2d 64, 3×3\nAvgPool 4×8", "FC 256 → 128\ndropout 0.4", "FC 2"]),
        ("ResNet1D\nP3", GREEN, ["x: 1 × 400", "Stem conv 16\nk=7, s=2", "ResBlock 16", "ResBlock 32\ns=2", "ResBlock 64\ns=2", "GAP, dropout 0.3\nFC 2"]),
        ("SpectralFormer-lite\nP3", GREEN, ["x: 400", "40 tokens × 10\n+ 1 neighbour/side", "Linear 64\n+ CLS + position", "4 Transformer\nlayers, 4 heads", "CAF skip into\nlayers 3 and 4", "CLS → LN → FC 2"]),
        ("pm_mlp\nP4 control", PURPLE, ["x: 2 × 400", "Tokenizer\nconv → pool", "10 tokens × 6", "MLP 60→12→12\ntanh", "Cosine head 2"]),
        ("vqc_reup0\nP4", PURPLE, ["x: 2 × 400", "Tokenizer\nconv → pool", "Linear 60→12\none upload", "6 qubits\n10 layers + CNOT", "⟨Z⟩, ⟨X⟩: 12", "Cosine head 2"]),
        ("vqc_reup1 / reup2\nP4", PURPLE, ["x: 2 × 400", "Tokenizer\nconv → pool", "10 tokens × 6\nupload RY/RZ", "per token: upload,\nRY/RZ, CNOT ring", "1 or 2 passes\ndepth 10 / 20", "⟨Z⟩, ⟨X⟩\nCosine head 2"]),
    ]
    h = 1.15 * len(rows) + 0.8
    fig, ax = _canvas(15, h, "Model architectures (B = 400 bands after binning)")
    for r, (name, color, blocks) in enumerate(rows):
        y = h - 1.65 - 1.15 * r
        ax.text(0.1, y + 0.42, name, fontsize=9.5, va="center", color="#191919")
        for k, t in enumerate(blocks):
            x = 2.2 + k * 2.13
            _box(ax, x, y, 1.8, 0.85, t, GREY if k == 0 else color, 8)
            if k:
                _arrow(ax, x - 0.33, y + 0.42, x, y + 0.42)
    fig.savefig(ARCH_FIG / "architecture_models.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ARCH_FIG.mkdir(parents=True, exist_ok=True)
    fig_overview()
    fig_models()
    print("architecture figures ->", ARCH_FIG)
