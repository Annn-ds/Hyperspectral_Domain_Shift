"""Deep spectral baselines adapted to point spectra (1 vector per leaf, no spatial context).

All models take x of shape (N, B) and return logits (N, 2).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1D_Hu(nn.Module):
    """Hu et al. 2015 (J. Sensors 258619): conv(k1=B/9, 20 maps) -> maxpool(k2) -> FC100 -> out, tanh."""

    def __init__(self, n_bands, n_classes=2, n_maps=20, fc=100, dropout=0.5):
        super().__init__()
        k1 = max(3, n_bands // 9)
        n1 = n_bands - k1 + 1
        k2 = max(2, (n1 + 34) // 35)  # Hu et al.: n3 in [30, 40]
        self.conv = nn.Conv1d(1, n_maps, k1)
        self.pool = nn.MaxPool1d(k2)
        self.fc = nn.Linear(n_maps * (n1 // k2), fc)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(fc, n_classes)

    def forward(self, x):
        h = self.pool(torch.tanh(self.conv(x.unsqueeze(1))))
        h = torch.tanh(self.fc(h.flatten(1)))
        return self.out(self.drop(h))


class HybridSNSpectral(nn.Module):
    """HybridSN (Roy et al. 2019) adapted to point spectra.

    Original: 3D conv 8@3x3x7, 16@3x3x5, 32@3x3x3 on an S x S x B patch, reshape to
    (S', S', 32*B'), Conv2D 64@3x3, FC256 -> FC128 (dropout 0.4) -> softmax.
    Here the spatial size is 1x1, so the 3D kernels become (7,1,1)/(5,1,1)/(3,1,1) over the
    spectral axis (implemented literally with Conv3d), and the 2D conv runs over the
    (feature-map x band) plane of the 3D output instead of the absent spatial plane.
    An adaptive pool keeps the flattened size fixed so FC256 stays small enough for ~100 samples.
    """

    def __init__(self, n_bands, n_classes=2, dropout=0.4, pool_hw=(4, 8)):
        super().__init__()
        self.c3 = nn.Sequential(
            nn.Conv3d(1, 8, (7, 1, 1)), nn.ReLU(),
            nn.Conv3d(8, 16, (5, 1, 1)), nn.ReLU(),
            nn.Conv3d(16, 32, (3, 1, 1)), nn.ReLU(),
        )
        self.c2 = nn.Sequential(nn.Conv2d(1, 64, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(pool_hw))
        self.head = nn.Sequential(
            nn.Linear(64 * pool_hw[0] * pool_hw[1], 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        h = self.c3(x[:, None, :, None, None])          # (N, 32, B', 1, 1)
        h = h.squeeze(-1).squeeze(-1).unsqueeze(1)       # (N, 1, 32, B') feature-map x band plane
        h = self.c2(h)
        return self.head(h.flatten(1))


class _ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                   if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.sc(x))


class ResNet1D(nn.Module):
    """Small 1D ResNet over the spectral axis (generic deep spectral baseline)."""

    def __init__(self, n_bands, n_classes=2, width=16, dropout=0.3):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv1d(1, w, 7, 2, 3, bias=False), nn.BatchNorm1d(w), nn.ReLU())
        self.blocks = nn.Sequential(_ResBlock(w, w, 1), _ResBlock(w, 2 * w, 2), _ResBlock(2 * w, 4 * w, 2))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * w, n_classes))

    def forward(self, x):
        h = self.blocks(self.stem(x.unsqueeze(1)))
        return self.head(h.mean(-1))


class SpectralFormerLite(nn.Module):
    """SpectralFormer (Hong et al. 2021), pixel-wise variant, scaled down.

    - Group-wise spectral embedding (GSE): bands are split into tokens of `patch` bands; each token
      also sees its `n_neighbor` neighbouring groups on each side (unfold), then a linear embedding.
    - CLS token + learned position embedding, Transformer encoder.
    - Cross-layer adaptive fusion (CAF): output of layer l-2 is fused into layer l via a learned
      1x1 conv over the concatenated features (as in the paper's CAF skip).
    """

    def __init__(self, n_bands, n_classes=2, patch=10, n_neighbor=1, dim=64, depth=4,
                 heads=4, dropout=0.1):
        super().__init__()
        self.patch, self.nn_ = patch, n_neighbor
        self.n_tok = n_bands // patch
        self.embed = nn.Linear(patch * (2 * n_neighbor + 1), dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, self.n_tok + 1, dim) * 0.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
            for _ in range(depth)])
        self.caf = nn.ModuleList([nn.Conv1d(2 * (self.n_tok + 1), self.n_tok + 1, 1)
                                  for _ in range(max(0, depth - 2))])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, n_classes)

    def forward(self, x):
        n = x.shape[0]
        g = x[:, : self.n_tok * self.patch].reshape(n, self.n_tok, self.patch)   # (N, T, p)
        if self.nn_:
            gp = F.pad(g.transpose(1, 2), (self.nn_, self.nn_), mode="replicate")  # (N, p, T+2k)
            g = gp.unfold(2, 2 * self.nn_ + 1, 1)                                   # (N, p, T, 2k+1)
            g = g.permute(0, 2, 3, 1).reshape(n, self.n_tok, -1)
        h = torch.cat([self.cls.expand(n, -1, -1), self.embed(g)], 1) + self.pos
        outs = [h]
        for i, layer in enumerate(self.layers):
            if i >= 2:
                h = self.caf[i - 2](torch.cat([h, outs[i - 1]], 1))
            h = layer(h)
            outs.append(h)
        return self.out(self.norm(h[:, 0]))


ARCHS = {
    "cnn1d_hu": CNN1D_Hu,
    "hybridsn": HybridSNSpectral,
    "resnet1d": ResNet1D,
    "spectralformer": SpectralFormerLite,
}
