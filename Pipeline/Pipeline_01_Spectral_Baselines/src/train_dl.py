"""sklearn-compatible wrapper for the deep spectral models.

No validation split is held out (folds have only 16-90 training spectra): a fixed epoch budget,
weight decay, dropout, augmentation and a small seed ensemble are used instead of early stopping.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin

from models_dl import ARCHS


class DLClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, arch="hybridsn", epochs=150, lr=1e-3, weight_decay=1e-2, batch_size=16,
                 n_seeds=3, augment=True, mixup_alpha=0.2, noise_std=0.05, seed=0, device=None):
        self.arch = arch
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.n_seeds = n_seeds
        self.augment = augment
        self.mixup_alpha = mixup_alpha
        self.noise_std = noise_std
        self.seed = seed
        self.device = device

    def _dev(self):
        return self.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _augment(self, xb, gen):
        n, b = xb.shape
        # band-wise noise, global gain and offset (in standardized feature space)
        xb = xb + self.noise_std * torch.randn(n, b, device=xb.device, generator=gen)
        gain = 1 + 0.1 * (torch.rand(n, 1, device=xb.device, generator=gen) - 0.5)
        off = 0.2 * (torch.rand(n, 1, device=xb.device, generator=gen) - 0.5)
        return xb * gain + off

    def fit(self, X, y):
        dev = self._dev()
        self.classes_ = np.unique(y)
        X = np.asarray(X, np.float32)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-8
        Xt = torch.tensor((X - self.mu_) / self.sd_, device=dev)
        yt = torch.tensor(np.asarray(y), dtype=torch.long, device=dev)
        self.models_, self.losses_ = [], []
        for s in range(self.n_seeds):
            seed = self.seed * 1000 + s
            torch.manual_seed(seed)
            gen = torch.Generator(device=dev).manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = ARCHS[self.arch](X.shape[1]).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
            n = len(Xt)
            losses = []
            for _ in range(self.epochs):
                model.train()
                perm = torch.randperm(n, device=dev, generator=gen)
                tot = 0.0
                for i in range(0, n, self.batch_size):
                    idx = perm[i:i + self.batch_size]
                    if len(idx) < 2:
                        continue
                    xb, yb = Xt[idx], F.one_hot(yt[idx], 2).float()
                    if self.augment:
                        xb = self._augment(xb, gen)
                        if self.mixup_alpha > 0:
                            lam = float(rng.beta(self.mixup_alpha, self.mixup_alpha))
                            j = torch.randperm(len(idx), device=dev, generator=gen)
                            xb = lam * xb + (1 - lam) * xb[j]
                            yb = lam * yb + (1 - lam) * yb[j]
                    loss = torch.sum(-yb * F.log_softmax(model(xb), 1), 1).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += loss.item() * len(idx)
                sched.step()
                losses.append(tot / n)
            model.eval()
            self.models_.append(model)
            self.losses_.append(losses)
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        dev = self._dev()
        Xt = torch.tensor((np.asarray(X, np.float32) - self.mu_) / self.sd_, device=dev)
        p = torch.stack([F.softmax(m(Xt), 1) for m in self.models_]).mean(0)
        return p.cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
