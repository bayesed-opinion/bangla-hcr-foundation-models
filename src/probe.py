"""Linear probe: multinomial logistic regression on frozen features.

Features are standardised with train statistics; the model is fitted full-batch with
L-BFGS (strong Wolfe line search) on the GPU. The L2 penalty is chosen from a fixed
grid by validation accuracy, sweeping from strongest to weakest with warm starts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

WD_GRID = tuple(10.0 ** e for e in range(-1, -8, -1))  # 1e-1 ... 1e-7


@dataclass
class ProbeResult:
    wd: float
    val_acc: float
    sweep: dict = field(default_factory=dict)   # wd -> val acc
    W: torch.Tensor | None = None
    b: torch.Tensor | None = None
    mu: torch.Tensor | None = None
    sd: torch.Tensor | None = None

    def predict(self, X: np.ndarray, dev: str = "cuda", chunk: int = 65536) -> np.ndarray:
        out = []
        for i in range(0, len(X), chunk):
            x = (torch.as_tensor(X[i:i + chunk], device=dev).float() - self.mu) / self.sd
            out.append((x @ self.W + self.b).argmax(1).cpu().numpy())
        return np.concatenate(out)


def _fit(X, y, wd, W, b, n_classes, max_iter):
    W = W.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y) + 0.5 * wd * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def fit_probe(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
              n_classes: int = 50, wds=WD_GRID, max_iter: int = 300, dev: str = "cuda") -> ProbeResult:
    Xt = torch.as_tensor(Xtr, device=dev).float()
    mu = Xt.mean(0)
    sd = Xt.std(0).clamp_min(1e-6)
    Xt = (Xt - mu) / sd
    yt = torch.as_tensor(ytr, device=dev).long()
    Xv = (torch.as_tensor(Xva, device=dev).float() - mu) / sd
    yv = torch.as_tensor(yva, device=dev).long()
    W = torch.zeros(Xt.shape[1], n_classes, device=dev)
    b = torch.zeros(n_classes, device=dev)
    best = None
    sweep = {}
    for wd in wds:
        W, b = _fit(Xt, yt, wd, W, b, n_classes, max_iter)
        acc = ((Xv @ W + b).argmax(1) == yv).float().mean().item()
        sweep[wd] = acc
        if best is None or acc > best.val_acc:
            best = ProbeResult(wd, acc, W=W.clone(), b=b.clone(), mu=mu, sd=sd)
    best.sweep = sweep
    return best


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {"acc": float((y_true == y_pred).mean()),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}


def pooled(f: dict, pool: str) -> np.ndarray:
    """Select a pooled representation from a features npz: cls | mean | cat | gap."""
    if pool == "cat":
        return np.concatenate([f["cls"], f["mean"]], axis=1)
    return f[pool]
