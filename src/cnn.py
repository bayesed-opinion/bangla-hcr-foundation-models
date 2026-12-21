"""Small CNN trained from scratch on canonical 28x28 glyphs (the conventional BHCR baseline).

VGG-style: 3 stages of [conv3x3-BN-ReLU] x2 + max-pool (32/64/128 channels), global
average pool, dropout, linear. ~290k parameters. Augmentation (GPU, per image):
random affine - rotation +-10 deg, scale 0.9-1.1, shear +-5 deg, translation +-2 px.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _stage(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 50, width: int = 32, dropout: float = 0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(_stage(1, w), _stage(w, 2 * w), _stage(2 * w, 4 * w))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * w, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=(2, 3)))


def to_input(x_uint8: torch.Tensor) -> torch.Tensor:
    """(B,28,28) uint8 -> (B,1,28,28) float, roughly zero-mean/unit-scale."""
    return (x_uint8.float().unsqueeze(1) / 255.0 - 0.1) / 0.25


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random affine per image on (B,1,H,W) normalised input; background value preserved."""
    b, _, h, _ = x.shape
    dev = x.device
    u = lambda lo, hi: torch.rand(b, device=dev, generator=gen) * (hi - lo) + lo  # noqa: E731
    rot = u(-10, 10) * math.pi / 180
    shear = u(-5, 5) * math.pi / 180
    s = u(0.9, 1.1)
    tx, ty = u(-2, 2) * 2 / h, u(-2, 2) * 2 / h
    cos, sin = torch.cos(rot), torch.sin(rot)
    theta = torch.stack([
        torch.stack([cos / s, (-sin + torch.tan(shear)) / s, tx], 1),
        torch.stack([sin / s, cos / s, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    bg = x.amin(dim=(1, 2, 3), keepdim=True)
    return F.grid_sample(x - bg, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + bg
