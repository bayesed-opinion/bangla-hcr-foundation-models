"""Stroke-width normalisation (ablation): redraw every character with the same pen width.

Applied to the canonical 28x28 images, identically for all datasets:
  28x28 -> bicubic upscale to WORK x WORK -> binarise (Otsu) -> skeletonize (1-px centre line)
  -> dilate with a disk of radius RADIUS -> slight Gaussian blur (anti-aliasing) -> area-downscale to 28.
The character's shape and position are kept; only stroke thickness (pen, scanner, photo resolution)
is equalised across datasets.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

WORK = 112   # working resolution (4x)
RADIUS = 2   # pen radius at WORK resolution (~0.5 px at 28x28); chosen with --calibrate: median ink 0.12-0.14
             # for all three datasets (originals 0.085-0.154)


def normalise_stroke(img: np.ndarray, radius: int = RADIUS) -> np.ndarray:
    """(28,28) uint8 white-on-black -> (28,28) uint8 with a uniform stroke width."""
    if img.max() == 0:
        return img.copy()
    big = cv2.resize(img, (WORK, WORK), interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    skel = skeletonize(bw > 0).astype(np.uint8) * 255
    pen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    thick = cv2.dilate(skel, pen)
    thick = cv2.GaussianBlur(thick, (5, 5), 1.0)
    return cv2.resize(thick, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
