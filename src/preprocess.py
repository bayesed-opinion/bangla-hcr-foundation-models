"""Canonical preprocessing shared by all datasets.

Every image, whatever its source, goes through the same steps so that
cross-dataset differences reflect handwriting, not image format:

1. grayscale, uint8
2. polarity: ink is white on black (AIBangla photos are dark-on-light -> inverted)
3. background suppression: pixels outside the ink mask are set to 0 (ink keeps its
   grey-level so anti-aliasing / stroke intensity is preserved). Ink mask:
   - clean scans (BanglaLekha, Ekush): global Otsu threshold
   - photos (AIBangla): paper shading flattened (max-filter background estimate,
     divided out), then an adaptive (local) threshold, then printed form-box edges
     near the border and line-like / side-spanning border components are erased
4b. drop tiny specks, BUT keep a small mark that sits next to the character and is not tiny
    relative to the character (v5, 23 Dec 2026): the speck threshold is a fraction of the whole
    image, and in AIBangla's photographed form boxes the character is small, so v4 erased the nukta
    dot of ড় ঢ় য় in ~1/4-1/3 of test images (scripts/check_dots.py)
5. crop to the bounding box of the remaining ink
6. pad to a square with a fixed margin, resize to CANON x CANON (area interpolation)

CANON = 28 because Ekush is only distributed at 28x28; downsampling everything to
the lowest common resolution keeps the comparison fair.
"""
from __future__ import annotations

import cv2
import numpy as np

CANON = 28
MARGIN = 0.12          # fraction of the square side left as padding on each side
LINE_FRAC = 0.5        # a line must span >= this fraction of the image side to count as a box edge
EDGE_BAND = 0.2        # ...and lie within this outer fraction of the image (box edges, not matras)
THIN_FRAC = 0.06       # border-touching component this thin (fraction of side) is a line, not ink
SPAN_FRAC = 0.85       # border-touching component spanning this much of a side is a paper/box edge
ADAPT_C = 12           # adaptive threshold: ink must be this much darker than its neighbourhood
MIN_SPECK_FRAC = 0.002 # connected components smaller than this fraction of the image area are noise...
RESCUE_FRAC = 0.01     # ...unless >= this fraction of the character's ink (a nukta is ~2-7%)
RESCUE_REACH = 0.35    # ...and its centre lies within the character's box grown by this fraction of its size
RESCUE_ASPECT = 3.0    # ...and it is compact (long side / short side <= this) and off the image edge:
                       #    a dot, not a leftover fragment of the printed form box


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.astype(np.uint8)


def normalise_polarity(g: np.ndarray) -> np.ndarray:
    """Make ink bright on dark background, deciding from the image border."""
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    return 255 - g if np.median(border) > 127 else g


def box_line_mask(binary: np.ndarray) -> np.ndarray:
    """Mask of printed form-box edges: long straight lines lying in the outer band of the image.

    Restricting to the outer band matters: Bangla letters have a long horizontal
    headline (matra) that a plain line detector would erase.
    """
    h, w = binary.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(w * LINE_FRAC)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(h * LINE_FRAC))))
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk)
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vk)
    band_y, band_x = int(h * EDGE_BAND), int(w * EDGE_BAND)
    horiz[band_y: h - band_y, :] = 0
    vert[:, band_x: w - band_x] = 0
    return cv2.dilate(horiz | vert, np.ones((5, 5), np.uint8))


def drop_border_lines(binary: np.ndarray) -> np.ndarray:
    """Remove border-touching components that look like form/paper edges, not handwriting.

    A border-touching component is dropped if it is line-like (its thin side is
    <= THIN_FRAC of the image side) or if it spans nearly a whole side
    (>= SPAN_FRAC). Character strokes that merely touch the crop edge are kept.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = binary.shape
    x, y, bw, bh = (stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP],
                    stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    touches = (x <= 1) | (y <= 1) | (x + bw >= w - 1) | (y + bh >= h - 1)
    line_like = (np.minimum(bw / w, bh / h) <= THIN_FRAC) & (np.maximum(bw / w, bh / h) >= 0.25)
    spanning = (bw >= SPAN_FRAC * w) | (bh >= SPAN_FRAC * h)
    drop = touches & (line_like | spanning)
    drop[0] = True  # background label
    out = binary.copy()
    out[drop[lab]] = 0
    return out if out.any() else binary   # never erase everything


def flatten_background(g: np.ndarray) -> np.ndarray:
    """Remove uneven paper illumination/shading from a dark-ink-on-light-paper photo.

    The paper brightness is estimated with a max filter wider than any pen stroke
    (which erases the thin dark ink) plus a median blur, and divided out, so the
    paper becomes uniformly white whatever its shade (grey boxes, shadows).
    """
    k = max(15, (min(g.shape) // 12) | 1)  # min/6 tested: fewer hollow strokes but 4x more empty outputs
    bg = cv2.medianBlur(cv2.dilate(g, np.ones((k, k), np.uint8)), k)
    flat = g.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
    return np.clip(flat * 255, 0, 255).astype(np.uint8)


def speck_filter(binary: np.ndarray, rescue: bool = True) -> np.ndarray:
    """Boolean ink mask: components >= MIN_SPECK_FRAC of the image, plus (rescue) small components close to
    them that are >= RESCUE_FRAC of their ink, such as the nukta dot."""
    n, lab, stats, cen = cv2.connectedComponentsWithStats(binary, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = area[1:] >= MIN_SPECK_FRAC * binary.size
    if rescue and keep.any():
        big = np.flatnonzero(keep)
        x0 = stats[big, cv2.CC_STAT_LEFT].min()
        y0 = stats[big, cv2.CC_STAT_TOP].min()
        x1 = (stats[big, cv2.CC_STAT_LEFT] + stats[big, cv2.CC_STAT_WIDTH]).max()
        y1 = (stats[big, cv2.CC_STAT_TOP] + stats[big, cv2.CC_STAT_HEIGHT]).max()
        reach = RESCUE_REACH * max(x1 - x0, y1 - y0)
        min_area = max(4, RESCUE_FRAC * area[big].sum())
        for i in np.flatnonzero(~keep[1:]) + 1:          # small components (0 = background)
            cx, cy = cen[i]
            l, t, w, h = stats[i, :4]
            compact = max(w, h) <= RESCUE_ASPECT * min(w, h)
            off_edge = l > 0 and t > 0 and l + w < binary.shape[1] and t + h < binary.shape[0]
            if (area[i] >= min_area and compact and off_edge
                    and x0 - reach <= cx <= x1 + reach and y0 - reach <= cy <= y1 + reach):
                keep[i] = True
    return keep[lab]


def canonicalise(img: np.ndarray, size: int = CANON, photo_cleanup: bool = False, rescue: bool = True) -> np.ndarray:
    """photo_cleanup=True for photographed form crops (AIBangla): flattens the paper
    background and removes box edges, shadows and paper borders before the shared
    steps. Off for already-clean scans."""
    g = to_gray(img)
    if photo_cleanup:
        if np.median(g) < 127:      # unexpected light-on-dark photo: make it dark-on-light first
            g = 255 - g
        flat = cv2.GaussianBlur(flatten_background(g), (3, 3), 0)
        # adaptive threshold: ink must be darker than its local neighbourhood, so large
        # uniform regions (shaded box interiors, shadows) can never become "ink"
        block = max(15, (min(g.shape) // 8) | 1)
        local = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, block, ADAPT_C)
        # ...and also dark globally (Otsu on the flattened image), which rejects paper texture
        _, glob = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        binary = local & glob
        binary[box_line_mask(binary) > 0] = 0
        binary = drop_border_lines(binary)
        g = 255 - flat               # ink bright on dark, like the scanned datasets
        # black level = typical paper brightness (median, robust to leftover shading)
        thr = float(np.median(g[binary == 0])) if (binary == 0).any() else 0.0
    else:
        g = normalise_polarity(g)
        blur = cv2.GaussianBlur(g, (3, 3), 0) if min(g.shape) > 40 else g
        thr, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = speck_filter(binary, rescue)
    if not mask.any():                      # nothing survived: fall back to the raw threshold
        mask = binary > 0
    if not mask.any():
        return np.zeros((size, size), np.uint8)
    ink = np.where(mask, g, 0).astype(np.float32)
    # stretch ink intensities to the full range so all datasets share a contrast scale
    vals = ink[mask]
    lo, hi = float(thr), float(np.percentile(vals, 99))
    ink = np.clip((ink - lo) / max(hi - lo, 1.0), 0, 1) * 255 * mask
    ys, xs = np.nonzero(mask)
    crop = ink[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    side = int(round(max(crop.shape) / (1 - 2 * MARGIN)))
    canvas = np.zeros((side, side), np.float32)
    y0, x0 = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[y0: y0 + crop.shape[0], x0: x0 + crop.shape[1]] = crop
    out = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return np.clip(out, 0, 255).astype(np.uint8)
