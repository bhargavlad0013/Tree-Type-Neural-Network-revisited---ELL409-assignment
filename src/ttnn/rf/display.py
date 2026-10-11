"""Overlay geometry (spec 5.3): diverging blue-white-red, symmetric around 0, alpha 0.55 over a desaturated copy."""
from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

CMAP = matplotlib.colormaps["bwr"]


def upsample_map(m: np.ndarray, size: int = 256, _bug: str | None = None) -> np.ndarray:
    """64x64 (or coarser) map -> size x size, bicubic. `_bug` exists ONLY so test 11 can prove the test catches it."""
    if _bug == "transpose":
        m = m.T
    if _bug == "flipv":
        m = m[::-1]
    t = torch.from_numpy(np.ascontiguousarray(m)).float()[None, None]
    return F.interpolate(t, size=(size, size), mode="bicubic", align_corners=False)[0, 0].numpy()


def overlay(img: np.ndarray, m: np.ndarray, vmax: float | None = None, alpha: float = 0.55, _bug: str | None = None) -> np.ndarray:
    """img (S,S,3) float [0,1]; map m (h,w) signed. Red = supports dog (>0), blue = supports cat (<0).
    vmax=None: scaled to the map's own max|.| (the caption must say so); a number gives a shared scale."""
    S = img.shape[0]
    if _bug == "rgb":
        img = img[..., ::-1]
    grey = img.mean(-1, keepdims=True)
    base = 0.5 * grey + 0.5 * (0.5 * img + 0.5 * grey)                      # desaturated copy
    mm = upsample_map(m, S, _bug)
    v = float(np.abs(m).max()) if vmax is None else float(vmax)
    v = max(v, 1e-12)
    rgb = CMAP(np.clip(mm / v, -1, 1) * 0.5 + 0.5)[..., :3]
    return (1 - alpha) * base + alpha * rgb
