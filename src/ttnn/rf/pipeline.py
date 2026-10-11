"""Differentiable image -> feature pipeline Phi_view (Section 3 spec, 3.1) built from the SAVED Section 1 fitted state.

Network-resolution input x: float32 in [0,1], shape (B,3,H,W) with H = W = 64 for the ResNet views (mid, sem) and
32 for `low`. For CIFAR the stored 32x32 image is first upsampled to 64x64 (bilinear, antialias, exactly like the
feature extraction); for Cats-vs-Dogs the stored 64x64 centre crop is used directly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import _p, pool_name
from ..features import MEAN, STD, _resnet, load_views
from ..data import make_task
from ..config import load_config

D_FEAT = 64
BASELINE = (0.485, 0.456, 0.406)          # constant ImageNet-mean colour (the baseline image b)
NET_RES = {"low": 32, "mid": 64, "sem": 64}
GRID = {"low": (32, 32), "mid": (4, 4), "sem": (2, 2)}          # feature grid before GAP (low: input grid)
THEORETICAL_RF = {"mid": 211, "sem": 435}


def baseline_image(view: str) -> torch.Tensor:
    r = NET_RES[view]
    return torch.tensor(BASELINE, dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, r, r).clone()


def load_native(task: str, view: str, pool_idx: np.ndarray, cache_root) -> np.ndarray:
    """uint8 images (n,H,W,3) as stored: low -> pix32 (both tasks); mid/sem -> img64 (catsdogs) or pix32 (CIFAR)."""
    pool = pool_name(task)
    d = cache_root / "pools" / pool
    fn = "img64.npy" if (task == "catsdogs" and view != "low") else "pix32.npy"
    A = np.load(d / fn, mmap_mode="r")
    return np.asarray(A[np.asarray(pool_idx)])


def to_net_input(native_u8: np.ndarray, task: str, view: str) -> torch.Tensor:
    """uint8 (n,H,W,3) -> float (n,3,R,R) in [0,1] at network resolution (CIFAR: bilinear antialias 32->64)."""
    x = torch.from_numpy(np.ascontiguousarray(native_u8)).float().div(255).permute(0, 3, 1, 2)
    R = NET_RES[view]
    if x.shape[2] != R:
        x = F.interpolate(x, size=(R, R), mode="bilinear", align_corners=False, antialias=True)
    return x


class Phi(nn.Module):
    """x (B,3,R,R) in [0,1] -> whitened PCA features (B,64). Differentiable; frozen weights; BatchNorm in eval."""

    def __init__(self, view: str, state: dict, d: int = D_FEAT):
        super().__init__()
        self.view, self.d = view, d
        if view != "low":
            m = _resnet()
            self.trunk = nn.ModuleList([m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3] + ([m.layer4] if view == "sem" else []))
            for p in self.parameters():
                p.requires_grad_(False)
            self.register_buffer("mean", MEAN.clone()); self.register_buffer("std", STD.clone())
            self.register_buffer("s_mu", torch.tensor(state["scaler_mean"], dtype=torch.float32))
            self.register_buffer("s_sd", torch.tensor(state["scaler_std"], dtype=torch.float32))
        comp = np.asarray(state["pca_components"])[:d]
        ev = np.asarray(state["explained_variance"])[:d]
        self.register_buffer("pca_mu", torch.tensor(state["pca_mean"], dtype=torch.float32))
        self.register_buffer("W", torch.tensor(comp / np.sqrt(ev)[:, None], dtype=torch.float32))      # (d, D)
        self.eval()

    def pooled(self, x: torch.Tensor, return_act: bool = False):
        """ResNet source features: (B,C) global average pool (and the last activation map (B,C,h,w))."""
        h = (x - self.mean) / self.std
        for layer in self.trunk:
            h = layer(h)
        u = h.mean((2, 3))
        return (u, h) if return_act else u

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.view == "low":
            z = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)               # HWC flatten, /255 already applied
        else:
            z = (self.pooled(x) - self.s_mu) / self.s_sd
        return (z - self.pca_mu) @ self.W.T


_STATE_CACHE: dict = {}


def get_state(task: str, view: str) -> dict:
    """Fitted scaler / PCA state saved by Section 1 (never refitted)."""
    key = task
    if key not in _STATE_CACHE:
        cfg = load_config(overrides={"task.name": task})
        t = make_task(cfg)
        _STATE_CACHE[key] = load_views(cfg, t)
    return _STATE_CACHE[key].state[view]


_PHI: dict = {}


def get_phi(task: str, view: str) -> Phi:
    if (task, view) not in _PHI:
        _PHI[(task, view)] = Phi(view, get_state(task, view))
    return _PHI[(task, view)]


def phi_batched(phi: Phi, x: torch.Tensor, bs: int = 256) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([phi(x[i:i + bs]) for i in range(0, len(x), bs)])
