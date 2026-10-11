"""Attribution methods (spec 3.3): occlusion (primary), integrated gradients, exact CAM, exact linear template.
Maps are arrays at the network-input grid (R x R, R = 64 or 32); `to_display` brings them to the common 64 x 64 grid."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .pipeline import BASELINE, Phi, baseline_image

N_WIN = 13


# ------------------------------------------------------------------ occlusion
def window_positions(R: int, side: int | None = None, stride: int | None = None) -> list[tuple[int, int, int]]:
    """Occlusion windows: side = R/4, stride = R/16 (16 and 4 px at R = 64; 8 and 2 px at R = 32) -> 13 x 13 windows.
    Returns (top, left, side) triples in raster order."""
    side = R // 4 if side is None else side
    stride = R // 16 if stride is None else stride
    pos = list(range(0, R - side + 1, stride)) if side > 0 else [0]
    return [(t, l, side) for t in pos for l in pos]


def occluded_batch(x: torch.Tensor, base: torch.Tensor, wins=None) -> torch.Tensor:
    """x (3,R,R) -> (n_win,3,R,R): each window replaced by the baseline colour."""
    R = x.shape[-1]
    wins = window_positions(R) if wins is None else wins
    out = x.unsqueeze(0).repeat(len(wins), 1, 1, 1)
    for k, (t, l, s) in enumerate(wins):
        out[k, :, t:t + s, l:l + s] = base[0, :, :1, :1].expand(3, s, s)
    return out


def occ_pixel_map(g0: float | torch.Tensor, g_occ: torch.Tensor, R: int, wins=None) -> np.ndarray:
    """O[r] = g(x) - g(x with window r replaced); each pixel gets the mean of O over the windows covering it."""
    wins = window_positions(R) if wins is None else wins
    O = (torch.as_tensor(g0, dtype=torch.float32) - g_occ).numpy()
    acc, cnt = np.zeros((R, R), np.float64), np.zeros((R, R), np.float64)
    for o, (t, l, s) in zip(O, wins):
        acc[t:t + s, l:l + s] += o
        cnt[t:t + s, l:l + s] += 1
    return (acc / np.maximum(cnt, 1)).astype(np.float32)


def flip_pixel_map(flips: np.ndarray, R: int, wins=None) -> np.ndarray:
    """Decision-flip map: fraction of the windows covering a pixel whose removal flips the prediction."""
    wins = window_positions(R) if wins is None else wins
    acc, cnt = np.zeros((R, R)), np.zeros((R, R))
    for f, (t, l, s) in zip(flips, wins):
        acc[t:t + s, l:l + s] += float(f)
        cnt[t:t + s, l:l + s] += 1
    return (acc / np.maximum(cnt, 1)).astype(np.float32)


def phi_with_occlusions(phi: Phi, x: torch.Tensor, base: torch.Tensor, wins=None) -> torch.Tensor:
    """(1 + n_win, 64): row 0 = original image, rows 1.. = occluded variants in raster window order."""
    xb = torch.cat([x.unsqueeze(0), occluded_batch(x, base, wins)])
    with torch.no_grad():
        return torch.cat([phi(xb[i:i + 256]) for i in range(0, len(xb), 256)])


def to_display(m: np.ndarray, size: int = 64) -> np.ndarray:
    """Bring a map to the common 64 x 64 display grid (bilinear when it is coarser)."""
    if m.shape[-1] == size:
        return m
    t = torch.from_numpy(np.ascontiguousarray(m)).float()[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


# ------------------------------------------------------------------ integrated gradients
def integrated_gradients(phi: Phi, node_fns: list, x: torch.Tensor, base: torch.Tensor, steps: int = 32,
                         max_rel_err: float = 0.02, max_steps: int = 128):
    """IG of each node score g_v = f_v(Phi(.)) w.r.t. the [0,1] input pixels. Baseline `base`, Riemann midpoints.
    x (3,R,R). Returns maps (n_nodes,R,R), steps used (n_nodes), relative completeness error (n_nodes).
    A node whose relative completeness error exceeds `max_rel_err` is recomputed with doubled steps (up to `max_steps`, default 128 as in the spec)."""
    R = x.shape[-1]
    d = (x - base[0]).unsqueeze(0)
    with torch.no_grad():
        g_x = torch.stack([fn(phi(x.unsqueeze(0))) for fn in node_fns]).flatten()
        g_b = torch.stack([fn(phi(base)) for fn in node_fns]).flatten()
    maps = np.zeros((len(node_fns), R, R), np.float32)
    used = np.zeros(len(node_fns), int)
    err = np.zeros(len(node_fns))
    todo = list(range(len(node_fns)))
    ladder = [steps * 2 ** k for k in range(10) if steps * 2 ** k <= max_steps]        # spec: 32 -> 64 -> 128 (max_steps = 128)
    for st in ladder:
        if not todo:
            break
        alphas = (torch.arange(st, dtype=torch.float32) + 0.5) / st
        path = (base[0].unsqueeze(0) + alphas.view(-1, 1, 1, 1) * d).requires_grad_(True)
        feats = phi(path)
        for i in list(todo):
            g = node_fns[i](feats).sum()
            (grad,) = torch.autograd.grad(g, path, retain_graph=True)
            ig = ((x - base[0]) * grad.mean(0)).sum(0)                      # channel sum
            total = float(ig.sum()); target = float(g_x[i] - g_b[i])
            rel = abs(total - target) / max(abs(target), 1e-8)
            maps[i], used[i], err[i] = ig.numpy(), st, rel
            if rel <= max_rel_err or st == ladder[-1]:
                todo.remove(i)
    return maps, used, err


def gaussian_smooth(m: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Gaussian smoothing for DISPLAY only (statistics use the unsmoothed maps)."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(m, sigma)


# ------------------------------------------------------------------ exact CAM and exact template (linear nodes)
def linear_params(net) -> tuple[torch.Tensor, float]:
    """w (64,), c for a linear node (nn.Linear(64,1)); raises for anything else."""
    assert isinstance(net, torch.nn.Linear), "exact CAM / template need a linear node"
    return net.weight.detach()[0], float(net.bias.detach()[0])


def cam_map(phi: Phi, net, x: torch.Tensor):
    """Exact spatial decomposition of a linear node on mid/sem: sum(CAM) = g(x) - g(u = 0).
    CAM[i,j] = (1/(h'w')) sum_c a_c A_c(i,j), a = (w W_pca) / scaler_std. Returns (CAM (h',w'), g(x), g(u=0))."""
    assert phi.view in ("mid", "sem")
    w, c = linear_params(net)
    with torch.no_grad():
        u, A = phi.pooled(x.unsqueeze(0), return_act=True)
        a = (w @ phi.W) / phi.s_sd                                           # (C,)
        cam = (a.view(1, -1, 1, 1) * A).sum(1)[0] / (A.shape[2] * A.shape[3])
        g_x = float(net(phi(x.unsqueeze(0))))
        const = c + float(((-phi.s_mu / phi.s_sd - phi.pca_mu) @ (phi.W.T @ w)))
    return cam.numpy(), g_x, const


def template_image(phi: Phi, net) -> tuple[np.ndarray, float]:
    """Exact pixel template of a linear node on `low`: g(x) = <w_pix, x_flat> + c'  (x in [0,1], HWC flatten).
    Returns (w_pix as (32,32,3), c')."""
    assert phi.view == "low"
    w, c = linear_params(net)
    w_pix = (phi.W.T @ w)                                                     # (3072,)
    c_prime = c - float(phi.pca_mu @ w_pix)
    return w_pix.view(32, 32, 3).numpy(), c_prime


def template_score(w_pix: np.ndarray, c_prime: float, x: torch.Tensor) -> float:
    xf = x.permute(1, 2, 0).reshape(-1).numpy().astype(np.float64)
    return float(w_pix.reshape(-1).astype(np.float64) @ xf + c_prime)
