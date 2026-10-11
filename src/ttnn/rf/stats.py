"""Map statistics (spec 3.6), faithfulness curves (3.7), concept properties (3.9), interventions (7.1)."""
from __future__ import annotations

import zlib

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from .attrib import to_display

CONST_EPS_RETAIN = 0.5            # |g_orig| must exceed this (logit units) for a retained fraction to be defined (fixed in advance)


# ------------------------------------------------------------------ 3.6 map statistics
def effective_area(a: np.ndarray) -> float:
    """EA = exp(H(q)) / n_pixels, q = |a| / sum|a|. 1 = uniform, 1/n = a single pixel."""
    q = np.abs(a).ravel().astype(np.float64)
    s = q.sum()
    if s <= 0:
        return float("nan")
    q = q / s
    nz = q[q > 0]
    return float(np.exp(-(nz * np.log(nz)).sum()) / q.size)


def _axis_cover(n: int, lo: float, hi: float) -> np.ndarray:
    i = np.arange(n)
    return np.clip(np.minimum(i + 1, hi) - np.maximum(i, lo), 0, 1)


def centre_mass(a: np.ndarray) -> float:
    """Fraction of sum|a| inside the central half-area box (side = n / sqrt(2), fractional pixel coverage so a
    constant map gives exactly 0.5)."""
    n = a.shape[0]
    side = n / np.sqrt(2)
    lo, hi = (n - side) / 2, (n + side) / 2
    w = np.outer(_axis_cover(n, lo, hi), _axis_cover(n, lo, hi))
    q = np.abs(a).astype(np.float64)
    return float((q * w).sum() / q.sum()) if q.sum() > 0 else float("nan")


def sign_balance(a: np.ndarray) -> float:
    s = np.abs(a).sum()
    return float(a.sum() / s) if s > 0 else float("nan")


def spearman_map(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a.ravel()), rankdata(b.ravel())
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def fisher_mean(rs) -> float:
    r = np.clip(np.asarray([x for x in rs if np.isfinite(x)], float), -0.9999, 0.9999)
    return float(np.tanh(np.arctanh(r).mean())) if len(r) else float("nan")


def bootstrap_ci(vals, B: int = 2000, seed_key: str = "x", stat=np.mean):
    vals = np.asarray([v for v in vals if np.isfinite(v)], float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(zlib.crc32(f"rfboot|{seed_key}".encode()))
    idx = rng.integers(0, len(vals), size=(B, len(vals)))
    bs = np.apply_along_axis(stat, 1, vals[idx]) if stat is not np.mean else vals[idx].mean(1)
    return float(stat(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ------------------------------------------------------------------ 3.7 faithfulness
KS = list(range(0, 65, 4))                  # 17 points: number of 8x8 cells removed / inserted (of 64)


def cell_order(m64: np.ndarray, c0: float) -> np.ndarray:
    """Cells of an 8 x 8 grid sorted by (c0 * map) summed inside the cell, largest support for the current sign first."""
    cells = (c0 * m64).reshape(8, 8, 8, 8).sum((1, 3)).ravel()
    return np.argsort(-cells, kind="stable")


def _cell_mask(order: np.ndarray, k: int, R: int) -> torch.Tensor:
    mask = torch.zeros(8, 8)
    mask.view(-1)[torch.as_tensor(order[:k].copy())] = 1
    s = R // 8
    return mask.repeat_interleave(s, 0).repeat_interleave(s, 1)


def variants(x: torch.Tensor, base: torch.Tensor, order: np.ndarray):
    """(deletion (17,3,R,R), insertion (17,3,R,R)) image batches for one ordering."""
    R = x.shape[-1]
    ms = [_cell_mask(order, k, R) for k in KS]
    b = base[0]
    dele = torch.stack([x * (1 - m) + b * m for m in ms])
    ins = torch.stack([b * (1 - m) + x * m for m in ms])
    return dele, ins


def curves_from_scores(g_del: np.ndarray, g_ins: np.ndarray, g_x: float, g_b: float):
    """d_k = c0 g(x_k)/|g(x)|, i_k = (c0 g(x_k) - c0 g(b)) / (c0 g(x) - c0 g(b)); i is None if the denominator < 1e-6."""
    c0 = np.sign(g_x) if g_x != 0 else 1.0
    d = c0 * g_del / max(abs(g_x), 1e-12)
    den = c0 * g_x - c0 * g_b
    i = None if abs(den) < 1e-6 else (c0 * g_ins - c0 * g_b) / den
    return d, i


# ------------------------------------------------------------------ 3.9 concept properties
def image_properties(img01: np.ndarray) -> dict:
    """img01: (64,64,3) float in [0,1] (the crop the network saw, at 64 x 64)."""
    from matplotlib.colors import rgb_to_hsv
    from scipy.ndimage import laplace, sobel
    hsv = rgb_to_hsv(np.clip(img01, 0, 1))
    gray = img01 @ np.array([0.299, 0.587, 0.114])
    ex, ey = np.abs(sobel(gray, axis=1)).mean(), np.abs(sobel(gray, axis=0)).mean()
    n = img01.shape[0]
    s = n / np.sqrt(2); lo, hi = int(round((n - s) / 2)), int(round((n + s) / 2))
    inner = np.zeros((n, n), bool); inner[lo:hi, lo:hi] = True
    hue = hsv[..., 0] * 360
    return dict(brightness=float(hsv[..., 2].mean()), saturation=float(hsv[..., 1].mean()),
                orange_frac=float(((hue >= 10) & (hue <= 40) & (hsv[..., 1] > 0.25)).mean()),
                edge_x=float(ex), edge_y=float(ey), orientation_ratio=float(ex / (ex + ey + 1e-12)),
                hf_energy=float(laplace(gray).var()), centre_contrast=float(gray[inner].std() - gray[~inner].std()),
                fg_colour=float(np.linalg.norm(img01[inner].mean(0) - img01[~inner].mean(0))))


PROPS = ["brightness", "saturation", "orange_frac", "edge_x", "edge_y", "orientation_ratio", "hf_energy", "centre_contrast", "fg_colour"]


# ------------------------------------------------------------------ 7.1 interventions
EDITS = ["blur", "greyscale", "patch_shuffle", "hflip", "vflip", "rot90", "central_occ", "border_occ"]


def apply_edit(x: torch.Tensor, edit: str, base: torch.Tensor, img_id: int) -> torch.Tensor:
    """x (3,R,R) in [0,1] at network resolution. Parameters are fixed in the spec (blur sigma 3 px at 64 px, scaled with R)."""
    R = x.shape[-1]
    if edit == "blur":
        from scipy.ndimage import gaussian_filter
        sg = 3.0 * R / 64
        return torch.from_numpy(np.stack([gaussian_filter(c, sg, mode="reflect") for c in x.numpy()])).float()
    if edit == "greyscale":
        g = (x * torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(0, keepdim=True)
        return g.expand(3, R, R).clone()
    if edit == "patch_shuffle":
        p = R // 4
        perm = np.random.default_rng(zlib.crc32(f"rf|shuffle|{img_id}".encode())).permutation(16)
        out = x.clone()
        for dst, src in enumerate(perm):
            di, dj, si, sj = dst // 4, dst % 4, src // 4, src % 4
            out[:, di * p:(di + 1) * p, dj * p:(dj + 1) * p] = x[:, si * p:(si + 1) * p, sj * p:(sj + 1) * p]
        return out
    if edit == "hflip":
        return x.flip(2)
    if edit == "vflip":
        return x.flip(1)
    if edit == "rot90":
        return torch.rot90(x, 1, (1, 2))
    c = R // 4
    b = base[0, :, :1, :1].expand(3, R, R)
    if edit == "central_occ":                    # central half-side box (32 x 32 at 64) replaced by b
        out = x.clone(); out[:, c:R - c, c:R - c] = b[:, c:R - c, c:R - c]; return out
    if edit == "border_occ":                     # everything outside the central box replaced by b
        out = b.clone(); out[:, c:R - c, c:R - c] = x[:, c:R - c, c:R - c]; return out
    raise ValueError(edit)
