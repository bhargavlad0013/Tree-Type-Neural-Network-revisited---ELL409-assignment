"""Heavy computations (workers) and result stores for Section 3. Everything is cached with a fingerprint."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..config import REPO
from . import zoo
from .attrib import (cam_map, integrated_gradients, occ_pixel_map, phi_with_occlusions, template_image, to_display, window_positions)
from .images import RF_DIR, HeldOut, load_sets
from .pipeline import NET_RES, baseline_image, get_phi, get_state, load_native, to_net_input
from .stats import EDITS, KS, apply_edit, cell_order, curves_from_scores, variants

CACHE_DIR = RF_DIR / "cache"
VIEWS = ("low", "mid", "sem")
CODE_VERSION = "rf-v1-occ13-ig32"


def fingerprint(task: str, view: str, extra: str = "") -> str:
    """Hash of the trunk + PCA state and the code constants; a mismatching cache is never reused."""
    st = get_state(task, view)
    h = hashlib.sha1()
    for k in ("pca_components", "explained_variance", "pca_mean", "scaler_mean", "scaler_std"):
        if st.get(k) is not None:
            h.update(np.ascontiguousarray(st[k]).tobytes())
    h.update((CODE_VERSION + task + view + extra).encode())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ occlusion feature cache
def _occ_job(args):
    task, view, idxs, root = args
    torch.set_num_threads(1)
    phi, base = get_phi(task, view), baseline_image(view)
    nat = load_native(task, view, idxs, root)
    x = to_net_input(nat, task, view)
    return {int(i): phi_with_occlusions(phi, x[k], base).numpy().astype(np.float32) for k, i in enumerate(idxs)}


def occ_cache_path(task, view) -> Path:
    return CACHE_DIR / f"occ_{task}_{view}.npz"


def load_occ_cache(task, view) -> dict:
    p = occ_cache_path(task, view)
    if not p.exists():
        return {}
    z = np.load(p)
    if str(z["fp"]) != fingerprint(task, view):
        print(f"[cache] fingerprint mismatch for {p.name}: ignoring the stale cache")
        return {}
    return {int(k): z[k] for k in z.files if k != "fp"}


def ensure_occ_feats(task: str, view: str, idxs, workers: int = 10) -> dict:
    """(170,64) features per image idx: row 0 original, rows 1..169 occluded (raster window order)."""
    from ..data import _p
    from ..config import load_config
    root = _p(load_config(overrides={"task.name": task}), "cache")
    cache = load_occ_cache(task, view)
    need = sorted(set(int(i) for i in idxs) - set(cache))
    if need:
        chunks = [need[k::workers * 4] for k in range(workers * 4) if need[k::workers * 4]]
        with mp.get_context("spawn").Pool(workers) as pool:
            for part in tqdm(pool.imap_unordered(_occ_job, [(task, view, c, root) for c in chunks]), total=len(chunks), desc=f"occ {task}/{view}"):
                cache.update(part)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = occ_cache_path(task, view).with_name("tmp_" + occ_cache_path(task, view).name)
        np.savez(tmp, fp=fingerprint(task, view), **{str(k): v for k, v in cache.items()})
        tmp.replace(occ_cache_path(task, view))
    return {int(i): cache[int(i)] for i in idxs}


def occ_map_for(tree, node: int, feats170: np.ndarray, view: str) -> tuple[np.ndarray, float]:
    """Occlusion pixel map (R x R) of node `node` from cached features; also returns g(x)."""
    fn = zoo.node_fn(tree, node)
    with torch.no_grad():
        g = fn(torch.from_numpy(feats170))
    R = NET_RES[view]
    return occ_pixel_map(float(g[0]), g[1:], R), float(g[0])


# ------------------------------------------------------------------ integrated gradients (+ exact CAM / template)
def _ig_job(args):
    task, view, idxs, node_specs, root, steps = args
    torch.set_num_threads(1)
    phi, base = get_phi(task, view), baseline_image(view)
    nat = load_native(task, view, idxs, root)
    x = to_net_input(nat, task, view)
    mods = {}
    fns, keys = [], []
    for key, path, node in node_specs:
        if path not in mods:
            mods[path] = zoo.load_model(Path(path))
        fns.append(zoo.node_fn(mods[path]["tree"], node)); keys.append(key)
    out = {}
    for k, i in enumerate(idxs):
        maps, used, err = integrated_gradients(phi, fns, x[k], base, steps)
        for j, key in enumerate(keys):
            out[(key, int(i))] = (maps[j], int(used[j]), float(err[j]))
    return out


def run_ig(task: str, view: str, idxs, node_specs: list, workers: int = 10, steps: int = 32) -> dict:
    """node_specs: [(key, zoo_path, node_id)] -> {(key, idx): (map R x R, steps, rel_err)}"""
    from ..data import _p
    from ..config import load_config
    root = _p(load_config(overrides={"task.name": task}), "cache")
    idxs = sorted(set(int(i) for i in idxs))
    chunks = [idxs[k::workers * 3] for k in range(workers * 3) if idxs[k::workers * 3]]
    res = {}
    with mp.get_context("spawn").Pool(workers) as pool:
        for part in tqdm(pool.imap_unordered(_ig_job, [(task, view, c, node_specs, root, steps) for c in chunks]), total=len(chunks), desc=f"IG {task}/{view}"):
            res.update(part)
    return res


def cam_for(tree, node: int, view: str, task: str, x: torch.Tensor):
    """Exact CAM (mid/sem) of a linear node on a network-resolution image."""
    return cam_map(get_phi(task, view), tree.net[node], x)


# ------------------------------------------------------------------ faithfulness (deletion / insertion)
def _faith_job(args):
    task, view, idxs, node_specs, maps_in, root, n_rand = args
    torch.set_num_threads(1)
    phi, base = get_phi(task, view), baseline_image(view)
    nat = load_native(task, view, idxs, root)
    x = to_net_input(nat, task, view)
    R = NET_RES[view]
    mods, fns, keys = {}, [], []
    for key, path, node in node_specs:
        if path not in mods:
            mods[path] = zoo.load_model(Path(path))
        fns.append(zoo.node_fn(mods[path]["tree"], node)); keys.append(key)
    out = {}
    for k, i in enumerate(idxs):
        xi = x[k]
        with torch.no_grad():
            g_x = [float(fn(phi(xi.unsqueeze(0)))) for fn in fns]
            g_b = [float(fn(phi(base))) for fn in fns]
        rng = np.random.default_rng(zlib.crc32(f"rf|rand|{task}|{i}".encode()))
        rand_orders = [rng.permutation(64) for _ in range(n_rand)]
        # random orderings do not depend on the node: share the trunk evaluation across nodes
        rfeat = []
        for o in rand_orders:
            dele, ins = variants(xi, base, o)
            with torch.no_grad():
                rfeat.append((phi(dele), phi(ins)))
        for j, key in enumerate(keys):
            res = {}
            c0 = np.sign(g_x[j]) if g_x[j] != 0 else 1.0
            for meth in ("occ", "ig", "cam", "anti"):
                m = maps_in.get((key, int(i), "occ" if meth == "anti" else meth))
                if m is None:
                    continue
                m64 = to_display(m)
                order = cell_order(m64, c0)
                if meth == "anti":
                    order = order[::-1].copy()
                dele, ins = variants(xi, base, order)
                with torch.no_grad():
                    gd, gi = fns[j](phi(dele)).numpy(), fns[j](phi(ins)).numpy()
                res[meth] = curves_from_scores(gd, gi, g_x[j], g_b[j])
            ds, is_ = [], []
            for fd, fi in rfeat:
                with torch.no_grad():
                    gd, gi = fns[j](fd).numpy(), fns[j](fi).numpy()
                d, i_ = curves_from_scores(gd, gi, g_x[j], g_b[j])
                ds.append(d); is_.append(i_)
            res["random"] = (np.mean(ds, 0), None if any(v is None for v in is_) else np.mean(is_, 0))
            res["g_x"], res["g_b"] = g_x[j], g_b[j]
            out[(key, int(i))] = res
    return out


def run_faith(task: str, view: str, idxs, node_specs: list, maps_in: dict, workers: int = 10, n_rand: int = 5) -> dict:
    from ..data import _p
    from ..config import load_config
    root = _p(load_config(overrides={"task.name": task}), "cache")
    idxs = sorted(set(int(i) for i in idxs))
    chunks = [idxs[k::workers * 3] for k in range(workers * 3) if idxs[k::workers * 3]]
    res = {}
    with mp.get_context("spawn").Pool(workers) as pool:
        for part in tqdm(pool.imap_unordered(_faith_job, [(task, view, c, node_specs, maps_in, root, n_rand) for c in chunks]), total=len(chunks), desc=f"faith {task}/{view}"):
            res.update(part)
    return res


# ------------------------------------------------------------------ interventions
def _edit_job(args):
    task, view, idxs, root = args
    torch.set_num_threads(1)
    phi, base = get_phi(task, view), baseline_image(view)
    nat = load_native(task, view, idxs, root)
    x = to_net_input(nat, task, view)
    out = {}
    for k, i in enumerate(idxs):
        batch = torch.stack([x[k]] + [apply_edit(x[k], e, base, int(i)) for e in EDITS])
        with torch.no_grad():
            out[int(i)] = phi(batch).numpy().astype(np.float32)
    return out


def run_edits(task: str, view: str, idxs, workers: int = 10) -> dict:
    from ..data import _p
    from ..config import load_config
    root = _p(load_config(overrides={"task.name": task}), "cache")
    idxs = sorted(set(int(i) for i in idxs))
    chunks = [idxs[k::workers * 4] for k in range(workers * 4) if idxs[k::workers * 4]]
    res = {}
    with mp.get_context("spawn").Pool(workers) as pool:
        for part in tqdm(pool.imap_unordered(_edit_job, [(task, view, c, root) for c in chunks]), total=len(chunks), desc=f"edits {task}/{view}"):
            res.update(part)
    return res
