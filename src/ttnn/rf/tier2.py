"""Section 3 Tier 2: RF-7 stability, RF-9 gratings, RF-10 forest, RF-11 HOG view, RF-12 IG baseline sensitivity."""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import zlib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..config import load_config
from ..data import _p
from ..ddroot import dd_config, metrics, prepare
from ..forest import forest_P, predict_forest, score_ref_forest
from ..node import build_net
from ..size import fallback_share, tree_P
from ..tree import TTNN, grow_tree, score_ref
from . import zoo
from .attrib import integrated_gradients, occ_pixel_map, to_display
from .compute import ensure_occ_feats, load_occ_cache, occ_map_for, run_faith
from .images import RF_DIR, HeldOut, load_sets
from .pipeline import NET_RES, baseline_image, get_phi, load_native, to_net_input
from .run import RES, TASKS, VIEWS, get_model, load_maps, model_path, model_specs
from .stats import centre_mass, effective_area, fisher_mean, spearman_map

HS = (0, 4, 8, 16, 24, 32, 64, 256)
RHOS = (0.0, 0.2)
SEEDS = range(5)


def z5_spec(task, h, rho, s):
    return dict(zoo="Z5", task=task, view="mid", kind="root", h=h, rho=rho, seed=s)


# ------------------------------------------------------------------ RF-7: seed stability / degradation across widths
def stability_images(task):
    E = load_sets(task)["E"]
    return list(E[:50]) + list(E[100:150])          # 50 cats + 50 dogs


def stage_stability(workers: int = 10):
    for task in TASKS:
        ids = stability_images(task)
        cache = load_occ_cache(task, "mid")
        M = {}                                        # (rho,h,s) -> {img: 64x64 map}
        specs, maps_in = [], {}
        for rho in RHOS:
            for h in HS:
                for s in SEEDS:
                    p = model_path(z5_spec(task, h, rho, s))
                    tree = zoo.load_model(p)["tree"]
                    mp_ = {}
                    for i in ids:
                        m, g = occ_map_for(tree, 0, cache[i], "mid")
                        mp_[i] = m
                        key = f"Z5|{h}|{rho}|{s}|0"
                        maps_in[(key, int(i), "occ")] = m
                    M[(rho, h, s)] = mp_
                    specs.append((f"Z5|{h}|{rho}|{s}|0", str(p), 0))
        res = run_faith(task, "mid", ids, specs, maps_in, workers, n_rand=5)
        rows = []
        for rho in RHOS:
            ref = {i: np.mean([to_display(M[(rho, 0, s)][i]) for s in SEEDS], 0) for i in ids}
            for h in HS:
                stab, sim_lin, ea, cm, gain = [], [], [], [], []
                for i in ids:
                    maps_s = [to_display(M[(rho, h, s)][i]) for s in SEEDS]
                    pair = [spearman_map(maps_s[a], maps_s[b]) for a in range(5) for b in range(a + 1, 5)]
                    stab.append(fisher_mean(pair))
                    sim_lin += [spearman_map(m, ref[i]) for m in maps_s]
                    ea += [effective_area(m) for m in maps_s]; cm += [centre_mass(m) for m in maps_s]
                for s in SEEDS:
                    key = f"Z5|{h}|{rho}|{s}|0"
                    gain += [res[(key, int(i))]["random"][0].mean() - res[(key, int(i))]["occ"][0].mean() for i in ids]
                rows.append(dict(task=task, rho=rho, h=h, stability=fisher_mean(stab), EA=float(np.nanmean(ea)), CM=float(np.nanmean(cm)),
                                 sim_to_linear_root=fisher_mean(sim_lin), faith_gain=float(np.mean(gain)), faith_gain_sem=float(np.std(gain, ddof=1) / np.sqrt(len(gain))),
                                 faith_gain_median=float(np.median(gain)), frac_beats_random=float(np.mean(np.array(gain) > 0)), n_images=len(ids)))
        import pandas as pd
        pd.DataFrame(rows).to_csv(RES / f"stability_{task}.csv", index=False)
        print(f"[stability] {task}: {len(rows)} settings", flush=True)


# ------------------------------------------------------------------ RF-9: gratings
ORI = [22.5 * k for k in range(8)]
FREQ = [2, 4, 8, 16]
GRAT_CONTRAST = 0.5


def grating(R: int, theta_deg: float, freq: float, variant: str, view: str) -> torch.Tensor:
    """Sinusoidal grating on the baseline image: peak-to-peak amplitude = contrast 0.5 (amplitude 0.25 around the baseline),
    `freq` cycles per image, orientation theta (0 deg = vertical stripes). variant 'full' or 'centre' (central half-area box)."""
    yy, xx = torch.meshgrid(torch.arange(R) / R, torch.arange(R) / R, indexing="ij")
    th = np.deg2rad(theta_deg)
    s = torch.sin(2 * np.pi * freq * (xx * np.cos(th) + yy * np.sin(th)))
    b = baseline_image(view)[0]
    img = b + (GRAT_CONTRAST / 2) * s.unsqueeze(0)
    if variant == "centre":
        side = R / np.sqrt(2); lo, hi = int(round((R - side) / 2)), int(round((R + side) / 2))
        mask = torch.zeros(R, R); mask[lo:hi, lo:hi] = 1
        img = b * (1 - mask) + img * mask
    return img.clamp(0, 1)


def stage_gratings():
    for task in TASKS:
        out = {}
        for view in VIEWS:
            R = NET_RES[view]
            phi = get_phi(task, view)
            for variant in ("full", "centre"):
                imgs = torch.stack([grating(R, o, f, variant, view) for f in FREQ for o in ORI])
                with torch.no_grad():
                    feats = phi(imgs)
                for pre in ("tut", "h8", "w32", "w256"):
                    name = "tut" if pre == "tut" and view == "mid" else "tutlow" if pre == "tut" and view == "low" else None if pre == "tut" else f"{pre}_{view}"
                    if name is None:
                        continue
                    tree = get_model(task, name)["tree"]
                    g = zoo.node_fn(tree, 0)(feats).detach().numpy().reshape(len(FREQ), len(ORI))
                    out[f"{name}|{variant}"] = g
        np.savez_compressed(RES / f"gratings_{task}.npz", **out)
        print(f"[gratings] {task}", flush=True)


# ------------------------------------------------------------------ RF-12: IG baseline sensitivity and method agreement by width
def _blur_base(x: torch.Tensor) -> torch.Tensor:
    from scipy.ndimage import gaussian_filter
    R = x.shape[-1]
    sg = 8.0 * R / 64
    return torch.from_numpy(np.stack([gaussian_filter(c, sg, mode="reflect") for c in x.numpy()])).float().unsqueeze(0)


def _igblur_job(args):
    task, view, idxs, specs, root = args
    torch.set_num_threads(1)
    phi = get_phi(task, view)
    nat = load_native(task, view, idxs, root)
    x = to_net_input(nat, task, view)
    mods, fns, keys = {}, [], []
    for key, path, node in specs:
        if path not in mods:
            mods[path] = zoo.load_model(Path(path))
        fns.append(zoo.node_fn(mods[path]["tree"], node)); keys.append(key)
    out = {}
    for k, i in enumerate(idxs):
        maps, used, err = integrated_gradients(phi, fns, x[k], _blur_base(x[k]), 32)
        for j, key in enumerate(keys):
            out[(key, int(i))] = (maps[j], int(used[j]), float(err[j]))
    return out


def stage_igblur(workers: int = 10):
    for task in TASKS:
        from ..data import _p
        root = _p(load_config(overrides={"task.name": task}), "cache")
        s = load_sets(task)
        ids = sorted(set(list(s["E"][:50]) + list(s["E"][100:150]) + [i for v in s["D"].values() for i in v]))
        out = {}
        for view in VIEWS:
            specs = [(f"{n}|0", str(model_path(model_specs(task)[n])), 0) for n in (f"h8_{view}",) + ((("tut",) if view == "mid" else ()))]
            chunks = [ids[k::workers * 2] for k in range(workers * 2) if ids[k::workers * 2]]
            with mp.get_context("spawn").Pool(workers) as pool:
                for part in tqdm(pool.imap_unordered(_igblur_job, [(task, view, c, specs, root) for c in chunks]), total=len(chunks), desc=f"ig-blur {task}/{view}"):
                    for (key, i), (m, used, err) in part.items():
                        out[f"{key}|{i}"] = m
        np.savez_compressed(RES / f"maps_igblur_{task}.npz", **out)
        print(f"[ig-blur] {task}", flush=True)


# ------------------------------------------------------------------ RF-10: one-vs-rest forest roots (Z7)
def forest_cfg():
    return dd_config({"task.name": "cifar10", "views.view": "mid", "node.width": 16, "dd.strength": 0.0, "seed": 0, "dd.what": "tree"})


def stage_build_forest():
    torch.set_num_threads(1)
    cfg = forest_cfg()
    D = prepare(cfg)
    X, y = D["X"], D["y_clean"]
    nc = cfg["node"]
    tcfg = copy.deepcopy(cfg)
    tcfg["node"]["fallback_steps"] = min(nc["steps_cap"], nc["steps_base"] + nc["steps_per_h"] * max(nc["fallback_width"], 16))
    trees, nidx = [], []
    for k in range(10):
        t = grow_tree(X, (y == k).long(), tcfg, 0, keep_idx=True, progress=False, tag=f"c{k}|")
        trees.append(t); nidx.append(t.node_idx)
    sc = lambda Z: score_ref_forest(trees, Z)
    acc = {k: float((predict_forest(sc(Z)) == yy).float().mean()) for k, Z, yy in (("train", X, y), ("val", D["Xva"], D["y_val"]), ("test", D["Xte"], D["y_te"]))}
    p = zoo.ZOO_DIR / "Z7" / "Z7__cifar10__mid__forest__h16.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(states=[t.to_state() for t in trees], node_idx=nidx, acc=acc, per_class=[dict(N=len(t), P=tree_P(t)) for t in trees]), p)
    print(f"[forest] built: acc {acc}, N_total {sum(len(t) for t in trees)}, P {forest_P(trees)}", flush=True)


def load_forest():
    d = torch.load(zoo.ZOO_DIR / "Z7" / "Z7__cifar10__mid__forest__h16.pt", weights_only=False)
    return [TTNN.from_state(s) for s in d["states"]], d


def stage_forest(workers: int = 10):
    trees, meta = load_forest()
    H = HeldOut("cifar10")
    rng = np.random.default_rng(zlib.crc32(b"rf|images|cifar10"))
    ids = {k: [int(H.pool_idx[i]) for i in rng.choice(np.where(H.labels == k)[0], 100, replace=False)] for k in range(10)}
    allids = sorted({i for v in ids.values() for i in v})
    # top-8 held-out images per class by root score
    top = {}
    for k in range(10):
        g = zoo.node_fn(trees[k], 0)(H.feats("mid")).detach().numpy()
        top[k] = [int(H.pool_idx[i]) for i in np.argsort(-g)[:8]]
    ensure_occ_feats("cifar10", "mid", sorted(set(allids) | {i for v in top.values() for i in v}), workers)
    cache = load_occ_cache("cifar10", "mid")
    out = {}
    for k in range(10):
        for i in ids[k] + top[k]:
            m, g = occ_map_for(trees[k], 0, cache[i], "mid")
            out[f"{k}|{i}"] = m; out[f"{k}|{i}|g"] = np.float32(g)
    json.dump(dict(ids={str(k): v for k, v in ids.items()}, top={str(k): v for k, v in top.items()}), open(RES / "forest_ids.json", "w"))
    np.savez_compressed(RES / "maps_forest.npz", **out)
    print("[forest] maps written", flush=True)


# ------------------------------------------------------------------ RF-11: HOG view (Z8)
def hog_features(img01: np.ndarray) -> np.ndarray:
    """img01 (64,64,3) -> 144 HOG features (9 orientations, 16x16 cells, 1x1 blocks, L2)."""
    from skimage.color import rgb2gray
    from skimage.feature import hog
    return hog(rgb2gray(img01), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(1, 1), block_norm="L2", feature_vector=True).astype(np.float32)


def hog_matrix(task: str, pool_idx) -> np.ndarray:
    root = _p(load_config(overrides={"task.name": task}), "cache")
    out = []
    for a in range(0, len(pool_idx), 500):
        x = to_net_input(load_native(task, "mid", pool_idx[a:a + 500], root), task, "mid").permute(0, 2, 3, 1).numpy()
        out += [hog_features(im) for im in x]
    return np.stack(out)


def stage_hog():
    torch.set_num_threads(1)
    res = {}
    for task in TASKS:
        H = HeldOut(task)
        cfg = dd_config({"task.name": task})
        t = H.task
        Ftr, Fva, Fte = (hog_matrix(task, idx) for idx in (t.train_idx, t.val_idx, t.test_idx))
        mu, sd = Ftr.mean(0), np.maximum(Ftr.std(0), 1e-6)
        Xtr, Xva, Xte = (torch.tensor((F - mu) / sd, dtype=torch.float32) for F in (Ftr, Fva, Fte))
        for h in (0, 8):
            c = copy.deepcopy(cfg)
            c["node"]["width"] = h
            nc = c["node"]
            c["node"]["fallback_steps"] = min(nc["steps_cap"], nc["steps_base"] + nc["steps_per_h"] * max(nc["fallback_width"], h))
            tree = grow_tree(Xtr, t.y_train, c, 0, keep_idx=True, progress=False)
            ev = lambda Z, yy: float(((score_ref(tree, Z) >= 0) != (yy == 1)).float().mean())
            meta = dict(task=task, h=h, N=len(tree), P=tree_P(tree), d=144, train_err=ev(Xtr, t.y_train), val_err=ev(Xva, t.y_val), test_err=ev(Xte, t.y_test),
                        fallback_share=float(fallback_share(tree)), unresolved=tree.unresolved_count)
            p = zoo.ZOO_DIR / "Z8" / f"Z8__{task}__hog__h{h}.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state=tree.to_state(), node_idx=[np.asarray(i, np.int32) for i in tree.node_idx], meta=meta, mu=mu, sd=sd, Xtr=Xtr), p)
            res[f"{task}|{h}"] = meta
            print(f"[hog] {meta}", flush=True)
    json.dump(res, open(RES / "hog_meta.json", "w"))


def hog_node_weights(task: str, h: int, node: int) -> np.ndarray:
    """(144,) readable weights: the weight vector for a linear node, the training-average gradient E[df/dx] otherwise."""
    d = torch.load(zoo.ZOO_DIR / "Z8" / f"Z8__{task}__hog__h{h}.pt", weights_only=False)
    tree = TTNN.from_state(d["state"])
    if isinstance(tree.net[node], torch.nn.Linear):
        return tree.net[node].weight.detach()[0].numpy()
    X = d["Xtr"][np.asarray(d["node_idx"][node])].clone().requires_grad_(True)
    zoo.node_fn(tree, node)(X).sum().backward()
    return X.grad.mean(0).numpy()
