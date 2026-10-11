"""Section 3 run stages: registry of models/nodes, image sets, and the result files read by the figures."""
from __future__ import annotations

import json
import pickle
import zlib
from pathlib import Path

import numpy as np
import torch

from ..tree import score_ref
from . import zoo
from .attrib import (cam_map, flip_pixel_map, occ_pixel_map, template_image, to_display, window_positions)
from .compute import (ensure_occ_feats, load_occ_cache, occ_map_for, run_edits, run_faith, run_ig)
from .images import RF_DIR, HeldOut, check_sets, draw_sets, load_sets, save_sets
from .pipeline import NET_RES, baseline_image, get_phi, load_native, to_net_input
from .stats import PROPS, image_properties

TASKS = zoo.TASKS
VIEWS = ("low", "mid", "sem")
RES = RF_DIR / "res"


# ------------------------------------------------------------------ registry
def model_specs(task: str) -> dict:
    """name -> zoo spec. Names are used as keys everywhere."""
    m = {"tut": dict(zoo="Z1", task=task, view="mid", kind="tree", h=0, rho=0.0, seed=0),
         "tutlow": dict(zoo="Z1", task=task, view="low", kind="root", h=0, rho=0.0, seed=0)}
    for v in VIEWS:
        m[f"h8_{v}"] = dict(zoo="Z2", task=task, view=v, kind="tree", h=8, rho=0.0, seed=0)
        for h in (32, 256):
            m[f"w{h}_{v}"] = dict(zoo="Z3", task=task, view=v, kind="root", h=h, rho=0.0, seed=0)
    m["shuf_h8"] = dict(zoo="Z6", task=task, view="mid", kind="shuf", h=8, rho=0.0, seed=0)
    m["noisy_h8"] = dict(zoo="Z4", task=task, view="mid", kind="tree", h=8, rho=0.2, seed=0)
    m["noisy_w32"] = dict(zoo="Z4", task=task, view="mid", kind="root", h=32, rho=0.2, seed=0)
    return m


def model_path(spec: dict) -> Path:
    return zoo.ZOO_DIR / spec["zoo"] / (zoo.spec_id(spec) + ".pt")


_MODELS: dict = {}


def get_model(task: str, name: str) -> dict:
    k = (task, name)
    if k not in _MODELS:
        _MODELS[k] = zoo.load_model(model_path(model_specs(task)[name]))
    return _MODELS[k]


def analysed_nodes(task: str, name: str) -> list[int]:
    """tut (Z1): depth <= 3 (15 nodes). Z2/Z4 trees: all nodes if N <= 40 else the top 3 levels. roots: [0]."""
    t = get_model(task, name)["tree"]
    if name == "tut":
        return [i for i in range(len(t)) if t.depth[i] <= 3]
    if model_specs(task)[name]["kind"] == "tree":
        return list(range(len(t))) if len(t) <= 40 else [i for i in range(len(t)) if t.depth[i] <= 2]
    return [0]


def root_models(task: str) -> list[str]:
    return ["tut", "tutlow"] + [f"{p}_{v}" for v in VIEWS for p in ("h8", "w32", "w256")]


# ------------------------------------------------------------------ stage 0: image sets
def stage_sets():
    for task in TASKS:
        H = HeldOut(task)
        sets = draw_sets(H, get_model(task, "h8_mid")["tree"])
        save_sets(sets)
        check_sets(H, sets)
        print(f"[sets] {task}: E={len(sets['E'])} C={len(sets['C'])} D={ {g: len(v) for g, v in sets['D'].items()} }", flush=True)


def display_ids(task: str, groups=("conf_cat", "conf_dog", "err_cat", "err_dog", "random")) -> list[int]:
    s = load_sets(task)
    return [i for g in groups for i in s["D"][g]]


def r2_ids(task: str) -> list[int]:
    """8 images: 2 confident cats, 2 confident dogs, 2 errors of each class (first of each group; fixed rule)."""
    s = load_sets(task)["D"]
    return s["conf_cat"][:2] + s["conf_dog"][:2] + s["err_cat"][:2] + s["err_dog"][:2]


# ------------------------------------------------------------------ domain images
def stage_domain_ids():
    """8 images per analysed node of `tut` and `h8_mid` from its domain (seeded), plus the top/bottom-8 images for R7."""
    for task in TASKS:
        H = HeldOut(task)
        out = {}
        for name in ("tut", "h8_mid", "noisy_h8"):
            mdl = get_model(task, name)
            tree, nidx = mdl["tree"], mdl["node_idx"]
            f_tr = H.views.train["mid"][:, :64]
            feats = {}
            for node in analysed_nodes(task, name):
                rows = np.asarray(nidx[node])
                rng = np.random.default_rng(zlib.crc32(f"rf|domain|{task}|{name}|{node}".encode()))
                samp = rng.choice(rows, min(8, len(rows)), replace=False)
                g = zoo.node_fn(tree, node)(f_tr[rows]).detach().numpy()
                order = np.argsort(g, kind="stable")
                rec = dict(sample=[int(H.task.train_idx[r]) for r in samp],
                           top=[int(H.task.train_idx[rows[i]]) for i in order[::-1][:8]],
                           bottom=[int(H.task.train_idx[rows[i]]) for i in order[:8]], n_domain=len(rows))
                feats[node] = rec
            out[name] = feats
        # root top/bottom 8 from the HELD-OUT pool (R7)
        for name in ("h8_mid",):
            tree = get_model(task, name)["tree"]
            g = zoo.node_fn(tree, 0)(H.feats("mid")).detach().numpy()
            order = np.argsort(g, kind="stable")
            out[name][0]["top_heldout"] = [int(H.pool_idx[i]) for i in order[::-1][:8]]
            out[name][0]["bottom_heldout"] = [int(H.pool_idx[i]) for i in order[:8]]
        (RF_DIR / f"rf_domain_ids_{task}.json").write_text(json.dumps(out))
        print(f"[domain] {task} written", flush=True)


def load_domain(task: str) -> dict:
    d = json.loads((RF_DIR / f"rf_domain_ids_{task}.json").read_text())
    return {m: {int(n): r for n, r in nodes.items()} for m, nodes in d.items()}


def all_image_ids(task: str, view: str) -> list[int]:
    s = load_sets(task)
    ids = set(s["E"]) | {i for v in s["D"].values() for i in v}
    if view == "mid":
        for m, nodes in load_domain(task).items():
            for n, r in nodes.items():
                for k in ("sample", "top", "bottom", "top_heldout", "bottom_heldout"):
                    ids |= set(r.get(k, []))
    return sorted(ids)


# ------------------------------------------------------------------ stage 1: occlusion feature caches
def stage_occ_feats(workers: int = 10):
    for task in TASKS:
        for view in VIEWS:
            ensure_occ_feats(task, view, all_image_ids(task, view), workers)
            print(f"[occ-feats] {task}/{view} ok", flush=True)


# ------------------------------------------------------------------ stage 2: occlusion maps for all analysed nodes
def stage_occ_maps(include=("tut", "tutlow", "h8_low", "h8_mid", "h8_sem", "w32_low", "w32_mid", "w32_sem", "w256_low", "w256_mid", "w256_sem",
                            "noisy_h8", "noisy_w32"), tag: str = "occ"):
    RES.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        out = {}
        dom = load_domain(task)
        for name in include:
            spec = model_specs(task)[name]
            view = spec["view"]
            cache = load_occ_cache(task, view)
            tree = get_model(task, name)["tree"]
            ids = set(load_sets(task)["E"]) | {i for v in load_sets(task)["D"].values() for i in v}
            for node in analysed_nodes(task, name):
                my = set(ids)
                for k in ("sample", "top", "bottom"):
                    my |= set(dom.get(name, {}).get(node, {}).get(k, []))
                if node == 0:
                    for k in ("top_heldout", "bottom_heldout"):
                        my |= set(dom.get(name, {}).get(0, {}).get(k, []))
                for i in sorted(my):
                    if i not in cache:
                        continue
                    m, g = occ_map_for(tree, node, cache[i], view)
                    out[f"{name}|{node}|{i}"] = m
                    out[f"{name}|{node}|{i}|g"] = np.float32(g)
            print(f"[occ-maps] {task} {name}: {len(analysed_nodes(task, name))} nodes", flush=True)
        np.savez_compressed(RES / f"maps_{tag}_{task}.npz", **out)


def load_maps(task: str, tag: str = "occ") -> dict:
    z = np.load(RES / f"maps_{tag}_{task}.npz")
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ stage 3: IG, exact CAM, templates
def stage_ig(workers: int = 10, steps: int = 32):
    RES.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        s = load_sets(task)
        E = list(s["E"]); D = [i for v in s["D"].values() for i in v]
        out, steps_log = {}, []
        for view in VIEWS:
            root_specs = [(f"{n}|0", str(model_path(model_specs(task)[n])), 0) for n in root_models(task) if model_specs(task)[n]["view"] == view]
            part = run_ig(task, view, E + D, root_specs, workers, steps)
            if view == "mid":
                node_specs = [(f"h8_mid|{n}", str(model_path(model_specs(task)["h8_mid"])), n) for n in analysed_nodes(task, "h8_mid") if n != 0]
                part.update(run_ig(task, view, D, node_specs, workers, steps))
            for (key, idx), (m, used, err) in part.items():
                out[f"{key}|{idx}"] = m
                steps_log.append(dict(key=key, idx=idx, steps=used, rel_err=err, view=view))
            print(f"[ig] {task}/{view}: {len(part)} maps", flush=True)
        np.savez_compressed(RES / f"maps_ig_{task}.npz", **out)
        json.dump(steps_log, open(RES / f"ig_steps_{task}.json", "w"))


def stage_cam_template():
    """Exact CAM of the linear `tut` nodes (mid) and the exact pixel template of the `low` linear root."""
    for task in TASKS:
        s = load_sets(task)
        ids = list(s["E"]) + [i for v in s["D"].values() for i in v]
        H = HeldOut(task)
        out = {}
        tree = get_model(task, "tut")["tree"]
        phi = get_phi(task, "mid")
        x = to_net_input(load_native(task, "mid", ids, H.cache_root), task, "mid")
        for node in analysed_nodes(task, "tut"):
            for k, i in enumerate(ids):
                if node != 0 and i not in {j for v in s["D"].values() for j in v}:
                    continue
                cam, g, const = cam_map(phi, tree.net[node], x[k])
                out[f"tut|{node}|{i}"] = cam.astype(np.float32)
                out[f"tut|{node}|{i}|const"] = np.float32(const)
        lowtree = get_model(task, "tutlow")["tree"]
        w, c = template_image(get_phi(task, "low"), lowtree.net[0])
        out["tutlow|template"] = w.astype(np.float32); out["tutlow|c"] = np.float32(c)
        np.savez_compressed(RES / f"cam_template_{task}.npz", **out)
        print(f"[cam/template] {task}", flush=True)


# ------------------------------------------------------------------ stage 4: faithfulness
def stage_faith(workers: int = 10, n_rand: int = 5):
    RES.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        E = load_sets(task)["E"]
        occ, ig, cam = load_maps(task, "occ"), load_maps(task, "ig"), np.load(RES / f"cam_template_{task}.npz")
        res = {}
        for view in VIEWS:
            names = [n for n in ("tut", "h8_" + view, "w32_" + view, "w256_" + view) if model_specs(task)[n]["view"] == view and n != "tutlow"]
            specs, maps_in = [], {}
            for n in names:
                key = f"{n}|0"
                specs.append((key, str(model_path(model_specs(task)[n])), 0))
                for i in E:
                    maps_in[(key, int(i), "occ")] = occ[f"{n}|0|{i}"]
                    maps_in[(key, int(i), "ig")] = ig[f"{n}|0|{i}"]
                    if n == "tut" and f"tut|0|{i}" in cam.files:
                        maps_in[(key, int(i), "cam")] = to_display(cam[f"tut|0|{i}"]) if False else cam[f"tut|0|{i}"]
            part = run_faith(task, view, E, specs, maps_in, workers, n_rand)
            res.update(part)
            print(f"[faith] {task}/{view}: {len(part)} curves", flush=True)
        with open(RES / f"faith_{task}.pkl", "wb") as f:
            pickle.dump(res, f)


# ------------------------------------------------------------------ stage 5: concepts and interventions
def stage_edits(workers: int = 10):
    for task in TASKS:
        H = HeldOut(task)
        C = load_sets(task)["C"]
        for view in VIEWS:
            feats = run_edits(task, view, C, workers)
            ids = sorted(feats)
            np.savez_compressed(RES / f"edits_{task}_{view}.npz", ids=np.array(ids), feats=np.stack([feats[i] for i in ids]))
            print(f"[edits] {task}/{view}", flush=True)
        x = to_net_input(load_native(task, "mid", C, H.cache_root), task, "mid").permute(0, 2, 3, 1).numpy()
        import pandas as pd
        pd.DataFrame([dict(idx=int(i), **image_properties(x[k])) for k, i in enumerate(C)]).to_csv(RES / f"props_{task}.csv", index=False)
        print(f"[props] {task}", flush=True)


# ------------------------------------------------------------------ stage 6: tree-level quantities (RF-3)
def stage_tree_level():
    RES.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        view, name = "mid", "h8_mid"
        tree = get_model(task, name)["tree"]
        cache = load_occ_cache(task, view)
        ids = [i for v in load_sets(task)["D"].values() for i in v]
        R = NET_RES[view]
        out = {}
        for i in ids:
            f = torch.from_numpy(cache[i])
            with torch.no_grad():
                s = score_ref(tree, f)                                         # reference scorer: row 0 original, rows 1.. occluded
                s0 = float(s[0])
                T = occ_pixel_map(s0, s[1:], R)
                flips = ((s[1:] >= 0) != (s0 >= 0)).numpy()
                F_ = flip_pixel_map(flips, R)
                # waterfall: root own score then each fired child contributes +w_A / -w_B (recursively)
                steps_ = []

                def rec(node, depth):
                    own = float(zoo.node_fn(tree, node)(f[:1])[0])
                    return own

                def fired(node):
                    sv = float(score_ref(tree, f[:1], node)[0])
                    return sv >= 0, sv

                items = [("root", 0, float(zoo.node_fn(tree, 0)(f[:1])[0]))]

                # s_root = g_root + w_A 1[s_A >= 0] - w_B 1[s_B >= 0]: only the ROOT's direct fired children add to the root score
                # (deeper fired nodes only decide whether their own parent fires, so they are not separate waterfall steps).
                for side, ch in (("A", tree.child_A[0]), ("B", tree.child_B[0])):
                    if ch == -1:
                        continue
                    fi, sv = fired(ch)
                    if fi:
                        items.append((side, ch, tree.edge_w[ch] if side == "A" else -tree.edge_w[ch]))
            out[f"{i}|T"], out[f"{i}|F"] = T, F_
            out[f"{i}|items"] = np.array([(n, v) for _, n, v in items], np.float32)
            out[f"{i}|side"] = np.array([sd for sd, _, _ in items])
            out[f"{i}|s"] = np.float32(s0)
            assert abs(sum(v for _, _, v in items) - s0) < 1e-4, "waterfall does not sum to the tree score"
        np.savez_compressed(RES / f"tree_level_{task}.npz", **out)
        print(f"[tree-level] {task}: {len(ids)} images", flush=True)


# ------------------------------------------------------------------ sanity: model / label randomisation (3.8, test 10)
N_RAND = 5


def stage_sanity():
    """Occlusion maps of (a) the trained h=8 mid root, (b) the same architecture at random init (seeds 1000..1004),
    (c) the root trained on permuted labels (Z6), on E and D; similarity of (a) with (b) and (c)."""
    from ..node import build_net
    from .stats import spearman_map, fisher_mean
    for task in TASKS:
        s = load_sets(task)
        ids = list(s["E"]) + [i for v in s["D"].values() for i in v]
        cache = load_occ_cache(task, "mid")
        trained = get_model(task, "h8_mid")["tree"]
        shuf = get_model(task, "shuf_h8")["tree"]
        occ = load_maps(task, "occ")
        out = {}
        sims_rand, sims_shuf = {}, {}
        for i in ids:
            f = torch.from_numpy(cache[i])
            m_t = to_display(occ[f"h8_mid|0|{i}"])
            m_s, _ = occ_map_for(shuf, 0, cache[i], "mid")
            sims_shuf[i] = spearman_map(m_t, to_display(m_s))
            r = []
            for k in range(N_RAND):
                torch.manual_seed(1000 + k)
                net = build_net(64, 8, 1)
                with torch.no_grad():
                    g = net(f).squeeze(1)
                m_r = occ_pixel_map(float(g[0]), g[1:], 64)
                r.append(spearman_map(m_t, m_r))
                if k == 0:
                    out[f"rand|{i}"] = m_r
            sims_rand[i] = r
            out[f"shuf|{i}"] = np.asarray(m_s, np.float32)
        out["ids"] = np.array(ids)
        out["sim_rand"] = np.array([sims_rand[i] for i in ids]); out["sim_shuf"] = np.array([sims_shuf[i] for i in ids])
        np.savez_compressed(RES / f"sanity_{task}.npz", **out)
        mr, ms = fisher_mean(out["sim_rand"].ravel()), fisher_mean(out["sim_shuf"])
        print(f"[sanity] {task}: model-randomisation similarity {mr:+.3f}, label-randomisation similarity {ms:+.3f}"
              + ("  <-- ABOVE 0.2 IN ABSOLUTE VALUE: FLAG" if abs(mr) > 0.2 else ""), flush=True)
