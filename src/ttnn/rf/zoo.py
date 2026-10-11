"""Model zoo (spec section 4): deterministic retraining with the Section 2 trainer, weights and node domains saved."""
from __future__ import annotations

import copy
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from ..config import REPO
from ..ddroot import dd_config, fit_p1, metrics, prepare, DD_DIR
from ..node import NodeFit, build_net, norm_arch
from ..size import fallback_share, tree_P
from ..tree import TTNN, grow_tree, score_ref
from ..utils import atomic_write, node_seed

ZOO_DIR = REPO / "results" / "rf" / "zoo"
TASKS = ["cifar_catdog", "catsdogs"]


def spec_id(s: dict) -> str:
    return (f"{s['zoo']}__{s['task']}__{s['view']}__{s['kind']}__h{s['h']}L{s.get('L', 1)}__rho{s['rho']}__s{s['seed']}")


def zoo_specs(tier2: bool = False) -> list[dict]:
    S = []
    for t in TASKS:
        S.append(dict(zoo="Z1", task=t, view="mid", kind="tree", h=0, rho=0.0, seed=0))
        S.append(dict(zoo="Z1", task=t, view="low", kind="root", h=0, rho=0.0, seed=0))     # linear root on `low` (exact template, R4 inset)
        for v in ("low", "mid", "sem"):
            S.append(dict(zoo="Z2", task=t, view=v, kind="tree", h=8, rho=0.0, seed=0))
            for h in (32, 256):
                S.append(dict(zoo="Z3", task=t, view=v, kind="root", h=h, rho=0.0, seed=0))
        S.append(dict(zoo="Z4", task=t, view="mid", kind="tree", h=8, rho=0.2, seed=0))
        S.append(dict(zoo="Z4", task=t, view="mid", kind="root", h=32, rho=0.2, seed=0))
        for rho in (0.0, 0.2):
            for h in (0, 4, 8, 16, 24, 32, 64, 256):
                for s in range(5):
                    S.append(dict(zoo="Z5", task=t, view="mid", kind="root", h=h, rho=rho, seed=s))
        S.append(dict(zoo="Z6", task=t, view="mid", kind="shuf", h=8, rho=0.0, seed=0))
    return S


def _one_node_tree(fit: NodeFit, n: int, n_pos: int) -> TTNN:
    t = TTNN(64)
    t.add(fit, parent=-1, side="R", edge_w=0.0, depth=0, path="R", n_train=n, n_pos=n_pos, is_fallback=False, unresolved=False)
    t.res_depth = np.zeros(n, dtype=np.int64)
    return t


def build(s: dict) -> dict:
    """Train one zoo model. Returns dict(tree, node_idx, meta). Single-threaded: thread count changes float summation
    order and therefore the trained weights (reproduction against the stored runs needs the same setting)."""
    torch.set_num_threads(1)
    L = 1
    ov = {"task.name": s["task"], "views.view": s["view"], "node.width": s["h"], "dd.strength": s["rho"], "seed": s["seed"],
          "dd.what": "tree" if s["kind"] == "tree" else "root"}
    cfg = dd_config(ov)
    nc = cfg["node"]
    D = prepare(cfg)
    h, L = norm_arch(s["h"], 1)
    seed = s["seed"]
    X = D["X"]
    if s["kind"] == "tree":
        tcfg = copy.deepcopy(cfg)
        tcfg["node"]["fallback_steps"] = min(nc["steps_cap"], nc["steps_base"] + nc["steps_per_h"] * max(nc["fallback_width"], h))
        tree = grow_tree(X, D["y_tilde"], tcfg, seed, keep_idx=True, progress=False)
        node_idx = tree.node_idx
    else:
        y = D["y_tilde"]
        if s["kind"] == "shuf":
            rng = np.random.default_rng(zlib.crc32(f"rf|shuf|{s['task']}|{seed}".encode()))
            y = torch.tensor(rng.permutation(y.numpy()))
        fit = fit_p1(X, y, h, L, node_seed(seed, "R"), nc)
        tree = _one_node_tree(fit, len(y), int((y == 1).sum()))
        node_idx = [np.arange(len(y))]
    z = lambda Xs: score_ref(tree, Xs)
    m = metrics(z(X), z(D["Xva"]), z(D["Xte"]), D["y_tilde"], D["y_clean"], D["y_val"], D["y_te"], D["flip"])
    meta = dict(s, N=len(tree), D=int(max(tree.depth)), P=tree_P(tree), fallback_share=float(fallback_share(tree)),
                train_err=m["e_tr"], train_err_clean=m["e_ct"], val_err=m["e_val"], test_err=m["e_test"], e_H=m["e_H"],
                unresolved=tree.unresolved_count, train_rows=[int(i) for i in D["rows"]] if len(D["rows"]) < 10 else "all")
    return dict(tree=tree, node_idx=node_idx, meta=meta)


def save_model(s: dict, mdl: dict) -> Path:
    p = ZOO_DIR / s["zoo"] / f"{spec_id(s)}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save(dict(state=mdl["tree"].to_state(), node_idx=[np.asarray(i, np.int32) for i in mdl["node_idx"]], meta=mdl["meta"]), tmp)
    tmp.replace(p)
    return p


def load_model(s_or_path) -> dict:
    p = s_or_path if isinstance(s_or_path, Path) else ZOO_DIR / s_or_path["zoo"] / f"{spec_id(s_or_path)}.pt"
    d = torch.load(p, weights_only=False)
    return dict(tree=TTNN.from_state(d["state"]), node_idx=d["node_idx"], meta=d["meta"])


def build_and_save(s: dict, force: bool = False) -> dict:
    p = ZOO_DIR / s["zoo"] / f"{spec_id(s)}.pt"
    if p.exists() and not force:
        return load_model(p)["meta"]
    mdl = build(s)
    save_model(s, mdl)
    return mdl["meta"]


# ------------------------------------------------------------------ node scoring on features
def node_fn(tree: TTNN, i: int):
    """feats (B,64) -> own score g_v of node i. Constant nodes return their constant."""
    if tree.net[i] is None:
        c = tree.const[i]
        return lambda f: torch.full((f.shape[0],), c)
    net = tree.net[i]
    return lambda f: net(f).squeeze(1)


def get(s: dict) -> dict:
    return load_model(s)


def stored_reference(meta: dict):
    """The matching stored Section 2 run (DD-T tree / DD-R1 root) if there is one, else None."""
    if meta["view"] != "mid" or meta["kind"] not in ("tree", "root"):
        return None
    what = meta["kind"]
    for f in DD_DIR.glob(f"dd-{what}__{meta['task']}__flip_uniform{meta['rho']}__P1__n5000__h{meta['h']}L{0 if meta['h'] == 0 else 1}__s{meta['seed']}__*.json"):
        r = json.loads(f.read_text())
        if r["status"] == "ok":
            return r
    return None
