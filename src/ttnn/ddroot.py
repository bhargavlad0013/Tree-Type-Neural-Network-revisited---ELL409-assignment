"""Root-only training protocols P1 / P2, metrics, and the Section 2 run function (spec sections 3.4, 5)."""
from __future__ import annotations

import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import REPO, config_hash, load_config, set_dotted
from .data import _p
from .node import build_net, fit_node, norm_arch
from .noise import NoiseDraw, class_flip_rates, nested_class_subset
from .runner import commit_hash, get_data
from .size import fallback_share, p_formula, tree_P
from .tree import grow_tree, score_ref
from .utils import atomic_write, node_seed

S2 = 4000
CHECKPOINTS = [10, 20, 50, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000]
DD_DEFAULT = dict(what="root", kind="flip_uniform", strength=0.0, protocol="P1", n=5000, S2=S2)
DD_DIR = REPO / "results" / "dd" / "runs"


# ------------------------------------------------------------------ configs
def dd_config(overrides: dict | None = None) -> dict:
    """Section 1 base config + a `dd` block. P1 budget = 4 x Section 1 budget: min(10000, 1200 + 32 h)."""
    cfg = load_config()
    cfg["node"].update(steps_base=1200, steps_per_h=32, steps_cap=10000, steps_mult=1, n_hidden=1, lr=0.003)
    cfg["dd"] = copy.deepcopy(DD_DEFAULT)
    cfg["tree"].update(max_depth=60, max_nodes=40000)
    for k, v in (overrides or {}).items():
        set_dotted(cfg, k, v)
    return cfg


def dd_run_id(cfg: dict) -> str:
    d, n = cfg["dd"], cfg["node"]
    h, L = norm_arch(n["width"], n["n_hidden"])
    mode = f"__{cfg['tree']['mode']}" if d["what"] == "tree" else ""
    return (f"dd-{d['what']}__{cfg['task']['name']}__{d['kind']}{d['strength']}__{d['protocol']}__n{d['n']}"
            f"__h{h}L{L}__s{cfg['seed']}{mode}__{config_hash(cfg)}")


def dd_run_path(cfg: dict) -> Path:
    return DD_DIR / f"{dd_run_id(cfg)}.json"


# ------------------------------------------------------------------ protocols
def fit_p1(X: torch.Tensor, y: torch.Tensor, h: int, L: int, seed: int, node_cfg: dict):
    """P1: Section 1's fit_node, unchanged (stop at first check with zero errors on y~)."""
    return fit_node(X, y, h, L, seed, node_cfg)


def fit_p2(X: torch.Tensor, y: torch.Tensor, h: int, L: int, seed: int, node_cfg: dict,
           steps: int = S2, checkpoints: list[int] | None = None, ckpt_fn=None):
    """P2: same constructor, loss, optimiser, init and update order as fit_node, exactly `steps` steps,
    no early stopping, final iterate. ckpt_fn(net, step) is called at the checkpoint steps."""
    h, L = norm_arch(h, L)
    pos_weight = (y == 0).sum().float() / (y == 1).sum().float()
    yf = y.float()
    torch.manual_seed(seed)
    net = build_net(X.shape[1], h, L)
    opt = torch.optim.Adam(net.parameters(), lr=node_cfg["lr"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ck, out = set(checkpoints or []), []
    for step in range(steps):
        opt.zero_grad()
        loss_fn(net(X).squeeze(1), yf).backward()
        opt.step()
        if ckpt_fn is not None and (step + 1) in ck:
            out.append(ckpt_fn(net, step + 1))
    return net, steps, out


# ------------------------------------------------------------------ metrics
def metrics(z_tr, z_val, z_te, y_tilde, y_clean, y_val, y_te, flip_idx) -> dict:
    """All 0-1 errors use 'score >= 0 means 1'. e_H pools val and test by size."""
    pred = lambda z: (z >= 0).long()
    ptr = pred(z_tr)
    e_tr = float((ptr != y_tilde).float().mean())
    e_ct = float((ptr != y_clean).float().mean())
    phi = float((ptr[flip_idx] == y_tilde[flip_idx]).float().mean()) if len(flip_idx) else float("nan")
    e_val = float((pred(z_val) != y_val).float().mean())
    e_test = float((pred(z_te) != y_te).float().mean())
    nv, nt = len(y_val), len(y_te)
    e_H = (nv * e_val + nt * e_test) / (nv + nt)
    return dict(e_tr=e_tr, e_ct=e_ct, phi=phi, e_val=e_val, e_test=e_test, e_H=e_H)


def bce_heldout(z_val, z_te, y_val, y_te) -> float:
    z, y = torch.cat([z_val, z_te]), torch.cat([y_val, y_te]).float()
    return float(nn.functional.binary_cross_entropy_with_logits(z, y))


def _scores(net, X):
    with torch.no_grad():
        return net(X).squeeze(1)


# ------------------------------------------------------------------ one run
def prepare(cfg: dict):
    """Clean views, (possibly subsampled) noisy training data. Returns a dict of tensors/arrays."""
    task, views = get_data(cfg)
    v, d = cfg["views"]["view"], cfg["views"]["d"]
    Xtr, Xva, Xte = (getattr(views, s)[v][:, :d].contiguous() for s in ("train", "val", "test"))
    y = task.y_train.numpy()
    n = cfg["dd"]["n"]
    rows = np.arange(len(y)) if n == len(y) else nested_class_subset(y, n)
    Xs, ys = Xtr.numpy()[rows], y[rows]
    draw = NoiseDraw(cfg["dd"]["kind"], cfg["task"]["name"], cfg["seed"], Xs, ys)
    Xn, yn, flip = draw.apply(cfg["dd"]["strength"])
    if cfg["dd"]["kind"].startswith("feat"):
        var = Xs.var(0)
        assert np.all(np.abs(var - 1) < 0.01), "whitened training features do not have unit variance"
    return dict(X=torch.tensor(Xn), y_tilde=torch.tensor(yn), y_clean=torch.tensor(ys), flip=torch.tensor(flip, dtype=torch.long),
                Xva=Xva, Xte=Xte, y_val=task.y_val, y_te=task.y_test, rows=rows,
                class_flip=class_flip_rates(ys, flip), n_flip=len(flip))


def run_dd(cfg: dict) -> dict:
    torch.set_num_threads(max(1, cfg["num_threads"]))
    dd, nc = cfg["dd"], cfg["node"]
    h, L = norm_arch(nc["width"], nc["n_hidden"])
    D = prepare(cfg)
    seed = cfg["seed"]
    res = dict(run_id=dd_run_id(cfg), cfg=cfg, cfg_hash=config_hash(cfg), commit=commit_hash(), status="ok",
               task=cfg["task"]["name"], kind=dd["kind"], strength=dd["strength"], protocol=dd["protocol"], n=dd["n"],
               what=dd["what"], h=h, L=L, seed=seed, k=D["n_flip"], class_flip=D["class_flip"],
               n_val=len(D["y_val"]), n_test=len(D["y_te"]),
               env=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads()))
    t0 = time.time()
    mk = lambda f, X1, X2, X3: metrics(f(X1), f(X2), f(X3), D["y_tilde"], D["y_clean"], D["y_val"], D["y_te"], D["flip"])
    if dd["what"] == "root":
        sd = node_seed(seed, "R")
        if dd["protocol"] == "P1":
            fit = fit_p1(D["X"], D["y_tilde"], h, L, sd, nc)
            net, steps_used, hit = fit.net, fit.steps_used, fit.hit_step_cap
            if net is None:                                     # single-class training labels (never happens here)
                raise RuntimeError("constant node in root-only run")
            ck = []
        else:
            def ckpt(net_, step):
                f = lambda X: _scores(net_, X)
                m = mk(f, D["X"], D["Xva"], D["Xte"])
                return dict(step=step, e_tr=m["e_tr"], e_ct=m["e_ct"], phi=m["phi"], e_H=m["e_H"])
            net, steps_used, ck = fit_p2(D["X"], D["y_tilde"], h, L, sd, nc, steps=dd["S2"], checkpoints=CHECKPOINTS, ckpt_fn=ckpt)
            hit = False
        f = lambda X: _scores(net, X)
        m = mk(f, D["X"], D["Xva"], D["Xte"])
        res.update(m)
        res["bce_H"] = bce_heldout(f(D["Xva"]), f(D["Xte"]), D["y_val"], D["y_te"])
        res.update(steps_used=steps_used, hit_step_cap=bool(hit), p_node=int(sum(p.numel() for p in net.parameters())),
                   checkpoints=ck)
        assert res["p_node"] == p_formula(D["X"].shape[1], h, L)
    else:
        tcfg = copy.deepcopy(cfg)       # P1 budget rule for EVERY node, fallback nodes included
        tcfg["node"]["fallback_steps"] = min(nc["steps_cap"], nc["steps_base"] + nc["steps_per_h"] * max(nc["fallback_width"], h))
        tree = grow_tree(D["X"], D["y_tilde"], tcfg, seed, progress=False, deadline=time.time() + cfg["limits"]["max_seconds_per_run"])
        f = lambda X: score_ref(tree, X)
        m = mk(f, D["X"], D["Xva"], D["Xte"])
        res.update(m)
        root_only = metrics(score_ref(tree, D["X"], included={0}), score_ref(tree, D["Xva"], included={0}),
                            score_ref(tree, D["Xte"], included={0}), D["y_tilde"], D["y_clean"], D["y_val"], D["y_te"], D["flip"])
        res.update(e_R_root=root_only["e_H"], e_tr_root=root_only["e_tr"], e_val_root=root_only["e_val"], e_test_root=root_only["e_test"])
        if tree.unresolved_count == 0:
            assert m["e_tr"] == 0.0, "invariant violated"
        res.update(N=len(tree), D=int(max(tree.depth)), P=tree_P(tree), unresolved=tree.unresolved_count,
                   fallback_share=fallback_share(tree), pure=bool(fallback_share(tree) == 0),
                   hit_cap_frac=float(np.mean([tree.hit_step_cap[i] for i in range(len(tree)) if tree.net[i] is not None] or [0.0])),
                   interpolated=bool(tree.unresolved_count == 0), mode=cfg["tree"]["mode"])
        res["steps_used"] = int(sum(tree.steps_used))
        res["hit_step_cap"] = bool(any(tree.hit_step_cap))
        res["p_node"] = int(tree.net[0] is not None and sum(p.numel() for p in tree.net[0].parameters()))
    res["wall_s"] = time.time() - t0
    return res


def execute_dd(cfg: dict) -> dict:
    """Run with failures recorded (status failed / timeout), never silent."""
    try:
        res = run_dd(cfg)
    except TimeoutError as e:
        res = dict(run_id=dd_run_id(cfg), cfg=cfg, cfg_hash=config_hash(cfg), status="timeout", error=str(e))
    except RuntimeError as e:
        res = dict(run_id=dd_run_id(cfg), cfg=cfg, cfg_hash=config_hash(cfg), status="failed", error=repr(e))
    DD_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write(DD_DIR / f"{res['run_id']}.json", json.dumps(res, default=float).encode())
    return res


def dd_is_done(cfg: dict) -> bool:
    p = dd_run_path(cfg)
    if not p.exists():
        return False
    d = json.loads(p.read_text())
    return d.get("status") == "ok" and d.get("cfg_hash") == config_hash(cfg)
