"""One run = one config -> one JSON (+ NPZ). Binary tasks: one tree; task `cifar10`: OvR forest."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import sklearn
import torch

from .config import REPO, config_hash
from .data import Task, _p, make_task
from .evaluate import error_vs_m
from .features import Views, load_views, trunk_params
from .forest import forest_error_vs_m, forest_P, grow_forest, predict_forest, score_ref_forest
from .node import norm_arch
from .size import fallback_share, p_node, tree_P
from .tree import TTNN, best_first_order, grow_tree, score_ref
from .utils import atomic_write

EPS_LIST = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
_CACHE: dict = {}


def run_id(cfg: dict) -> str:
    n, t = cfg["node"], cfg["task"]["name"]
    h, L = norm_arch(n["width"], n["n_hidden"])
    extra = "" if n["steps_mult"] == 1 else f"__x{n['steps_mult']}"
    return (f"{t}__h{h}L{L}__{cfg['tree']['mode']}__{cfg['views']['view']}d{cfg['views']['d']}"
            f"__s{cfg['seed']}{extra}__{config_hash(cfg)}")


def get_data(cfg: dict) -> tuple[Task, Views]:
    """Task + cached views (memoised per process)."""
    t = cfg["task"]
    key = (t["name"], t["n_train"], t["n_val"], t["subsample_seed"], t["split_seed"], cfg["views"]["d_max"])
    if key not in _CACHE:
        task = make_task(cfg)
        _CACHE[key] = (task, load_views(cfg, task))
    return _CACHE[key]


def commit_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def node_table(tree: TTNN, cls: int | None = None) -> list[dict]:
    rows = []
    for i in range(len(tree)):
        r = dict(id=i, parent=tree.parent[i], side=tree.side[i], depth=tree.depth[i], n_train=tree.n_train[i],
                 n_pos=tree.n_pos[i], n_err=tree.n_err[i], edge_w=tree.edge_w[i], h=tree.arch[i][0],
                 L=tree.arch[i][1], p=p_node(tree, i), is_fallback=tree.is_fallback[i],
                 steps_used=tree.steps_used[i], hit_step_cap=tree.hit_step_cap[i], constant=tree.net[i] is None)
        if cls is not None:
            r["class"] = cls
        rows.append(r)
    return rows


def tree_summary(tree: TTNN) -> dict:
    N = len(tree)
    wA = [tree.edge_w[i] for i in range(1, N) if tree.side[i] == "A"]
    wB = [tree.edge_w[i] for i in range(1, N) if tree.side[i] == "B"]
    nonconst = [i for i in range(N) if tree.net[i] is not None]
    return dict(N=N, D=int(max(tree.depth)), P=tree_P(tree), unresolved=tree.unresolved_count,
                fallback_share=fallback_share(tree),
                hit_cap_frac=float(np.mean([tree.hit_step_cap[i] for i in nonconst])) if nonconst else 0.0,
                n_constant=N - len(nonconst), wA_mean=float(np.mean(wA)) if wA else None,
                wA_max=float(np.max(wA)) if wA else None, wB_mean=float(np.mean(wB)) if wB else None,
                wB_max=float(np.max(wB)) if wB else None,
                P_by_depth={int(d): int(sum(p_node(tree, i) + (i > 0) for i in range(N) if tree.depth[i] == d))
                            for d in sorted(set(tree.depth))})


def eps_table(train_err: np.ndarray, P_m: np.ndarray, unresolved: bool) -> dict:
    out = {}
    for e in EPS_LIST:
        ok = np.where(train_err <= e)[0]
        out[str(e)] = None if len(ok) == 0 else dict(m=int(ok[0]) + 1, P=int(P_m[ok[0]]))
    return out


def run_single(cfg: dict) -> dict:
    """Execute one run (no I/O except via `save_run`). Returns the result dict."""
    torch.set_num_threads(max(1, cfg["num_threads"]))
    task, views = get_data(cfg)
    vname, d = cfg["views"]["view"], cfg["views"]["d"]
    Xtr, Xva, Xte = (getattr(views, s)[vname][:, :d].contiguous() for s in ("train", "val", "test"))
    seed = cfg["seed"]
    deadline = time.time() + cfg["limits"]["max_seconds_per_run"]
    res = dict(run_id=run_id(cfg), cfg=cfg, cfg_hash=config_hash(cfg), commit=commit_hash(),
               env=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                        sklearn=sklearn.__version__, threads=torch.get_num_threads()))
    t0 = time.time()
    splits = {"train": (Xtr, task.y_train), "val": (Xva, task.y_val), "test": (Xte, task.y_test)}
    npz = {"train_idx": task.train_idx, "y_train": task.y_train.numpy()}
    if task.n_classes == 2:
        tree = grow_tree(Xtr, task.y_train, cfg, seed, progress=False, deadline=deadline)
        t1 = time.time()
        ev = error_vs_m(tree, splits)
        res.update(tree_summary(tree))
        res["nodes"] = node_table(tree)
        res["curves"] = dict(m=list(range(1, len(tree) + 1)), P_m=ev["P_m"].tolist(),
                             **{k: v.tolist() for k, v in ev["err"].items()})
        res["final"] = {k: float(v[-1]) for k, v in ev["err"].items()}
        res["root_train_err"] = float(ev["err"]["train"][0])
        res["eps"] = eps_table(ev["err"]["train"], ev["P_m"], tree.unresolved_count > 0)
        npz["res_depth"] = tree.res_depth
        pred = {k: (score_ref(tree, X) >= 0).long() for k, (X, _) in splits.items()}
        res["acc"] = {k: float((pred[k] == splits[k][1]).float().mean()) for k in splits}
    else:
        forest = grow_forest(Xtr, task.y_train, task.n_classes, cfg, seed, progress=False, deadline=deadline)
        t1 = time.time()
        ev = forest_error_vs_m(forest, splits)
        per = [dict(tree_summary(t), cls=k) for k, t in enumerate(forest)]
        res["per_class"] = per
        res["nodes"] = [r for k, t in enumerate(forest) for r in node_table(t, k)]
        res.update(N=sum(p["N"] for p in per), P=forest_P(forest), D=max(p["D"] for p in per),
                   unresolved=sum(p["unresolved"] for p in per),
                   fallback_share=sum(p["fallback_share"] * p["P"] for p in per) / sum(p["P"] for p in per),
                   hit_cap_frac=float(np.mean([p["hit_cap_frac"] for p in per])))
        res["curves"] = dict(m=list(range(1, ev["M"] + 1)), P_m=ev["P_m"].tolist(),
                             **{k: v.tolist() for k, v in ev["err"].items()})
        res["final"] = {k: float(v[-1]) for k, v in ev["err"].items()}
        res["root_train_err"] = float(ev["err"]["train"][0])
        res["eps"] = eps_table(ev["err"]["train"], ev["P_m"], res["unresolved"] > 0)
        res["acc"] = {k: float((predict_forest(score_ref_forest(forest, X)) == y).float().mean())
                      for k, (X, y) in splits.items()}
        assert abs(res["acc"]["train"] - (1 - res["final"]["train"])) < 1e-9, "forest evaluator != reference"
    assert abs(res["acc"]["train"] - (1 - res["final"]["train"])) < 1e-9, "fast evaluator disagrees with reference"
    res["interpolated"] = bool(res["unresolved"] == 0)
    res["size_trunk"] = trunk_params(vname, d)
    res["P_trunk"] = res["size_trunk"]["total"]
    res["timings"] = dict(grow_s=t1 - t0, eval_s=time.time() - t1, total_s=time.time() - t0)
    res["status"] = "ok"
    res["_npz"] = npz
    return res


def save_run(res: dict) -> None:
    """Atomic write of results/runs/<id>.json (+ .npz)."""
    rdir = _p(res["cfg"], "results") / "runs"
    rdir.mkdir(parents=True, exist_ok=True)
    npz = res.pop("_npz", None)
    if npz is not None:
        tmp = rdir / f"{res['run_id']}.tmp.npz"
        np.savez_compressed(tmp, **npz)
        tmp.replace(rdir / f"{res['run_id']}.npz")
    atomic_write(rdir / f"{res['run_id']}.json", json.dumps(res).encode())


def run_path(cfg: dict) -> Path:
    return _p(cfg, "results") / "runs" / f"{run_id(cfg)}.json"


def execute(cfg: dict) -> dict:
    """run_single with failures recorded (status failed/timeout) instead of crashing a sweep."""
    try:
        res = run_single(cfg)
    except TimeoutError as e:
        res = dict(run_id=run_id(cfg), cfg=cfg, cfg_hash=config_hash(cfg), status="timeout", error=str(e))
    except RuntimeError as e:   # max_nodes exceeded etc.; recorded loudly, never silent
        res = dict(run_id=run_id(cfg), cfg=cfg, cfg_hash=config_hash(cfg), status="failed", error=repr(e))
    save_run(res)
    return res
