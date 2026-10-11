"""Grid expansion, resume, multiprocessing (spawn) for experiments."""
from __future__ import annotations

import copy
import itertools
import json
import multiprocessing as mp
import time
from pathlib import Path

import yaml

from .config import REPO, config_hash, load_config, set_dotted
from .runner import execute, run_id, run_path


def chosen_view_cfg() -> dict:
    p = REPO / "configs" / "chosen.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def expand(exp_yaml: str | Path) -> list[dict]:
    """Expand an experiment yaml (`set`, `grid`, `order`: outermost first) into configs."""
    spec = yaml.safe_load(Path(exp_yaml).read_text())
    base = load_config()
    for k, v in chosen_view_cfg().get("set", {}).items():      # pilot choice (DR-10)
        set_dotted(base, k, v)
    for k, v in (spec.get("set") or {}).items():
        set_dotted(base, k, v)
    grid = spec["grid"]
    order = spec.get("order") or list(grid)
    assert set(order) == set(grid), "order must list every grid key"
    cfgs = []
    for combo in itertools.product(*(grid[k] for k in order)):
        c = copy.deepcopy(base)
        c["exp_name"] = spec["name"]
        for k, v in zip(order, combo):
            set_dotted(c, k, v)
        cfgs.append(c)
    seen, out = set(), []
    for c in cfgs:                       # drop duplicates (e.g. same hash)
        r = run_id(c)
        if r not in seen:
            seen.add(r); out.append(c)
    return out


def is_done(cfg: dict) -> bool:
    p = run_path(cfg)
    if not p.exists():
        return False
    d = json.loads(p.read_text())
    return d.get("status") == "ok" and d.get("cfg_hash") == config_hash(cfg)


def _work(cfg: dict) -> dict:
    r = execute(cfg)
    return {k: r.get(k) for k in ("run_id", "status", "N", "P", "error")} | \
        {"train": (r.get("final") or {}).get("train"), "val": (r.get("final") or {}).get("val"),
         "secs": (r.get("timings") or {}).get("total_s")}


def run_sweep(cfgs: list[dict], workers: int = 1, force: bool = False) -> None:
    pending = [c for c in cfgs if force or not is_done(c)]
    print(f"[SWEEP] {len(cfgs)} runs, {len(pending)} pending, workers={workers}", flush=True)
    t0, n = time.time(), len(pending)
    if not pending:
        return
    it = (mp.get_context("spawn").Pool(workers).imap(_work, pending) if workers > 1
          else map(_work, pending))
    for i, r in enumerate(it, 1):
        el = time.time() - t0
        eta = el / i * (n - i)
        print(f"[RUN {i}/{n}] {r['run_id']} | {r['status']} | {r['secs'] or 0:.0f} s | N={r['N']} | P={r['P']} | "
              f"train={r['train']} | val={r['val']} | ETA {int(eta // 3600)}h{int(eta % 3600 // 60):02d}m"
              + (f" | {r['error']}" if r["error"] else ""), flush=True)
