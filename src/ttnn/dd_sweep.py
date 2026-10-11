"""Section 2 sweeps: yaml with `blocks` (each: set + grid) -> configs; resume; spawn pool."""
from __future__ import annotations

import copy
import itertools
import multiprocessing as mp
import time
from pathlib import Path

import yaml

from .config import set_dotted
from .ddroot import dd_config, dd_is_done, dd_run_id, execute_dd

G_P1 = [0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 56, 64, 80, 96, 128, 192, 256, 384, 512, 768, 1024]
G_P2 = [h for h in G_P1 if h <= 512]


def expand(path: str | Path) -> list[dict]:
    spec = yaml.safe_load(Path(path).read_text())
    cfgs = []
    for blk in spec["blocks"]:
        base = dd_config()
        base["exp_name"] = spec["name"]
        for k, v in {**spec.get("set", {}), **blk.get("set", {})}.items():
            set_dotted(base, k, v)
        grid = {k: (G_P1 if v == "G_P1" else G_P2 if v == "G_P2" else v) for k, v in {**spec.get("grid", {}), **blk["grid"]}.items()}
        order = blk.get("order") or spec.get("order") or list(grid)
        for combo in itertools.product(*(grid[k] for k in order)):
            c = copy.deepcopy(base)
            for k, v in zip(order, combo):
                set_dotted(c, k, v)
            cfgs.append(c)
    seen, out = set(), []
    for c in cfgs:
        r = dd_run_id(c)
        if r not in seen:
            seen.add(r); out.append(c)
    return out


def _work(cfg: dict) -> dict:
    r = execute_dd(cfg)
    return {k: r.get(k) for k in ("run_id", "status", "error", "e_tr", "e_H", "N", "wall_s")}


def run(cfgs: list[dict], workers: int = 1, force: bool = False) -> None:
    pending = [c for c in cfgs if force or not dd_is_done(c)]
    print(f"[SWEEP] {len(cfgs)} runs, {len(pending)} pending, workers={workers}", flush=True)
    if not pending:
        return
    t0, n, tot = time.time(), len(pending), 0.0
    it = mp.get_context("spawn").Pool(workers).imap(_work, pending, chunksize=4) if workers > 1 else map(_work, pending)
    for i, r in enumerate(it, 1):
        eta = (time.time() - t0) / i * (n - i)
        print(f"[RUN {i}/{n}] {r['run_id']} | {r['status']} | {r['wall_s'] or 0:.1f} s | e_tr={r['e_tr']} | e_H={r['e_H']} | N={r['N']} | "
              f"ETA {int(eta // 3600)}h{int(eta % 3600 // 60):02d}m" + (f" | {r['error']}" if r["error"] else ""), flush=True)


def grid_run_ids(root: Path) -> set[str]:
    """Run ids of every run declared in the pre-registered experiment configs (configs/dd_*.yaml)."""
    ids = set()
    for y in sorted((root / "configs").glob("dd_*.yaml")):
        ids |= {dd_run_id(c) for c in expand(y)}
    return ids
