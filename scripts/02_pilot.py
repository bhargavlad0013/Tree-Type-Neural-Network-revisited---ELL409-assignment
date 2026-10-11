"""Pilots (spec 4.2, 5.1, 7): view choice (DR-10), lr confirmation, timing. Writes configs/chosen.yaml."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ttnn.config import load_config, set_dotted  # noqa: E402
from ttnn.runner import run_path  # noqa: E402
from ttnn.sweep import run_sweep  # noqa: E402


def cfgs(grid: dict, base_set: dict) -> list[dict]:
    import itertools
    base = load_config()
    for k, v in base_set.items():
        set_dotted(base, k, v)
    out = []
    for combo in itertools.product(*grid.values()):
        c = copy.deepcopy(base)
        c["exp_name"] = "pilot"
        for k, v in zip(grid, combo):
            set_dotted(c, k, v)
        out.append(c)
    return out


def load(c):
    return json.loads(run_path(c).read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["view", "lr", "timing"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.which == "view":
        cs = cfgs({"task.name": ["cifar_catdog", "catsdogs"], "node.width": [4, 32],
                   "views.view": ["low", "mid", "sem"]}, {"node.n_hidden": 1, "seed": 0})
        run_sweep(cs, a.workers)
        rows, per_view = [], {}
        for c in cs:
            r = load(c)
            rows.append(dict(task=c["task"]["name"], h=c["node"]["width"], view=c["views"]["view"], N=r["N"], P=r["P"],
                             val_err=r["final"]["val"], interpolated=r["interpolated"], unresolved=r["unresolved"]))
            per_view.setdefault(c["views"]["view"], []).append(r["final"]["val"])
        for r in rows:
            print(r)
        mean = {v: float(np.mean(e)) for v, e in per_view.items()}
        best = min(mean.values())
        choice = "mid" if mean["mid"] - best <= 0.005 else min(mean, key=mean.get)   # ties (within 0.5 pt) -> mid
        print("mean val error per view:", mean, "->", choice)
        (ROOT / "configs" / "chosen.yaml").write_text(yaml.safe_dump({"set": {"views.view": choice}}))
        (ROOT / "docs" / "pilot_view.json").write_text(json.dumps({"rows": rows, "mean_val_err": mean, "choice": choice}, indent=1))
    elif a.which == "lr":
        cs = cfgs({"node.lr": [1e-3, 3e-3, 1e-2], "node.width": [16, 256]}, {"task.name": "cifar_catdog", "seed": 0})
        from ttnn.sweep import chosen_view_cfg
        for c in cs:
            for k, v in chosen_view_cfg().get("set", {}).items():
                set_dotted(c, k, v)
        run_sweep(cs, a.workers)
        rows = [dict(lr=c["node"]["lr"], h=c["node"]["width"], N=load(c)["N"], P=load(c)["P"], val_err=load(c)["final"]["val"],
                     secs=load(c)["timings"]["total_s"]) for c in cs]
        for r in rows:
            print(r)
        (ROOT / "docs" / "pilot_lr.json").write_text(json.dumps(rows, indent=1))
    else:
        from ttnn.sweep import chosen_view_cfg
        cs = cfgs({"node.width": [0, 16, 256]}, {"task.name": "cifar_catdog", "seed": 0, "node.n_hidden": 1})
        for c in cs:
            for k, v in chosen_view_cfg().get("set", {}).items():
                set_dotted(c, k, v)
        run_sweep(cs, 1, force=True)
        for c in cs:
            r = load(c)
            print(f"h={c['node']['width']}: {r['timings']['total_s']:.1f} s N={r['N']} P={r['P']} unresolved={r['unresolved']}")
