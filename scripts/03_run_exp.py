"""Run an experiment: python scripts/03_run_exp.py --exp A [--workers K] [--force] [--dry-run]"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ttnn.sweep import expand, is_done, run_sweep  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first n runs (timing)")
    a = ap.parse_args()
    cfgs = expand(ROOT / "configs" / f"exp_{a.exp}.yaml")
    if a.limit:
        cfgs = cfgs[: a.limit]
    print(f"{len(cfgs)} runs, {sum(not is_done(c) for c in cfgs)} pending")
    if not a.dry_run:
        run_sweep(cfgs, a.workers, a.force)
