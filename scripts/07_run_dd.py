"""python scripts/07_run_dd.py --exp dd_r1 [--workers K] [--force] [--dry-run]"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ttnn.dd_sweep import expand, run
from ttnn.ddroot import dd_is_done

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfgs = expand(ROOT / "configs" / f"{a.exp}.yaml")
    print(f"{a.exp}: {len(cfgs)} runs, {sum(not dd_is_done(c) for c in cfgs)} pending")
    if not a.dry_run:
        run(cfgs, a.workers, a.force)
