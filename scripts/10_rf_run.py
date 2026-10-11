"""python scripts/10_rf_run.py --stage sets|domain|occfeats|occmaps|ig|cam|faith|edits|tree  (Section 3 Tier 1 stages)"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ttnn.rf import run

STAGES = {"sets": run.stage_sets, "domain": run.stage_domain_ids, "occfeats": run.stage_occ_feats, "occmaps": run.stage_occ_maps,
          "ig": run.stage_ig, "cam": run.stage_cam_template, "faith": run.stage_faith, "edits": run.stage_edits, "tree": run.stage_tree_level, "sanity": run.stage_sanity}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=list(STAGES) + ["all"])
    a = ap.parse_args()
    for s in (list(STAGES) if a.stage == "all" else [a.stage]):
        t0 = time.time()
        print(f"[STAGE {s}] ...", flush=True)
        STAGES[s]()
        print(f"[STAGE {s}] done in {time.time() - t0:.1f} s", flush=True)
