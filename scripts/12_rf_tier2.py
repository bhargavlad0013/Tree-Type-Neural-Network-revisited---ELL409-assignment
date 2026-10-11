"""python scripts/12_rf_tier2.py --stage hog|forestbuild|forest|stability|gratings|igblur|all   (Section 3 Tier 2)"""
import argparse, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ttnn.rf import tier2

STAGES = {"hog": tier2.stage_hog, "forestbuild": tier2.stage_build_forest, "forest": tier2.stage_forest, "stability": tier2.stage_stability,
          "gratings": tier2.stage_gratings, "igblur": tier2.stage_igblur}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=list(STAGES) + ["all"])
    a = ap.parse_args()
    for s in (list(STAGES) if a.stage == "all" else [a.stage]):
        t0 = time.time(); print(f"[STAGE {s}] ...", flush=True); STAGES[s](); print(f"[STAGE {s}] done in {time.time() - t0:.1f} s", flush=True)
