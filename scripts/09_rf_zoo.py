"""Build the Section 3 model zoo (Z1-Z6, optionally Z7/Z8) and write zoo.csv; checks reproduction against stored runs."""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from ttnn.rf import zoo


def _work(s):
    t0 = time.time()
    meta = zoo.build_and_save(s, force=True)
    meta["build_s"] = time.time() - t0
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--tier2", action="store_true")
    a = ap.parse_args()
    specs = zoo.zoo_specs(a.tier2)
    specs.sort(key=lambda s: -(s["zoo"] == "Z1"))             # slowest first
    print(f"[ZOO] {len(specs)} models, workers={a.workers}", flush=True)
    metas = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, m in enumerate(pool.imap_unordered(_work, specs), 1):
            metas.append(m)
            print(f"[{i}/{len(specs)}] {m['zoo']} {m['task']} {m['view']} {m['kind']} h={m['h']} rho={m['rho']} s={m['seed']} N={m['N']} P={m['P']} "
                  f"train={m['train_err']:.4f} val={m['val_err']:.4f} test={m['test_err']:.4f} ({m.get('build_s', 0):.0f}s)", flush=True)
    df = pd.DataFrame(metas).drop(columns=["train_rows"], errors="ignore")
    df = df.sort_values(["zoo", "task", "view", "kind", "h", "rho", "seed"])
    out = ROOT / "section3 plots"; out.mkdir(exist_ok=True)
    df.to_csv(out / "RT1_zoo.csv", index=False)
    (out / "RT1_zoo.tex").write_text(df.drop(columns=["build_s"], errors="ignore").to_latex(index=False, float_format=lambda v: f"{v:.4g}"))
    print("zoo.csv written")
