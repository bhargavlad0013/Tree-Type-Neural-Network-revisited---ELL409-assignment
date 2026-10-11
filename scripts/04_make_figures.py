"""Regenerate all figures/tables from results/runs into 'section1 plots/' (never retrains)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ttnn.plots import forest_figs, size_figs, tables, tier2, tree_figs  # noqa: E402
from ttnn.plots.common import OUT, load_runs  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of: F1,F2,F3,F4,F5,F6,F7,F8,F9,F10,F11,T,facts")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    want = lambda k: not only or k in only
    OUT.mkdir(exist_ok=True)
    df = load_runs()
    print(f"loaded {len(df)} runs; non-interpolating: {int((~df.interpolated).sum())}")
    steps = [("F1", size_figs.fig_F1), ("F2", size_figs.fig_F2), ("F3", size_figs.fig_F3), ("F4", size_figs.fig_F4),
             ("F5", size_figs.fig_F5), ("F6", tree_figs.fig_F6), ("F6", tree_figs.fig_F6_forest), ("F7", tier2.fig_F7),
             ("F8", tier2.fig_F8), ("F9", tier2.fig_F9), ("F10", forest_figs.fig_F10), ("F11", forest_figs.fig_F11)]
    for k, f in steps:
        if want(k):
            f(df)
    if want("T"):
        for f in (tables.T1, tables.T2, tables.T3, tables.T4, tables.T5, tables.T6, tables.T7, tables.convergence_audit):
            f(df)
    if want("facts"):
        tables.facts(df)
