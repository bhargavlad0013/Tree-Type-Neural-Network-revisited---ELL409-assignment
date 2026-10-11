"""Regenerate every Section 2 figure and table from results/dd/runs into 'section2 plots/' (never retrains)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from ttnn.dd_analysis import analyse_all, load_rows, tree_vs_root
from ttnn.dd_sweep import grid_run_ids
from ttnn.plots import dd_figs, dd_tables
from ttnn.plots.dd_common import OUT2

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier2", action="store_true"); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    OUT2.mkdir(exist_ok=True)
    rows = load_rows()
    ROOT = Path(__file__).resolve().parents[1]
    in_grid = grid_run_ids(ROOT)
    extra = rows[~rows.run_id.isin(in_grid)]
    extra[["run_id", "task", "kind", "strength", "protocol", "n", "h", "seed"]].to_csv(OUT2 / "runs_outside_pre_registered_grids.csv", index=False)
    print(f"{len(extra)} run files lie outside the pre-registered grids (probe runs) and are excluded from analysis (listed in runs_outside_pre_registered_grids.csv)")
    rows = rows[rows.run_id.isin(in_grid)].copy()
    bad = rows[rows.status != "ok"]
    print(f"{len(rows)} run files, {len(bad)} not ok")
    ok = rows[rows.status == "ok"]
    # plot sanity (spec test 12): identical held-out set size across every run of a task
    for t, g in ok.groupby("task"):
        assert g.n_val.nunique() == 1 and g.n_test.nunique() == 1, f"{t}: held-out set size differs across runs"
    R = analyse_all(rows, a.B)
    print(f"{len(R)} settings analysed")
    d1 = dd_tables.table_D1(R)
    tvr = tree_vs_root(rows, a.B)
    dd_tables.table_D2(rows)
    dd_tables.table_D3(rows, tvr)
    dd_figs.fig_D1(rows, R); dd_figs.fig_D2(rows, R); dd_figs.fig_D3(rows, R); dd_figs.fig_D4(rows)
    dd_figs.fig_D5(rows, R); dd_figs.fig_D6(rows, R); dd_figs.fig_D7(rows, R); dd_figs.fig_D10(rows, R)
    if a.tier2:
        dd_figs.fig_D8(rows, R); dd_figs.fig_D9(rows, R); dd_tables.table_D4(R)
    dd_tables.facts(rows, R, tvr, d1)
