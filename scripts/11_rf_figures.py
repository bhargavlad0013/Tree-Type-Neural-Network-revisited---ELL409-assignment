"""Regenerate every Section 3 figure/table from saved results into 'section3 plots/' (never recomputes attributions)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ttnn.plots import rf_figs as F
from ttnn.plots import rf_facts
from ttnn.plots.rf_common import TASKS

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tier2", action="store_true")
    a = ap.parse_args()
    F.fig_R1()
    for t in TASKS:
        F.fig_R2(t); F.fig_R3(t); F.fig_R4(t); F.fig_R5(t); F.fig_R5(t, "tut", "_tutorial", max_depth=2); F.fig_R6(t); F.fig_R7(t); F.fig_R8(t)
    F.table_RT2_and_R9(); F.table_agreement(); F.table_RT4_and_R11(); F.fig_mean_maps(); F.table_RT5_and_R12(); F.fig_R10_and_RT3()
    if a.tier2:
        from ttnn.plots import rf_figs2 as G
        G.fig_R13(); G.fig_R14(); G.fig_R15(); G.fig_R16_forest(); G.fig_R16_hog(); G.table_RT10_and_fig()
    rf_facts.build_facts(a.tier2)
