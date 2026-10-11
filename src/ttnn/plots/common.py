"""Shared plotting helpers. Figures read ONLY results/runs/*.json (never in-memory training state)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import REPO
from ..node import norm_arch
from ..size import p_formula

OUT = REPO / "section1 plots"
RUNS = REPO / "results" / "runs"
TASKS = ["cifar_catdog", "catsdogs"]
TASK_LABEL = {"cifar_catdog": "CIFAR-10 (cat vs dog)", "catsdogs": "Cats-vs-Dogs", "cifar10": "CIFAR-10 (10 classes, one-vs-rest)"}
WIDTHS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024]
EPS_LIST = [0.10, 0.05, 0.02, 0.01, 0.005, 0.001, 0.0]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25})


def load_runs() -> pd.DataFrame:
    rows = []
    for f in sorted(RUNS.glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("status") != "ok":
            continue
        c = r["cfg"]
        if c["node"]["lr"] != 0.003:      # lr-pilot runs are not part of any figure
            continue
        h, L = norm_arch(c["node"]["width"], c["node"]["n_hidden"])
        rows.append(dict(run_id=r["run_id"], task=c["task"]["name"], view=c["views"]["view"], d=c["views"]["d"],
                         h=h, L=L, mode=c["tree"]["mode"], seed=c["seed"], steps_mult=c["node"]["steps_mult"],
                         hash=r["cfg_hash"], N=r["N"], D=r["D"], P=r["P"], P_trunk=r["P_trunk"],
                         unresolved=r["unresolved"], fallback_share=r["fallback_share"], hit_cap_frac=r["hit_cap_frac"],
                         interpolated=r["interpolated"], root_err=r["root_train_err"], rec=r))
    df = pd.DataFrame(rows)
    sanity_runs(df)
    return df


def sanity_runs(df: pd.DataFrame) -> None:
    """Plot-sanity checks (spec 9, test 11)."""
    for r in df["rec"]:
        c = r["curves"]
        P = np.array(c["P_m"])
        assert (np.diff(P) > 0).all(), f"{r['run_id']}: P_m not strictly increasing"
        for s in ("train", "val", "test"):
            assert abs(c[s][-1] - r["final"][s]) < 1e-12, f"{r['run_id']}: last curve point != final {s} error"
        assert c["P_m"][-1] == r["P"], f"{r['run_id']}: P_m[-1] != P"
        if "per_class" not in r:
            assert abs(c["train"][0] - r["root_train_err"]) < 1e-12


def main_A(df: pd.DataFrame, task: str, view="mid", d=64, mode="faithful", mult=1) -> pd.DataFrame:
    """Experiment-A-style selection: L=1 (h=0 means linear), one view/d/mode."""
    m = (df.task == task) & (df.view == view) & (df.d == d) & (df["mode"] == mode) & (df.steps_mult == mult)
    m &= (df.L == 1) | (df.h == 0)
    return df[m]


def xpos(hs) -> dict:
    return {h: i for i, h in enumerate(sorted(hs))}


def set_hticks(ax, hs, step=1):
    pos = xpos(hs)
    ax.set_xticks(list(pos.values())[::step])
    ax.set_xticklabels(["lin" if h == 0 else str(h) for h in pos][::step], rotation=0)
    ax.set_xlabel("node width h (L=1; 'lin' = linear node, categorical axis)")


def mean_band(sub: pd.DataFrame, col: str):
    """per-h mean, min, max of `col` over seeds -> (hs, mean, lo, hi)."""
    g = sub.groupby("h")[col].agg(["mean", "min", "max"])
    return g.index.values, g["mean"].values, g["min"].values, g["max"].values


def footer(fig, task: str, df: pd.DataFrame, note: str = ""):
    hs = sorted(set(df["hash"]))
    from ..runner import commit_hash
    txt = (f"task: {task} | view: {','.join(sorted(set(df.view)))} | d: {','.join(map(str, sorted(set(df.d))))} | "
           f"mode: {','.join(sorted(set(df['mode'])))} | seeds: {len(set(df.seed))} | runs: {len(df)} | "
           f"cfg hashes: {hs[0]}..{hs[-1]} ({len(hs)}) | commit {commit_hash()} {note}")
    fig.text(0.005, 0.003, txt, fontsize=5.5, color="0.35", ha="left", va="bottom")


def save_fig(fig, name: str, csv: pd.DataFrame, runs: list[str], foot_df: pd.DataFrame, task: str, note: str = ""):
    OUT.mkdir(parents=True, exist_ok=True)
    footer(fig, task, foot_df, note)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    csv.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.runs.txt").write_text("\n".join(sorted(set(runs))))
    plt.close(fig)
    back = pd.read_csv(OUT / f"{name}.csv")
    assert len(back) == len(csv), f"{name}: CSV row count mismatch"
    print(f"[fig] {name}: {len(set(runs))} runs", flush=True)


def write_table(df: pd.DataFrame, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.tex").write_text(df.to_latex(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"[table] {name} ({len(df)} rows)", flush=True)


def pstar_stats(sub: pd.DataFrame):
    """Rows of interpolating runs only (non-interpolating are excluded from full-tree statistics)."""
    return sub[sub.interpolated]


def h_mono(sub: pd.DataFrame):
    """Smallest h at which the root alone has train error 0 (N=1), per seed -> list; and median."""
    out = []
    for s, g in sub.groupby("seed"):
        ok = g[(g.root_err == 0) & (g.N == 1)]
        out.append(int(ok.h.min()) if len(ok) else None)
    vals = [v for v in out if v is not None]
    return (int(np.median(vals)) if vals else None), out


def p_root(h: int, d: int = 64) -> int:
    return p_formula(d, h, 0 if h == 0 else 1)
