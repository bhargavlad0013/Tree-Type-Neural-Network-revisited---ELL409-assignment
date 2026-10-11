"""F7 views, F8 input dimension d, F9 accuracy-size frontier."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import TASK_LABEL, TASKS, WIDTHS, save_fig, xpos


def _sel(df, t, view=None, d=64):
    m = (df.task == t) & (df.d == d) & (df["mode"] == "faithful") & (df.steps_mult == 1) & ((df.L == 1) | (df.h == 0)) & df.interpolated
    if view:
        m &= df.view == view
    return df[m]


def fig_F7(df: pd.DataFrame):
    hs = [0, 4, 16, 64, 256]
    pos = xpos(hs)
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex="col")
    rows, used = [], []
    for j, t in enumerate(TASKS):
        for view, col in zip(["low", "mid", "sem"], ["tab:blue", "tab:orange", "tab:green"]):
            g = _sel(df, t, view)
            g = g[g.h.isin(hs)]
            used += list(g.run_id)
            for i, key in enumerate(["P", "N", None]):
                ax = axes[i, j]
                xs = sorted(set(g.h))
                if key:
                    vals = [g[g.h == h][key] for h in xs]
                    ax.plot([pos[h] for h in xs], [v.mean() for v in vals], "o-", c=col, label=view)
                    ax.fill_between([pos[h] for h in xs], [v.min() for v in vals], [v.max() for v in vals], color=col, alpha=0.2)
                    ax.set_yscale("log"); ax.set_ylabel("P* (log)" if key == "P" else "N_h (log)")
                else:
                    vals = [[r["final"]["val"] for r in g[g.h == h].rec] for h in xs]
                    ax.plot([pos[h] for h in xs], [np.mean(v) for v in vals], "o-", c=col, label=view)
                    ax.fill_between([pos[h] for h in xs], [np.min(v) for v in vals], [np.max(v) for v in vals], color=col, alpha=0.2)
                    ax.set_ylabel("validation error of the full tree")
            for h in xs:
                gg = g[g.h == h]
                rows.append(dict(task=t, view=view, h=h, P_mean=gg.P.mean(), N_mean=gg.N.mean(), val_err=np.mean([r["final"]["val"] for r in gg.rec]), n_seeds=len(gg)))
        axes[0, j].set_title(TASK_LABEL[t]); axes[0, j].legend()
        axes[2, j].set_xticks(range(len(hs))); axes[2, j].set_xticklabels(["lin" if h == 0 else str(h) for h in hs]); axes[2, j].set_xlabel("node width h (L=1)")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_fig(fig, "F7_views", pd.DataFrame(rows), used, df[df.run_id.isin(used)], "both", "| bands min-max over seeds")


def fig_F8(df: pd.DataFrame):
    hs = [0, 2, 8, 32, 128]
    pos = xpos(hs)
    ds = [8, 16, 32, 64, 128]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    rows, used = [], []
    cm = plt.cm.viridis(np.linspace(0, 0.9, len(ds)))
    for j, t in enumerate(TASKS):
        stat = []
        for d, col in zip(ds, cm):
            g = _sel(df, t, "mid", d)
            g = g[g.h.isin(hs)]
            if g.empty:
                continue
            used += list(g.run_id)
            xs = sorted(set(g.h))
            mm = [g[g.h == h].P.mean() for h in xs]
            axes[0, j].plot([pos[h] for h in xs], mm, "o-", c=col, label=f"d={d}")
            ia = int(np.argmin(mm)); stat.append((d, xs[ia], mm[ia]))
            for h, v in zip(xs, mm):
                rows.append(dict(task=t, d=d, h=h, P_mean=v, n_seeds=len(g[g.h == h])))
        a = axes[0, j]; a.set_yscale("log"); a.set_title(TASK_LABEL[t] + ": P*(h) by input dimension d"); a.legend()
        a.set_xticks(range(len(hs))); a.set_xticklabels(["lin" if h == 0 else str(h) for h in hs]); a.set_xlabel("node width h (L=1)"); a.set_ylabel("P* (log)")
        b = axes[1, j]
        b.plot([s[0] for s in stat], [s[2] for s in stat], "o-", c="tab:blue"); b.set_xscale("log", base=2); b.set_yscale("log")
        b.set_xlabel("input dimension d (log2)"); b.set_ylabel("min over h of P* (log)", color="tab:blue")
        b2 = b.twinx(); b2.plot([s[0] for s in stat], [s[1] for s in stat], "s--", c="tab:red"); b2.set_ylabel("argmin h", color="tab:red"); b2.grid(False)
        for s in stat:
            rows.append(dict(task=t, d=s[0], argmin_h=s[1], min_P=s[2], kind="summary"))
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_fig(fig, "F8_input_dimension", pd.DataFrame(rows), used, df[df.run_id.isin(used)], "both", "| mean over seeds, h grid restricted to {0,2,8,32,128}")


def pareto(pts):
    """pts: (P, err) -> indices of non-dominated points (lower both)."""
    idx = np.argsort([p[0] for p in pts], kind="stable")
    best, out = np.inf, []
    for i in idx:
        if pts[i][1] < best:
            out.append(i); best = pts[i][1]
    return out


def fig_F9(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    rows, used = [], []
    for ax, t in zip(axes, TASKS):
        g = df[(df.task == t) & (df["mode"] == "faithful") & (df.steps_mult == 1) & df.interpolated & (df.d == 64)]
        pts = g.groupby(["view", "h", "L"]).apply(lambda x: pd.Series(dict(P=x.P.mean(), val=np.mean([r["final"]["val"] for r in x.rec]),
                                                                           test=np.mean([r["final"]["test"] for r in x.rec]))), include_groups=False).reset_index()
        used += list(g.run_id)
        for view, mk in zip(["low", "mid", "sem"], ["^", "o", "s"]):
            p = pts[pts.view == view]
            ax.scatter(p.P, p.test, marker=mk, c="0.8", s=10)
            ax.scatter(p.P, p.val, marker=mk, s=16, label=f"{view} (val)", alpha=0.8)
        pf = pareto(list(zip(pts.P, pts.val)))
        pp = pts.iloc[pf]
        ax.plot(pp.P, pp.val, "r-", lw=1.5, label="Pareto front (val)")
        ax.scatter(pp.P, pp.val, c="r", s=22, zorder=5)
        for _, r in pp.iterrows():
            rows.append(dict(task=t, view=r.view, h=r.h, L=r.L, P=r.P, val_err=r.val, test_err=r.test, pareto=True))
        for _, r in pts.iterrows():
            rows.append(dict(task=t, view=r.view, h=r.h, L=r.L, P=r.P, val_err=r.val, test_err=r.test, pareto=False))
        ax.set_xscale("log"); ax.set_xlabel("P* (parameters, log; upper bound on minimal size)"); ax.set_ylabel("error of the full tree")
        ax.set_title(TASK_LABEL[t] + ": accuracy-size frontier (grey = test, faint)"); ax.legend(fontsize=6)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_fig(fig, "F9_accuracy_size_frontier", pd.DataFrame(rows), used, df[df.run_id.isin(used)], "both", "| points = mean over seeds per (view,h,L)")
