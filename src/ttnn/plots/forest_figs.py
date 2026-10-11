"""F10 forest anatomy, F11 cost of exactness for the forest (Experiment G, task cifar10)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import EPS_LIST, TASK_LABEL, p_root, save_fig, set_hticks, xpos

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def forest_df(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df.task == "cifar10") & (df.view == "mid") & (df.d == 64) & (df["mode"] == "faithful") & (df.steps_mult == 1)]


def fig_F10(df: pd.DataFrame):
    sub = forest_df(df)
    hs = sorted(set(sub.h)); pos = xpos(hs); x = [pos[h] for h in hs]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    a, b, c, d = axes.ravel()
    rows = []
    P = [sub[sub.h == h].P for h in hs]; N = [sub[sub.h == h].N for h in hs]
    a.errorbar(x, [p.mean() for p in P], yerr=[[p.mean() - p.min() for p in P], [p.max() - p.mean() for p in P]], fmt="o-", ms=3, label="total P* (10 trees)")
    a.errorbar(x, [n.mean() for n in N], yerr=[[n.mean() - n.min() for n in N], [n.max() - n.mean() for n in N]], fmt="s-", ms=3, label="total N (nodes)")
    a.axhline(5000, ls="--", c="gray", label="P = n_train (5000)")
    a.set_yscale("log"); a.set_ylabel("log scale"); set_hticks(a, hs); a.legend(); a.set_title("(a) forest size vs node width (bars: min-max over 2 seeds)")
    hbest = hs[int(np.argmin([p.mean() for p in P]))]
    w = 0.38
    for off, h, lab in [(-w / 2, 0, "h=0 (linear, tutorial)"), (w / 2, hbest, f"best h={hbest} (min P*)")]:
        g = sub[sub.h == h]
        Nk = np.mean([[pc["N"] for pc in r["per_class"]] for r in g.rec], axis=0)
        b.bar(np.arange(10) + off, Nk, w, label=lab)
        for k in range(10):
            rows.append(dict(panel="b", h=h, cls=CLASSES[k], N_k=Nk[k]))
    b.set_xticks(range(10)); b.set_xticklabels(CLASSES, rotation=45, ha="right"); b.set_yscale("log"); b.set_ylabel("N_k: nodes in class tree (log)")
    b.legend(); b.set_title("(b) which classes need big trees")
    ppn = [(sub[sub.h == h].P / sub[sub.h == h].N) for h in hs]
    c.plot(x, [p.mean() for p in ppn], "o-", ms=3, label="P*/N: mean parameters per node")
    c.plot(x, [p_root(h) for h in hs], "k:", label="p(h)")
    c.set_yscale("log"); set_hticks(c, hs); c.set_ylabel("parameters per node (log)"); c.legend(); c.set_title("(c) parameters per node")
    for key, lab in (("val", "validation"), ("test", "test (faint)"), ("train", "train")):
        acc = [np.mean([r["acc"][key] for r in sub[sub.h == h].rec]) for h in hs]
        d.plot(x, acc, "o-" if key == "val" else "--", ms=3, alpha=1 if key != "test" else 0.4, label=lab + " accuracy")
    d.set_ylim(0.2, 1.02); set_hticks(d, hs); d.set_ylabel("forest accuracy"); d.legend(); d.set_title("(d) accuracy vs node width")
    for i, h in enumerate(hs):
        g = sub[sub.h == h]
        rows.append(dict(panel="acd", h=h, P_mean=g.P.mean(), N_mean=g.N.mean(), val_acc=np.mean([r["acc"]["val"] for r in g.rec]),
                         test_acc=np.mean([r["acc"]["test"] for r in g.rec]), train_acc=np.mean([r["acc"]["train"] for r in g.rec]), n_seeds=len(g)))
    fig.suptitle(TASK_LABEL["cifar10"] + ": forest anatomy (Experiment G)", fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    save_fig(fig, "F10_forest_anatomy", pd.DataFrame(rows), list(sub.run_id), sub, "cifar10", "| error bars min-max over seeds")


def fig_F11(df: pd.DataFrame):
    sub = forest_df(df)
    hs = sorted(set(sub.h)); pos = xpos(hs)
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    cm = plt.cm.plasma(np.linspace(0.05, 0.85, len(EPS_LIST)))
    rows = []
    for e, col in zip(EPS_LIST, cm):
        xs, ys = [], []
        for h in hs:
            v = [r["eps"][str(e)]["P"] for r in sub[sub.h == h].rec if r["eps"][str(e)] is not None]
            if len(v) == len(sub[sub.h == h]):
                xs.append(pos[h]); ys.append(np.mean(v)); rows.append(dict(eps=e, h=h, P_eps=np.mean(v)))
        ax.plot(xs, ys, "o-", ms=2.5, c=col, label=f"eps={e}")
    ax.set_yscale("log"); ax.set_ylabel("P_eps(h): forest parameters (log), per-tree budget m")
    set_hticks(ax, hs); ax.legend(fontsize=6); ax.set_title("CIFAR-10 10-class forest: cost of exactness")
    save_fig(fig, "F11_forest_cost_of_exactness", pd.DataFrame(rows), list(sub.run_id), sub, "cifar10")
