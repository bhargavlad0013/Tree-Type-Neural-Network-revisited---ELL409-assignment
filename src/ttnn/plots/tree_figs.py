"""F6: node-link diagrams, icicle plot, T^(m) small multiples; class trees of the forest."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import TASK_LABEL, TASKS, main_A, save_fig

CM = plt.cm.Reds


def _children(nodes):
    ch = {r["id"]: {"A": None, "B": None} for r in nodes}
    for r in nodes:
        if r["parent"] != -1:
            ch[r["parent"]][r["side"]] = r["id"]
    return ch


def layout(nodes, keep):
    """x: leaves of the displayed tree get consecutive integers (in-order, A left, B right);
    internal nodes at the mean of their children; y = -depth."""
    ch, byid = _children(nodes), {r["id"]: r for r in nodes}
    xs, counter = {}, [0]

    def rec(i):
        kids = [c for c in (ch[i]["A"], ch[i]["B"]) if c is not None and c in keep]
        if not kids:
            xs[i] = counter[0]; counter[0] += 1
        else:
            for c in kids:
                rec(c)
            xs[i] = float(np.mean([xs[c] for c in kids]))

    import sys
    sys.setrecursionlimit(10000)
    rec(0)
    return xs, {i: -byid[i]["depth"] for i in keep}


def draw_tree(ax, nodes, keep=None, max_depth=None, edge_labels=False, size=1.0):
    byid = {r["id"]: r for r in nodes}
    keep = set(byid) if keep is None else set(keep)
    if max_depth is not None:
        keep = {i for i in keep if byid[i]["depth"] <= max_depth}
    xs, ys = layout(nodes, keep)
    for i in keep:
        r = byid[i]
        if r["parent"] != -1 and r["parent"] in keep:
            p = r["parent"]
            ax.plot([xs[p], xs[i]], [ys[p], ys[i]], c="tab:green" if r["side"] == "A" else "tab:red", lw=0.8, zorder=1)
            if edge_labels:
                ax.text((xs[p] + xs[i]) / 2, (ys[p] + ys[i]) / 2, f"{r['edge_w']:.1f}", fontsize=5, ha="center")
    ids = sorted(keep)
    ax.scatter([xs[i] for i in ids], [ys[i] for i in ids],
               s=[size * (6 + 22 * np.log10(1 + byid[i]["n_train"])) for i in ids],
               c=[byid[i]["n_err"] / max(byid[i]["n_train"], 1) for i in ids], cmap=CM, vmin=0, vmax=0.5,
               edgecolors="k", linewidths=0.4, zorder=2)
    ax.set_yticks(sorted(set(ys.values()))); ax.set_yticklabels([str(-y) for y in sorted(set(ys.values()))])
    ax.set_ylabel("depth"); ax.set_xticks([]); ax.grid(False)


def icicle(ax, nodes):
    ch, byid = _children(nodes), {r["id"]: r for r in nodes}
    size = {}

    def sz(i):
        size[i] = 1 + sum(sz(c) for c in ch[i].values() if c is not None)
        return size[i]
    import sys
    sys.setrecursionlimit(10000)
    sz(0)

    def draw(i, x0):
        r = byid[i]
        ax.add_patch(plt.Rectangle((x0, -r["depth"] - 0.9), size[i], 0.9, color=CM(min(r["n_err"] / max(r["n_train"], 1), 0.5) / 0.5), ec="k", lw=0.1))
        x = x0 + 1
        for c in (ch[i]["A"], ch[i]["B"]):
            if c is not None:
                draw(c, x); x += size[c]
    draw(0, 0)
    ax.set_xlim(0, size[0]); ax.set_ylim(-max(r["depth"] for r in nodes) - 1, 0.1)
    ax.set_xlabel("subtree size (nodes); width of a rectangle = size of that subtree"); ax.set_ylabel("depth"); ax.grid(False)


def best_first_table(nodes):
    ch, byid = _children(nodes), {r["id"]: r for r in nodes}
    order, fr = [], [0]
    while fr:
        fr.sort(key=lambda i: (-byid[i]["n_err"], byid[i]["depth"], i))
        c = fr.pop(0); order.append(c)
        fr += [k for k in (ch[c]["A"], ch[c]["B"]) if k is not None]
    return order


def fig_F6(df: pd.DataFrame):
    for t in TASKS:
        sub = main_A(df, t)
        g = sub[(sub.h == 0) & (sub.seed == 0)]
        assert len(g) == 1, f"baseline run missing for {t}"
        r = g.iloc[0].rec
        nodes, N = r["nodes"], r["N"]
        order = best_first_table(nodes)
        fig = plt.figure(figsize=(12, 11))
        gs = fig.add_gridspec(3, 6, height_ratios=[2.2, 1.2, 1.2])
        ax = fig.add_subplot(gs[0, :]); draw_tree(ax, nodes, max_depth=4, edge_labels=True)
        ax.set_title(f"{TASK_LABEL[t]}: baseline tree (h=0, linear nodes, faithful), top 5 levels of N={N}, P={r['P']}, D={r['D']}. "
                     "Node area ~ log n_train, colour = n_err/n_train (0..0.5), A-edges green, B-edges red, labels = edge weights")
        ax = fig.add_subplot(gs[1, :]); icicle(ax, nodes); ax.set_title("Icicle plot of the whole tree (colour = n_err/n_train)")
        for k, m in enumerate([1, 2, 4, 8, 16, N]):
            ax = fig.add_subplot(gs[2, k])
            draw_tree(ax, nodes, keep=order[:m])
            ax.set_title(f"m={m}, P={r['curves']['P_m'][m-1]}\ntrain err {r['curves']['train'][m-1]:.3f}, val err {r['curves']['val'][m-1]:.3f}", fontsize=7)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        csv = pd.DataFrame(nodes)
        save_fig(fig, f"F6_baseline_tree_{t}", csv, [r["run_id"]], g, t)
        # full tree at h=8 if N <= 80
        g8 = sub[(sub.h == 8) & (sub.seed == 0)]
        if len(g8) and g8.iloc[0].N <= 80:
            r8 = g8.iloc[0].rec
            fig, ax = plt.subplots(figsize=(11, 4.5))
            draw_tree(ax, r8["nodes"], edge_labels=True)
            ax.set_title(f"{TASK_LABEL[t]}: full tree at h=8 (L=1): N={r8['N']}, P={r8['P']}, D={r8['D']}")
            save_fig(fig, f"F6_full_tree_h8_{t}", pd.DataFrame(r8["nodes"]), [r8["run_id"]], g8, t)


def fig_F6_forest(df: pd.DataFrame):
    g = df[(df.task == "cifar10") & (df.view == "mid") & (df.h == 0) & (df.seed == 0) & (df["mode"] == "faithful") & (df.steps_mult == 1)]
    assert len(g) == 1
    r = g.iloc[0].rec
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (k, name) in zip(axes, [(3, "cat"), (5, "dog")]):
        nodes = [dict(n, id=n["id"]) for n in r["nodes"] if n["class"] == k]
        pc = r["per_class"][k]
        draw_tree(ax, nodes, max_depth=4, edge_labels=True)
        ax.set_title(f"one-vs-rest tree for '{name}' (CIFAR-10, h=0): N={pc['N']}, P={pc['P']}, D={pc['D']}; top 5 levels")
    save_fig(fig, "F6_class_trees_cifar10_h0", pd.DataFrame([n for n in r["nodes"] if n["class"] in (3, 5)]), [r["run_id"]], g, "cifar10")
