"""Section 3 Tier 2 figures R13-R16 and tables RT7-RT9."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..rf import run as rfrun
from ..rf import tier2
from ..rf.attrib import to_display
from ..rf.images import load_sets
from ..rf.stats import bootstrap_ci, centre_mass, effective_area, sign_balance, spearman_map, fisher_mean
from .rf_common import CLS, OUT3, RES, TASK_LABEL, TASKS, disp, label_of, maps, save3, show, write_table

VIEWS = ("low", "mid", "sem")


def _h_interp():
    """Section 2 interpolation thresholds (P1, L=1, uniform flips) per (task, rho)."""
    d = pd.read_csv(OUT3.parent / "section2 plots" / "table_D1_settings.csv")
    d = d[d.protocol == "P1"]
    return {(r.task, float(r.strength)): r.h_interp for r in d.itertuples()}


def _xh(h):
    return np.where(np.asarray(h) <= 0, -1.2, np.log2(np.maximum(h, 1)))


# ------------------------------------------------------------------ R13 / RT7
def fig_R13():
    hi = _h_interp()
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
    allr = []
    for ti, task in enumerate(TASKS):
        df = pd.read_csv(RES / f"stability_{task}.csv")
        allr.append(df)
        for ci, (col, lab) in enumerate((("stability", "seed stability (mean pairwise Spearman)"), ("EA", "concentration EA"), ("sim_to_linear_root", "similarity to the linear root's mean map"), ("faith_gain_median", "faithfulness gain (median)"))):
            ax = axes[ti, ci]
            for rho, c in ((0.0, "tab:blue"), (0.2, "tab:red")):
                g = df[df.rho == rho]
                ax.plot(_xh(g.h), g[col], "-o", c=c, ms=3, label=f"rho = {rho}")
                ax.axvline(float(_xh([hi[(task, rho)]])[0]), c=c, ls=":", lw=1)
            ax.set_xticks(_xh(list(tier2.HS))); ax.set_xticklabels(["lin" if h == 0 else str(h) for h in tier2.HS], fontsize=6)
            ax.set_xlabel("node width h (log2; dotted = Section 2 h_interp)"); ax.set_ylabel(lab, fontsize=7)
            if ti == 0:
                ax.set_title(lab, fontsize=7)
            if ci == 0 and ti == 0:
                ax.legend(fontsize=6)
        axes[ti, 0].text(0.02, 0.95, TASK_LABEL[task], transform=axes[ti, 0].transAxes, fontsize=7, va="top")
    fig.suptitle("R13. Does the receptive field degrade near the interpolation threshold? Root-only nodes (view mid), 5 seeds, 100 held-out images, occlusion maps. Faithfulness gain = deletion AUC(random) - deletion AUC(occlusion), MEDIAN over images and seeds (the mean is outlier-dominated, see RT7)", fontsize=8)
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    save3(fig, "R13_stability_across_double_descent", pd.concat(allr), "both", "occlusion; Spearman", "50 cats + 50 dogs of E", [])
    write_table(pd.concat(allr), "RT7_stability_across_h")


# ------------------------------------------------------------------ R14
def fig_R14():
    for task in TASKS:
        occ = maps(task, "occ")
        ids = rfrun.r2_ids(task)
        cols = [("h8_mid", "clean h = 8 (Z2)"), ("noisy_h8", "rho = 0.2 h = 8 (Z4)"), ("w32_mid", "clean h = 32 (Z3)"), ("noisy_w32", "rho = 0.2 h = 32 (Z4)")]
        fig, axes = plt.subplots(len(ids), 4, figsize=(8.4, 2.1 * len(ids)))
        rows = []
        for c, (name, lab) in enumerate(cols):
            for r, i in enumerate(ids):
                m = occ[f"{name}|0|{i}"]
                ea, cm = effective_area(to_display(m)), centre_mass(to_display(m))
                show(axes[r, c], disp(task, i), m, title=(lab + "\n" if r == 0 else "") + f"EA {ea:.2f}  CM {cm:.2f}")
                rows.append(dict(task=task, model=name, image=i, EA=ea, CM=cm))
        fig.suptitle(f"R14. {TASK_LABEL[task]}: noisy-label models vs clean models (root occlusion maps, view mid, each panel scaled to its own maximum)", fontsize=7)
        fig.tight_layout(rect=(0, 0.01, 1, 0.95))
        save3(fig, f"R14_noisy_label_fields_{task}", pd.DataFrame(rows), task, "occlusion", "D (first 2 of each group)", ids)


# ------------------------------------------------------------------ R15
def fig_R15():
    for task in TASKS:
        z = np.load(RES / f"gratings_{task}.npz")
        fig, axes = plt.subplots(3, 4, figsize=(11, 8), subplot_kw=dict(projection="polar"))
        rows = []
        th = np.deg2rad(tier2.ORI + [0.0])
        for vi, view in enumerate(VIEWS):
            for fi, f in enumerate(tier2.FREQ):
                ax = axes[vi, fi]
                for name, col in ((f"h8_{view}", "tab:blue"), (f"w32_{view}", "tab:orange")):
                    for variant, ls in (("full", "-"), ("centre", "--")):
                        g = z[f"{name}|{variant}"][fi]
                        ax.plot(th, np.r_[g, g[0]], ls, c=col, label=f"{name} {variant}" if (vi == 0 and fi == 0) else None)
                        for o, v in zip(tier2.ORI, g):
                            rows.append(dict(task=task, view=view, model=name, variant=variant, freq=f, orientation_deg=o, score=float(v)))
                ax.set_title(f"{view}, {f} cycles/image", fontsize=7)
        axes[0, 0].legend(fontsize=5, loc="upper left", bbox_to_anchor=(-0.4, 1.35))
        fig.suptitle(f"R15. {TASK_LABEL[task]}: grating tuning of the root scores (radius = node score; solid = full-image grating, dashed = central half-box). "
                     "Gratings are far from the training distribution: these curves describe the node's behaviour on those inputs only.", fontsize=7)
        fig.tight_layout(rect=(0, 0.01, 1, 0.93))
        save3(fig, f"R15_grating_tuning_{task}", pd.DataFrame(rows), task, "synthetic gratings (contrast 0.5)", "synthetic", [])


# ------------------------------------------------------------------ R16a forest
def fig_R16_forest():
    from ..rf.images import display_image
    from ..data import _p
    from ..config import load_config
    from ..rf.pipeline import load_native
    root = _p(load_config(overrides={"task.name": "cifar10"}), "cache")
    z = np.load(RES / "maps_forest.npz")
    ids = json.load(open(RES / "forest_ids.json"))
    names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    fig, axes = plt.subplots(10, 12, figsize=(14, 12.5))
    rows = []
    for k in range(10):
        L = ids["ids"][str(k)]
        M = np.stack([to_display(z[f"{k}|{i}"]) for i in L])
        mabs = np.abs(M).mean(0)
        axes[k, 0].imshow(mabs, cmap="magma"); axes[k, 0].set_title("mean |map| (100)" if k == 0 else "", fontsize=6)
        axes[k, 0].set_ylabel(names[k], fontsize=7); axes[k, 0].set_xticks([]); axes[k, 0].set_yticks([])
        for c in range(3):
            i = L[c]
            show(axes[k, 1 + c], display_image(load_native("cifar10", "mid", np.array([i]), root)[0]), z[f"{k}|{i}"], title="example (occlusion)" if k == 0 else None)
        for c, i in enumerate(ids["top"][str(k)]):
            axes[k, 4 + c].imshow(display_image(load_native("cifar10", "mid", np.array([i]), root)[0])); axes[k, 4 + c].set_xticks([]); axes[k, 4 + c].set_yticks([])
            if k == 0 and c == 0:
                axes[k, 4 + c].set_title("top-8 held-out images by root score ->", fontsize=6, loc="left")
        rows.append(dict(cls=names[k], EA=float(np.mean([effective_area(m) for m in M])), CM=float(np.mean([centre_mass(m) for m in M])), SB=float(np.mean([sign_balance(m) for m in M]))))
    fig.suptitle("R16a. CIFAR-10 one-vs-rest forest (h = 16): root of each class tree. Mean absolute occlusion map over 100 held-out images of the class, three examples (red = supports 'this class'), and the 8 highest-scoring held-out images.", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    save3(fig, "R16a_forest_roots", pd.DataFrame(rows), "cifar10", "occlusion", "100 held-out images per class", [])
    write_table(pd.DataFrame(rows), "RT8_forest_map_statistics")


# ------------------------------------------------------------------ R16b HOG glyphs
def _glyphs(ax, w, title):
    W = w.reshape(4, 4, 9)
    v = np.abs(W).max() + 1e-12
    for i in range(4):
        for j in range(4):
            for k in range(9):
                ang = np.deg2rad((k + 0.5) * 20.0)                # orientation bin centre
                dx, dy = np.cos(ang), -np.sin(ang)
                ln = 0.45 * abs(W[i, j, k]) / v
                ax.plot([j - dx * ln, j + dx * ln], [3 - i - dy * ln, 3 - i + dy * ln], c="tab:red" if W[i, j, k] > 0 else "tab:blue", lw=1.6)
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(-0.6, 3.6); ax.set_aspect("equal"); ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_title(title, fontsize=7)
    ax.grid(True, alpha=0.3)


def fig_R16_hog():
    meta = json.load(open(RES / "hog_meta.json"))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    rows = []
    for ti, task in enumerate(TASKS):
        for ci, (h, node, lab) in enumerate(((0, 0, "linear root: weights"), (0, 1, "linear node 1: weights"), (8, 0, "h=8 root: mean gradient"), (8, 1, "h=8 node 1: mean gradient"))):
            try:
                w = tier2.hog_node_weights(task, h, node)
            except IndexError:
                axes[ti, ci].axis("off"); continue
            m = meta[f"{task}|{h}"]
            _glyphs(axes[ti, ci], w, TASK_LABEL[task] + "\n" + lab + "\n" + f"(N={m['N']}, P={m['P']}, held-out err {(m['val_err'] + m['test_err']) / 2:.3f})")
            rows += [dict(task=task, h=h, node=node, cell_row=i, cell_col=j, orientation_bin=k, value=float(w.reshape(4, 4, 9)[i, j, k])) for i in range(4) for j in range(4) for k in range(9)]
    fig.suptitle("R16b. HOG view (d = 144, no PCA): each node's readable receptive field. 4x4 grid of cells, nine orientation sticks per cell, length ~ |value|, red = supports dog, blue = supports cat. "
                 "Not comparable in size with the PCA-64 trees.", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.9))
    save3(fig, "R16b_hog_glyph_maps", pd.DataFrame(rows), "both", "HOG weights / mean gradient", "training domain", [])
    write_table(pd.DataFrame([dict(key=k, **v) for k, v in meta.items()]), "RT9_hog_models")


# ------------------------------------------------------------------ RF-12: IG baseline sensitivity and method agreement by width
def table_RT10_and_fig():
    rows = []
    for task in TASKS:
        ig, igb = maps(task, "ig"), np.load(RES / f"maps_igblur_{task}.npz")
        for view in VIEWS:
            for n in (f"h8_{view}",) + (("tut",) if view == "mid" else ()):
                imgs = [int(k.split("|")[-1]) for k in igb.files if k.startswith(f"{n}|0|")]
                sims = [spearman_map(to_display(ig[f"{n}|0|{i}"]), to_display(igb[f"{n}|0|{i}"])) for i in imgs]
                m, lo, hi = bootstrap_ci(sims, 2000, f"igblur|{task}|{n}")
                rows.append(dict(task=task, comparison="IG constant-colour baseline vs IG blurred baseline (sigma 8px)", model=n, view=view, n_images=len(imgs), spearman=m, ci_lo=lo, ci_hi=hi))
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ti, task in enumerate(TASKS):
        g = df[df.task == task]
        axes[ti].barh(range(len(g)), g.spearman, xerr=[g.spearman - g.ci_lo, g.ci_hi - g.spearman], color="tab:orange")
        axes[ti].set_yticks(range(len(g))); axes[ti].set_yticklabels([f"{m} ({v})" for m, v in zip(g.model, g.view)], fontsize=7)
        axes[ti].set_xlabel("Spearman similarity of IG maps (default vs blurred baseline)"); axes[ti].set_title(TASK_LABEL[task], fontsize=8)
    fig.suptitle("R16c. Sensitivity of integrated gradients to the baseline (constant ImageNet-mean colour vs Gaussian-blurred image, sigma 8 px)", fontsize=8)
    fig.tight_layout(rect=(0, 0.01, 1, 0.92))
    save3(fig, "R16c_ig_baseline_sensitivity", df, "both", "IG (two baselines)", "D + 50 cats + 50 dogs of E", [])
    write_table(df, "RT10b_ig_baseline_sensitivity")
