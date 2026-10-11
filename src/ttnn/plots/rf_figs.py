"""Section 3 figures R1-R12 and tables RT2-RT6 (Tier 1). Read saved results only."""
from __future__ import annotations

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from ..rf import run as rfrun
from ..rf import zoo
from ..rf.attrib import to_display
from ..rf.images import load_sets
from ..rf.pipeline import BASELINE, GRID, NET_RES, THEORETICAL_RF
from ..rf.stats import (EDITS, PROPS, CONST_EPS_RETAIN, bootstrap_ci, centre_mass, effective_area, fisher_mean, sign_balance, spearman_map)
from ..plots.tree_figs import layout
from .rf_common import (CLS, OUT3, RES, TASK_LABEL, TASKS, disp, label_of, maps, model_errors, save3, show, write_table)

VIEWS = ("low", "mid", "sem")
ROLE = {"R": "k", "A": "tab:green", "B": "tab:red"}


def _g(occ, name, node, i):
    return float(occ[f"{name}|{node}|{i}|g"])


def _title0(task, i, occ, name="tut"):
    lab = label_of(task, i)
    g = _g(occ, name, 0, i)
    return f"label {CLS[lab]} | g={g:+.2f} (pred {'dog' if g >= 0 else 'cat'})"


# ------------------------------------------------------------------ R1 / RT6
def table_RT6():
    rows = []
    for v in VIEWS:
        R = NET_RES[v]
        win = R // 4
        rows.append(dict(view=v, input_grid=f"{R}x{R}", feature_grid=("none (pixels -> PCA)" if v == "low" else f"{GRID[v][0]}x{GRID[v][1]} -> GAP"),
                         theoretical_rf_px=("n/a" if v == "low" else THEORETICAL_RF[v]), occlusion_window_px=win, occlusion_stride_px=R // 16,
                         n_windows=13 * 13, occlusion_map_native=f"{R}x{R}", display_grid="64x64", cam_resolution=("n/a" if v == "low" else f"{GRID[v][0]}x{GRID[v][1]}"),
                         ig_resolution=f"{R}x{R}"))
    df = pd.DataFrame(rows)
    write_table(df, "RT6_resolution_per_view")
    return df


def fig_R1():
    fig, ax = plt.subplots(figsize=(11, 3.2)); ax.axis("off")
    boxes = ["image\n64x64 crop\n(CIFAR: 32x32\nupsampled to 64)", "ResNet-18\nup to layer3 (mid)\nor layer4 (sem)\nfrozen", "global avg pool\nlayer3: 4x4 -> 256\nlayer4: 2x2 -> 512",
             "StandardScaler\n(train rows)", "PCA whitened\nd = 64", "node\n(linear or MLP)\ng_v(x)"]
    x = 0.0
    for k, b in enumerate(boxes):
        ax.text(x + 0.07, 0.55, b, ha="center", va="center", fontsize=7, bbox=dict(boxstyle="round", fc="0.93", ec="k"))
        if k:
            ax.annotate("", xy=(x - 0.005, 0.55), xytext=(x - 0.045, 0.55), arrowprops=dict(arrowstyle="->"))
        x += 0.165
    ax.text(0.0, 0.05, "Theoretical receptive fields: layer3 about 211 px, layer4 about 435 px, larger than the 64 px input -> structurally every node sees the whole image.\n"
            "`low` view: 32x32x3 pixels -> PCA(64) directly. Occlusion windows: 16 px (8 px for `low`), stride 4 px (2 px), 13x13 windows, baseline = ImageNet-mean colour.",
            fontsize=7, va="bottom")
    save3(fig, "R1_pipeline_and_resolution", table_RT6(), "both", "schematic", "n/a")


# ------------------------------------------------------------------ R2
def fig_R2(task):
    from ..rf.images import load_sets
    occ, ig, cam = maps(task, "occ"), maps(task, "ig"), np.load(RES / f"cam_template_{task}.npz")
    ids = rfrun.r2_ids(task)
    fig, axes = plt.subplots(len(ids), 4, figsize=(8, 2.1 * len(ids)))
    rows = []
    for r, i in enumerate(ids):
        img = disp(task, i)
        show(axes[r, 0], img, title=_title0(task, i, occ))
        show(axes[r, 1], img, occ[f"tut|0|{i}"], title="occlusion" if r == 0 else None)
        show(axes[r, 2], img, ig[f"tut|0|{i}"], smooth=True, title="integrated gradients (smoothed for display)" if r == 0 else None)
        show(axes[r, 3], img, cam[f"tut|0|{i}"], title="exact CAM (4x4)" if r == 0 else None)
        rows.append(dict(task=task, image=i, label=label_of(task, i), g_root=_g(occ, "tut", 0, i)))
    fig.suptitle(f"R2. {TASK_LABEL[task]}: receptive field of the ROOT of the tutorial tree (linear nodes, view mid). Rows: 2 confident cats, 2 confident dogs, "
                 "2 errors of each class.\nRed = supports dog, blue = supports cat; each panel scaled to its own maximum. Maps are attributions, not causal explanations.", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.94))
    save3(fig, f"R2_root_receptive_fields_{task}", pd.DataFrame(rows), task, "occlusion 16px/stride 4 | IG 32+ steps | exact CAM", "D (first 2 of each group)", ids)


# ------------------------------------------------------------------ R3
def fig_R3(task):
    occ = maps(task, "occ")
    ids = rfrun.r2_ids(task)
    cols = [("tut", "linear (Z1)"), ("h8_mid", "h = 8 (Z2)"), ("w32_mid", "h = 32 (Z3)"), ("w256_mid", "h = 256 (Z3)")]
    fig, axes = plt.subplots(len(ids), len(cols), figsize=(2.1 * len(cols), 2.1 * len(ids)))
    rows = []
    for c, (name, lab) in enumerate(cols):
        tr, ho = model_errors(task, rfrun.model_specs(task)[name])
        for r, i in enumerate(ids):
            show(axes[r, c], disp(task, i), occ[f"{name}|0|{i}"], title=(f"{lab}\ntrain err {tr:.3f}, held-out {ho:.3f}" if r == 0 else None))
            rows.append(dict(task=task, model=name, image=i, g=_g(occ, name, 0, i), train_err=tr, held_out_err=ho))
    fig.suptitle(f"R3. {TASK_LABEL[task]}: capacity changes the field (root occlusion maps, view mid, each panel scaled to its own maximum)", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    save3(fig, f"R3_capacity_{task}", pd.DataFrame(rows), task, "occlusion 16px/stride 4", "D (first 2 of each group)", ids)


# ------------------------------------------------------------------ R4
def fig_R4(task):
    occ = maps(task, "occ")
    cam = np.load(RES / f"cam_template_{task}.npz")
    ids = rfrun.r2_ids(task)
    w = cam["tutlow|template"]
    lum = w.sum(-1)
    cols = [("h8_low", "low (h=8)"), ("h8_mid", "mid (h=8)"), ("h8_sem", "sem (h=8)")]
    fig, axes = plt.subplots(len(ids), 5, figsize=(10.5, 2.1 * len(ids)))
    rows = []
    for c, (name, lab) in enumerate(cols):
        for r, i in enumerate(ids):
            show(axes[r, c], disp(task, i), occ[f"{name}|0|{i}"], title=(lab if r == 0 else None))
            rows.append(dict(task=task, model=name, image=i, g=_g(occ, name, 0, i)))
    for r, i in enumerate(ids):
        show(axes[r, 3], disp(task, i), lum, title=("low linear root: exact template\n(signed luminance of weights)" if r == 0 else None))
        if r == 0:
            lo, hi = w.min(), w.max()
            axes[r, 4].imshow((w - lo) / (hi - lo)); axes[r, 4].set_title("template weights as RGB\n(min-max normalised)", fontsize=6.5)
        else:
            axes[r, 4].axis("off")
        axes[r, 4].set_xticks([]); axes[r, 4].set_yticks([])
    fig.suptitle(f"R4. {TASK_LABEL[task]}: feature views change the field (roots of the h = 8 trees; occlusion, each panel scaled to its own maximum). "
                 "`low` maps live on a 32x32 grid, `mid` on 64x64 (4x4 features), `sem` on 64x64 (2x2 features).", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    save3(fig, f"R4_views_{task}", pd.DataFrame(rows), task, "occlusion | exact linear template (low)", "D (first 2 of each group)", ids)


# ------------------------------------------------------------------ R5: the tree of receptive fields
def _node_table(tree):
    return [dict(id=i, parent=tree.parent[i], side=tree.side[i], depth=tree.depth[i]) for i in range(len(tree))]


def _tree_thumbs(task, name, nodes, absolute, ax, dom, occ, max_depth=None):
    tree = rfrun.get_model(task, name)["tree"]
    tab = _node_table(tree)
    keep = {n for n in nodes if (max_depth is None or tree.depth[n] <= max_depth)}
    xs, ys = layout(tab, keep)
    for n in keep:
        if tree.parent[n] != -1 and tree.parent[n] in keep:
            p = tree.parent[n]
            ax.plot([xs[p], xs[n]], [ys[p], ys[n]], c=ROLE[tree.side[n]], lw=1, zorder=1)
            ax.text((xs[p] + xs[n]) / 2, (ys[p] + ys[n]) / 2, f"{tree.edge_w[n]:.1f}", fontsize=5.5, ha="center", color=ROLE[tree.side[n]], bbox=dict(fc="w", ec="none", pad=0.5))
    rows = []
    for n in keep:
        ids = dom[name][n]["sample"]
        arr = np.stack([to_display(occ[f"{name}|{n}|{i}"]) for i in ids])
        m = np.abs(arr).mean(0) if absolute else arr.mean(0)
        ins = ax.inset_axes([xs[n] - 0.38, ys[n] - 0.38, 0.76, 0.76], transform=ax.transData)
        v = np.abs(m).max() + 1e-12
        ins.imshow(m, cmap="magma" if absolute else "bwr", vmin=0 if absolute else -v, vmax=v)
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor(ROLE[tree.side[n]]); sp.set_linewidth(2.2)
        ax.text(xs[n], ys[n] - 0.45, f"n={tree.n_train[n]}, err={tree.n_err[n]}", ha="center", va="top", fontsize=5.5)
        rows.append(dict(task=task, model=name, node=n, side=tree.side[n], depth=tree.depth[n], n_train=tree.n_train[n], n_err=tree.n_err[n],
                         edge_w=tree.edge_w[n], n_images=len(ids), map_kind="mean_abs" if absolute else "mean_signed"))
    nl = max(xs.values()) + 1
    ax.set_xlim(-0.7, nl - 0.3); ax.set_ylim(min(ys.values()) - 0.8, 0.6); ax.axis("off")
    return rows, [i for n in keep for i in dom[name][n]["sample"]]


def fig_R5(task, name="h8_mid", suffix="", max_depth=None):
    occ, dom = maps(task, "occ"), rfrun.load_domain(task)
    tree = rfrun.get_model(task, name)["tree"]
    nodes = rfrun.analysed_nodes(task, name)
    nl = max(2, sum(1 for n in nodes if tree.child_A[n] == -1 and tree.child_B[n] == -1))
    fig, axes = plt.subplots(1, 2, figsize=(max(9, 1.7 * nl * 2), 3.8 + 1.7 * (max(tree.depth[n] for n in nodes if max_depth is None or tree.depth[n] <= max_depth) + 1)))
    rows, ids = [], []
    for ax, absolute, ttl in ((axes[0], False, "mean SIGNED occlusion map (red = supports dog, blue = supports cat; each node scaled to its own max)"),
                              (axes[1], True, "mean ABSOLUTE occlusion map (where the node looks, whatever the direction)")):
        r, i = _tree_thumbs(task, name, nodes, absolute, ax, dom, occ, max_depth)
        rows += r; ids += i
        ax.set_title(ttl, fontsize=7)
    fig.suptitle(f"R5{suffix}. {TASK_LABEL[task]}: the tree of receptive fields ({name}); each node averaged over 8 TRAINING images of its own domain. "
                 "Frame: root black, A-child green, B-child red; edge labels = w_A / w_B.", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.94))
    save3(fig, f"R5{suffix}_tree_of_receptive_fields_{task}", pd.DataFrame(rows), task, "occlusion 16px/stride 4 (mean over 8 domain images per node)", "node domains S_v", ids)


# ------------------------------------------------------------------ R6: decision cards
def fig_R6(task):
    occ = maps(task, "occ")
    tl = np.load(RES / f"tree_level_{task}.npz", allow_pickle=True)
    s = load_sets(task)["D"]
    ids = [s["conf_cat"][0], s["conf_dog"][0], s["err_cat"][0], s["err_dog"][0]]
    name = "h8_mid"
    tree = rfrun.get_model(task, name)["tree"]
    fig, axes = plt.subplots(len(ids), 7, figsize=(15, 2.3 * len(ids)), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.5, 1, 1]))
    rows = []
    for r, i in enumerate(ids):
        img = disp(task, i)
        items = tl[f"{i}|items"]; sides = tl[f"{i}|side"]; s0 = float(tl[f"{i}|s"])
        lab = label_of(task, i)
        show(axes[r, 0], img, title=f"label {CLS[lab]} | tree score {s0:+.2f} -> {'dog' if s0 >= 0 else 'cat'}" + (" (ERROR)" if (s0 >= 0) != bool(lab) else ""))
        show(axes[r, 1], img, occ[f"{name}|0|{i}"], title="root own score (occlusion)" if r == 0 else None)
        kids = [(int(n), sd) for (n, _), sd in zip(items, sides) if sd != "root"][:2]
        for c in range(2):
            ax = axes[r, 2 + c]
            if c < len(kids):
                n, sd = kids[c]
                show(ax, img, occ[f"{name}|{n}|{i}"], title=f"fired {sd}-child, node {n}" if True else None)
            else:
                ax.axis("off")
        ax = axes[r, 4]
        vals = [float(v) for _, v in items]; labs = ["root" if sd == "root" else f"{sd}{int(n)}" for (n, _), sd in zip(items, sides)]
        cum = np.cumsum(vals)
        ax.bar(range(len(vals)), vals, bottom=np.concatenate([[0], cum[:-1]]), color=["k"] + ["tab:green" if l[0] == "A" else "tab:red" for l in labs[1:]])
        ax.bar(len(vals), s0, color="tab:blue"); ax.axhline(0, c="0.5", lw=0.7)
        ax.set_xticks(range(len(vals) + 1)); ax.set_xticklabels(labs + ["score"], fontsize=6); ax.set_title("waterfall: root + fired children", fontsize=6.5)
        show(axes[r, 5], img, tl[f"{i}|T"], title="tree occlusion map" if r == 0 else None)
        F = tl[f"{i}|F"]
        axes[r, 6].imshow(img); axes[r, 6].imshow(to_display(F), cmap="Reds", alpha=0.6, vmin=0, vmax=1); axes[r, 6].set_xticks([]); axes[r, 6].set_yticks([])
        axes[r, 6].set_title("decision-flip map\n(regions whose removal flips the prediction)" if r == 0 else None, fontsize=6.5)
        rows.append(dict(task=task, image=i, label=lab, tree_score=s0, fired=";".join(labs), contributions=";".join(f"{v:.3f}" for v in vals)))
    fig.suptitle(f"R6. {TASK_LABEL[task]}: decision cards ({name} tree). Tree-level maps come from occlusion only (the tree score has indicator terms). Each map scaled to its own maximum.", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.94))
    save3(fig, f"R6_decision_cards_{task}", pd.DataFrame(rows), task, "occlusion (tree score via reference scorer)", "D (4 images)", ids)


# ------------------------------------------------------------------ R7
def fig_R7(task):
    occ, dom = maps(task, "occ"), rfrun.load_domain(task)
    name = "h8_mid"
    tree = rfrun.get_model(task, name)["tree"]
    others = sorted([n for n in range(1, len(tree))], key=lambda n: -tree.n_train[n])[:2]
    nodes = [0] + others
    fig, axes = plt.subplots(6, 8, figsize=(13, 17))
    rows, ids_used = [], []
    for k, n in enumerate(nodes):
        d = dom[name][n]
        for part, (key, ttl) in enumerate(((("top_heldout" if n == 0 else "top"), "highest"), (("bottom_heldout" if n == 0 else "bottom"), "lowest"))):
            r = 2 * k + part
            for c, i in enumerate(d[key][:8]):
                task_img = disp(task, i)
                sd = "R" if n == 0 else tree.side[n]
                show(axes[r, c], task_img, occ[f"{name}|{n}|{i}"], title=f"g={_g(occ, name, n, i):+.2f}" + (f" | node {n} ({sd}), {ttl} scores, {'held-out' if n == 0 else 'training'} images" if c == 0 else ""))
                rows.append(dict(task=task, node=n, role=sd, which=ttl, image=i, g=_g(occ, name, n, i)))
                ids_used.append(i)
    fig.suptitle(f"R7. {TASK_LABEL[task]}: what each node looks for. Rows: root and the two largest-domain nodes of the {name} tree; 8 highest and 8 lowest node scores "
                 "(root: held-out images, children: their own training domain). Occlusion overlays, each panel scaled to its own maximum.", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    save3(fig, f"R7_what_each_node_looks_for_{task}", pd.DataFrame(rows), task, "occlusion 16px/stride 4", "node domains / held-out", ids_used)


# ------------------------------------------------------------------ R8
def _sim_matrix(task, name, nodes, imgs, occ):
    n = len(nodes)
    M = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(n):
            M[a, b] = fisher_mean([spearman_map(to_display(occ[f"{name}|{nodes[a]}|{i}"]), to_display(occ[f"{name}|{nodes[b]}|{i}"])) for i in imgs])
    return M


def fig_R8(task):
    occ = maps(task, "occ")
    D = [i for v in load_sets(task)["D"].values() for i in v]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    rows = []
    for r, (name, md) in enumerate((("h8_mid", None), ("tut", 2))):
        tree = rfrun.get_model(task, name)["tree"]
        nodes = [n for n in rfrun.analysed_nodes(task, name) if md is None or tree.depth[n] <= md]
        M = _sim_matrix(task, name, nodes, D, occ)
        ax = axes[r, 0]
        im = ax.imshow(M, cmap="viridis", vmin=-0.2, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks(range(len(nodes))); ax.set_xticklabels([f"{n}{tree.side[n] if n else 'R'}" for n in nodes], fontsize=6, rotation=90)
        ax.set_yticks(range(len(nodes))); ax.set_yticklabels([f"{n}{tree.side[n] if n else 'R'}" for n in nodes], fontsize=6)
        ax.set_title(f"{name}: map similarity (Spearman, Fisher mean over the 24 display images)", fontsize=7)
        for a in range(len(nodes)):
            for b in range(len(nodes)):
                rows.append(dict(task=task, model=name, node_a=nodes[a], node_b=nodes[b], similarity=M[a, b]))
        depths = sorted({tree.depth[n] for n in nodes if n != 0})
        data = [[M[0, nodes.index(n)] for n in nodes if n != 0 and tree.depth[n] == d] for d in depths]
        axes[r, 1].boxplot(data, labels=[str(d) for d in depths]); axes[r, 1].set_xlabel("node depth"); axes[r, 1].set_ylabel("similarity to the root map")
        axes[r, 1].set_title("similarity to the root vs depth", fontsize=7)
        rc, ss = [], []
        for n in nodes:
            if n == 0:
                continue
            p = tree.parent[n]
            if p == 0:
                rc.append(M[0, nodes.index(n)])
        for p in nodes:
            ch = [c for c in (tree.child_A[p], tree.child_B[p]) if c != -1 and c in nodes]
            if len(ch) == 2:
                ss.append(M[nodes.index(ch[0]), nodes.index(ch[1])])
        axes[r, 2].boxplot([rc, ss], labels=["root-child", "sibling-sibling"]); axes[r, 2].set_ylabel("similarity")
        axes[r, 2].set_title("children vs root, children vs each other", fontsize=7)
    fig.suptitle(f"R8. {TASK_LABEL[task]}: do the nodes look at different things? (occlusion maps on the 24 display images)", fontsize=8)
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    save3(fig, f"R8_node_similarity_{task}", pd.DataFrame(rows), task, "occlusion; Spearman over 4096 pixels", "D (24 images)", D)


# ------------------------------------------------------------------ R9 / RT2
MODELS_FAITH = [("h8", "h = 8 (Z2)"), ("w32", "h = 32 (Z3)"), ("w256", "h = 256 (Z3)")]
METH = [("occ", "occlusion", "tab:blue"), ("ig", "integrated gradients", "tab:orange"), ("cam", "exact CAM", "tab:green"), ("random", "random order", "0.5"), ("anti", "anti-occlusion", "tab:red")]
KS = list(range(0, 65, 4))


def _faith_arrays(res, key, E, meth, which):
    arr = []
    for i in E:
        r = res.get((key, int(i)))
        if r is None or meth not in r:
            continue
        v = r[meth][0 if which == "del" else 1]
        if v is None:
            continue
        arr.append(v)
    return np.array(arr)


def table_RT2_and_R9():
    all_rows = []
    for task in TASKS:
        res = pickle.load(open(RES / f"faith_{task}.pkl", "rb"))
        E = load_sets(task)["E"]
        fig, axes = plt.subplots(3, 4, figsize=(15, 10), sharey="row")
        for vi, view in enumerate(VIEWS):
            cols = [(f"{p}_{view}", lab) for p, lab in MODELS_FAITH] + ([("tut", "linear root (Z1)")] if view == "mid" else [])
            for ci in range(4):
                ax = axes[vi, ci]
                if ci >= len(cols):
                    ax.axis("off"); continue
                name, lab = cols[ci]
                key = f"{name}|0"
                dr = _faith_arrays(res, key, E, "random", "del")
                for meth, ml, col in METH:
                    for which, ls in (("del", "-"), ("ins", "--")):
                        A = _faith_arrays(res, key, E, meth, which)
                        if len(A) == 0:
                            continue
                        m = A.mean(0)
                        sd = np.std(A, 0, ddof=1) / np.sqrt(len(A)) * 1.96
                        ax.plot(KS, m, ls, c=col, label=f"{ml} ({'deletion' if which == 'del' else 'insertion'})" if ci == 0 and vi == 0 else None)
                        ax.fill_between(KS, m - sd, m + sd, color=col, alpha=0.12)
                    D = _faith_arrays(res, key, E, meth, "del"); I = _faith_arrays(res, key, E, meth, "ins")
                    if len(D) == 0:
                        continue
                    auc_d = D.mean(1)
                    row = dict(task=task, view=view, model=name, method=meth, n_images=len(D), AUC_del=float(auc_d.mean()),
                               AUC_ins=float(I.mean(1).mean()) if len(I) else np.nan, n_ins_undefined=len(E) - len(I))
                    if meth != "random":
                        # paired by image: random AUC_del minus method AUC_del
                        idx = [i for i in E if res.get((key, int(i)), {}).get(meth) is not None]
                        gain = np.array([res[(key, int(i))]["random"][0].mean() - res[(key, int(i))][meth][0].mean() for i in idx])
                        m_, lo, hi = bootstrap_ci(gain, 2000, f"{task}|{view}|{name}|{meth}")
                        row.update(gain=m_, gain_lo=lo, gain_hi=hi)
                        # robust supplement (EXPLORATORY, not in the spec): the spec's normalisation divides by |g(x)|, so images with a
                        # near-zero score dominate the means. Paired fraction of images where the method beats random, and the median gain.
                        fb, flo, fhi = bootstrap_ci((gain > 0).astype(float), 2000, f"{task}|{view}|{name}|{meth}|frac")
                        row.update(frac_beats_random=fb, frac_lo=flo, frac_hi=fhi, median_gain=float(np.median(gain)))
                    all_rows.append(row)
                ax.set_title(f"{view} | {lab}", fontsize=7); ax.set_xlabel("cells removed / inserted (of 64)")
                if ci == 0:
                    ax.set_ylabel("normalised node score")
        axes[0, 0].legend(fontsize=5.5, ncol=2)
        fig.suptitle(f"R9. {TASK_LABEL[task]}: faithfulness of the maps for the root nodes (200 held-out images, 8x8 cells replaced by the baseline). Deletion: lower = more faithful; "
                     "insertion (dashed): higher = more faithful. Bands: 95% over images.", fontsize=7)
        fig.tight_layout(rect=(0, 0.01, 1, 0.95))
        save3(fig, f"R9_faithfulness_{task}", pd.DataFrame([r for r in all_rows if r["task"] == task]), task, "deletion/insertion", "E (200 images)", E)
    write_table(pd.DataFrame(all_rows), "RT2_faithfulness")
    return pd.DataFrame(all_rows)


# ------------------------------------------------------------------ R11 / RT4 / mean maps
def _root_names(view):
    return ([("tut", "linear (Z1)")] if view == "mid" else [("tutlow", "linear (Z1)")] if view == "low" else []) + [(f"h8_{view}", "h = 8"), (f"w32_{view}", "h = 32"), (f"w256_{view}", "h = 256")]


def table_RT4_and_R11():
    rows_all = []
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ti, task in enumerate(TASKS):
        occ = maps(task, "occ")
        E = load_sets(task)["E"]
        dom = rfrun.load_domain(task)
        stats_by = {}
        for view in VIEWS:
            for name, lab in _root_names(view):
                M = [to_display(occ[f"{name}|0|{i}"]) for i in E]
                ea, cm, sb = [effective_area(m) for m in M], [centre_mass(m) for m in M], [sign_balance(m) for m in M]
                for q, v in (("EA", ea), ("CM", cm), ("SB", sb)):
                    mean, lo, hi = bootstrap_ci(v, 2000, f"{task}|{view}|{name}|{q}")
                    stats_by[(view, name, q)] = (mean, lo, hi)
                    rows_all.append(dict(task=task, view=view, model=name, node=0, node_images="E (200 held-out)", stat=q, mean=mean, ci_lo=lo, ci_hi=hi))
        for qi, q in enumerate(("EA", "CM", "SB")):
            ax = axes[ti, qi]
            w = 0.2
            for vi, view in enumerate(VIEWS):
                for k, (name, lab) in enumerate(_root_names(view)):
                    m, lo, hi = stats_by[(view, name, q)]
                    ax.bar(vi + (k - 1.5) * w, m, w, yerr=[[m - lo], [hi - m]], color=plt.cm.viridis(k / 3), capsize=1.5, label=lab if vi == 1 else None)
            if q == "CM":
                ax.axhline(0.5, c="k", ls=":", lw=0.8, label="uniform = 0.5")
            ax.set_xticks(range(3)); ax.set_xticklabels(VIEWS); ax.set_title(f"{TASK_LABEL[task]}: {q}")
            if qi == 0 and ti == 0:
                ax.legend(fontsize=6)
        # per analysed node stats (non-root: own domain images)
        for name in ("tut", "h8_mid", "h8_low", "h8_sem"):
            if name not in ("tut", "h8_mid"):
                continue
            for n in rfrun.analysed_nodes(task, name):
                ids = dom[name][n]["sample"]
                M = [to_display(occ[f"{name}|{n}|{i}"]) for i in ids]
                for q, f in (("EA", effective_area), ("CM", centre_mass), ("SB", sign_balance)):
                    v = [f(m) for m in M]
                    rows_all.append(dict(task=task, view="mid", model=name, node=n, node_images=f"S_v sample ({len(ids)} training images)", stat=q, mean=float(np.nanmean(v)), ci_lo=np.nan, ci_hi=np.nan))
    fig.suptitle("R11. Concentration (EA), centre mass (CM) and sign balance (SB) of the ROOT occlusion maps on the 200 held-out statistics images; bars = 95% bootstrap CI over images", fontsize=8)
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    save3(fig, "R11_concentration_centre_mass", pd.DataFrame(rows_all), "both", "occlusion 16px/stride 4", "E (200)", [])
    write_table(pd.DataFrame(rows_all), "RT4_map_statistics")
    return pd.DataFrame(rows_all)


def fig_mean_maps():
    fig, axes = plt.subplots(6, 4, figsize=(8, 12))
    rows = []
    for ti, task in enumerate(TASKS):
        occ = maps(task, "occ")
        s = load_sets(task)
        E, EL = s["E"], np.array(s["E_labels"])
        for vi, view in enumerate(VIEWS):
            name = f"h8_{view}"
            M = np.stack([to_display(occ[f"{name}|0|{i}"]) for i in E])
            panels = [("mean signed", M.mean(0), "bwr"), ("mean absolute", np.abs(M).mean(0), "magma"), ("mean over cats", M[EL == 0].mean(0), "bwr"), ("mean over dogs", M[EL == 1].mean(0), "bwr")]
            for c, (ttl, m, cm) in enumerate(panels):
                ax = axes[ti * 3 + vi, c]
                v = np.abs(m).max() + 1e-12
                ax.imshow(m, cmap=cm, vmin=0 if cm == "magma" else -v, vmax=v); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{TASK_LABEL[task][:9]} | {view} | {ttl}", fontsize=5.5)
                rows.append(dict(task=task, view=view, panel=ttl, max_abs=float(v)))
    fig.suptitle("R11b. Mean maps of the h = 8 roots over the 200 held-out statistics images: signed, absolute, and class-conditional (each panel scaled to its own maximum)", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    save3(fig, "R11b_mean_maps", pd.DataFrame(rows), "both", "occlusion", "E (200)", [])


# ------------------------------------------------------------------ R12 / RT5
def _root_scores(task, name, view, feats):
    tree = rfrun.get_model(task, name)["tree"]
    return zoo.node_fn(tree, 0)(torch.from_numpy(feats.reshape(-1, 64))).detach().numpy().reshape(feats.shape[:-1])


def table_RT5_and_R12():
    rows_c, rows_i = [], []
    for task in TASKS:
        props = pd.read_csv(RES / f"props_{task}.csv")
        cols = [("tut", "mid")] + [(f"{p}_{v}", v) for v in VIEWS for p in ("h8", "w32", "w256")]
        corr = np.zeros((len(PROPS), len(cols)))
        fig = plt.figure(figsize=(15, 6.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
        axh = fig.add_subplot(gs[:, 0])
        ret = {}
        for ci, (name, view) in enumerate(cols):
            z = np.load(RES / f"edits_{task}_{view}.npz")
            order = np.argsort(z["ids"]); ids = z["ids"][order]; F = z["feats"][order]
            g = _root_scores(task, name, view, F)                       # (n, 9): original + 8 edits
            pr = props.set_index("idx").loc[ids]
            for pi, p in enumerate(PROPS):
                r, _ = spearmanr(g[:, 0], pr[p].values)
                corr[pi, ci] = r
                rows_c.append(dict(task=task, model=name, view=view, property=p, spearman=float(r), n=len(ids)))
            go = g[:, 0]
            ok = np.abs(go) > CONST_EPS_RETAIN
            for ei, e in enumerate(EDITS):
                frac = g[ok, ei + 1] / go[ok]
                m, lo, hi = bootstrap_ci(frac, 2000, f"{task}|{name}|{e}")
                ret[(name, e)] = (m, lo, hi)
                rows_i.append(dict(task=task, model=name, view=view, edit=e, retained_mean=m, ci_lo=lo, ci_hi=hi, mean_delta=float((g[:, ei + 1] - go).mean()), n_used=int(ok.sum())))
        im = axh.imshow(corr, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
        axh.set_xticks(range(len(cols))); axh.set_xticklabels([f"{n}\n({v})" for n, v in cols], fontsize=6, rotation=0)
        axh.set_yticks(range(len(PROPS))); axh.set_yticklabels(PROPS)
        for pi in range(len(PROPS)):
            for ci in range(len(cols)):
                axh.text(ci, pi, f"{corr[pi, ci]:+.2f}", ha="center", va="center", fontsize=6)
        plt.colorbar(im, ax=axh, fraction=0.04)
        axh.set_title("Spearman correlation of the root score g(x) with simple image properties (2000 held-out images). Correlation is not use.", fontsize=7)
        for ri, (mname, mlab) in enumerate((("h8", "h = 8 (Z2)"), ("w32", "h = 32 (Z3)"))):
            ax = fig.add_subplot(gs[ri, 1])
            w = 0.27
            for vi, view in enumerate(VIEWS):
                name = f"{mname}_{view}"
                m = np.array([ret[(name, e)][0] for e in EDITS]); lo = np.array([ret[(name, e)][1] for e in EDITS]); hi = np.array([ret[(name, e)][2] for e in EDITS])
                ax.bar(np.arange(len(EDITS)) + (vi - 1) * w, m, w, yerr=[m - lo, hi - m], capsize=1.5, label=view)
            ax.axhline(1, c="k", ls=":", lw=0.7); ax.set_xticks(range(len(EDITS))); ax.set_xticklabels(EDITS, rotation=30, fontsize=6)
            ax.set_ylabel("retained fraction g(edit)/g(orig)"); ax.set_title(f"root {mlab}: score retained after each edit (95% CI)", fontsize=7)
            if ri == 0:
                ax.legend(fontsize=6)
        fig.suptitle(f"R12. {TASK_LABEL[task]}: concept correlations (left) and interventions (right)", fontsize=8)
        fig.tight_layout(rect=(0, 0.01, 1, 0.95))
        save3(fig, f"R12_concepts_and_interventions_{task}", pd.DataFrame([r for r in rows_c if r["task"] == task] + [r for r in rows_i if r["task"] == task]), task, "Spearman | edits (blur sigma 3px, grey, shuffle 4x4, flips, rot90, centre/border occlusion)", "C (2000 held-out)", [])
    write_table(pd.DataFrame(rows_c), "RT5a_concept_correlations")
    write_table(pd.DataFrame(rows_i), "RT5b_interventions")
    return pd.DataFrame(rows_c), pd.DataFrame(rows_i)


# ------------------------------------------------------------------ R10 / RT3 sanity checks
def fig_R10_and_RT3():
    rows = []
    for task in TASKS:
        z = np.load(RES / f"sanity_{task}.npz")
        occ = maps(task, "occ")
        ids = rfrun.r2_ids(task)
        fig, axes = plt.subplots(len(ids), 3, figsize=(6.5, 2.1 * len(ids)))
        sr = fisher_mean(z["sim_rand"].ravel()); ss = fisher_mean(z["sim_shuf"])
        for r, i in enumerate(ids):
            img = disp(task, i)
            show(axes[r, 0], img, occ[f"h8_mid|0|{i}"], title="trained root (h=8, mid)" if r == 0 else None)
            show(axes[r, 1], img, z[f"rand|{i}"], title=("same architecture, random init\nsimilarity to trained (all images): " + f"{sr:+.2f}") if r == 0 else None)
            show(axes[r, 2], img, z[f"shuf|{i}"], title=("trained on permuted labels\nsimilarity: " + f"{ss:+.2f}") if r == 0 else None)
        fig.suptitle(f"R10. {TASK_LABEL[task]}: sanity checks. Occlusion maps, each panel scaled to its own maximum. A map that survives randomisation would reflect the image or trunk, not the node.", fontsize=7)
        fig.tight_layout(rect=(0, 0.01, 1, 0.94))
        a = z["sim_rand"].ravel()
        for kind, v in (("model randomisation (5 random inits)", a), ("label randomisation (permuted labels)", z["sim_shuf"])):
            m, lo, hi = bootstrap_ci(np.arctanh(np.clip(v, -0.9999, 0.9999)), 2000, f"sanity|{task}|{kind}")
            rows.append(dict(task=task, check=kind, similarity=float(np.tanh(m)), ci_lo=float(np.tanh(lo)), ci_hi=float(np.tanh(hi)), n_images=len(z["ids"]),
                             flag=bool(abs(np.tanh(m)) > 0.2)))
        save3(fig, f"R10_sanity_{task}", pd.DataFrame([r for r in rows if r["task"] == task]), task, "occlusion", "D (8 images) + E (similarity)", ids)
    write_table(pd.DataFrame(rows), "RT3_sanity_scores")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ method agreement (H-RF1; Tier 1)
def table_agreement():
    rows = []
    for task in TASKS:
        occ, ig = maps(task, "occ"), maps(task, "ig")
        cam = np.load(RES / f"cam_template_{task}.npz")
        E = load_sets(task)["E"]
        for view in VIEWS:
            for name, lab in _root_names(view):
                if name == "tutlow":
                    continue
                sims = [spearman_map(to_display(occ[f"{name}|0|{i}"]), to_display(ig[f"{name}|0|{i}"])) for i in E]
                m, lo, hi = bootstrap_ci(sims, 2000, f"agree|{task}|{name}|oi")
                pool8 = lambda a: to_display(a).reshape(8, 8, 8, 8).mean((1, 3))
                sims8 = [spearman_map(pool8(occ[f"{name}|0|{i}"]), pool8(ig[f"{name}|0|{i}"])) for i in E]   # EXPLORATORY: coarse 8x8-cell agreement
                m8, lo8, hi8 = bootstrap_ci(sims8, 2000, f"agree|{task}|{name}|oi8")
                rows.append(dict(task=task, comparison="occlusion vs IG", view=view, model=name, n_images=len(E), spearman_mean=m, ci_lo=lo, ci_hi=hi, fisher_mean=fisher_mean(sims),
                                 exploratory_pooled8_mean=m8, exploratory_pooled8_lo=lo8, exploratory_pooled8_hi=hi8))
                if name == "tut":
                    for a, b, ma, mb in (("occlusion", "exact CAM", occ, None), ("IG", "exact CAM", ig, None)):
                        src = occ if a == "occlusion" else ig
                        sims2 = [spearman_map(to_display(src[f"tut|0|{i}"]), to_display(cam[f"tut|0|{i}"])) for i in E]
                        m2, lo2, hi2 = bootstrap_ci(sims2, 2000, f"agree|{task}|tut|{a}|cam")
                        rows.append(dict(task=task, comparison=f"{a} vs {b}", view=view, model=name, n_images=len(E), spearman_mean=m2, ci_lo=lo2, ci_hi=hi2, fisher_mean=fisher_mean(sims2)))
    df = pd.DataFrame(rows)
    write_table(df, "RT10a_method_agreement")
    return df
