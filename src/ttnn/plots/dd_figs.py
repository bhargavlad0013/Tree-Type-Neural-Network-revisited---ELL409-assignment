"""Figures D1-D10 (Section 2)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..dd_analysis import DETECT, find, n_scaling, p_of, tree_vs_root
from .dd_common import (RHOS, TASK_LABEL, TASKS, X_LIN, check_interp_marker, curve_df, plot_split_curve, rho_color, save2, setting_rows,
                        style_h_axis, xh)

N1 = dict(kind="flip_uniform", n=5000, L=1)


def _runs(rows, settings):
    ids = set()
    for task, kw in settings:
        ids |= set(setting_rows(rows, task=task, **kw).run_id)
    return rows[rows.run_id.isin(ids)]


def _get(R, task, proto, rho, n=5000, L=1, kind="flip_uniform"):
    r = find(R, task=task, kind=kind, strength=rho, protocol=proto, n=n, L=L)
    if r is not None:
        check_interp_marker(r)
    return r


# ------------------------------------------------------------------ D1
def fig_D1(rows, R):
    fig = plt.figure(figsize=(12, 14))
    gs = fig.add_gridspec(4, 2, height_ratios=[3, 1, 3, 1], hspace=0.7)
    csv, used = [], []
    for pi, (proto, rhos, hmax) in enumerate((("P1", RHOS, 1024), ("P2", [0.0, 0.1, 0.2], 512))):
        for j, t in enumerate(TASKS):
            a = fig.add_subplot(gs[2 * pi, j]); b = fig.add_subplot(gs[2 * pi + 1, j], sharex=a)
            for rho in rhos:
                r = _get(R, t, proto, rho)
                if r is None:
                    continue
                c = rho_color(rho)
                plot_split_curve(a, r, c, label=f"rho={rho}", key="e")
                plot_split_curve(b, r, c, key="etr", band=False, marker_peak=False)
                csv.append(curve_df(r)); used.append((t, dict(strength=rho, protocol=proto, **N1)))
            style_h_axis(a, hmax, top=True, xlabel=False); b.set_xlim(a.get_xlim()); style_h_axis(b, hmax, top=False)
            a.set_ylabel("held-out error e_H (val+test pooled)"); b.set_ylabel("train error e_tr")
            a.set_title(f"{TASK_LABEL[t]} | protocol {proto} ({'stop at first interpolation' if proto == 'P1' else '4000 fixed steps'})")
            a.legend(title="label-flip rho", ncol=2, fontsize=6)
    fig.suptitle("D1. Model-wise curves, root-only node (L=1). Mean over seeds, band = min-max over seeds; dashed = under-parameterised "
                 "(h < h_interp), solid = interpolating; dotted vertical = h_interp; dot = h_peak (only if detected)", fontsize=8)
    save2(fig, "D1_model_wise_curves", pd.concat(csv), _runs(rows, used), "| band: min-max over seeds")


# ------------------------------------------------------------------ D2
def fig_D2(rows, R):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    csv, used = [], []
    mk = {"P1": "o", "P2": "s"}
    for j, t in enumerate(TASKS):
        ax = axes[0, j]
        for proto, rhos in (("P1", RHOS), ("P2", [0.0, 0.1, 0.2])):
            for q, col, ls in (("d_up", "tab:red", "-"), ("d_down", "tab:blue", "--")):
                xs, ys, lo, hi = [], [], [], []
                for rho in rhos:
                    r = _get(R, t, proto, rho)
                    if r is None or r["h_interp"] is None:
                        continue
                    xs.append(rho); ys.append(r[q]); lo.append(r["ci"][q][0]); hi.append(r["ci"][q][1])
                    csv.append(dict(task=t, protocol=proto, rho=rho, quantity=q, value=r[q], ci_lo=r["ci"][q][0], ci_hi=r["ci"][q][1], panel="a"))
                    used.append((t, dict(strength=rho, protocol=proto, **N1)))
                ax.errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], fmt=mk[proto] + ls, c=col, ms=4, capsize=2,
                            alpha=1 if proto == "P1" else 0.55, label=f"{q} ({proto})")
        ax.axhline(DETECT, c="k", ls=":", lw=1, label="0.005 detection line")
        ax.set_xlabel("label-flip fraction rho"); ax.set_ylabel("rise d_up / fall d_down of e_H (95% bootstrap CI)")
        ax.set_title(f"(a) {TASK_LABEL[t]}"); ax.legend(fontsize=5.5)
    ax = axes[0, 2]
    for proto in ("P1", "P2"):
        for t, c in zip(TASKS, ["tab:orange", "tab:green"]):
            for rho in (RHOS if proto == "P1" else [0, .1, .2]):
                r = _get(R, t, proto, rho)
                if r is not None and r["detected"]:
                    ax.scatter(r["h_interp"], r["h_peak"], marker=mk[proto], c=c, s=30, label=f"{TASK_LABEL[t]} {proto}")
                    csv.append(dict(task=t, protocol=proto, rho=rho, quantity="peak_vs_interp", value=r["h_peak"], ci_lo=r["h_interp"], ci_hi=np.nan, panel="b"))
    xx = np.array([1, 1024.0]); ax.plot(xx, xx, "k-", lw=1); ax.fill_between(xx, xx / 2, xx * 2, color="0.8", alpha=0.5, label="+/- one octave")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2); ax.set_xlim(8, 256); ax.set_ylim(8, 256)
    ax.set_xlabel("h_interp"); ax.set_ylabel("h_peak"); ax.set_title("(b) peak vs threshold, detected settings only")
    h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); ax.legend(u.values(), u.keys(), fontsize=5.5)
    for j, (q, lab) in enumerate((("h_interp", "h_interp (smallest width from which e_tr <= 0.001)"), ("p_ratio", "p_interp / n"))):
        ax = axes[1, j]
        for t, c in zip(TASKS, ["tab:orange", "tab:green"]):
            for proto, ls in (("P1", "-"), ("P2", "--")):
                xs, ys, lo, hi = [], [], [], []
                for rho in (RHOS if proto == "P1" else [0, .1, .2]):
                    r = _get(R, t, proto, rho)
                    if r is None or r["h_interp"] is None:
                        continue
                    xs.append(rho); ys.append(r[q]); lo.append(r["ci"][q][0]); hi.append(r["ci"][q][1])
                    csv.append(dict(task=t, protocol=proto, rho=rho, quantity=q, value=r[q], ci_lo=r["ci"][q][0], ci_hi=r["ci"][q][1], panel="c"))
                ax.errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], fmt="o" + ls, c=c, ms=4, capsize=2, label=f"{TASK_LABEL[t]} {proto}")
        ax.set_xlabel("label-flip fraction rho"); ax.set_ylabel(lab, fontsize=7); ax.set_title(f"(c) {q}"); ax.legend(fontsize=5.5)
    axes[1, 2].axis("off")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    save2(fig, "D2_peak_summary", pd.DataFrame(csv), _runs(rows, used), "| bars: 95% bootstrap CI over seeds")


# ------------------------------------------------------------------ D3
def fig_D3(rows, R):
    fig, axes = plt.subplots(4, 3, figsize=(13, 12))
    csv, used = [], []
    for i, (rho, t) in enumerate([(0.2, "cifar_catdog"), (0.2, "catsdogs"), (0.1, "cifar_catdog"), (0.1, "catsdogs")]):
        r = _get(R, t, "P1", rho)
        x = xh(r["hs"])
        a, b, c = axes[i]
        a.plot(x, r["etr_mean"], "-o", ms=2.5, c="tab:blue"); a.fill_between(x, r["etr_min"], r["etr_max"], alpha=0.2)
        a.set_ylabel("e_tr (vs noisy labels)"); a.set_title(f"{TASK_LABEL[t]}, rho={rho}")
        b.plot(x, r["ect_mean"], "-o", ms=2.5, c="tab:red", label="e_ct (train error vs CLEAN labels)")
        b.plot(x, r["phi_mean"], "-s", ms=2.5, c="tab:green", label="phi (flipped labels fit)")
        b.axhline(rho, c="k", ls=":", label=f"rho={rho}"); b.legend(fontsize=5.5); b.set_ylabel("e_ct, phi")
        sub = setting_rows(rows, task=t, strength=rho, protocol="P1", **N1)
        c.plot(x, r["steps_mean"], "-o", ms=2.5, c="tab:purple")
        cap = sub[sub.hit_step_cap == True]
        c.scatter(xh(cap.h), cap.steps_used, marker="x", c="r", s=14, label="run hit its step budget with errors", zorder=5)
        c.set_ylabel("steps_used (training time to interpolate)"); c.set_yscale("log"); c.legend(fontsize=5.5)
        for ax in (a, b, c):
            if r["h_interp"] is not None:
                ax.axvline(float(xh(r["h_interp"])), c="k", ls=":", lw=0.9)
            style_h_axis(ax, 1024, top=False, xlabel=(i == 3))
        csv.append(curve_df(r)); used.append((t, dict(strength=rho, protocol="P1", **N1)))
    fig.suptitle("D3. Memorisation diagnostics, P1 (dotted vertical = h_interp)", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    save2(fig, "D3_memorisation_diagnostics", pd.concat(csv), _runs(rows, used))


# ------------------------------------------------------------------ D4
def fig_D4(rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    csv, used = [], []
    hs = [8, 16, 32, 64, 256]
    cm = plt.cm.viridis(np.linspace(0, 0.9, len(hs)))
    for i, t in enumerate(TASKS):
        sub = setting_rows(rows, task=t, strength=0.2, protocol="P2", **N1)
        used.append((t, dict(strength=0.2, protocol="P2", **N1)))
        for h, c in zip(hs, cm):
            g = sub[sub.h == h]
            assert len(g) >= 1
            cks = pd.DataFrame([dict(step=ck["step"], e_H=ck["e_H"], e_tr=ck["e_tr"], seed=s) for s, lst in zip(g.seed, g.ckpt) for ck in lst])
            m = cks.groupby("step").agg(e_H=("e_H", "mean"), e_tr=("e_tr", "mean"), e_H_min=("e_H", "min"), e_H_max=("e_H", "max")).reset_index()
            axes[i, 0].plot(m.step, m.e_H, "-o", ms=2.5, c=c, label=f"h={h}"); axes[i, 0].fill_between(m.step, m.e_H_min, m.e_H_max, color=c, alpha=0.15)
            axes[i, 1].plot(m.step, m.e_tr, "-o", ms=2.5, c=c, label=f"h={h}")
            csv.append(m.assign(task=t, h=h))
        for k, lab in enumerate(("held-out error e_H", "train error e_tr (vs noisy labels)")):
            axes[i, k].set_xscale("log"); axes[i, k].set_xlabel("training step (log)"); axes[i, k].set_ylabel(lab)
            axes[i, k].set_title(f"{TASK_LABEL[t]} | P2, rho=0.2"); axes[i, k].legend(fontsize=6)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save2(fig, "D4_stepwise_trajectories", pd.concat(csv), _runs(rows, used), "| band: min-max over seeds")


# ------------------------------------------------------------------ D5
def fig_D5(rows, R):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), gridspec_kw=dict(width_ratios=[1.5, 1]))
    csv, used = [], []
    ncol = {1250: "tab:red", 2500: "tab:orange", 5000: "tab:blue"}
    for i, t in enumerate(TASKS):
        a, b = axes[i]
        for n, c in ncol.items():
            r = _get(R, t, "P1", 0.2, n=n)
            plot_split_curve(a, r, c, label=f"n={n}", key="e", marker_peak=False)
            csv.append(curve_df(r)); used.append((t, dict(strength=0.2, protocol="P1", kind="flip_uniform", n=n, L=1)))
        style_h_axis(a, 1024, top=True); a.set_ylabel("held-out error e_H"); a.set_title(f"{TASK_LABEL[t]} | P1, rho=0.2 (dotted = h_interp per n)"); a.legend()
        ns = n_scaling(rows, t)
        b.plot(ns["ns"], ns["h_interp"], "o-", c="tab:blue", label="h_interp")
        b.plot(ns["ns"], ns["h_peak"], "s--", c="tab:red", label="h_peak (argmax in window, whatever the verdict)")
        ref = ns["h_interp"][-1] * (np.array(ns["ns"]) / ns["ns"][-1])
        b.plot(ns["ns"], ref, "k:", label="slope-1 reference")
        b.set_xscale("log", base=2); b.set_yscale("log", base=2); b.set_xlabel("n_train"); b.set_ylabel("width h")
        b.set_title(f"fitted slope of log2 h_interp vs log2 n = {ns['slope']:.2f}  (95% CI {ns['slope_ci'][0]:.2f} to {ns['slope_ci'][1]:.2f})", fontsize=7)
        b.legend(fontsize=6)
        csv.append(pd.DataFrame(dict(task=t, n=ns["ns"], h_interp=ns["h_interp"], h_peak=ns["h_peak"], slope=ns["slope"], slope_lo=ns["slope_ci"][0], slope_hi=ns["slope_ci"][1])))
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save2(fig, "D5_sample_wise_check", pd.concat(csv), _runs(rows, used), "| band: min-max over seeds")


# ------------------------------------------------------------------ D6
def fig_D6(rows, R):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    csv, used = [], []
    for i, t in enumerate(TASKS):
        a, b = axes[i]
        for rho in (0.0, 0.1, 0.2):
            c = rho_color(rho)
            r = _get(R, t, "P1", rho)
            a.plot(xh(r["hs"]), r["e_mean"], "-", c=c, lw=0.9, label=f"root-only e_R, rho={rho}")
            b.plot([p_of(h, 1) for h in r["hs"]], r["e_mean"], "-", c=c, lw=0.9, label=f"root-only, rho={rho}")
            if r["h_interp"] is not None:
                a.axvline(float(xh(r["h_interp"])), c=c, ls=":", lw=0.9)
            T = setting_rows(rows, task=t, strength=rho, protocol="P1", what="tree", **{k: v for k, v in N1.items() if k != "L"}).copy()
            used.append((t, dict(strength=rho, protocol="P1", what="tree", **{k: v for k, v in N1.items() if k != "L"}))); used.append((t, dict(strength=rho, protocol="P1", **N1)))
            g = T.groupby("h").agg(e=("e_H", "mean"), lo=("e_H", "min"), hi=("e_H", "max"), P=("P", "mean"), N=("N", "mean"), fb=("fallback_share", "max")).reset_index()
            for _, q in g.iterrows():
                hyb = q.fb > 0
                a.errorbar(float(xh(q.h)), q.e, yerr=[[q.e - q.lo], [q.hi - q.e]], fmt="D", ms=5, c=c, mfc="none" if hyb else c, capsize=2)
                b.errorbar(q.P, q.e, yerr=[[q.e - q.lo], [q.hi - q.e]], fmt="D", ms=5, c=c, mfc="none" if hyb else c, capsize=2)
            csv.append(g.assign(task=t, rho=rho, kind="tree")); csv.append(curve_df(r).assign(rho=rho, kind="root"))
        style_h_axis(a, 1024, top=True); a.set_ylabel("held-out error e_H")
        a.set_title(f"{TASK_LABEL[t]}: thin line = root-only (P1), diamonds = full tree (every tree point interpolates)", fontsize=7)
        b.set_xscale("log"); b.set_xlabel("total parameters (log): root-only at p(h), full tree at P*(h, rho)"); b.set_ylabel("held-out error e_H")
        if i == 0:
            a.legend(fontsize=5.5);
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save2(fig, "D6_tree_vs_root", pd.concat(csv), _runs(rows, used), "| hollow = hybrid (fallback nodes); error bars min-max over seeds")


# ------------------------------------------------------------------ D7
def fig_D7(rows, R):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    csv, used = [], []
    hs = [0, 2, 4, 8, 16, 24, 32, 48, 64, 128]
    rhos = [0.0, 0.1, 0.2]
    allv = []
    G = {}
    for t in TASKS:
        for rho in rhos:
            T = setting_rows(rows, task=t, strength=rho, protocol="P1", what="tree", kind="flip_uniform", n=5000)
            used.append((t, dict(strength=rho, protocol="P1", what="tree", kind="flip_uniform", n=5000)))
            for h in hs:
                g = T[T.h == h]
                if len(g):
                    G[(t, rho, h)] = g; allv.append(np.log10(g.P.mean()))
    lo, hi = min(allv), max(allv)
    for ax, t in zip(axes, TASKS):
        M = np.full((len(rhos), len(hs)), np.nan)
        for (tt, rho, h), g in G.items():
            if tt != t:
                continue
            ri, ci = rhos.index(rho), hs.index(h)
            M[ri, ci] = np.log10(g.P.mean())
            ax.text(ci, ri, f"{g.P.mean():.0f}\nN={g.N.mean():.1f}", ha="center", va="center", fontsize=5.5, color="w" if M[ri, ci] > (lo + hi) / 2 else "k")
            if (g.fallback_share > 0).any() or (g.unresolved > 0).any():
                ax.add_patch(plt.Rectangle((ci - .5, ri - .5), 1, 1, fill=False, hatch="xxx", ec="r"))
            csv.append(dict(task=t, rho=rho, h=h, P_star=g.P.mean(), N=g.N.mean(), fallback_share=g.fallback_share.mean(), n_seeds=len(g)))
        im = ax.imshow(np.ma.masked_invalid(M), cmap="viridis_r", vmin=lo, vmax=hi, aspect="auto", origin="lower")
        for ri, rho in enumerate(rhos):
            r = _get(R, t, "P1", rho)
            if r["h_interp"] is not None:
                pos = np.interp(np.log2(max(r["h_interp"], 1)), [np.log2(max(h, 1)) for h in hs], range(len(hs)))
                ax.plot(pos, ri - 0.38, "r^", ms=7); ax.text(pos, ri - 0.46, f"p(h_interp)={r['p_interp']}", color="r", fontsize=5.5, ha="center", va="top")
                csv.append(dict(task=t, rho=rho, h_interp=r["h_interp"], p_interp=r["p_interp"], kind="marker"))
        ax.set_xticks(range(len(hs))); ax.set_xticklabels(["lin" if h == 0 else str(h) for h in hs]); ax.set_yticks(range(len(rhos))); ax.set_yticklabels(rhos)
        ax.set_xlabel("node width h"); ax.set_ylabel("label-flip rho"); ax.grid(False)
        ax.set_title(f"{TASK_LABEL[t]}: P*(h, rho) (red triangle = p(h_interp) of the root-only model)", fontsize=8)
        fig.colorbar(im, ax=ax).set_label("log10 P*")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save2(fig, "D7_cost_of_memorising_noise", pd.DataFrame(csv), _runs(rows, used), "| mean over seeds; hatched = hybrid or unresolved")


# ------------------------------------------------------------------ D10
def fig_D10(rows, R):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    csv, used = [], []
    for pi, (proto, rhos, hmax) in enumerate((("P1", RHOS, 1024), ("P2", [0.0, 0.1, 0.2], 512))):
        for j, t in enumerate(TASKS):
            a = axes[pi, j]
            for rho in rhos:
                r = _get(R, t, proto, rho)
                plot_split_curve(a, r, rho_color(rho), label=f"rho={rho}", key="bce", marker_peak=False)
                csv.append(curve_df(r)); used.append((t, dict(strength=rho, protocol=proto, **N1)))
            style_h_axis(a, hmax, top=True); a.set_ylabel("held-out BCE-with-logits (unweighted)"); a.set_title(f"{TASK_LABEL[t]} | {proto}"); a.legend(fontsize=6, ncol=2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save2(fig, "D10_loss_version_of_D1", pd.concat(csv), _runs(rows, used), "| band: min-max over seeds")


# ------------------------------------------------------------------ Tier 2: D8, D9
def fig_D8(rows, R):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharey="row")
    csv, used = [], []
    spec = [("flip_uniform", "N1 uniform flips", RHOS), ("flip_ambiguity", "N2 ambiguity flips", [0.1, 0.2]),
            ("feat_gauss", "N3 Gaussian feature noise", [0.5, 1.0, 2.0]), ("feat_t", "N4 Student-t feature noise", [0.5, 1.0, 2.0])]
    for i, t in enumerate(TASKS):
        for j, (kind, lab, strengths) in enumerate(spec):
            a = axes[i, j]
            for k, s in enumerate(strengths):
                r = _get(R, t, "P1", s, kind=kind)
                if r is None:
                    continue
                col = rho_color(s) if kind in ("flip_uniform", "flip_ambiguity") else plt.cm.cividis(0.05 + 0.8 * k / max(len(strengths) - 1, 1))
                plot_split_curve(a, r, col, label=f"{'rho' if 'flip' in kind else 'sigma'}={s}", key="e", marker_peak=True)
                csv.append(curve_df(r)); used.append((t, dict(strength=s, protocol="P1", kind=kind, n=5000, L=1)))
            style_h_axis(a, 1024, top=False, xlabel=(i == 1)); a.set_title(f"{TASK_LABEL[t]}: {lab}", fontsize=8); a.legend(fontsize=6)
            if j == 0:
                a.set_ylabel("held-out error e_H")
    fig.suptitle("D8 (Tier 2, exploratory mechanism check). Dotted = h_interp, dot = h_peak when detected", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    save2(fig, "D8_noise_mechanisms_tier2", pd.concat(csv), _runs(rows, used), "| Tier 2, mechanism check")


def fig_D9(rows, R):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    csv, used = [], []
    cols = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    for a, t in zip(axes, TASKS):
        for L, c in cols.items():
            r = _get(R, t, "P1", 0.2, L=L)
            if r is None:
                continue
            p = [p_of(h, L) for h in r["hs"]]
            a.plot(p, r["e_mean"], "-o", ms=2.5, c=c, label=f"L={L}"); a.fill_between(p, r["e_min"], r["e_max"], color=c, alpha=0.15)
            if r["p_interp"] is not None and not np.isnan(r["p_interp"]):
                a.axvline(r["p_interp"], c=c, ls=":")
            csv.append(curve_df(r).assign(p=p)); used.append((t, dict(strength=0.2, protocol="P1", kind="flip_uniform", n=5000, L=L)))
        a.set_xscale("log"); a.set_xlabel("node parameters p(h, L) (log)"); a.set_ylabel("held-out error e_H"); a.set_title(f"{TASK_LABEL[t]} | P1, rho=0.2 (dotted = p_interp per L)")
        a.legend()
    fig.suptitle("D9 (Tier 2, exploratory depth check)", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save2(fig, "D9_depth_tier2", pd.concat(csv), _runs(rows, used), "| Tier 2")
