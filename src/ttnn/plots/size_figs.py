"""F1 iso-size map, F2 size map (width x depth), F3 anatomy, F4 trade-off plane, F5 cost of exactness."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import (TASK_LABEL, TASKS, WIDTHS, EPS_LIST, main_A, mean_band, p_root, save_fig, set_hticks, xpos,
                     h_mono, pstar_stats)


# ------------------------------------------------------------------ F1
def _iso(sub: pd.DataFrame):
    sub = pstar_stats(sub)
    hs = sorted(set(sub.h))
    Nmax = int(sub.N.max())
    mg = np.unique(np.round(np.geomspace(1, max(Nmax, 2), 150)).astype(int))
    logP = np.full((len(hs), len(mg)), np.nan)
    err = np.full_like(logP, np.nan)
    cnt = np.zeros_like(logP)
    for i, h in enumerate(hs):
        runs = sub[sub.h == h]
        S1, S2, C = np.zeros(len(mg)), np.zeros(len(mg)), np.zeros(len(mg))
        for r in runs.rec:
            P, e, N = np.array(r["curves"]["P_m"]), np.array(r["curves"]["train"]), r["N"]
            ok = mg <= N
            S1[ok] += np.log10(P[mg[ok] - 1]); S2[ok] += e[mg[ok] - 1]; C[ok] += 1
        v = C >= 2
        logP[i, v], err[i, v], cnt[i] = S1[v] / C[v], S2[v] / C[v], C
    return hs, mg, logP, err, cnt


def fig_F1(df: pd.DataFrame):
    data = {t: _iso(main_A(df, t)) for t in TASKS}
    lo = min(np.nanmin(d[2]) for d in data.values())
    hi = max(np.nanmax(d[2]) for d in data.values())
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    rows, used = [], []
    for j, t in enumerate(TASKS):
        hs, mg, logP, err, cnt = data[t]
        sub = pstar_stats(main_A(df, t))
        used += list(sub.run_id)
        X, Y = np.meshgrid(np.arange(len(hs)), mg)
        for i in range(len(hs)):
            for k, m in enumerate(mg):
                rows.append(dict(task=t, h=hs[i], m=int(m), log10P=logP[i, k], train_err=err[i, k], n_seeds=int(cnt[i, k])))
        mstar = {e: [] for e in (0.0, 0.01)}
        Nm = []
        for h in hs:
            g = sub[sub.h == h]
            Nm.append(g.N.mean())
            for e in mstar:
                mstar[e].append(np.mean([r["eps"][str(e)]["m"] for r in g.rec]))
        pm = [sub[sub.h == h].P.mean() for h in hs]
        ia = int(np.argmin(pm))
        for row in (0, 1):
            ax = axes[row, j]
            ax.set_facecolor("0.85")
            if row == 0:
                z = np.ma.masked_invalid(logP.T)
                cs = ax.contourf(X, Y, z, levels=np.linspace(lo, hi, 15), cmap="viridis")
                cb = fig.colorbar(cs, ax=ax); cb.set_label("log10 P (mean over seeds)")
            else:
                z = np.ma.masked_invalid(err.T)
                cs = ax.contourf(X, Y, z, levels=np.linspace(0, 0.5, 21), cmap="magma_r")
                cb = fig.colorbar(cs, ax=ax); cb.set_label("training error (training labels)")
                lv = [1e-9, 0.001, 0.01, 0.05, 0.10]
                cl = ax.contour(X, Y, z, levels=lv, colors="w", linewidths=0.7)
                ax.clabel(cl, fmt={1e-9: "0", 0.001: ".001", 0.01: ".01", 0.05: ".05", 0.10: ".10"}, fontsize=5)
            c2 = ax.contourf(X, Y, (cnt.T == 2).astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
            ax.plot(range(len(hs)), mstar[0.0], "k-", lw=1.4, label="m*_0 (exact interpolation)")
            ax.plot(range(len(hs)), mstar[0.01], "k--", lw=1.0, label="m*_0.01")
            ax.plot(range(len(hs)), Nm, "k:", lw=1.2, label="N_h (tree end)")
            for s_, g in sub.groupby("seed"):
                ax.plot([xpos(hs)[h] for h in g.sort_values("h").h], [r["eps"]["0.0"]["m"] for r in g.sort_values("h").rec],
                        "k.", ms=2, alpha=0.5)
            ax.set_yscale("log"); ax.set_ylim(1, max(mg))
            set_hticks(ax, hs)
            ax.set_ylabel("number of nodes m (log scale)")
            if row == 0:
                ax.plot(ia, 1, "*", color="red", ms=12, clip_on=False)
                ax.annotate(f"min P*: h={hs[ia]}, P={pm[ia]:.0f}, N={Nm[ia]:.1f}", (ia, 1), xytext=(3, 18),
                            textcoords="offset points", fontsize=7, color="red")
                ax.set_title(f"{TASK_LABEL[t]}: iso-size map log10 P(h, m)")
                ax.legend(loc="upper right", fontsize=6)
            else:
                ax.set_title(f"{TASK_LABEL[t]}: training error (hatched = only 2 seeds; grey = m > N_h)")
    csv = pd.DataFrame(rows)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_fig(fig, "F1_iso_size_map", csv, used, df[df.run_id.isin(used)], "both", "| mean over seeds, contour smoothing is display only")


# ------------------------------------------------------------------ F2
def fig_F2(df: pd.DataFrame):
    Ls = [0, 1, 2, 3]
    hw = [4, 8, 16, 32, 64, 128, 256]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    rows, used = [], []
    vals = {}
    for t in TASKS:
        for L in Ls:
            for h in ([0] if L == 0 else hw):
                g = df[(df.task == t) & (df.view == "mid") & (df.d == 64) & (df["mode"] == "faithful") & (df.steps_mult == 1)
                       & (df.h == h) & ((df.L == L) if L else (df.h == 0))]
                if len(g):
                    vals[(t, L, h)] = g
    allv = [np.log10(g.P.mean()) for g in vals.values()]
    lo, hi = min(allv), max(allv)
    for ax, t in zip(axes, TASKS):
        cols = [0] + hw
        M = np.full((4, len(cols)), np.nan)
        for (tt, L, h), g in vals.items():
            if tt != t:
                continue
            ci = cols.index(h)
            M[L, ci] = np.log10(g.P.mean())
            used += list(g.run_id)
            rows.append(dict(task=t, L=L, h=h, P_star=g.P.mean(), N=g.N.mean(), n_runs=len(g), unresolved_runs=int((g.unresolved > 0).sum())))
            txt = f"{g.P.mean():.0f}\nN={g.N.mean():.1f}"
            ax.text(ci, L, txt, ha="center", va="center", fontsize=6, color="w" if M[L, ci] > (lo + hi) / 2 else "k")
            if (g.unresolved > 0).any():
                ax.add_patch(plt.Rectangle((ci - .5, L - .5), 1, 1, fill=False, hatch="xxx", ec="r"))
        im = ax.imshow(np.ma.masked_invalid(M), cmap="viridis_r", vmin=lo, vmax=hi, aspect="auto", origin="lower")
        k = np.nanargmin(M)
        ax.plot(k % M.shape[1] - 0.33, k // M.shape[1] + 0.33, "r*", ms=13)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(["lin"] + [str(h) for h in hw])
        ax.set_yticks(range(4)); ax.set_yticklabels(["0 (linear)", "1", "2", "3"])
        ax.set_xlabel("node width h"); ax.set_ylabel("hidden layers L"); ax.grid(False)
        ax.set_title(f"{TASK_LABEL[t]}: P* (mean over seeds), star = minimum")
        fig.colorbar(im, ax=ax).set_label("log10 P*")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_fig(fig, "F2_size_map_width_depth", pd.DataFrame(rows), used, df[df.run_id.isin(used)], "both")


# ------------------------------------------------------------------ F3
def fig_F3(df: pd.DataFrame):
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex="col")
    rows, used = [], []
    for j, t in enumerate(TASKS):
        sub = main_A(df, t)
        used += list(sub.run_id)
        full = pstar_stats(sub)
        hs = sorted(set(sub.h))
        pos = xpos(hs)
        x = np.array([pos[h] for h in hs])
        a, b, c, d_ = axes[:, j]
        hsP, mP, loP, hiP = mean_band(full, "P")
        xp = [pos[h] for h in hsP]
        a.plot(xp, mP, "o-", ms=3, label="P*(h) (upper bound on minimal size)"); a.fill_between(xp, loP, hiP, alpha=0.25, label="min-max over seeds")
        a.axhline(5000, ls="--", c="gray", label="P = n_train"); a.plot(x, [p_root(h) for h in hs], "k:", label="p(h): root-only cost")
        hm, _ = h_mono(sub)
        ia = int(np.argmin(mP))
        a.plot(xp[ia], mP[ia], "r*", ms=13, label=f"argmin h={hsP[ia]}, P={mP[ia]:.0f}")
        if hm is not None:
            a.axvline(pos[hm], c="g", ls="-.", label=f"h_mono = {hm}")
        a.set_yscale("log"); a.set_ylabel("P* (parameters, log)"); a.set_title(f"{TASK_LABEL[t]}"); a.legend(fontsize=5.5)
        hsN, mN, loN, hiN = mean_band(full, "N")
        b.plot([pos[h] for h in hsN], mN, "o-", ms=3, label="N_h (nodes)"); b.fill_between([pos[h] for h in hsN], loN, hiN, alpha=0.25)
        hsD, mD, _, _ = mean_band(full, "D")
        b2 = b.twinx(); b2.grid(False)
        b2.plot([pos[h] for h in hsD], mD, "s-", ms=3, c="tab:orange", label="D_h (depth, right axis, linear)")
        b2.set_ylabel("D_h (depth, linear)", color="tab:orange")
        b.set_yscale("log"); b.set_ylabel("N_h (log)", color="tab:blue")
        b.legend(loc="upper right", fontsize=6); b2.legend(loc="center right", fontsize=6)
        per = full.assign(ppn=full.P / full.N)
        hsP2, mm, lo2, hi2 = mean_band(per, "ppn")
        c.plot([pos[h] for h in hsP2], mm, "o-", ms=3, label="P*/N (mean parameters per node)")
        c.fill_between([pos[h] for h in hsP2], lo2, hi2, alpha=0.25)
        c.plot(x, [p_root(h) for h in hs], "k:", label="p(h)")
        c.set_yscale("log"); c.set_ylabel("parameters per node (log)"); c.legend()
        share = {k: [] for k in ("depth 0", "depth 1", "depth 2-3", "depth 4+")}
        for h in hs:
            acc = dict.fromkeys(share, 0.0); n = 0
            for r in full[full.h == h].rec:
                tot = sum(r["P_by_depth"].values())
                for dd, v in r["P_by_depth"].items():
                    dd = int(dd); k = "depth 0" if dd == 0 else "depth 1" if dd == 1 else "depth 2-3" if dd <= 3 else "depth 4+"
                    acc[k] += v / tot
                n += 1
            for k in share:
                share[k].append(acc[k] / max(n, 1))
        d_.stackplot(x, *share.values(), labels=list(share), alpha=0.85)
        d_.set_ylabel("share of P by node depth"); d_.set_ylim(0, 1); d_.legend(loc="lower left", fontsize=6)
        set_hticks(d_, hs)
        for h_i, h in enumerate(hs):
            g = sub[sub.h == h]
            rows.append(dict(task=t, h=h, P_mean=g.P.mean(), P_min=g.P.min(), P_max=g.P.max(), N_mean=g.N.mean(), D_mean=g.D.mean(),
                             params_per_node=(g.P / g.N).mean(), p_h=p_root(h), n_seeds=len(g), n_unresolved=int((g.unresolved > 0).sum()),
                             **{f"share_{k}": share[k][h_i] for k in share}))
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    save_fig(fig, "F3_anatomy_of_Pstar", pd.DataFrame(rows), used, df[df.run_id.isin(used)], "both", "| bands = min-max over seeds")


# ------------------------------------------------------------------ F4
def fig_F4(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    rows, used = [], []
    for ax, t in zip(axes, TASKS):
        sub = pstar_stats(main_A(df, t))
        used += list(sub.run_id)
        Ns = np.geomspace(0.8, 1.5 * sub.N.max(), 100)
        for c, lab in [(1e3, "1k"), (3e3, "3k"), (1e4, "10k"), (3e4, "30k"), (1e5, "100k"), (3e5, "300k")]:
            ax.plot(Ns, c / Ns, c="0.7", lw=0.7)
            xl = min(c / 45, 0.8 * Ns[-1]); ax.text(xl, c / xl, lab, fontsize=6, color="0.3", backgroundcolor="w")
        hs = sorted(set(sub.h))
        cm = plt.cm.viridis(np.linspace(0, 1, len(hs)))
        best = None
        for h, col in zip(hs, cm):
            g = sub[sub.h == h]
            ax.plot(g.N, [p_root(h)] * len(g), ".", c=col, alpha=0.3, ms=4)
            n, p = g.N.mean(), p_root(h)
            ax.plot(n, p, "o", c=col, ms=6); ax.annotate("lin" if h == 0 else str(h), (n, p), fontsize=6, xytext=(3, 3), textcoords="offset points")
            rows.append(dict(task=t, h=h, N_mean=n, p_h=p, N_times_p=n * p, P_star_mean=g.P.mean()))
            if best is None or n * p < best[0]:
                best = (n * p, h, n, p)
        ax.plot(best[2], best[3], "r*", ms=13)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("N_h: number of nodes in the full tree (log)"); ax.set_ylabel("p(h): parameters per node (log)")
        ax.set_title(f"{TASK_LABEL[t]}: star = lowest N*p (h={best[1]}); grey curves = iso-P (N*p = const)", fontsize=7)
        ax.set_ylim(30, 4e4); ax.set_xlim(0.7, Ns[-1])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_fig(fig, "F4_tradeoff_plane", pd.DataFrame(rows), used, df[df.run_id.isin(used)], "both", "| N*p ignores the N-1 combine weights")


# ------------------------------------------------------------------ F5
def fig_F5(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    rows, used = [], []
    cm = plt.cm.plasma(np.linspace(0.05, 0.85, len(EPS_LIST)))
    for ax, t in zip(axes, TASKS):
        sub = main_A(df, t)
        used += list(sub.run_id)
        hs = sorted(set(sub.h)); pos = xpos(hs)
        for e, col in zip(EPS_LIST, cm):
            xs, ys = [], []
            for h in hs:
                v = [r["eps"][str(e)]["P"] for r in sub[sub.h == h].rec if r["eps"][str(e)] is not None]
                if len(v) == len(sub[sub.h == h]):
                    xs.append(pos[h]); ys.append(np.mean(v))
                    rows.append(dict(task=t, eps=e, h=h, P_eps=np.mean(v), n_seeds=len(v)))
            ax.plot(xs, ys, "o-", ms=2.5, c=col, label=f"eps={e}")
        ax.set_yscale("log"); ax.set_ylabel("P_eps(h): parameters at first m with train err <= eps (log)")
        set_hticks(ax, hs); ax.set_title(f"{TASK_LABEL[t]}: cost of exactness"); ax.legend(fontsize=6)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_fig(fig, "F5_cost_of_exactness", pd.DataFrame(rows), used, df[df.run_id.isin(used)], "both", "| mean over seeds")
