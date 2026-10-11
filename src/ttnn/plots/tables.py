"""Tables T1-T7, convergence audit, facts.json."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import OUT, TASKS, WIDTHS, h_mono, main_A, p_root, write_table
from .forest_figs import CLASSES, forest_df

MS = lambda x: (float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"))


def _row(g: pd.DataFrame) -> dict:
    out = {"n_seeds": len(g)}
    for k in ("N", "D", "P", "fallback_share"):
        out[f"{k}_mean"], out[f"{k}_std"] = MS(list(g[k]))
    return out


def T1(df):
    rows = []
    for t in TASKS:
        for mode in ("faithful", "pruned"):
            g = df[(df.task == t) & (df.view == "mid") & (df.d == 64) & (df.h == 0) & (df["mode"] == mode) & (df.steps_mult == 1)]
            if g.empty:
                continue
            r = {"task": t, "mode": mode, "n_seeds": len(g)}
            for k in ("N", "D", "P", "fallback_share"):
                r[k], r[k + "_std"] = MS(list(g[k]))
            for k, f in (("wA_mean", "wA_mean"), ("wA_max", "wA_max"), ("wB_mean", "wB_mean"), ("wB_max", "wB_max")):
                r[k] = float(np.mean([x["rec"][f] for _, x in g.iterrows() if x["rec"][f] is not None]))
            for s in ("train", "val", "test"):
                r[f"acc_{s}"], r[f"acc_{s}_std"] = MS([x["acc"][s] for x in g.rec])
            rows.append(r)
    write_table(pd.DataFrame(rows), "T1_baseline_tree")


def T2(df):
    rows = []
    for t in TASKS:
        sub = main_A(df, t)
        hm, _ = h_mono(sub)
        for h in sorted(set(sub.h)):
            g = sub[sub.h == h]
            rows.append(dict(task=t, h=h, **_row(g), n_unresolved=int((g.unresolved > 0).sum()), h_mono=hm,
                             val_err=np.mean([r["final"]["val"] for r in g.rec]), test_err=np.mean([r["final"]["test"] for r in g.rec])))
    write_table(pd.DataFrame(rows), "T2_per_width")


def T3(df):
    rows = []
    for t in TASKS:
        for view in ("low", "mid", "sem"):
            g = df[(df.task == t) & (df.view == view) & (df.d == 64) & (df["mode"] == "faithful") & (df.steps_mult == 1) & df.interpolated & ((df.L == 1) | (df.h == 0))]
            if g.empty:
                continue
            hh = g.groupby("h").P.mean()
            r0 = g.iloc[0].rec["size_trunk"]
            rows.append(dict(task=t, view=view, min_tree_P=hh.min(), argmin_h=int(hh.idxmin()), trunk_resnet=r0["resnet"], trunk_pca=r0["pca"],
                             P_trunk=r0["total"], trunk_over_tree=r0["total"] / hh.min(), scaler_mean_vectors=r0["scaler_and_mean_vectors"]))
    write_table(pd.DataFrame(rows), "T3_size_budget_tree_vs_trunk")


def T4(df):
    rows = []
    for t in TASKS:
        for h in (0, 2, 8, 32):
            for mode in ("faithful", "pruned"):
                g = df[(df.task == t) & (df.view == "mid") & (df.d == 64) & (df.h == h) & (df["mode"] == mode) & (df.steps_mult == 1) & ((df.L == 1) | (df.h == 0))]
                if g.empty:
                    continue
                rows.append(dict(task=t, h=h, mode=mode, **_row(g), val_err=np.mean([r["final"]["val"] for r in g.rec]), test_err=np.mean([r["final"]["test"] for r in g.rec])))
    write_table(pd.DataFrame(rows), "T4_pruning_ablation")


def T5(df):
    rows = []
    for t in TASKS:
        for h in (4, 16, 64):
            for mult in (1, 4):
                g = df[(df.task == t) & (df.view == "mid") & (df.d == 64) & (df.h == h) & (df.L == 1) & (df["mode"] == "faithful") & (df.steps_mult == mult) & (df.seed == 0)]
                if g.empty:
                    continue
                r = g.iloc[0]
                rows.append(dict(task=t, h=h, steps_mult=mult, N=r.N, P_star=r.P, hit_step_cap_share=r.hit_cap_frac, D=r.D, fallback_share=r.fallback_share,
                                 val_err=r.rec["final"]["val"]))
    write_table(pd.DataFrame(rows), "T5_optimisation_budget")


def T6(df):
    for t in TASKS:
        g = main_A(df, t)
        g = g[(g.h == 0) & (g.seed == 0)]
        pd.DataFrame(g.iloc[0].rec["nodes"]).to_csv(OUT / f"T6_nodes_h0_{t}.csv", index=False)
    f = forest_df(df)
    f = f[(f.h == 0) & (f.seed == 0)]
    pd.DataFrame(f.iloc[0].rec["nodes"]).to_csv(OUT / "T6_nodes_h0_cifar10_forest.csv", index=False)
    print("[table] T6 node tables written")


def T7(df):
    sub = forest_df(df)
    rows = []
    for h in sorted(set(sub.h)):
        g = sub[sub.h == h]
        Nk = np.mean([[pc["N"] for pc in r["per_class"]] for r in g.rec], axis=0)
        r = dict(h=h, **_row(g), per_class_N="; ".join(f"{c}:{n:.0f}" for c, n in zip(CLASSES, Nk)))
        for s in ("train", "val", "test"):
            r[f"acc_{s}"], r[f"acc_{s}_std"] = MS([x["acc"][s] for x in g.rec])
        r["N_total_mean"], r["N_total_std"] = r.pop("N_mean"), r.pop("N_std")
        rows.append(r)
    write_table(pd.DataFrame(rows), "T7_forest_summary")


def convergence_audit(df):
    """Spec test 10: fraction of nodes with hit_step_cap at each (task, h, L); flag > 5%."""
    g = df[(df["mode"] == "faithful") & (df.view == "mid") & (df.d == 64)].groupby(["task", "L", "h", "steps_mult"]).hit_cap_frac.agg(["mean", "max"]).reset_index()
    g["flag_gt_5pct"] = g["mean"] > 0.05
    write_table(g, "convergence_audit")
    bad = g[g.flag_gt_5pct]
    print(f"[audit] {len(bad)} of {len(g)} (task,L,h,mult) cells have > 5% of nodes at the step budget with errors")
    return g


def facts(df):
    f = {}
    for t in TASKS:
        sub = main_A(df, t)
        full = sub[sub.interpolated]
        base = sub[sub.h == 0]
        hs = full.groupby("h").P.mean()
        hm, per = h_mono(sub)
        f[t] = dict(
            baseline_h0=dict(N=float(base.N.mean()), D=float(base.D.mean()), P=float(base.P.mean()), runs=list(base.run_id)),
            h_mono=dict(value=hm, per_seed=per),
            argmin_P_star=dict(h=int(hs.idxmin()), P=float(hs.min()), N=float(full[full.h == hs.idxmin()].N.mean()),
                               runs=list(full[full.h == hs.idxmin()].run_id)),
            ratio_Pstar_h0_over_min=float(hs.loc[0] / hs.min()) if 0 in hs.index else None,
            n_unresolved_runs=int((sub.unresolved > 0).sum()),
            P_star_by_h={int(h): float(v) for h, v in hs.items()})
    fo = forest_df(df)
    if len(fo):
        hs = fo.groupby("h").P.mean()
        f["cifar10_forest"] = dict(h0=dict(P=float(hs.loc[0]), N=float(fo[fo.h == 0].N.mean()), runs=list(fo[fo.h == 0].run_id)),
                                   argmin=dict(h=int(hs.idxmin()), P=float(hs.min()), runs=list(fo[fo.h == hs.idxmin()].run_id)),
                                   val_acc_by_h={int(h): float(np.mean([r["acc"]["val"] for r in fo[fo.h == h].rec])) for h in hs.index})
    (OUT / "facts.json").write_text(json.dumps(f, indent=1))
    print("[facts] written")
