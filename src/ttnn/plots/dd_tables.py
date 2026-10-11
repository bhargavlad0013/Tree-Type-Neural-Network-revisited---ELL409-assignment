"""Tables D1-D4 and facts_dd.json (Section 2). Numbers come from dd_analysis only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..dd_analysis import DETECT, find, n_scaling, tree_vs_root
from .dd_common import OUT2, TASKS, setting_rows


def _setting_row(r: dict) -> dict:
    ci = lambda q: (r["ci"][q][0], r["ci"][q][1])
    out = dict(task=r["task"], kind=r["kind"], strength=r["strength"], protocol=r["protocol"], n=r["n"], L=r["L"], n_seeds=r["n_seeds"],
               h_interp=r["h_interp"], p_ratio=r["p_ratio"], h_peak=r["h_peak"], e_peak=r["e_peak"], e_classical=r["e_classical"],
               e_modern=r["e_modern"], G=r["G"], d_up=r["d_up"], d_down=r["d_down"], detected=r["detected"], e_r4=r["e_r4"], e_hmax=r["e_hmax"],
               n_boot_none=r["n_boot_none"], hit_cap_frac=r["hit_cap_frac"])
    for q in ("h_interp", "p_ratio", "h_peak", "d_up", "d_down", "G", "e_classical", "e_modern"):
        out[f"{q}_lo"], out[f"{q}_hi"] = ci(q)
    return out


def write_table(df: pd.DataFrame, name: str):
    OUT2.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT2 / f"{name}.csv", index=False)
    (OUT2 / f"{name}.tex").write_text(df.to_latex(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"[table] {name} ({len(df)} rows)", flush=True)


def table_D1(R):
    rows = [_setting_row(r) for r in R if r["kind"] == "flip_uniform" and r["L"] == 1 and r["n"] == 5000]
    df = pd.DataFrame(rows).sort_values(["task", "protocol", "strength"])
    write_table(df, "table_D1_settings")
    return df


def table_D2(rows):
    out = []
    for t in TASKS:
        ns = n_scaling(rows, t)
        for n, hi, hp in zip(ns["ns"], ns["h_interp"], ns["h_peak"]):
            out.append(dict(task=t, n=n, h_interp=hi, h_peak=hp, slope=ns["slope"], slope_lo=ns["slope_ci"][0], slope_hi=ns["slope_ci"][1], n_boot_none=ns["n_boot_none"]))
    df = pd.DataFrame(out); write_table(df, "table_D2_n_scaling"); return df


def table_D3(rows, tvr):
    ok = rows[(rows.status == "ok") & (rows.what == "tree")]
    R1 = rows[(rows.status == "ok") & (rows.what == "root") & (rows.kind == "flip_uniform") & (rows.protocol == "P1") & (rows.n == 5000) & (rows.L == 1)]
    out = []
    for (t, rho, h), g in ok.groupby(["task", "strength", "h"]):
        r1 = R1[(R1.task == t) & (R1.strength == rho) & (R1.h == h) & (R1.seed.isin(g.seed))]
        out.append(dict(task=t, rho=rho, h=h, n_seeds=len(g), N=g.N.mean(), D=g.D.mean(), P_star=g.P.mean(), fallback_share=g.fallback_share.mean(),
                        unresolved=int(g.unresolved.sum()), pure=bool(g.pure.all()), e_T=g.e_H.mean(), e_R_m1_of_tree=g.e_R_root.mean(),
                        e_R_DDR1=r1.e_H.mean(), phi_T=g.phi.mean(), wall_s=g.wall_s.mean()))
    df = pd.DataFrame(out)
    write_table(df, "table_D3_trees")
    if len(tvr):
        write_table(tvr, "table_D3b_tree_minus_root")
    return df


def table_D4(R):
    rows = [_setting_row(r) for r in R if not (r["kind"] == "flip_uniform" and r["L"] == 1 and r["n"] == 5000)]
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values(["task", "kind", "L", "n", "strength"])
    write_table(df, "table_D4_tier2_and_n_settings")
    return df


def facts(rows, R, tvr, d1):
    """Every number the text will quote, each with run ids; and the pre-registered predictions H1-H7 evaluated."""
    ids = lambda **kw: sorted(setting_rows(rows, **kw).run_id)
    f = {"predictions": {}, "settings": {}}
    for _, r in d1.iterrows():
        key = f"{r.task}|{r.protocol}|rho={r.strength}"
        f["settings"][key] = {k: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v)) for k, v in r.items()}
        f["settings"][key]["run_ids"] = ids(task=r.task, kind="flip_uniform", strength=r.strength, protocol=r.protocol, n=5000, L=1)
    P = lambda t, rho, p="P1": d1[(d1.task == t) & (d1.strength == rho) & (d1.protocol == p)].iloc[0]
    # H1
    h1 = {}
    for t in TASKS:
        a, b = P(t, 0.0), P(t, 0.3)
        h1[t] = dict(h_interp_rho0=a.h_interp, p_ratio_rho0=a.p_ratio, in_24_40=bool(24 <= a.h_interp <= 40) if a.h_interp == a.h_interp else None,
                     h_interp_rho30=b.h_interp, ratio_30_over_0=(b.h_interp / a.h_interp) if (a.h_interp and b.h_interp == b.h_interp) else None)
    f["predictions"]["H1"] = h1
    # H2
    f["predictions"]["H2"] = {t: {str(r): float(P(t, r).d_up) for r in (0.0, 0.05, 0.1, 0.2, 0.3)} for t in TASKS}
    f["predictions"]["H2_monotone_nondecreasing"] = {t: bool(all(np.diff([P(t, r).d_up for r in (0.0, 0.05, 0.1, 0.2, 0.3)]) >= -1e-12)) for t in TASKS}
    # H3
    det = d1[d1.detected == True]
    f["predictions"]["H3"] = dict(n_detected=int(len(det)),
                                 within_octave=[bool(0.5 <= r.h_peak / r.h_interp <= 2) for _, r in det.iterrows()],
                                 settings=[f"{r.task}|{r.protocol}|rho={r.strength}" for _, r in det.iterrows()])
    # H4
    f["predictions"]["H4"] = {t: {str(rho): dict(d_down_P1=float(P(t, rho, "P1").d_down), d_down_P2=float(P(t, rho, "P2").d_down),
                                                   detected_P1=bool(P(t, rho, "P1").detected), detected_P2=bool(P(t, rho, "P2").detected))
                                  for rho in (0.0, 0.1, 0.2)} for t in TASKS}
    # H5
    f["predictions"]["H5"] = {}
    for t in TASKS:
        ns = n_scaling(rows, t)
        f["predictions"]["H5"][t] = dict(h_interp=ns["h_interp"], h_peak=ns["h_peak"], slope=ns["slope"], slope_ci=list(ns["slope_ci"]), within_025_of_1=bool(abs(ns["slope"] - 1) <= 0.25))
    # H6
    if len(tvr):
        h6 = {}
        for t in TASKS:
            for rho in (0.0, 0.1, 0.2):
                hi = P(t, rho).h_interp
                sub = tvr[(tvr.task == t) & (tvr.strength == rho)]
                below = sub[sub.h < hi]
                h6[f"{t}|rho={rho}"] = dict(h_interp=hi, gap_vs_R256_below_interp={int(h): dict(gap256=float(g), lo=float(lo), hi=float(hh)) for h, g, lo, hh in
                                                                                  zip(below.h, below.gap256, below.gap256_lo, below.gap256_hi)},
                                            gap_vs_same_width_below_interp={int(h): dict(gap=float(g), lo=float(lo), hi=float(hh)) for h, g, lo, hh in
                                                                            zip(below.h, below.gap, below.gap_lo, below.gap_hi)})
        f["predictions"]["H6"] = h6
    # H7
    f["predictions"]["H7"] = {t: dict(P1=dict(detected=bool(P(t, 0.0, "P1").detected), d_up=float(P(t, 0.0, "P1").d_up), d_down=float(P(t, 0.0, "P1").d_down)),
                                      P2=dict(detected=bool(P(t, 0.0, "P2").detected), d_up=float(P(t, 0.0, "P2").d_up), d_down=float(P(t, 0.0, "P2").d_down))) for t in TASKS}
    f["detection_rule"] = f"detected iff 95% bootstrap lower bound of both d_up and d_down > {DETECT} (pre-registered)"
    f["n_failed_runs"] = int((rows.status != "ok").sum())
    (OUT2 / "facts_dd.json").write_text(json.dumps(f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("[facts] facts_dd.json written")
    return f
