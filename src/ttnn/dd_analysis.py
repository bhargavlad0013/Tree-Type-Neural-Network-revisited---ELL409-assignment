"""Pre-registered Section 2 analysis (spec section 7). The ONLY place that computes h_interp, peaks,
detection and bootstrap CIs; figures and tables call it."""
from __future__ import annotations

import json
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .ddroot import DD_DIR
from .size import p_formula

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning)
TOL_TR = 0.001          # h_interp: seed-mean training error <= 0.001 for all larger widths
DETECT = 0.005          # bootstrap lower bound of d_up and d_down must exceed this
B_DEFAULT = 2000
D_FEAT = 64
Q = ("h_interp", "p_interp", "p_ratio", "h_peak", "e_peak", "d_up", "d_down", "e_classical", "e_modern", "G", "e_r4", "e_hmax")
H_VALUED = ("h_interp", "p_interp", "p_ratio", "h_peak")
KEYS = ["task", "kind", "strength", "protocol", "n", "L"]


# ------------------------------------------------------------------ loading
def load_rows(root: Path | None = None) -> pd.DataFrame:
    """One row per run file (all statuses kept: failed / timeout rows stay visible)."""
    rows = []
    for f in sorted((root or DD_DIR).glob("*.json")):
        r = json.loads(f.read_text())
        # L = the SWEPT depth (cfg.node.n_hidden); the h = 0 linear node belongs to the L=1 curve (left edge)
        rows.append(dict(run_id=r["run_id"], status=r["status"], error=r.get("error"), L_swept=r["cfg"]["node"]["n_hidden"],
                         **{k: r.get(k) for k in ("task", "kind", "strength", "protocol", "n", "what", "h", "seed", "k", "e_tr", "e_ct", "phi",
                                                  "e_val", "e_test", "e_H", "bce_H", "steps_used", "hit_step_cap", "p_node", "wall_s", "N", "D", "P",
                                                  "fallback_share", "unresolved", "pure", "e_R_root", "mode", "n_val", "n_test", "cfg_hash")},
                         ckpt=r.get("checkpoints"), class_flip=r.get("class_flip")))
        if r["status"] != "ok":
            rows[-1].update(task=r["cfg"]["task"]["name"], kind=r["cfg"]["dd"]["kind"], strength=r["cfg"]["dd"]["strength"],
                            protocol=r["cfg"]["dd"]["protocol"], n=r["cfg"]["dd"]["n"], what=r["cfg"]["dd"]["what"], seed=r["cfg"]["seed"])
    df = pd.DataFrame(rows).rename(columns={"L_swept": "L"})
    return df


# ------------------------------------------------------------------ core statistics
def p_of(h: int, L: int) -> int:
    return p_formula(D_FEAT, int(h), 0 if h == 0 else int(L))


def interp_threshold(hs: np.ndarray, etr_bar: np.ndarray, tol: float = TOL_TR):
    """Smallest grid width h such that etr_bar(h') <= tol for EVERY grid width h' >= h; None if none."""
    ok = np.nan_to_num(etr_bar, nan=1.0) <= tol
    i = len(hs)
    while i > 0 and ok[i - 1]:
        i -= 1
    return None if i == len(hs) else int(hs[i])


def stats(hs: np.ndarray, etr_bar: np.ndarray, e: np.ndarray, L: int, n: int) -> dict:
    """All section 3.5 / 3.6 quantities for ONE curve (seed-mean arrays on the grid hs)."""
    hi = interp_threshold(hs, etr_bar)
    out = {q: np.nan for q in Q}
    out["detected_point"] = False
    if hi is None:
        out["h_interp"] = None
        return out
    out["h_interp"] = hi
    out["p_interp"] = p_of(hi, L)
    out["p_ratio"] = out["p_interp"] / n
    W = np.where((hs >= hi / 4) & (hs <= 4 * hi))[0]
    ip = int(W[np.argmax(e[W])])                                    # first max => smaller h on ties
    out["h_peak"], out["e_peak"] = int(hs[ip]), float(e[ip])
    out["d_up"] = float(e[ip] - e[:ip].min()) if ip > 0 else 0.0
    out["d_down"] = float(e[ip] - e[ip + 1:].min()) if ip < len(hs) - 1 else 0.0
    cls, mod = e[hs < hi], e[hs >= hi]
    out["e_classical"] = float(cls.min()) if len(cls) else np.nan
    out["e_modern"] = float(mod.min())
    out["G"] = out["e_classical"] - out["e_modern"]
    out["e_r4"] = float(e[int(np.argmin(np.abs(hs - 4 * hi)))])
    out["e_hmax"] = float(e[-1])
    return out


def _pivot(df: pd.DataFrame, col: str):
    pv = df.pivot_table(index="seed", columns="h", values=col, aggfunc="mean", dropna=False)
    return pv.index.values, pv.columns.values.astype(int), pv.values


def bootstrap(hs, etr, e, L, n, rng, B=B_DEFAULT) -> dict:
    """etr, e: arrays (S, H) of per-seed curves. Returns {q: (lo, hi)} and the number of None-resamples."""
    S = etr.shape[0]
    idx = rng.integers(0, S, size=(B, S))
    vals = {q: np.full(B, np.nan) for q in Q}
    n_none = 0
    for b in range(B):
        s = stats(hs, np.nanmean(etr[idx[b]], 0), np.nanmean(e[idx[b]], 0), L, n)
        if s["h_interp"] is None:
            n_none += 1
            vals["d_up"][b] = vals["d_down"][b] = 0.0          # counts as "not detected"
            continue
        for q in Q:
            vals[q][b] = s[q]
    ci = {q: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if np.isfinite(v).any() else (np.nan, np.nan)
          for q, v in vals.items()}
    return dict(ci=ci, n_none=n_none, B=B)


def analyse_setting(df: pd.DataFrame, B: int = B_DEFAULT, metric: str = "e_H") -> dict:
    """df = all ok rows of ONE setting (task, kind, strength, protocol, n, L), any seeds, any grid."""
    key = {k: df[k].iloc[0] for k in KEYS}
    for k in KEYS:
        assert df[k].nunique() == 1, f"mixed settings in analyse_setting: {k}"
    seeds, hs, E = _pivot(df, metric)
    _, _, ETR = _pivot(df, "e_tr")
    L = int(key["L"] or 1)
    n = int(key["n"])
    res = dict(key, n_seeds=len(seeds), seeds=[int(s) for s in seeds], hs=[int(h) for h in hs])
    s = stats(hs, np.nanmean(ETR, 0), np.nanmean(E, 0), L, n)
    res.update(s)
    for name, col in (("etr", "e_tr"), ("ect", "e_ct"), ("phi", "phi"), ("e", metric), ("bce", "bce_H"), ("steps", "steps_used")):
        _, _, M = _pivot(df, col)
        with np.errstate(all="ignore"):
            res[f"{name}_mean"] = np.nanmean(M, 0).tolist()
            res[f"{name}_min"] = np.nanmin(M, 0).tolist() if not np.all(np.isnan(M)) else None
            res[f"{name}_max"] = np.nanmax(M, 0).tolist() if not np.all(np.isnan(M)) else None
    if len(seeds) >= 2 and s["h_interp"] is not None:
        rng = np.random.default_rng(zlib.crc32(f"boot|{key['task']}|{key['kind']}|{key['strength']}|{key['protocol']}|{key['n']}|{key['L']}".encode()))
        bs = bootstrap(hs, ETR, E, L, n, rng, B)
        res["ci"], res["n_boot_none"] = bs["ci"], bs["n_none"]
        res["detected"] = bool(bs["ci"]["d_up"][0] > DETECT and bs["ci"]["d_down"][0] > DETECT)
    else:
        res["ci"], res["n_boot_none"] = {q: (np.nan, np.nan) for q in Q}, None
        res["detected"] = False
    res["hit_cap_frac"] = float(df["hit_step_cap"].astype(float).mean()) if "hit_step_cap" in df else None
    return res


def analyse_all(rows: pd.DataFrame, B: int = B_DEFAULT) -> list[dict]:
    ok = rows[(rows.status == "ok") & (rows.what == "root")]
    out = []
    for _, g in ok.groupby(KEYS, dropna=False):
        out.append(analyse_setting(g, B))
    return out


def find(results: list[dict], **kw):
    m = [r for r in results if all(r[k] == v for k, v in kw.items())]
    assert len(m) <= 1, f"ambiguous setting {kw}"
    return m[0] if m else None


# ------------------------------------------------------------------ trees vs root (section 7.6)
def tree_vs_root(rows: pd.DataFrame, B: int = B_DEFAULT) -> pd.DataFrame:
    ok = rows[rows.status == "ok"]
    T = ok[(ok.what == "tree")]
    R = ok[(ok.what == "root") & (ok.kind == "flip_uniform") & (ok.protocol == "P1") & (ok.n == 5000) & (ok.L == 1)]
    out = []
    for (task, rho, h), g in T.groupby(["task", "strength", "h"]):
        r = R[(R.task == task) & (R.strength == rho)]
        paired = []
        for _, row in g.iterrows():
            e_r = r[(r.h == h) & (r.seed == row.seed)].e_H
            e_r256 = r[(r.h == 256) & (r.seed == row.seed)].e_H
            if len(e_r) == 1 and len(e_r256) == 1:
                paired.append((row.e_H, e_r.iloc[0], e_r256.iloc[0]))
        if not paired:
            continue
        a = np.array(paired)
        rng = np.random.default_rng(zlib.crc32(f"boot|tree|{task}|{rho}|{h}".encode()))
        idx = rng.integers(0, len(a), size=(B, len(a)))
        gap = (a[:, 0] - a[:, 1])[idx].mean(1)
        gap256 = (a[:, 0] - a[:, 2])[idx].mean(1)
        out.append(dict(task=task, strength=rho, h=int(h), n_seeds=len(a), e_T=a[:, 0].mean(), e_R=a[:, 1].mean(), e_R256=a[:, 2].mean(),
                        gap=(a[:, 0] - a[:, 1]).mean(), gap_lo=np.percentile(gap, 2.5), gap_hi=np.percentile(gap, 97.5),
                        gap256=(a[:, 0] - a[:, 2]).mean(), gap256_lo=np.percentile(gap256, 2.5), gap256_hi=np.percentile(gap256, 97.5)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ n-scaling (section 7.7)
def n_scaling(rows: pd.DataFrame, task: str, B: int = B_DEFAULT, ns=(1250, 2500, 5000)) -> dict:
    ok = rows[(rows.status == "ok") & (rows.what == "root") & (rows.task == task) & (rows.kind == "flip_uniform") &
              (rows.protocol == "P1") & (rows.strength == 0.2) & (rows.L == 1)]
    per_n, arr = {}, {}
    for n in ns:
        g = ok[ok.n == n]
        if g.empty:
            return {}
        seeds, hs, E = _pivot(g, "e_H")
        _, _, ETR = _pivot(g, "e_tr")
        per_n[n] = stats(hs, np.nanmean(ETR, 0), np.nanmean(E, 0), 1, n)
        arr[n] = (seeds, hs, ETR, E)
    xs = np.log2(list(ns))

    def slope(hint):
        if any(h is None for h in hint):
            return np.nan
        return float(np.polyfit(xs, np.log2(hint), 1)[0])

    res = dict(task=task, ns=list(ns), h_interp=[per_n[n]["h_interp"] for n in ns], h_peak=[per_n[n]["h_peak"] for n in ns],
               slope=slope([per_n[n]["h_interp"] for n in ns]))
    common = sorted(set.intersection(*[set(arr[n][0].tolist()) for n in ns]))
    rng = np.random.default_rng(zlib.crc32(f"boot|nscale|{task}".encode()))
    sl, hp = [], []
    for _ in range(B):
        pick = rng.choice(common, size=len(common), replace=True)
        hint, hpk = [], []
        for n in ns:
            seeds, hs, ETR, E = arr[n]
            ix = [list(seeds).index(s) for s in pick]
            st = stats(hs, np.nanmean(ETR[ix], 0), np.nanmean(E[ix], 0), 1, n)
            hint.append(st["h_interp"]); hpk.append(st["h_peak"])
        sl.append(slope(hint)); hp.append(hpk)
    sl = np.array(sl, float)
    res["slope_ci"] = (float(np.nanpercentile(sl, 2.5)), float(np.nanpercentile(sl, 97.5)))
    res["n_boot_none"] = int(np.isnan(sl).sum())
    return res
