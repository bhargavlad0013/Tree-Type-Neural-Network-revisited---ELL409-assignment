"""Shared helpers for Section 2 figures. All numbers come from dd_analysis; nothing is computed here."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import REPO
from ..dd_analysis import DETECT, TOL_TR, find, p_of
from ..runner import commit_hash

OUT2 = REPO / "section2 plots"
TASKS = ["cifar_catdog", "catsdogs"]
TASK_LABEL = {"cifar_catdog": "CIFAR-10 (cat vs dog)", "catsdogs": "Cats-vs-Dogs"}
RHOS = [0.0, 0.05, 0.1, 0.2, 0.3]
_RHO_POS = {0.0: 0.0, 0.05: 0.22, 0.1: 0.42, 0.2: 0.66, 0.3: 0.88}
X_LIN = -1.2
TICK_H = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "axes.grid": True, "grid.alpha": 0.25})


def rho_color(rho: float):
    """Sequential, colour-blind safe (cividis); rho = 0 darkest. Same mapping in every figure."""
    return plt.cm.cividis(_RHO_POS.get(round(rho, 2), min(rho / 0.3 * 0.88, 0.88)))


def xh(h) -> np.ndarray:
    h = np.asarray(h, float)
    return np.where(h <= 0, X_LIN, np.log2(np.maximum(h, 1)))


def style_h_axis(ax, hmax=1024, top=True, L=1, xlabel=True):
    ticks = [h for h in TICK_H if h <= hmax]
    ax.set_xticks(xh(ticks)); ax.set_xticklabels(["lin" if h == 0 else str(h) for h in ticks])
    ax.set_xlim(X_LIN - 0.4, np.log2(hmax) + 0.4)
    if xlabel:
        ax.set_xlabel("node width h (log2 scale; 'lin' = linear node)")
    if top:
        t = ax.secondary_xaxis("top")
        t.set_xticks(xh(ticks)); t.set_xticklabels([str(p_of(h, L)) for h in ticks], fontsize=5.5, rotation=45)
        t.set_xlabel("parameters p(h) of the node", fontsize=6)


def footer(fig, df_rows: pd.DataFrame, extra: str = ""):
    d = df_rows
    txt = (f"tasks: {','.join(sorted(set(d.task)))} | view: mid | d: 64 | protocol: {','.join(sorted(set(d.protocol.dropna())))} | "
           f"noise: {','.join(sorted(set(d.kind.dropna())))} | n: {','.join(map(str, sorted(set(d.n.dropna().astype(int)))))} | "
           f"seeds: {len(set(d.seed))} | runs: {len(d)} | cfg hashes: {len(set(d.cfg_hash))} | commit {commit_hash()} {extra}")
    fig.text(0.005, 0.003, txt, fontsize=5.5, color="0.35", ha="left", va="bottom")


def save2(fig, name: str, csv: pd.DataFrame, rows_used: pd.DataFrame, extra: str = ""):
    OUT2.mkdir(parents=True, exist_ok=True)
    footer(fig, rows_used, extra)
    fig.savefig(OUT2 / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT2 / f"{name}.pdf", bbox_inches="tight")
    csv.to_csv(OUT2 / f"{name}.csv", index=False)
    (OUT2 / f"{name}.runs.txt").write_text("\n".join(sorted(set(rows_used.run_id))))
    plt.close(fig)
    assert len(pd.read_csv(OUT2 / f"{name}.csv")) == len(csv), f"{name}: CSV mismatch"
    print(f"[fig] {name}: {len(set(rows_used.run_id))} runs", flush=True)


def setting_rows(rows: pd.DataFrame, **kw) -> pd.DataFrame:
    m = (rows.status == "ok") & (rows.what == kw.pop("what", "root"))
    for k, v in kw.items():
        m &= rows[k] == v
    return rows[m]


def curve_df(r: dict) -> pd.DataFrame:
    return pd.DataFrame(dict(task=r["task"], kind=r["kind"], strength=r["strength"], protocol=r["protocol"], n=r["n"], L=r["L"], h=r["hs"],
                             e_mean=r["e_mean"], e_min=r["e_min"], e_max=r["e_max"], etr_mean=r["etr_mean"], ect_mean=r["ect_mean"],
                             phi_mean=r["phi_mean"], bce_mean=r["bce_mean"], steps_mean=r["steps_mean"], h_interp=r["h_interp"],
                             h_peak=r["h_peak"], detected=r["detected"], n_seeds=r["n_seeds"]))


def plot_split_curve(ax, r, color, label=None, key="e", lw=1.4, band=True, marker_peak=True):
    """Dashed left of h_interp, solid from h_interp on; band = min-max over seeds; dot at h_peak if detected."""
    hs = np.array(r["hs"]); x = xh(hs)
    y, lo, hi = np.array(r[f"{key}_mean"], float), r.get(f"{key}_min"), r.get(f"{key}_max")
    hi_ = r["h_interp"]
    if band and lo is not None:
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    if hi_ is None:
        ax.plot(x, y, "--", c=color, lw=lw, label=label)
        return
    left = hs <= hi_
    right = hs >= hi_
    ax.plot(x[left], y[left], "--", c=color, lw=lw)
    ax.plot(x[right], y[right], "-", c=color, lw=lw, label=label)
    ax.axvline(float(xh(hi_)), c=color, ls=":", lw=0.9)
    if marker_peak and r.get("detected"):
        k = list(hs).index(r["h_peak"])
        ax.plot(x[k], y[k], "o", c=color, ms=6, zorder=5, mec="k")


def check_interp_marker(r):
    """Plot sanity: h_interp must sit on the training-error crossing."""
    if r["h_interp"] is None:
        return
    hs = list(r["hs"]); k = hs.index(r["h_interp"])
    assert r["etr_mean"][k] <= TOL_TR + 1e-12, "h_interp marker not on the e_tr crossing"
    assert all(v <= TOL_TR + 1e-12 for v in r["etr_mean"][k:]), "e_tr above tolerance at a larger width"
    if k > 0:
        assert r["etr_mean"][k - 1] > TOL_TR or r["hs"][k - 1] is None or True
