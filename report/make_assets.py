"""Regenerates every figure (figs/*.pdf|png), table fragment (tables/*.tex) and in-text number
(numbers.tex) of the report from saved results. Nothing is retrained except the two reference
baselines of Sec. 2.3 of the cleanup spec (logistic / softmax regression on the same 5000 x 64
features).  Run:  py -3.13 report/make_assets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
S1, S2, S3 = HERE / "data" / "section1", HERE / "data" / "section2", HERE / "data" / "section3"   # CSV/JSON behind the figures
RUNS = REPO / "results" / "runs"
FIG, TAB = HERE / "figs", HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

TASKS = ["cifar_catdog", "catsdogs"]                        # CIFAR-10 left, Cats-vs-Dogs right
TLAB = {"cifar_catdog": "CIFAR-10 (cat vs dog)", "catsdogs": "Cats-vs-Dogs"}
RHO_COL = {0.0: "#0072B2", 0.1: "#009E73", 0.2: "#E69F00", 0.3: "#D55E00"}   # Okabe-Ito, same everywhere
A_COL, B_COL = "#009E73", "#D55E00"
WTICKS = [0, 1, 4, 16, 32, 64, 256, 1024]

NUM: dict[str, str] = {}


def num(name: str, value: str) -> None:
    assert name.isalpha(), name
    NUM[name] = str(value)


def f3(x: float) -> str:
    return f"{x:.3f}"


def fi(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", "{,}")


def xpos(h):
    h = np.asarray(h, dtype=float)
    return np.where(h <= 0, -1.0, np.log2(np.maximum(h, 1)))


def width_axis(ax, ticks=WTICKS, label=True):
    ax.set_xticks(xpos(ticks))
    ax.set_xticklabels(["lin" if t == 0 else str(t) for t in ticks])
    if label:
        ax.set_xlabel("node width $h$")


def save(fig, name: str):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print(f"[fig] {name}", flush=True)


def write_tab(name: str, body: str):
    (TAB / f"{name}.tex").write_text(body + "\n", encoding="utf-8")
    print(f"[tab] {name}", flush=True)


def rd(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


# =====================================================================  data
T2 = rd(S1 / "T2_per_width.csv")
F3 = rd(S1 / "F3_anatomy_of_Pstar.csv")
F2 = rd(S1 / "F2_size_map_width_depth.csv")
F5 = rd(S1 / "F5_cost_of_exactness.csv")
F7 = rd(S1 / "F7_views.csv")
T3 = rd(S1 / "T3_size_budget_tree_vs_trunk.csv")
T7F = rd(S1 / "T7_forest_summary.csv")
D1 = rd(S2 / "D1_model_wise_curves.csv")
D3 = rd(S2 / "D3_memorisation_diagnostics.csv")
D6 = rd(S2 / "D6_tree_vs_root.csv")
TD1 = rd(S2 / "table_D1_settings.csv")
TD2 = rd(S2 / "table_D2_n_scaling.csv")
TD3 = rd(S2 / "table_D3_trees.csv")
TD3B = rd(S2 / "table_D3b_tree_minus_root.csv")
R13 = rd(S3 / "R13_stability_across_double_descent.csv")
RT1 = rd(S3 / "RT1_zoo.csv")
RT3 = rd(S3 / "RT3_sanity_scores.csv")
RT4 = rd(S3 / "RT4_map_statistics.csv")
RT5B = rd(S3 / "RT5b_interventions.csv")
RT10A = rd(S3 / "RT10a_method_agreement.csv")
FACTS_RF = json.loads((S3 / "facts_rf.json").read_text())


DERIVED = HERE / "data" / "derived"


def run_summaries() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run summaries of results/runs (root-alone curves of the linear tree; one point per interpolating run).
    Recomputed when results/runs is present, otherwise read from report/data/derived (so the report builds without results/)."""
    f_root, f_pts = DERIVED / "root_alone.csv", DERIVED / "run_points.csv"
    if RUNS.exists():
        root, pts = [], []
        for f in RUNS.glob("*.json"):
            d = json.loads(f.read_text())
            cfg = d["cfg"]
            t = cfg["task"]["name"]
            if t not in TASKS or cfg["tree"]["mode"] != "faithful" or cfg["node"].get("steps_mult", 1) != 1 or d.get("status") != "ok" or cfg["views"]["d"] != 64:
                continue
            w = cfg["node"]["width"]; L = 0 if w == 0 else cfg["node"]["n_hidden"]
            view = cfg["views"]["view"]
            pts.append(dict(task=t, view=view, h=w, L=L, seed=cfg["seed"], P=d["P"], val=d["final"]["val"], interpolated=bool(d["interpolated"])))
            if view == "mid" and w == 0:
                c = d["curves"]
                root.append(dict(task=t, seed=cfg["seed"], train1=c["train"][0], train2=c["train"][1], train16=c["train"][15], val1=c["val"][0], test1=c["test"][0]))
        DERIVED.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(root).sort_values(["task", "seed"]).to_csv(f_root, index=False)
        pd.DataFrame(pts).sort_values(["task", "view", "h", "L", "seed"]).to_csv(f_pts, index=False)
    return pd.read_csv(f_root), pd.read_csv(f_pts)


ROOT_ALONE, RUN_POINTS = run_summaries()


def d1_main() -> pd.DataFrame:
    d = TD1[(TD1.kind == "flip_uniform") & (TD1.n == 5000)]
    return d


# =====================================================================  reference baselines (the only new computation)
def baselines() -> dict:
    from sklearn.linear_model import LogisticRegression

    from ttnn.config import load_config
    from ttnn.runner import get_data

    out = {}
    for t in ["cifar_catdog", "catsdogs", "cifar10"]:
        cfg = load_config(overrides={"task.name": t})
        task, views = get_data(cfg)
        X = {"tr": views.train["mid"][:, :64].numpy(), "va": views.val["mid"][:, :64].numpy(), "te": views.test["mid"][:, :64].numpy()}
        y = {"tr": task.y_train.numpy(), "va": task.y_val.numpy(), "te": task.y_test.numpy()}
        m = LogisticRegression(C=1.0, max_iter=1000).fit(X["tr"], y["tr"])
        out[t] = {k: float(m.score(X[k], y[k])) for k in X}                   # accuracy
        out[t]["n_params"] = int(m.coef_.size + m.intercept_.size)
    return out


BASE = None
cache_json = HERE / "baselines.json"
if cache_json.exists():
    BASE = json.loads(cache_json.read_text())
else:
    BASE = baselines()
    cache_json.write_text(json.dumps(BASE, indent=1))


# =====================================================================  tables
def table_T1():
    """Baseline linear tree, linear root alone, logistic regression. Accuracies; train as percent."""
    rows = []
    t1 = rd(S1 / "T1_baseline_tree.csv")
    t1 = t1[t1["mode"] == "faithful"].set_index("task")
    root = {}
    for t in TASKS:
        q = ROOT_ALONE[ROOT_ALONE.task == t]
        assert len(q) == 3, (t, len(q))
        root[t] = 1 - q[["train1", "val1", "test1"]].mean().values
    for t in TASKS:
        num(f"baseN{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", fi(t1.loc[t, "N"]))
        num(f"baseP{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", fi(t1.loc[t, "P"]))
        num(f"baseTest{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", f3(t1.loc[t, "acc_test"]))
        num(f"baseVal{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", f3(t1.loc[t, "acc_val"]))
        num(f"rootTest{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", f3(root[t][2]))
        num(f"rootVal{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", f3(root[t][1]))
        num(f"rootTrain{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", f3(root[t][0]))
        num(f"lrVal{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", f3(BASE[t]["va"]))
        num(f"lrTest{'Cifar' if t == 'cifar_catdog' else 'Cvd'}", f3(BASE[t]["te"]))

    def cells(t, kind):
        if kind == "tree":
            r = t1.loc[t]
            return [fi(r["N"]), fi(r["P"]), "100", f3(r["acc_val"]), f3(r["acc_test"])]
        if kind == "root":
            return ["1", "65", f"{100 * root[t][0]:.1f}", f3(root[t][1]), f3(root[t][2])]
        b = BASE[t]
        return ["1", "65", f"{100 * b['tr']:.1f}", f3(b["va"]), f3(b["te"])]

    lines = [r"\begin{tabular}{@{}l rrrrr rrrrr@{}}", r"\toprule",
             r" & \multicolumn{5}{c}{CIFAR-10 (cat vs dog)} & \multicolumn{5}{c}{Cats-vs-Dogs}\\",
             r"\cmidrule(r){2-6}\cmidrule(l){7-11}",
             r"model & $N$ & $P$ & train \% & val & test & $N$ & $P$ & train \% & val & test\\", r"\midrule"]
    for lab, kind in [("linear-node tree (exact)", "tree"), ("linear root alone", "root"), ("logistic regression", "lr")]:
        lines.append(lab + " & " + " & ".join(cells("cifar_catdog", kind) + cells("catsdogs", kind)) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("T1_baseline", "\n".join(lines))
    # truncation numbers (mean over 3 seeds)
    for t in TASKS:
        tr = ROOT_ALONE[ROOT_ALONE.task == t][["train1", "train2", "train16"]].mean().values
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        num(f"truncOne{k}", f3(tr[0])); num(f"truncTwo{k}", f3(tr[1])); num(f"truncSixteen{k}", f3(tr[2]))


def table_T2():
    sel = [0, 4, 8, 16, 24, 32, 64, 256]
    lines = [r"\begin{tabular}{@{}r rrrr rrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{CIFAR-10 (cat vs dog)} & \multicolumn{4}{c}{Cats-vs-Dogs}\\",
             r"\cmidrule(r){2-5}\cmidrule(l){6-9}",
             r"$h$ & $N$ & $P^*$ & val & test & $N$ & $P^*$ & val & test\\", r"\midrule"]
    mins = {t: T2[T2.task == t].P_mean.min() for t in TASKS}
    for h in sel:
        cells = []
        for t in TASKS:
            r = T2[(T2.task == t) & (T2.h == h)].iloc[0]
            n = f"{r.N_mean:.0f}" if r.N_mean >= 10 else f"{r.N_mean:.1f}"
            p = fi(r.P_mean)
            if abs(r.P_mean - mins[t]) < 1e-6:
                p = r"\mathbf{" + p + "}"
            cells += [n, f"${p}$", f3(r.val_err), f3(r.test_err)]
        lines.append(("lin" if h == 0 else str(h)) + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("T2_width_sweep", "\n".join(lines))
    # numbers
    for t in TASKS:
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        d = T2[T2.task == t].set_index("h")
        pmin = d.P_mean.min(); hmin = int(d.P_mean.idxmin())
        num(f"pMin{k}", fi(pmin)); num(f"hMin{k}", str(hmin))
        num(f"pRatio{k}", f"{d.loc[0, 'P_mean'] / pmin:.1f}")
        num(f"nMin{k}", f"{d.loc[hmin, 'N_mean']:.1f}")
        p16 = 66 * 16 + 1
        a = np.log(d.loc[0, "N_mean"] / d.loc[16, "N_mean"]) / np.log(p16 / 65)
        num(f"expo{k}", f"{a:.2f}")
        num(f"nLin{k}", f"{d.loc[0, 'N_mean']:.0f}")
        num(f"pLin{k}", fi(d.loc[0, "P_mean"]))
        num(f"valLin{k}", f3(d.loc[0, "val_err"])); num(f"valWide{k}", f3(d.loc[256, "val_err"]))
    # best of 1x/4x budget: smallest exact network at 4x budget
    tt = TD3[TD3.rho == 0.0]
    num("pMinBig", fi(tt.P_star.min()))
    num("hMinBig", str(int(tt.loc[tt.P_star.idxmin(), "h"])))
    # depth (Table F2): smallest P* per L
    for L in (0, 1, 2, 3):
        for t in TASKS:
            k = "Cifar" if t == "cifar_catdog" else "Cvd"
            d = F2[(F2.task == t) & (F2.L == L)]
            num(f"depthP{'ABCD'[L]}{k}", fi(d.P_star.min()))
    # trunk
    tr = T3[(T3.task == "cifar_catdog") & (T3.view == "mid")].iloc[0]
    num("trunkM", f"{tr.P_trunk / 1e6:.2f}")
    # cost of exactness
    for t in TASKS:
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        d = F5[F5.task == t]
        num(f"epsTenP{k}", fi(d[d.eps == 0.1].P_eps.min()))


def table_T3():
    sel = [0, 16, 256]
    lines = [r"\begin{tabular}{@{}l rrr rrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{CIFAR-10 (cat vs dog)} & \multicolumn{3}{c}{Cats-vs-Dogs}\\",
             r"\cmidrule(r){2-4}\cmidrule(l){5-7}",
             r"view & lin & 16 & 256 & lin & 16 & 256\\", r"\midrule"]
    for v in ["low", "mid", "sem"]:
        cells = []
        for t in TASKS:
            for h in sel:
                cells.append(f3(F7[(F7.task == t) & (F7.view == v) & (F7.h == h)].val_err.iloc[0]))
        lines.append(r"\texttt{" + v + "} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("T3_views", "\n".join(lines))
    for t in TASKS:
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        low = F7[(F7.task == t) & (F7.view == "low") & (F7.h == 256)].val_err.iloc[0]
        mid = F7[(F7.task == t) & (F7.view == "mid") & (F7.h == 256)].val_err.iloc[0]
        num(f"viewGap{k}", f3(low - mid))


def table_T4():
    t = T7F.set_index("h")
    lines = [r"\begin{tabular}{@{}r rrrr@{}}", r"\toprule", r"$h$ & $N_{\mathrm{total}}$ & $P$ & val acc & test acc\\", r"\midrule"]
    for h in [0, 4, 16, 64, 256]:
        r = t.loc[h]
        p = fi(r.P_mean)
        if h == 16:
            p = r"\mathbf{" + p + "}"
        lines.append(f"{'lin' if h == 0 else h} & {r.N_total_mean:.0f} & ${p}$ & {f3(r.acc_val)} & {f3(r.acc_test)}" + r"\\")
    b = BASE["cifar10"]
    lines += [r"\midrule", f"softmax regression & -- & {b['n_params']} & {f3(b['va'])} & {f3(b['te'])}" + r"\\", r"\bottomrule", r"\end{tabular}"]
    write_tab("T4_forest", "\n".join(lines))
    num("forestMinP", fi(t.loc[16].P_mean)); num("forestMinN", f"{t.loc[16].N_total_mean:.0f}")
    num("forestMinVal", f3(t.loc[16].acc_val)); num("forestBestVal", f3(t.loc[256].acc_val))
    num("forestLinP", fi(t.loc[0].P_mean)); num("forestLinN", fi(t.loc[0].N_total_mean))
    num("forestLinVal", f3(t.loc[0].acc_val)); num("forestRatio", f"{t.loc[0].P_mean / t.loc[16].P_mean:.1f}")
    num("forestMinRatioN", f"{t.loc[16].P_mean / 5000:.1f}")
    num("softVal", f3(b["va"])); num("softTest", f3(b["te"])); num("softP", str(b["n_params"]))
    num("forestSixtyFourVal", f3(t.loc[64].acc_val))
    # per-class N at h=0
    pc = dict(x.split(":") for x in t.loc[0].per_class_N.split("; "))
    hard = sorted(pc.items(), key=lambda kv: -int(kv[1]))
    num("hardestClass", hard[0][0]); num("hardestN", hard[0][1]); num("easiestClass", hard[-1][0]); num("easiestN", hard[-1][1])


def table_T5():
    d = d1_main()
    d = d[d.protocol == "P1"].copy()
    lines = [r"\begin{tabular}{@{}l r rrrr rrr@{}}", r"\toprule",
             r"dataset & $\rho$ & $h_{\mathrm{interp}}$ & $p/n$ & $h_{\mathrm{peak}}$ & $e(h_{\mathrm{peak}})$ & $d_{\mathrm{up}}$ & $d_{\mathrm{down}}$ & $e(h_{\max})$\\", r"\midrule"]
    for t in TASKS:
        for i, (_, r) in enumerate(d[d.task == t].sort_values("strength").iterrows()):
            lab = TLAB[t] if i == 0 else ""
            lines.append(f"{lab} & {r.strength:g} & {int(r.h_interp)} & {r.p_ratio:.3f} & {int(r.h_peak)} & {f3(r.e_peak)} & {f3(r.d_up)} & {f3(r.d_down)} & {f3(r.e_hmax)}" + r"\\")
        if t == TASKS[0]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("T5_peaks", "\n".join(lines))
    a = TD1[(TD1.kind == "flip_uniform") & (TD1.n == 5000)]
    p1, p2 = a[a.protocol == "P1"], a[a.protocol == "P2"]
    num("gSmall", f3(p1[p1.strength > 0].G.abs().min()))
    num("nDetected", str(int(a.detected.sum()))); num("nSettings", str(len(a)))
    num("hiLow", f"{p1[p1.strength == 0.0].h_interp.min():.0f}"); num("hiLowMax", f"{p1[p1.strength == 0.0].h_interp.max():.0f}")
    num("hiHigh", f"{p1[p1.strength == 0.3].h_interp.max():.0f}")
    num("pnLow", f3(p1[p1.strength == 0.0].p_ratio.min())); num("pnLowMax", f3(p1[p1.strength == 0.0].p_ratio.max()))
    num("pnHigh", f3(p1[p1.strength == 0.3].p_ratio.max()))
    for t in TASKS:
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        q = p1[p1.task == t].set_index("strength")
        num(f"dUpZero{k}", f3(q.loc[0.0, "d_up"])); num(f"dUpHigh{k}", f3(q.loc[0.3, "d_up"]))
        num(f"peakZero{k}", f3(q.loc[0.0, "e_peak"])); num(f"bestSmallZero{k}", f3(q.loc[0.0, "e_classical"]))
        num(f"tailZero{k}", f3(q.loc[0.0, "e_hmax"]))
        num(f"bestSmallTwo{k}", f3(q.loc[0.2, "e_classical"])); num(f"bestLargeTwo{k}", f3(q.loc[0.2, "e_modern"]))
        num(f"peakTwo{k}", f3(q.loc[0.2, "e_peak"]))
        num(f"linHigh{k}", f3(q.loc[0.3, "e_classical"]))
    num("dDownMin", f3(a.d_down.min())); num("dDownMax", f3(a.d_down.max()))
    num("gMin", f3(p1.G.min())); num("gMax", f3(p1.G.max()))
    num("dUpLowerMin", f3(min(a.d_up_lo.min(), a.d_down_lo.min())))
    # appendix P2 table
    lines = [r"\begin{tabular}{@{}l r rrrr rrr@{}}", r"\toprule",
             r"dataset & $\rho$ & $h_{\mathrm{interp}}$ & $p/n$ & $h_{\mathrm{peak}}$ & $e(h_{\mathrm{peak}})$ & $d_{\mathrm{up}}$ & $d_{\mathrm{down}}$ & $e(h_{\max})$\\", r"\midrule"]
    for t in TASKS:
        for i, (_, r) in enumerate(p2[p2.task == t].sort_values("strength").iterrows()):
            lab = TLAB[t] if i == 0 else ""
            lines.append(f"{lab} & {r.strength:g} & {int(r.h_interp)} & {r.p_ratio:.3f} & {int(r.h_peak)} & {f3(r.e_peak)} & {f3(r.d_up)} & {f3(r.d_down)} & {f3(r.e_hmax)}" + r"\\")
        if t == TASKS[0]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("A1_peaks_P2", "\n".join(lines))
    # P1 vs P2 d_down
    pairs = []
    for t in TASKS:
        for s in (0.0, 0.1, 0.2):
            pairs.append(p2[(p2.task == t) & (p2.strength == s)].d_down.iloc[0] < p1[(p1.task == t) & (p1.strength == s)].d_down.iloc[0])
    num("pTwoShallower", str(int(sum(pairs))))


def table_T6():
    lines = [r"\begin{tabular}{@{}r rrr rrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{CIFAR-10 (cat vs dog)} & \multicolumn{3}{c}{Cats-vs-Dogs}\\",
             r"\cmidrule(r){2-4}\cmidrule(l){5-7}", r"$n$ & $h_{\mathrm{interp}}$ & $h_{\mathrm{peak}}$ & $p/n$ & $h_{\mathrm{interp}}$ & $h_{\mathrm{peak}}$ & $p/n$\\", r"\midrule"]
    for n in (1250, 2500, 5000):
        cells = []
        for t in TASKS:
            r = TD2[(TD2.task == t) & (TD2.n == n)].iloc[0]
            cells += [str(int(r.h_interp)), str(int(r.h_peak)), f"{(66 * r.h_interp + 1) / n:.3f}"]
        lines.append(str(n) + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("T6_nscaling", "\n".join(lines))
    num("nSlope", f"{TD2.slope.iloc[0]:.2f}")


def table_T7():
    """Capacity vs receptive-field statistics. Zoo models use the 4x budget, so N differs from Table 1."""
    z = RT1[(RT1.view == "mid") & (RT1.rho == 0.0) & (RT1.zoo.isin(["Z1", "Z2", "Z3"]))]
    st = RT4[(RT4.view == "mid") & (RT4.node == 0) & (RT4.node_images.str.startswith("E")) & (RT4.task == "catsdogs")]

    def get(model, stat):
        return st[(st.model == model) & (st.stat == stat)]["mean"].iloc[0]

    rows = [("tree, linear nodes", "Z1", 0, "tut"), (r"tree, $h=8$", "Z2", 8, "h8_mid"), (r"single node, $h=32$", "Z3", 32, "w32_mid"), (r"single node, $h=256$", "Z3", 256, "w256_mid")]
    lines = [r"\begin{tabular}{@{}l rr rr rr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{$N$} & \multicolumn{2}{c}{held-out error} & \multicolumn{2}{c}{root map, Cats-vs-Dogs}\\",
             r"\cmidrule(r){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"model & CIFAR-10 & CvD & CIFAR-10 & CvD & EA & CM\\", r"\midrule"]
    for lab, zoo, h, mname in rows:
        c = []
        for t in TASKS:
            r = z[(z.zoo == zoo) & (z.task == t) & (z.h == h)].iloc[0]
            c.append((int(r.N), r.e_H))
        lines.append(f"{lab} & {c[0][0]} & {c[1][0]} & {f3(c[0][1])} & {f3(c[1][1])} & {f3(get(mname, 'EA'))} & {f3(get(mname, 'CM'))}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("T7_capacity_rf", "\n".join(lines))
    for t in TASKS:
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        e0 = z[(z.zoo == "Z1") & (z.task == t)].e_H.iloc[0]
        e1 = z[(z.zoo == "Z3") & (z.task == t) & (z.h == 256)].e_H.iloc[0]
        num(f"capGain{k}", f"{e0 - e1:.3f}")
    num("eaLow", f3(min(get(m, "EA") for m in ["tut", "h8_mid", "w32_mid", "w256_mid"])))
    num("eaHigh", f3(max(get(m, "EA") for m in ["tut", "h8_mid", "w32_mid", "w256_mid"])))
    num("cmMid", f3(float(np.mean([get(m, "CM") for m in ["tut", "h8_mid", "w32_mid", "w256_mid"]]))))


def table_A2():
    """Budget comparison: default (1x) vs 4x steps, rho = 0."""
    sel = [0, 4, 16, 24, 32]
    lines = [r"\begin{tabular}{@{}r rr rr rr rr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{CIFAR-10 (cat vs dog)} & \multicolumn{4}{c}{Cats-vs-Dogs}\\",
             r"\cmidrule(r){2-5}\cmidrule(l){6-9}",
             r" & \multicolumn{2}{c}{default} & \multicolumn{2}{c}{4$\times$} & \multicolumn{2}{c}{default} & \multicolumn{2}{c}{4$\times$}\\",
             r"$h$ & $P^*$ & $N$ & $P^*$ & $N$ & $P^*$ & $N$ & $P^*$ & $N$\\", r"\midrule"]
    for h in sel:
        c = []
        for t in TASKS:
            a = T2[(T2.task == t) & (T2.h == h)].iloc[0]
            b = TD3[(TD3.task == t) & (TD3.rho == 0.0) & (TD3.h == h)].iloc[0]
            fN = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}"
            c += [fi(a.P_mean), fN(a.N_mean), fi(b.P_star), fN(b.N)]
        lines.append(("lin" if h == 0 else str(h)) + " & " + " & ".join(c) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("A2_budget", "\n".join(lines))


def table_interventions():
    r = RT5B[(RT5B.task == "catsdogs") & (RT5B.model.isin(["h8_low", "h8_mid", "h8_sem"]))]
    edits = [("blur", "blur"), ("hflip", "h-flip"), ("vflip", "v-flip"), ("patch_shuffle", "patch shuffle")]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(edits) + "@{}}", r"\toprule", "view & " + " & ".join(e[1] for e in edits) + r"\\", r"\midrule"]
    for m, v in [("h8_low", "low"), ("h8_mid", "mid"), ("h8_sem", "sem")]:
        vals = [r[(r.model == m) & (r.edit == e[0])].retained_mean.iloc[0] for e in edits]
        lines.append(r"\texttt{" + v + "} & " + " & ".join(f"{x:.2f}" for x in vals) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tab("T8_interventions", "\n".join(lines))


def numbers_misc():
    # section-2 tree vs root numbers
    for t in TASKS:
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        d = TD3[TD3.task == t]
        for rho, tag in ((0.0, "Zero"), (0.2, "Two")):
            q = d[d.rho == rho].set_index("h")
            num(f"treeN{tag}{k}", fi(q.loc[0, "N"])); num(f"treeP{tag}{k}", fi(q.loc[0, "P_star"]))
        # narrow tree error range, rho = .2 and 0, h <= 16
        for rho, tag in ((0.0, "Zero"), (0.2, "Two")):
            q = d[(d.rho == rho) & (d.h <= 16)]
            num(f"narrowLo{tag}{k}", f3(q.e_T.min())); num(f"narrowHi{tag}{k}", f3(q.e_T.max()))
        # gap to wide node, below threshold
        g = TD3B[(TD3B.task == t)]
        for rho, tag in ((0.0, "Zero"), (0.2, "Two")):
            q = g[(g.strength == rho) & (g.h <= 16)]
            num(f"gapWideLo{tag}{k}", f3(q.gap256.min())); num(f"gapWideHi{tag}{k}", f3(q.gap256.max()))
            q0 = g[(g.strength == rho) & (g.h == 0)].iloc[0]
            num(f"gapLin{tag}{k}", f3(q0.e_T - TD3[(TD3.task == t) & (TD3.rho == rho) & (TD3.h == 0)].e_R_DDR1.iloc[0]))
    # peak height of root-only for comparison
    # sanity (RT3)
    num("sanityModelCvd", f"{RT3[(RT3.task == 'catsdogs') & RT3.check.str.startswith('model')].similarity.iloc[0]:.2f}")
    num("sanityModelCifar", f"{RT3[(RT3.task == 'cifar_catdog') & RT3.check.str.startswith('model')].similarity.iloc[0]:.2f}")
    # IG
    ig = FACTS_RF["ig_completeness"]
    num("igOkCifar", f"{100 * ig['cifar_catdog']['frac_rel_err_below_2pct_final']:.0f}")
    num("igOkCvd", f"{100 * ig['catsdogs']['frac_rel_err_below_2pct_final']:.0f}")
    deep = RT10A[(RT10A.comparison.str.contains("occlusion vs IG")) & (RT10A.view.isin(["mid", "sem"]))]
    num("igAgreeLo", f"{deep.spearman_mean.min():.2f}"); num("igAgreeHi", f"{deep.spearman_mean.max():.2f}")
    # stability (R13)
    for t in TASKS:
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        for rho, tag in ((0.0, "Zero"), (0.2, "Two")):
            q = R13[(R13.task == t) & (R13.rho == rho)].set_index("h")
            hm = int(q.stability[q.index > 0].idxmin())
            num(f"stabMin{tag}{k}", f3(q.loc[hm, "stability"])); num(f"stabMinH{tag}{k}", str(hm))
            num(f"stabEnd{tag}{k}", f3(q.loc[256, "stability"]))
        q0 = R13[(R13.task == t) & (R13.rho == 0.2)].set_index("h")
        num(f"stabFour{k}", f3(q0.loc[4, "stability"]))
        c = R13[(R13.task == t) & (R13.rho == 0.0)].set_index("h")
        num(f"simMinZero{k}", f3(c.sim_to_linear_root[c.index > 0].min()))
        num(f"simMinTwo{k}", f3(q0.sim_to_linear_root[q0.index > 0].min()))
    num("eaRangeLo", f3(R13.EA.min())); num("eaRangeHi", f3(R13.EA.max()))
    # intervention numbers CvD h=8 mid / low
    r = RT5B[(RT5B.task == "catsdogs") & (RT5B.model.isin(["h8_low", "h8_mid", "h8_sem"]))]
    g = lambda m, e: r[(r.model == m) & (r.edit == e)].retained_mean.iloc[0]
    num("hflipLow", f"{g('h8_low', 'hflip'):.2f}"); num("hflipMid", f"{g('h8_mid', 'hflip'):.2f}")
    num("blurLow", f"{g('h8_low', 'blur'):.2f}"); num("blurMid", f"{g('h8_mid', 'blur'):.2f}")
    # correlations
    num("corrMax", "0.28")

    # --- additions: ratios, F1 numbers, node-map similarities, step-cap audit
    for t in TASKS:
        k = "Cifar" if t == "cifar_catdog" else "Cvd"
        P = float(NUM[f"baseP{k}"].replace("{,}", ""))
        num(f"baseRatio{k}", f"{P / 5000:.1f}")
        num(f"rootGap{k}", f"{float(NUM[f'rootTest{k}']) - float(NUM[f'baseTest{k}']):.3f}")
    b0 = pd.read_csv(S1 / "F6_baseline_tree_catsdogs.csv"); h8 = pd.read_csv(S1 / "F6_full_tree_h8_catsdogs.csv")
    for tag, d in (("Lin", b0), ("Eight", h8)):
        num(f"fOneN{tag}", str(len(d))); num(f"fOneP{tag}", fi(d.p.sum() + len(d) - 1))
    r8 = pd.read_csv(S3 / "R8_node_similarity_catsdogs.csv"); r8 = r8[r8.model == "h8_mid"]
    S = {(int(a), int(b)): v for a, b, v in zip(r8.node_a, r8.node_b, r8.similarity)}
    off = [v for (a, b), v in S.items() if a < b]
    num("simRootA", f"{S[(0, 1)]:.2f}"); num("simRootB", f"{S[(0, 5)]:.2f}"); num("simMedian", f"{np.median(off):.2f}")
    ca = pd.read_csv(S1 / "convergence_audit.csv")
    ca = ca[(ca.L.isin([0, 1])) & (ca.steps_mult == 1) & (ca.task != "cifar10")]
    num("capLin", f"{ca[(ca.L == 0)]['mean'].mean():.2f}")
    num("capOne", f"{ca[(ca.L == 1) & (ca.h == 1)]['mean'].mean():.2f}")
    num("capBigMax", f"{ca[(ca.L == 1) & (ca.h >= 48)]['mean'].max():.2f}")

    # --- additions 2: text numbers that were hand-typed
    mid = F7[(F7.view == "mid")].set_index(["task", "h"]).val_err; sem = F7[(F7.view == "sem")].set_index(["task", "h"]).val_err
    gaps = [sem[("cifar_catdog", 16)] - mid[("cifar_catdog", 16)], sem[("cifar_catdog", 256)] - mid[("cifar_catdog", 256)]]
    num("midSemCifarLo", f3(min(gaps))); num("midSemCifarHi", f3(max(gaps)))
    num("midSemCvdBest", f3(max(mid[("catsdogs", h)] - sem[("catsdogs", h)] for h in (16, 256))))
    num("gAbsMax", f3(abs(float(NUM["gMin"]))))
    tt = TD2.set_index(["task", "n"])
    num("pnScaleSmall", f"{(66 * tt.loc[('cifar_catdog', 1250), 'h_interp'] + 1) / 1250:.3f}")
    num("pnScaleBig", f"{(66 * tt.loc[('cifar_catdog', 5000), 'h_interp'] + 1) / 5000:.3f}")
    num("oneCut", f"{100 * np.mean([1 - T2[(T2.task == t) & (T2.h == 1)].P_mean.iloc[0] / T2[(T2.task == t) & (T2.h == 0)].P_mean.iloc[0] for t in TASKS]):.0f}")
    num("hiTwo", f"{d1_main()[(d1_main().protocol == 'P1') & (d1_main().strength == 0.2)].h_interp.iloc[0]:.0f}")
    b = pd.read_csv(S1 / "F6_baseline_tree_catsdogs.csv"); b = b[(b.depth >= 1) & (b.depth <= 3)]
    r = (b.n_err / b.n_train)
    num("nodeErrLo", f3(r.quantile(0.1))); num("nodeErrHi", f3(r.quantile(0.9)))
    # root-only held-out error range of the cleanup: n-scaling
    # forest-like numbers already stored


def write_numbers():
    lines = ["% generated by make_assets.py: do not edit"]
    for k in sorted(NUM):
        lines.append(f"\\newcommand{{\\{k}}}{{{NUM[k]}}}")
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[numbers] {len(NUM)} macros", flush=True)


# =====================================================================  figures
def draw_tree(ax, nodes, max_depth=None, size=26):
    from ttnn.plots.tree_figs import layout

    byid = {r["id"]: r for r in nodes}
    keep = {i for i, r in byid.items() if max_depth is None or r["depth"] <= max_depth}
    xs, ys = layout(nodes, keep)
    for i in keep:
        r = byid[i]
        if r["parent"] in keep:
            p = r["parent"]
            ax.plot([xs[p], xs[i]], [ys[p], ys[i]], c=A_COL if r["side"] == "A" else B_COL, lw=0.9, zorder=1)
    cmap = matplotlib.colormaps["YlOrRd"]
    for i in keep:
        r = byid[i]
        s = size * (0.45 + 0.55 * np.log10(max(r["n_train"], 2)) / np.log10(5000))
        ax.scatter([xs[i]], [ys[i]], s=s, c=[cmap(min(r["n_err"] / r["n_train"], 0.5) / 0.5)], edgecolor="k", linewidth=0.4, zorder=2)
    ax.set_ylim(-(max(byid[i]["depth"] for i in keep)) - 0.5, 0.5)
    ax.set_xlim(min(xs.values()) - 0.8, max(xs.values()) + 0.8)
    ax.set_yticks([-d for d in range(max(byid[i]["depth"] for i in keep) + 1)])
    ax.set_yticklabels([str(d) for d in range(max(byid[i]["depth"] for i in keep) + 1)])
    ax.set_xticks([])
    ax.set_ylabel("depth")
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)


def fig_F1():
    base = pd.read_csv(S1 / "F6_baseline_tree_catsdogs.csv").to_dict("records")
    h8 = pd.read_csv(S1 / "F6_full_tree_h8_catsdogs.csv").to_dict("records")
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.3), gridspec_kw=dict(width_ratios=[1.7, 1]))
    draw_tree(axes[0], base, max_depth=3, size=34)
    axes[0].set_title("(a) linear nodes ($h=0$), top 4 levels")
    draw_tree(axes[1], h8, size=44)
    axes[1].set_title("(b) $h=8$, full tree")
    handles = [Line2D([0], [0], c=A_COL, lw=1.4, label="A-child"), Line2D([0], [0], c=B_COL, lw=1.4, label="B-child")]
    axes[1].legend(handles=handles, loc="lower right", frameon=False)
    sm = cm.ScalarMappable(cmap="YlOrRd", norm=matplotlib.colors.Normalize(0, 0.5))
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("own error rate")
    save(fig, "F1_trees")


def fig_F2():
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 3.5), sharex="col")
    for j, t in enumerate(TASKS):
        d = F3[F3.task == t].sort_values("h")
        x = xpos(d.h.values)
        ax = axes[0, j]
        ax.fill_between(x, d.P_min, d.P_max, color="#0072B2", alpha=0.2, lw=0)
        ax.plot(x, d.P_mean, "o-", c="#0072B2", ms=2.5, label=r"$P^*(h)$")
        ax.plot(x, d.p_h, ":", c="k", label=r"$p(h)$, root only")
        i = int(np.argmin(d.P_mean.values))
        ax.plot(x[i], d.P_mean.values[i], "*", c="#D55E00", ms=11, zorder=5, label="minimum")
        ax.set_yscale("log"); ax.set_title(TLAB[t])
        if j == 0:
            ax.set_ylabel("parameters")
        ax = axes[1, j]
        ax.plot(x, d.N_mean, "o-", c="#E69F00", ms=2.5)
        ax.set_yscale("log")
        if j == 0:
            ax.set_ylabel("nodes $N$")
        width_axis(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.94))
    save(fig, "F2_size")


def fig_F3():
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.4))
    d = D1[(D1.protocol == "P1") & (D1.kind == "flip_uniform") & (D1.n == 5000)]
    for j, t in enumerate(TASKS):
        ax = axes[j]
        for rho in (0.0, 0.1, 0.2, 0.3):
            q = d[(d.task == t) & (d.strength == rho)].sort_values("h")
            x = xpos(q.h.values); hi = q.h_interp.iloc[0]; hp = q.h_peak.iloc[0]
            c = RHO_COL[rho]
            ax.fill_between(x, q.e_min, q.e_max, color=c, alpha=0.15, lw=0)
            before = q.h.values <= hi
            after = q.h.values >= hi
            ax.plot(x[before], q.e_mean.values[before], "--", c=c)
            ax.plot(x[after], q.e_mean.values[after], "-", c=c, label=rf"$\rho={rho:g}$")
            ax.axvline(float(xpos(hi)), c=c, ls=":", lw=0.8)
            ax.plot(float(xpos(hp)), q.e_mean.values[q.h.values == hp][0], "o", c=c, mec="k", mew=0.6, ms=4.5, zorder=5)
        ax.set_title(TLAB[t]); width_axis(ax)
        if j == 0:
            ax.set_ylabel("held-out error $e_H$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "F3_double_descent")


def fig_F4():
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.0))
    d = D3[(D3.protocol == "P1") & (D3.strength == 0.2)]
    for j, t in enumerate(TASKS):
        ax = axes[j]
        q = d[d.task == t].sort_values("h")
        x = xpos(q.h.values)
        ax.plot(x, q.phi_mean, "-", c="k", label=r"flipped labels fit ($\varphi$)")
        ax.plot(x, q.ect_mean, "-", c=RHO_COL[0.2], label="error vs clean labels")
        ax.axhline(0.2, c=RHO_COL[0.2], ls=":", lw=0.8)
        ax.axvline(float(xpos(q.h_interp.iloc[0])), c="0.4", ls=":", lw=0.8)
        ax.set_title(TLAB[t]); width_axis(ax); ax.set_ylim(0, 1.03)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "F4_memorisation")


def fig_F5():
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.3))
    for j, t in enumerate(TASKS):
        ax = axes[j]
        for rho in (0.0, 0.2):
            c = RHO_COL[rho]
            r = D6[(D6.task == t) & (D6.kind == "root") & (D6.rho == rho)].sort_values("h")
            ax.plot(66 * r.h.values + 1 - (r.h.values == 0) * 2, r.e_mean, "-", c=c, lw=1.0)
            q = D6[(D6.task == t) & (D6.kind == "tree") & (D6.rho == rho)].sort_values("P")
            ax.errorbar(q.P, q.e, yerr=[q.e - q.lo, q.hi - q.e], fmt="D", c=c, ms=3.2, lw=0.7, capsize=1.2)
        ax.set_xscale("log"); ax.set_title(TLAB[t]); ax.set_xlabel("total parameters")
        if j == 0:
            ax.set_ylabel("held-out error $e_H$")
            hs = [Line2D([0], [0], c="k", lw=1), Line2D([0], [0], c="k", marker="D", ls="", ms=3.2),
                  Line2D([0], [0], c=RHO_COL[0.0], lw=2), Line2D([0], [0], c=RHO_COL[0.2], lw=2)]
            fig.legend(hs, ["root only", "full tree", r"$\rho=0$", r"$\rho=0.2$"], frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "F5_tree_vs_root")


# ---- receptive-field figures (read saved maps only)
def _rf():
    from ttnn.plots import rf_common as rc
    from ttnn.rf import run as rfrun
    from ttnn.rf.attrib import to_display
    from ttnn.rf.display import overlay
    from ttnn.rf.images import load_sets
    return rc, rfrun, to_display, overlay, load_sets


def _ov(overlay, to_display, img, m):
    mm = to_display(m) if m.shape[-1] != 64 else m
    return overlay(img, mm)


def fig_F6():
    rc, rfrun, to_display, overlay, load_sets = _rf()
    t, name = "catsdogs", "h8_mid"
    occ, dom = rc.maps(t, "occ"), rfrun.load_domain(t)
    d = dom[name][0]
    fig, axes = plt.subplots(2, 8, figsize=(6.85, 1.75))
    for r, key in enumerate(["top_heldout", "bottom_heldout"]):
        for c, i in enumerate(d[key][:8]):
            ax = axes[r, c]
            ax.imshow(_ov(overlay, to_display, rc.disp(t, i), occ[f"{name}|0|{i}"]))
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel(["highest", "lowest"][r], fontsize=8)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    fig.savefig(FIG / "F6_root_extremes.png", dpi=200)
    fig.savefig(FIG / "F6_root_extremes.pdf", dpi=200)
    plt.close(fig); print("[fig] F6_root_extremes", flush=True)


def fig_F7():
    from ttnn.plots.tree_figs import layout
    rc, rfrun, to_display, overlay, load_sets = _rf()
    t, name = "catsdogs", "h8_mid"
    occ, dom = rc.maps(t, "occ"), rfrun.load_domain(t)
    tree = rfrun.get_model(t, name)["tree"]
    nodes = [dict(id=i, parent=tree.parent[i], side=tree.side[i], depth=tree.depth[i]) for i in range(len(tree))]
    keep = set(rfrun.analysed_nodes(t, name))
    xs, ys = layout(nodes, keep)
    YS = 1.9
    ys = {n: v * YS for n, v in ys.items()}
    fig, ax = plt.subplots(figsize=(6.0, 5.3))
    col = {"R": "k", "A": A_COL, "B": B_COL}
    for n in keep:
        p = tree.parent[n]
        if p != -1 and p in keep:
            ax.plot([xs[p], xs[n]], [ys[p], ys[n]], c=col[tree.side[n]], lw=0.9, zorder=1)
            f = 0.64
            ax.text(xs[p] + f * (xs[n] - xs[p]), ys[p] + f * (ys[n] - ys[p]), f"{tree.edge_w[n]:.1f}", fontsize=8, ha="center", va="center",
                    color=col[tree.side[n]], bbox=dict(fc="w", ec="none", pad=0.5), zorder=3)
    for n in keep:
        ids = dom[name][n]["sample"]
        m = np.stack([to_display(occ[f"{name}|{n}|{i}"]) for i in ids]).mean(0)
        v = np.abs(m).max() + 1e-12
        w = 0.78
        ins = ax.inset_axes([xs[n] - w / 2, ys[n] - w / 2, w, w], transform=ax.transData)
        ins.imshow(m, cmap="bwr", vmin=-v, vmax=v)
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor(col[tree.side[n]]); sp.set_linewidth(1.8)
        ax.text(xs[n], ys[n] - w / 2 - 0.05, f"$n$={tree.n_train[n]}\nerr={tree.n_err[n]}", ha="center", va="top", fontsize=8, zorder=4, bbox=dict(fc="w", ec="none", pad=0.6))
    ax.set_xlim(min(xs.values()) - 0.65, max(xs.values()) + 0.65)
    ax.set_ylim(min(ys.values()) - 0.95, 0.55)
    tick_y = sorted({ys[n] for n in keep})
    ax.set_yticks(tick_y); ax.set_yticklabels([str(int(round(-y / YS))) for y in tick_y])
    ax.set_ylabel("depth"); ax.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    fig.savefig(FIG / "F7_tree_of_maps.pdf", dpi=200)
    plt.close(fig); print("[fig] F7_tree_of_maps", flush=True)


def fig_F8():
    rc, rfrun, to_display, overlay, load_sets = _rf()
    t = "catsdogs"
    occ = rc.maps(t, "occ")
    cam = np.load(rc.RES / f"cam_template_{t}.npz")
    s = load_sets(t)["D"]
    ids = [s["conf_cat"][0], s["conf_dog"][0], s["err_cat"][0], s["err_dog"][0]]
    lum = cam["tutlow|template"].sum(-1)
    cols = [("h8_low", "low"), ("h8_mid", "mid"), ("h8_sem", "sem")]
    fig, axes = plt.subplots(4, 4, figsize=(4.25, 4.5))
    for r, i in enumerate(ids):
        img = rc.disp(t, i)
        for c, (name, lab) in enumerate(cols):
            axes[r, c].imshow(_ov(overlay, to_display, img, occ[f"{name}|0|{i}"]))
        axes[r, 3].imshow(_ov(overlay, to_display, img, lum))
        for c in range(4):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[0, c].set_title(["low", "mid", "sem", "linear\ntemplate"][c], fontsize=8)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    fig.savefig(FIG / "F8_views.pdf", dpi=200)
    plt.close(fig); print("[fig] F8_views", flush=True)


def fig_F9():
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.1))
    d1 = d1_main()
    for j, t in enumerate(TASKS):
        ax = axes[j]
        for rho in (0.0, 0.2):
            q = R13[(R13.task == t) & (R13.rho == rho)].sort_values("h")
            c = RHO_COL[rho]
            ax.plot(xpos(q.h.values), q.stability, "o-", c=c, ms=3, label=rf"$\rho={rho:g}$")
            hi = d1[(d1.task == t) & (d1.protocol == "P1") & (d1.strength == rho)].h_interp.iloc[0]
            ax.axvline(float(xpos(hi)), c=c, ls=":", lw=0.8)
        ax.set_title(TLAB[t]); width_axis(ax, ticks=[0, 4, 8, 16, 32, 64, 256]); ax.set_ylim(0, 1.03)
        if j == 0:
            ax.set_ylabel("seed stability"); ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "F9_stability")


# =====================================================================  appendix figures (A: Section 1, B: Section 2, C: Section 3)
VIEW_COL = {"low": "#CC6677", "mid": "#332288", "sem": "#44AA99"}
RHO_COL[0.05] = "#56B4E9"


def _hgrid_label(hs):
    return ["lin" if h == 0 else str(h) for h in hs]


def fig_A1_isosize():
    d = pd.read_csv(S1 / "F1_iso_size_map.csv")
    hs = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    d = d[d.h.isin(hs)]
    pv = (d.log10P.min(), d.log10P.max())
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.0), sharex=True)
    meshes = {}
    for j, t in enumerate(TASKS):
        for i, (col, cmap, vmin, vmax) in enumerate([("log10P", "viridis", pv[0], pv[1]), ("train_err", "magma", 0.0, 0.5)]):
            ax = axes[i, j]
            Ns = []
            for k, h in enumerate(hs):
                q = d[(d.task == t) & (d.h == h)].dropna(subset=[col]).sort_values("m")
                if len(q) == 0:
                    Ns.append(np.nan); continue
                m = q.m.values.astype(float)
                edges = np.concatenate([[m[0] - 0.5], m + 0.5])
                meshes[i] = ax.pcolormesh([k - 0.5, k + 0.5], edges, q[col].values[:, None], cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
                Ns.append(m.max())
            ax.plot(range(len(hs)), Ns, "-", c="w", lw=2.2)
            ax.plot(range(len(hs)), Ns, "-", c="k", lw=1.0)
            if i == 0:
                P = F3[F3.task == t].set_index("h").P_mean
                hmin = int(P[P.index.isin(hs)].idxmin())
                ax.plot(hs.index(hmin), Ns[hs.index(hmin)], "*", c="#D55E00", mec="k", ms=11, zorder=5)
                ax.set_title(TLAB[t])
            ax.set_yscale("log"); ax.set_ylim(0.6, 520)
            ax.set_facecolor("0.85")
            if j == 0:
                ax.set_ylabel("nodes $m$ kept")
    for i in (0, 1):
        axes[1, i].set_xticks(range(len(hs))); axes[1, i].set_xticklabels(_hgrid_label(hs), rotation=0)
        axes[1, i].set_xlabel("node width $h$")
    cb0 = fig.colorbar(meshes[0], ax=axes[0, :], fraction=0.03, pad=0.02); cb0.set_label(r"$\log_{10}P(h,m)$")
    cb1 = fig.colorbar(meshes[1], ax=axes[1, :], fraction=0.03, pad=0.02); cb1.set_label("training error")
    save(fig, "A1_isosize_map")


def fig_A2_depth_heatmap():
    d = F2.copy()
    cols = [0, 4, 8, 16, 32, 64, 128, 256]
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.5))
    vmin, vmax = np.log10(d.P_star.min()), np.log10(d.P_star.max())
    for j, t in enumerate(TASKS):
        ax = axes[j]
        G = np.full((4, len(cols)), np.nan); Nn = np.full((4, len(cols)), np.nan)
        for _, r in d[d.task == t].iterrows():
            if int(r.h) in cols:
                G[int(r.L), cols.index(int(r.h))] = np.log10(r.P_star); Nn[int(r.L), cols.index(int(r.h))] = r.N
        im = ax.imshow(np.ma.masked_invalid(G), cmap="viridis_r", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
        for L in range(4):
            for k in range(len(cols)):
                if not np.isnan(G[L, k]):
                    P = 10 ** G[L, k]
                    ax.text(k, L, (f"{P / 1000:.0f}k" if P >= 9950 else f"{P / 1000:.1f}k"), ha="center", va="center", fontsize=8,
                            color="w" if G[L, k] > (vmin + vmax) / 2 + 0.25 else "k")
        L0, k0 = np.unravel_index(np.nanargmin(G), G.shape)
        ax.add_patch(plt.Rectangle((k0 - 0.5, L0 - 0.5), 1, 1, fill=False, ec="#D55E00", lw=2.2))
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(_hgrid_label(cols))
        ax.set_yticks(range(4)); ax.set_yticklabels(["lin", "1", "2", "3"])
        ax.set_xlabel("node width $h$"); ax.set_title(TLAB[t])
        if j == 0:
            ax.set_ylabel("hidden layers $L$")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02); cb.set_label(r"$\log_{10}P^*$")
    save(fig, "A2_depth_heatmap")


def fig_A3_frontier():
    R = RUN_POINTS[RUN_POINTS.interpolated].groupby(["task", "view", "h", "L"], as_index=False)[["P", "val"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.7))
    for j, t in enumerate(TASKS):
        ax = axes[j]
        q = R[R.task == t]
        for v in ("low", "mid", "sem"):
            qq = q[q.view == v]
            ax.scatter(qq.P, qq.val, s=10, c=VIEW_COL[v], label=f"\\texttt{{{v}}}".replace("\\texttt{", "").replace("}", ""), alpha=0.85, lw=0)
        qs = q.sort_values("P")
        best, front = 9, []
        for _, r in qs.iterrows():
            if r.val < best - 1e-9:
                best = r.val; front.append((r.P, r.val))
        ax.step(*zip(*front), where="post", c="k", lw=1.0, label="Pareto front")
        ax.set_xscale("log"); ax.set_title(TLAB[t]); ax.set_xlabel(r"total parameters $P^*$")
        if j == 0:
            ax.set_ylabel("validation error")
            ax.legend(frameon=False, loc="center right", ncol=1)
    fig.tight_layout()
    save(fig, "A3_frontier")


def fig_A4_cost_of_exactness():
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.5))
    epss = sorted(F5.eps.unique(), reverse=True)
    cm_ = matplotlib.colormaps["viridis"]
    for j, t in enumerate(TASKS):
        ax = axes[j]
        for k, e in enumerate(epss):
            q = F5[(F5.task == t) & (F5.eps == e)].sort_values("h")
            ax.plot(xpos(q.h.values), q.P_eps, "-", c=cm_(k / (len(epss) - 1)), label=f"{e:g}")
        ax.set_yscale("log"); ax.set_title(TLAB[t]); width_axis(ax)
        if j == 0:
            ax.set_ylabel(r"parameters $P_\varepsilon$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, title=r"training error $\varepsilon$", loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.tight_layout()
    save(fig, "A4_cost_of_exactness")


def fig_A5_forest_classes():
    d = pd.read_csv(S1 / "F10_forest_anatomy.csv")
    d = d[d.panel == "b"]
    classes = list(dict.fromkeys(d.cls))
    fig, ax = plt.subplots(figsize=(6.85, 2.2))
    w = 0.38
    for k, (h, c) in enumerate([(0, "#0072B2"), (16, "#E69F00")]):
        q = d[d.h == h].set_index("cls").loc[classes]
        ax.bar(np.arange(len(classes)) + (k - 0.5) * w, q.N_k, w, color=c, label="lin" if h == 0 else f"$h={h}$")
    ax.set_yscale("log"); ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel("nodes $N_k$ of the class tree"); ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "A5_forest_classes")


def fig_B1_mechanisms():
    d = pd.read_csv(S2 / "D8_noise_mechanisms_tier2.csv")
    d = d[(d.protocol == "P1") & (d.n == 5000) & (d.L == 1)]
    spec = [("flip_uniform", "N1 uniform flips", [0.1, 0.2, 0.3], r"$\rho$"), ("flip_ambiguity", "N2 ambiguity flips", [0.1, 0.2], r"$\rho$"),
            ("feat_gauss", "N3 Gaussian features", [0.5, 1.0, 2.0], r"$\sigma$"), ("feat_t", "N4 Student-$t$ features", [0.5, 1.0, 2.0], r"$\sigma$")]
    fig, axes = plt.subplots(2, 4, figsize=(6.85, 3.7), sharey="row", sharex=True)
    for j, t in enumerate(TASKS):
        for k, (kind, ttl, strs, sym) in enumerate(spec):
            ax = axes[j, k]
            for si, sv in enumerate(strs):
                q = d[(d.task == t) & (d.kind == kind) & (d.strength == sv)].sort_values("h")
                if len(q) == 0:
                    continue
                c = RHO_COL[sv] if kind == "flip_uniform" else matplotlib.colormaps["cividis"](0.1 + 0.8 * si / max(len(strs) - 1, 1))
                x = xpos(q.h.values); hi = q.h_interp.iloc[0]; hp = q.h_peak.iloc[0]
                ax.fill_between(x, q.e_min, q.e_max, color=c, alpha=0.15, lw=0)
                b = q.h.values <= hi; a = q.h.values >= hi
                ax.plot(x[b], q.e_mean.values[b], "--", c=c, lw=1.0)
                ax.plot(x[a], q.e_mean.values[a], "-", c=c, lw=1.0, label=f"{sym}$={sv:g}$")
                ax.plot(float(xpos(hp)), q.e_mean.values[q.h.values == hp][0], "o", c=c, mec="k", mew=0.5, ms=3.5, zorder=5)
            if j == 0:
                ax.set_title(ttl, fontsize=8)
            ax.legend(frameon=False, loc="upper left", fontsize=8, handlelength=1.2, borderpad=0.1, labelspacing=0.15)
            if j == 1:
                width_axis(ax, ticks=[0, 16, 64, 1024])
            if k == 0:
                ax.set_ylabel(f"{TLAB[t].split(' (')[0]}\nheld-out error $e_H$")
    fig.tight_layout(w_pad=0.4, h_pad=0.5)
    save(fig, "B1_noise_mechanisms")


def fig_B2_cost_heatmap():
    d = pd.read_csv(S2 / "D7_cost_of_memorising_noise.csv")
    d = d[d.kind == "tree"] if "kind" in d and (d.kind == "tree").any() else d[d.P_star.notna()]
    cols = [0, 2, 4, 8, 16, 24, 32, 48, 64, 128]
    rhos = [0.0, 0.1, 0.2]
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.2))
    vmin, vmax = np.log10(d.P_star.min()), np.log10(d.P_star.max())
    for j, t in enumerate(TASKS):
        ax = axes[j]
        G = np.full((3, len(cols)), np.nan)
        for _, r in d[d.task == t].iterrows():
            if r.rho in rhos and int(r.h) in cols:
                G[rhos.index(r.rho), cols.index(int(r.h))] = r.P_star
        im = ax.imshow(np.log10(G), cmap="viridis_r", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
        for a in range(3):
            for b in range(len(cols)):
                v = G[a, b]
                lab = f"{v / 1000:.0f}k" if v >= 10000 else (f"{v / 1000:.1f}k" if v >= 1000 else f"{v:.0f}")
                ax.text(b, a, lab, ha="center", va="center", fontsize=8, color="w" if np.log10(v) > (vmin + vmax) / 2 + 0.3 else "k")
            k0 = int(np.nanargmin(G[a]))
            ax.add_patch(plt.Rectangle((k0 - 0.5, a - 0.5), 1, 1, fill=False, ec="#D55E00", lw=2))
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(_hgrid_label(cols), fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels([f"{r:g}" for r in rhos])
        ax.set_xlabel("node width $h$"); ax.set_title(TLAB[t])
        if j == 0:
            ax.set_ylabel(r"label noise $\rho$")
    fig.tight_layout()
    save(fig, "B2_cost_heatmap")


def fig_B3_bce():
    d = D1[(D1.protocol == "P1") & (D1.kind == "flip_uniform") & (D1.n == 5000)]
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.3))
    for j, t in enumerate(TASKS):
        ax = axes[j]
        for rho in (0.0, 0.1, 0.2, 0.3):
            q = d[(d.task == t) & (d.strength == rho)].sort_values("h")
            c = RHO_COL[rho]
            ax.plot(xpos(q.h.values), q.bce_mean, "-", c=c, label=rf"$\rho={rho:g}$")
            ax.axvline(float(xpos(q.h_interp.iloc[0])), c=c, ls=":", lw=0.8)
        ax.set_title(TLAB[t]); width_axis(ax)
        if j == 0:
            ax.set_ylabel("held-out cross-entropy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "B3_heldout_loss")


def fig_B4_steps():
    d = pd.read_csv(S2 / "D4_stepwise_trajectories.csv")
    hs = sorted(d.h.unique())
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 3.8), sharex=True)
    cm_ = matplotlib.colormaps["viridis"]
    for i, t in enumerate(TASKS):
        for k, h in enumerate(hs):
            q = d[(d.task == t) & (d.h == h)].sort_values("step")
            c = cm_(k / (len(hs) - 1) * 0.9)
            axes[i, 0].fill_between(q.step, q.e_H_min, q.e_H_max, color=c, alpha=0.15, lw=0)
            axes[i, 0].plot(q.step, q.e_H, "-", c=c, label=f"$h={int(h)}$")
            axes[i, 1].plot(q.step, q.e_tr, "-", c=c)
        axes[i, 0].set_ylabel(f"{TLAB[t].split(' (')[0]}\nheld-out error $e_H$"); axes[i, 1].set_ylabel("training error (noisy labels)")
        for a in axes[i]:
            a.set_xscale("log")
    for a in axes[1]:
        a.set_xlabel("training step")
    axes[0, 0].legend(frameon=False, ncol=1, loc="upper right", fontsize=8, handlelength=1.2, labelspacing=0.15)
    fig.tight_layout()
    save(fig, "B4_stepwise")


def fig_B5_nscaling():
    d = pd.read_csv(S2 / "D5_sample_wise_check.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.4))
    cols = {1250: "#56B4E9", 2500: "#0072B2", 5000: "#000000"}
    for j, t in enumerate(TASKS):
        ax = axes[j]
        for n in (1250, 2500, 5000):
            q = d[(d.task == t) & (d.n == n)].sort_values("h")
            x = xpos(q.h.values); hi = q.h_interp.iloc[0]
            ax.fill_between(x, q.e_min, q.e_max, color=cols[n], alpha=0.12, lw=0)
            b = q.h.values <= hi; a = q.h.values >= hi
            ax.plot(x[b], q.e_mean.values[b], "--", c=cols[n]); ax.plot(x[a], q.e_mean.values[a], "-", c=cols[n], label=f"$n={n}$")
            ax.axvline(float(xpos(hi)), c=cols[n], ls=":", lw=0.8)
        ax.set_title(TLAB[t]); width_axis(ax)
        if j == 0:
            ax.set_ylabel("held-out error $e_H$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "B5_nscaling")


def _first_ids(t):
    rc, rfrun, to_display, overlay, load_sets = _rf()
    s = load_sets(t)["D"]
    return [s["conf_cat"][0], s["conf_dog"][0], s["err_cat"][0], s["err_dog"][0]]


def fig_C1_capacity_maps():
    rc, rfrun, to_display, overlay, load_sets = _rf()
    t = "catsdogs"
    occ = rc.maps(t, "occ"); ids = _first_ids(t)
    z = RT1[(RT1.view == "mid") & (RT1.rho == 0.0) & (RT1.task == t) & (RT1.zoo.isin(["Z1", "Z2", "Z3"]))]
    cols = [("tut", "tree lin", "Z1", 0), ("h8_mid", "tree 8", "Z2", 8), ("w32_mid", "node 32", "Z3", 32), ("w256_mid", "node 256", "Z3", 256)]
    fig, axes = plt.subplots(4, 4, figsize=(3.4, 3.75))
    for c, (name, lab, zoo, h) in enumerate(cols):
        e = z[(z.zoo == zoo) & (z.h == h)].e_H.iloc[0]
        for r, i in enumerate(ids):
            axes[r, c].imshow(_ov(overlay, to_display, rc.disp(t, i), occ[f"{name}|0|{i}"]))
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[0, c].set_title(f"{lab}\n{e:.3f}", fontsize=8)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    fig.savefig(FIG / "C1_capacity_maps.pdf", dpi=200); plt.close(fig); print("[fig] C1_capacity_maps", flush=True)


def fig_C2_methods():
    rc, rfrun, to_display, overlay, load_sets = _rf()
    t = "catsdogs"
    occ, ig = rc.maps(t, "occ"), rc.maps(t, "ig")
    cam = np.load(rc.RES / f"cam_template_{t}.npz")
    ids = _first_ids(t)
    fig, axes = plt.subplots(4, 3, figsize=(3.4, 4.55))
    for r, i in enumerate(ids):
        img = rc.disp(t, i)
        axes[r, 0].imshow(_ov(overlay, to_display, img, occ[f"tut|0|{i}"]))
        from ttnn.rf.attrib import gaussian_smooth
        mm = gaussian_smooth(to_display(ig[f"tut|0|{i}"]), 1.5)
        axes[r, 1].imshow(overlay(img, mm))
        axes[r, 2].imshow(_ov(overlay, to_display, img, cam[f"tut|0|{i}"]))
        for c in range(3):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    for c, ttl in enumerate(["occlusion", "integrated\ngradients", "exact CAM"]):
        axes[0, c].set_title(ttl, fontsize=8)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    fig.savefig(FIG / "C2_methods.pdf", dpi=200); plt.close(fig); print("[fig] C2_methods", flush=True)


def fig_C3_interventions():
    P = RT5A = rd(S3 / "RT5a_concept_correlations.csv")
    P = P[P.task == "catsdogs"]
    models = ["tut", "h8_low", "w32_low", "w256_low", "h8_mid", "w32_mid", "w256_mid", "h8_sem", "w32_sem", "w256_sem"]
    props = list(dict.fromkeys(P.property))
    G = np.array([[P[(P.model == m) & (P.property == p)].spearman.iloc[0] for m in models] for p in props])
    fig = plt.figure(figsize=(6.85, 3.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.55, wspace=0.32)
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(G, cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
    for a in range(G.shape[0]):
        for b in range(G.shape[1]):
            ax.text(b, a, f"{G[a, b]:.2f}".replace("0.", ".").replace("-.", "-."), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(["tut", "8", "32", "256", "8", "32", "256", "8", "32", "256"], fontsize=8)
    ax.set_yticks(range(len(props))); ax.set_yticklabels([p.replace("_", " ") for p in props], fontsize=8)
    for x0, lab in [(0, ""), (2, "low"), (5, "mid"), (8, "sem")]:
        ax.text(x0, -0.9, lab, ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("node width $h$ (view in header)")
    cb = fig.colorbar(im, ax=ax, location="bottom", fraction=0.06, pad=0.22); cb.set_label("Spearman correlation with root score")
    B = RT5B[RT5B.task == "catsdogs"]
    edits = ["blur", "greyscale", "patch_shuffle", "hflip", "vflip", "rot90", "central_occ", "border_occ"]
    labs = ["blur", "grey", "shuffle", "h-flip", "v-flip", "rot90", "centre", "border"]
    for r, (h, mods) in enumerate([(8, ["h8_low", "h8_mid", "h8_sem"]), (32, ["w32_low", "w32_mid", "w32_sem"])]):
        axb = fig.add_subplot(gs[r, 1])
        for k, (m, v) in enumerate(zip(mods, ["low", "mid", "sem"])):
            q = B[B.model == m].set_index("edit").loc[edits]
            axb.bar(np.arange(len(edits)) + (k - 1) * 0.27, q.retained_mean, 0.27, yerr=[q.retained_mean - q.ci_lo, q.ci_hi - q.retained_mean],
                    color=VIEW_COL[v], label=v, error_kw=dict(lw=0.6, capsize=1))
        axb.axhline(1, c="0.5", ls=":", lw=0.7)
        axb.set_ylabel(f"kept, $h={h}$"); axb.set_xticks(range(len(edits)))
        axb.set_xticklabels(labs if r == 1 else [], rotation=35, ha="right", fontsize=8)
        if r == 0:
            axb.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=8)
    save(fig, "C3_concepts_interventions")


def fig_C4_stability_panels():
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 3.6), sharex=True)
    d1 = d1_main()
    for j, t in enumerate(TASKS):
        for i, (col, lab) in enumerate([("sim_to_linear_root", "similarity to linear root"), ("EA", "effective-area fraction")]):
            ax = axes[i, j]
            for rho in (0.0, 0.2):
                q = R13[(R13.task == t) & (R13.rho == rho)].sort_values("h")
                c = RHO_COL[rho]
                ax.plot(xpos(q.h.values), q[col], "o-", c=c, ms=3, label=rf"$\rho={rho:g}$")
                hi = d1[(d1.task == t) & (d1.protocol == "P1") & (d1.strength == rho)].h_interp.iloc[0]
                ax.axvline(float(xpos(hi)), c=c, ls=":", lw=0.8)
            if i == 0:
                ax.set_title(TLAB[t])
            if i == 1:
                ax.set_ylim(0, 1)
            if j == 0:
                ax.set_ylabel(lab)
    for a in axes[1]:
        width_axis(a, ticks=[0, 4, 8, 16, 32, 64, 256])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "C4_stability_panels")



HAVE_RF = (REPO / "results" / "rf").exists() and (REPO / "cache").exists()
RF_FIGS = ("F6", "F7", "F8", "C1", "C2")


def run_rf(name, fn):
    if HAVE_RF:
        fn()
    else:
        print(f"[skip] {name}: needs results/rf and cache/ (not in this folder); the saved figs/{name}* is kept", flush=True)


def main():
    table_T1(); table_T2(); table_T3(); table_T4(); table_T5(); table_T6(); table_T7(); table_A2(); table_interventions(); numbers_misc()
    write_numbers()
    fig_F1(); fig_F2(); fig_F3(); fig_F4(); fig_F5(); fig_F9()
    run_rf("F6", fig_F6); run_rf("F7", fig_F7); run_rf("F8", fig_F8)
    for fn in (fig_A1_isosize, fig_A2_depth_heatmap, fig_A3_frontier, fig_A4_cost_of_exactness, fig_A5_forest_classes,
               fig_B1_mechanisms, fig_B2_cost_heatmap, fig_B3_bce, fig_B4_steps, fig_B5_nscaling,
               fig_C3_interventions, fig_C4_stability_panels):
        fn()
    run_rf("C1", fig_C1_capacity_maps); run_rf("C2", fig_C2_methods)


if __name__ == "__main__":
    main()
