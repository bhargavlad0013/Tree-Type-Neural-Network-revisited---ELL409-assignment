"""facts_rf.json: every number the text will quote, plus the pre-registered hypotheses H-RF1..H-RF8 evaluated from the saved tables."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .rf_common import OUT3, RES, TASKS

N = lambda x: None if (isinstance(x, float) and np.isnan(x)) else (float(x) if isinstance(x, (np.floating, float)) else (int(x) if isinstance(x, (np.integer,)) else x))


def build_facts(tier2: bool = False) -> dict:
    rt2 = pd.read_csv(OUT3 / "RT2_faithfulness.csv")
    rt4 = pd.read_csv(OUT3 / "RT4_map_statistics.csv")
    rt3 = pd.read_csv(OUT3 / "RT3_sanity_scores.csv")
    c = pd.read_csv(OUT3 / "RT5a_concept_correlations.csv")
    iv = pd.read_csv(OUT3 / "RT5b_interventions.csv")
    f = {"image_sets": {t: "rf_display_ids_%s.json" % t for t in TASKS}, "hypotheses": {}}
    roots = rt4[(rt4.node == 0)]
    # H-RF1: occlusion vs IG agreement (mid roots) and both beating random in deletion
    h1 = {}
    for t in TASKS:
        g2 = rt2[(rt2.task == t) & (rt2.view == "mid")]
        h1[t] = {m: dict(gain_occ=N(g2[(g2.model == m) & (g2.method == "occ")].gain.iloc[0]), gain_occ_lo=N(g2[(g2.model == m) & (g2.method == "occ")].gain_lo.iloc[0]),
                         gain_ig=N(g2[(g2.model == m) & (g2.method == "ig")].gain.iloc[0]), gain_ig_lo=N(g2[(g2.model == m) & (g2.method == "ig")].gain_lo.iloc[0]),
                         frac_occ_beats_random=N(g2[(g2.model == m) & (g2.method == "occ")].frac_beats_random.iloc[0]), frac_ig_beats_random=N(g2[(g2.model == m) & (g2.method == "ig")].frac_beats_random.iloc[0]))
                 for m in g2.model.unique()}
    f["hypotheses"]["H-RF1_agreement"] = pd.read_csv(OUT3 / "RT10a_method_agreement.csv").to_dict("records")
    f["hypotheses"]["H-RF1_faithfulness_gains_mid"] = h1
    # H-RF2: centre mass above 0.5
    cm = roots[(roots.stat == "CM") & (roots.view.isin(["mid", "sem"]))]
    f["hypotheses"]["H-RF2_centre_mass"] = cm[["task", "view", "model", "mean", "ci_lo", "ci_hi"]].to_dict("records")
    # H-RF3: views
    f["hypotheses"]["H-RF3_view_stats"] = roots[roots.model.str.startswith("h8_")][["task", "view", "model", "stat", "mean", "ci_lo", "ci_hi"]].to_dict("records")
    # H-RF5: capacity vs faithfulness (mid)
    f["hypotheses"]["H-RF5_capacity"] = rt2[(rt2.view == "mid") & (rt2.method == "occ")][["task", "model", "AUC_del", "AUC_ins", "gain", "gain_lo", "gain_hi"]].to_dict("records")
    # H-RF7: concept correlations of the roots
    f["hypotheses"]["H-RF7_concepts"] = c.pivot_table(index=["task", "property"], columns="model", values="spearman").reset_index().to_dict("records")
    # H-RF8: patch shuffle retention mid vs sem
    f["hypotheses"]["H-RF8_patch_shuffle"] = iv[iv.edit == "patch_shuffle"][["task", "model", "view", "retained_mean", "ci_lo", "ci_hi"]].to_dict("records")
    f["interventions_all"] = iv.to_dict("records")
    f["sanity"] = rt3.to_dict("records")
    ig = {}
    for t in TASKS:
        st = json.load(open(RES / f"ig_steps_{t}.json"))
        d = pd.DataFrame(st)
        ig[t] = dict(n_maps=len(d), frac_ok_at_32=float((d.steps == 32).mean()), frac_rel_err_below_2pct_final=float((d.rel_err <= 0.02).mean()),
                     steps_hist={int(k): int(v) for k, v in d.steps.value_counts().items()}, median_rel_err=float(d.rel_err.median()))
    f["ig_completeness"] = ig
    zoo = pd.read_csv(OUT3 / "RT1_zoo.csv")
    f["zoo"] = dict(n_models=len(zoo), table="RT1_zoo.csv")
    if tier2 and (OUT3 / "RT7_stability_across_h.csv").exists():
        st = pd.read_csv(OUT3 / "RT7_stability_across_h.csv")
        f["hypotheses"]["H-RF6_stability_vs_h"] = st.to_dict("records")
    (OUT3 / "facts_rf.json").write_text(json.dumps(f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("[facts] facts_rf.json written")
    return f
