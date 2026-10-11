"""Section 2 gate tests (spec section 9): noise, protocols, metrics, N2-N4, subsets, trees, analysis, determinism."""
import copy
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ttnn.config import REPO, config_hash
from ttnn.dd_analysis import DETECT, analyse_setting, interp_threshold, stats
from ttnn.dd_sweep import G_P1
from ttnn.ddroot import S2, dd_config, dd_is_done, dd_run_id, fit_p1, fit_p2, metrics, prepare, run_dd
from ttnn.evaluate import error_vs_m
from ttnn.noise import NoiseDraw, class_flip_rates, n_flips, nested_class_subset
from ttnn.tree import grow_tree, score_ref


def synth(n=400, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    w = torch.randn(d, generator=g)
    return X, (X @ w >= 0).long()


# ---- 1 noise N1
def test_1_noise_n1():
    X, y = synth(5000, 64)
    d0 = NoiseDraw("flip_uniform", "t", 0, X.numpy(), y.numpy())
    prev = set()
    for rho in (0.05, 0.1, 0.2, 0.3):
        Xt, yt, flip = d0.apply(rho)
        assert len(flip) == int(round(rho * 5000)) == n_flips(rho, 5000)
        assert (yt[flip] != y.numpy()[flip]).all() and (np.delete(yt, flip) == np.delete(y.numpy(), flip)).all()
        assert prev <= set(flip.tolist()), "flip sets not nested"
        prev = set(flip.tolist())
        rates = class_flip_rates(y.numpy(), flip)
        assert all(abs(r - rho) < 0.03 for r in rates.values()), rates
    assert np.array_equal(d0.apply(0.2)[2], NoiseDraw("flip_uniform", "t", 0, X.numpy(), y.numpy()).apply(0.2)[2])
    assert not np.array_equal(d0.apply(0.2)[2], NoiseDraw("flip_uniform", "t", 1, X.numpy(), y.numpy()).apply(0.2)[2])
    assert len(d0.apply(0.0)[2]) == 0


def _h(t):
    return hashlib.sha1(t.numpy().tobytes()).hexdigest()


def test_1_noise_leaves_heldout_untouched():
    cfg = dd_config({"task.name": "cifar_catdog", "dd.strength": 0.2})
    from ttnn.runner import get_data
    task, views = get_data(cfg)
    before = [_h(views.val["mid"]), _h(views.test["mid"]), _h(task.y_val), _h(task.y_test)]
    prepare(cfg)
    after = [_h(views.val["mid"]), _h(views.test["mid"]), _h(task.y_val), _h(task.y_test)]
    assert before == after


# ---- 3 protocols
def test_3_protocols():
    X, y = synth(300, 8)
    cfg = dd_config()
    nc = cfg["node"]
    fit = fit_p1(X, y, 16, 1, 5, nc)
    assert fit.n_err == 0 and fit.steps_used % nc["check_every"] == 0
    assert int(((fit.z >= 0) != (y == 1)).sum()) == 0
    seen = []
    net, steps, _ = fit_p2(X, y, 16, 1, 5, nc, steps=S2, checkpoints=[10, 4000], ckpt_fn=lambda n_, s: seen.append(s))
    assert steps == S2 == 4000 and seen == [10, 4000]
    # same seed, 20 steps: identical weights (shared init and optimiser path)
    nc20 = dict(nc, steps_base=20, steps_per_h=0, steps_cap=20)
    f20 = fit_p1(X, y + 0 * y if False else (torch.rand(300, generator=torch.Generator().manual_seed(1)) > 0.5).long(), 16, 1, 9, nc20)
    yy = (torch.rand(300, generator=torch.Generator().manual_seed(1)) > 0.5).long()
    n20, st, _ = fit_p2(X, yy, 16, 1, 9, nc20, steps=20)
    assert f20.steps_used == 20 and st == 20
    for a, b in zip(f20.net.parameters(), n20.parameters()):
        assert torch.equal(a, b)


# ---- 4 metrics
def test_4_metrics():
    n = 20
    y = torch.tensor([0, 1] * 10)
    yt = y.clone(); flip = torch.tensor([0, 1, 2]); yt[flip] = 1 - yt[flip]
    z_tr = torch.where(yt == 1, 1.0, -1.0)                       # interpolates y~
    yv, yte = torch.tensor([0, 1, 1, 0, 1]), torch.tensor([1, 0, 0])
    z_v = torch.tensor([-1., 1., -1., -1., 1.]); z_t = torch.tensor([1., 1., -1.])
    m = metrics(z_tr, z_v, z_t, yt, y, yv, yte, flip)
    assert m["e_tr"] == 0.0 and m["phi"] == 1.0
    assert m["e_ct"] == pytest.approx(len(flip) / n)
    ev, et = 1 / 5, 1 / 3
    assert m["e_val"] == pytest.approx(ev) and m["e_test"] == pytest.approx(et)
    assert m["e_H"] == pytest.approx((5 * ev + 3 * et) / 8)
    m0 = metrics(z_tr, z_v, z_t, y, y, yv, yte, torch.tensor([], dtype=torch.long))
    assert np.isnan(m0["phi"])


# ---- 5 N2
def test_5_n2_ambiguity():
    X, y = synth(2000, 10)
    X = X + 0.8 * torch.randn_like(X)
    y_noisy_labels = y
    d2 = NoiseDraw("flip_ambiguity", "t", 0, X.numpy(), y.numpy())
    d1 = NoiseDraw("flip_uniform", "t", 0, X.numpy(), y.numpy())
    f2, f1 = d2.apply(0.2)[2], d1.apply(0.2)[2]
    assert d2.abs_z[f2].mean() < d2.abs_z[f1].mean(), "N2 flips are not concentrated at the boundary"
    assert set(d2.apply(0.1)[2].tolist()) <= set(d2.apply(0.2)[2].tolist())


# ---- 6 N3/N4
def test_6_feature_noise():
    X = np.random.default_rng(0).standard_normal((5000, 64)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    for kind in ("feat_gauss", "feat_t"):
        dr = NoiseDraw(kind, "t", 0, X, y)
        for s in (0.5, 1.0, 2.0):
            Xt, yt, fl = dr.apply(s)
            assert abs((Xt - X).std() / s - 1) < 0.03, (kind, s)
            assert (yt == y).all() and len(fl) == 0
    e = (NoiseDraw("feat_t", "t", 0, X, y).apply(1.0)[0] - X).ravel()
    kurt = ((e - e.mean()) ** 4).mean() / e.var() ** 2 - 3
    assert kurt > 3, kurt
    cfg = dd_config({"task.name": "cifar_catdog"})
    from ttnn.runner import get_data
    _, views = get_data(cfg)
    assert np.all(np.abs(views.train["mid"][:, :64].numpy().var(0) - 1) < 0.01)


# ---- 7 subsets
def test_7_subsets():
    y = np.array([0] * 2508 + [1] * 2492)
    np.random.default_rng(3).shuffle(y)
    s1250, s2500 = nested_class_subset(y, 1250), nested_class_subset(y, 2500)
    assert set(s1250) <= set(s2500) and len(s1250) == 1250 and len(s2500) == 2500
    for s, n in ((s1250, 1250), (s2500, 2500)):
        c = np.bincount(y[s], minlength=2)
        assert abs(c[0] - c[1]) <= 1


# ---- 8 tree under noise
def test_8_tree_under_noise():
    X, y = synth(300, 8)
    d = NoiseDraw("flip_uniform", "t", 0, X.numpy(), y.numpy())
    _, yt, flip = d.apply(0.2)
    yt = torch.tensor(yt)
    cfg = dd_config({"node.width": 4})
    tree = grow_tree(X, yt, cfg, 0, progress=False)
    ev = error_vs_m(tree, {"train": (X, yt), "clean": (X, y)})
    ref = lambda yy: float(((score_ref(tree, X) >= 0) != (yy == 1)).float().mean())
    assert ev["err"]["train"][-1] == ref(yt) and ev["err"]["clean"][-1] == ref(y)
    if tree.unresolved_count == 0:
        assert ref(yt) == 0.0


# ---- 10 analysis
def _synth_df(shape, S=5, noise=0.003, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(S):
        for h in G_P1:
            etr = max(0.0, 0.3 * (1 - h / 32)) if h < 32 else 0.0
            lh = np.log2(max(h, 1))
            e = {"dd": 0.2 + 0.1 * np.exp(-((lh - 5) ** 2) / 1.5) - 0.03 * (lh > 6) * (1 - np.exp(-(lh - 6))),
                 "mono": 0.3 - 0.01 * lh, "flat": 0.25}[shape]
            rows.append(dict(task="t", kind="flip_uniform", strength=0.2, protocol="P1", n=5000, L=1, h=h, seed=s, e_tr=etr,
                             e_ct=0.1, phi=1.0, e_H=e + noise * rng.standard_normal(), bce_H=0.5, steps_used=100, hit_step_cap=False, status="ok"))
    return pd.DataFrame(rows)


def test_10_analysis():
    r = analyse_setting(_synth_df("dd"), B=300)
    assert r["detected"] and r["h_interp"] == 32 and r["h_peak"] == 32
    assert r["ci"]["d_up"][0] > DETECT and r["ci"]["d_down"][0] > DETECT
    assert not analyse_setting(_synth_df("mono"), B=300)["detected"]
    assert not analyse_setting(_synth_df("flat"), B=300)["detected"]
    a, b = analyse_setting(_synth_df("dd"), B=300), analyse_setting(_synth_df("dd"), B=300)
    assert a["ci"] == b["ci"], "bootstrap not reproducible"
    hs = np.array(G_P1)
    assert interp_threshold(hs, np.full(len(hs), 0.2)) is None
    blip = np.where(hs < 32, 0.2, 0.0); blip[hs == 128] = 0.01
    assert interp_threshold(hs, blip) == 192, "an optimisation blip at a larger width must push h_interp up"
    assert stats(hs, np.full(len(hs), 0.2), np.full(len(hs), 0.2), 1, 5000)["h_interp"] is None


# ---- 11 determinism / resume / hash
def test_11_determinism_resume_hash():
    cfg = dd_config({"task.name": "cifar_catdog", "node.width": 4, "dd.strength": 0.1, "seed": 1})
    a, b = run_dd(cfg), run_dd(cfg)
    for k in ("e_tr", "e_ct", "phi", "e_H", "bce_H", "steps_used"):
        assert a[k] == b[k], k
    c = run_dd(dd_config({"task.name": "cifar_catdog", "node.width": 4, "dd.strength": 0.1, "seed": 2}))
    assert (a["e_tr"], a["e_H"]) != (c["e_tr"], c["e_H"])
    base = config_hash(cfg)
    for k, v in (("node.lr", 0.01), ("node.steps_base", 1300), ("dd.protocol", "P2"), ("dd.S2", 100), ("node.margin", 2.0), ("dd.strength", 0.2)):
        assert config_hash(dd_config({**{"task.name": "cifar_catdog", "node.width": 4, "dd.strength": 0.1, "seed": 1}, k: v})) != base, k
    assert dd_run_id(cfg) == dd_run_id(copy.deepcopy(cfg))


# ---- 2 reproduction (needs Section 1 results) and 9 tree == root at N = 1 (needs DD results)
def test_2_reproduction_of_section1():
    fs = glob.glob(str(REPO / "results" / "runs" / "cifar_catdog__h64L1__faithful__midd64__s0__*.json"))
    fs = [f for f in fs if "__x4" not in f]
    if not fs:
        pytest.skip("SKIPPED LOUDLY: Section 1 results not found")
    s1 = json.loads(Path(fs[0]).read_text())
    assert s1["N"] == 1 and not s1["nodes"][0]["hit_step_cap"]
    r = run_dd(dd_config({"task.name": "cifar_catdog", "node.width": 64, "seed": 0, "dd.strength": 0.0}))
    assert abs(r["e_tr"] - s1["final"]["train"]) < 1e-6 and abs(r["e_val"] - s1["final"]["val"]) < 1e-6 and abs(r["e_test"] - s1["final"]["test"]) < 1e-6


def test_9_tree_equals_root_when_single_node():
    from ttnn.dd_analysis import load_rows
    rows = load_rows()
    T = rows[(rows.what == "tree") & (rows.status == "ok") & (rows.N == 1)] if len(rows) else rows
    if len(T) == 0:
        pytest.skip("SKIPPED LOUDLY: no DD-T runs with N = 1 yet")
    R = rows[(rows.what == "root") & (rows.status == "ok") & (rows.kind == "flip_uniform") & (rows.protocol == "P1") & (rows.n == 5000) & (rows.L == 1)]
    checked = 0
    for _, t in T.iterrows():
        r = R[(R.task == t.task) & (R.strength == t.strength) & (R.h == t.h) & (R.seed == t.seed)]
        if len(r) == 1:
            assert r.iloc[0].e_H == t.e_H and r.iloc[0].e_tr == t.e_tr
            checked += 1
    print(f"test 9: checked {checked} N=1 trees against DD-R1")
