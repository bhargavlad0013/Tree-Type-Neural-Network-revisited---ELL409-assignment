"""Section 3 gate tests (spec section 12). Tests that need the zoo / image sets are skipped LOUDLY if they are missing."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from ttnn.config import REPO, load_config
from ttnn.data import _p, make_task
from ttnn.features import load_views
from ttnn.rf import attrib, display, zoo
from ttnn.rf.images import HeldOut, check_sets, display_image, load_sets, RF_DIR
from ttnn.rf.pipeline import NET_RES, baseline_image, get_phi, load_native, to_net_input, get_state
from ttnn.rf.stats import KS, centre_mass, cell_order, curves_from_scores, effective_area, variants
from ttnn.tree import score_ref

TASKS = ["cifar_catdog", "catsdogs"]


def _root(task):
    return _p(load_config(overrides={"task.name": task}), "cache")


def _linear(seed=0, d=64):
    torch.manual_seed(seed)
    return nn.Linear(d, 1)


# ---- 1 differentiable pipeline equals the cached features
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("view", ["low", "mid", "sem"])
def test_1_pipeline_equals_cached_features(task, view):
    cfg = load_config(overrides={"task.name": task}); t = make_task(cfg); V = load_views(cfg, t)
    sel = np.sort(np.random.default_rng(0).choice(len(t.train_idx), 64, replace=False))
    phi = get_phi(task, view)
    x = to_net_input(load_native(task, view, t.train_idx[sel], _root(task)), task, view)
    with torch.no_grad():
        f = phi(x)
    assert float((f - V.train[view][sel][:, :64]).abs().max()) < 1e-4
    x = x[:4].clone().requires_grad_(True)
    phi(x).sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad != 0).any()


# ---- 5 occlusion consistency
@pytest.mark.parametrize("view", ["low", "mid"])
def test_5_occlusion_consistency(view):
    task = "cifar_catdog"
    phi, base = get_phi(task, view), baseline_image(view)
    R = NET_RES[view]
    x = to_net_input(load_native(task, view, np.array([100]), _root(task)), task, view)[0]
    net = _linear(1)
    g = lambda im: float(net(phi(im if im.dim() == 4 else im.unsqueeze(0))))
    with torch.no_grad():
        full = attrib.occluded_batch(x, base, wins=[(0, 0, R)])
        assert abs(g(full) - g(base)) < 1e-6 and abs((g(x) - g(full)) - (g(x) - g(base))) < 1e-6
        zero = attrib.occluded_batch(x, base, wins=[(0, 0, 0)])
        assert float((zero[0] - x).abs().max()) == 0.0
        flat = base[0]
        feats = attrib.phi_with_occlusions(phi, flat, base)
        gg = net(feats).squeeze(1)
        m = attrib.occ_pixel_map(float(gg[0]), gg[1:], R)
    assert float(np.abs(m).max()) < 1e-5


# ---- 6 CAM exactness, 7 template exactness
@pytest.mark.parametrize("view", ["mid", "sem"])
def test_6_cam_exact(view):
    task = "catsdogs"
    phi = get_phi(task, view)
    net = _linear(2)
    x = to_net_input(load_native(task, view, np.array([50]), _root(task)), task, view)[0]
    cam, g_x, const = attrib.cam_map(phi, net, x)
    assert abs(cam.sum() - (g_x - const)) < 1e-4
    # g(u = 0) computed numerically: u = 0 -> scaler -> PCA -> node
    with torch.no_grad():
        z = ((torch.zeros(1, phi.s_mu.shape[0]) - phi.s_mu) / phi.s_sd - phi.pca_mu) @ phi.W.T
        assert abs(float(net(z)) - const) < 1e-4


def test_7_template_exact():
    task = "cifar_catdog"
    phi = get_phi(task, "low")
    net = _linear(3)
    x = to_net_input(load_native(task, "low", np.array([7]), _root(task)), task, "low")[0]
    w, c = attrib.template_image(phi, net)
    with torch.no_grad():
        g = float(net(phi(x.unsqueeze(0))))
    assert abs(attrib.template_score(w, c, x) - g) < 1e-5


# ---- 4 IG completeness (random MLP node on the real pipeline; the zoo nodes are logged by the run script)
def test_4_ig_completeness():
    task, view = "catsdogs", "mid"
    phi, base = get_phi(task, view), baseline_image(view)
    torch.manual_seed(0)
    net = nn.Linear(64, 1)
    net.weight.data *= 6                                  # a node with a real score change between image and baseline
    fn = lambda f: net(f).squeeze(1)
    x = to_net_input(load_native(task, view, np.arange(10, 18), _root(task)), task, view)
    errs = []
    for k in range(len(x)):
        maps, used, err = attrib.integrated_gradients(phi, [fn], x[k], base, 32, max_steps=512)   # implementation check; production uses the spec's cap of 128
        errs.append(err[0])
    assert np.mean(np.array(errs) < 0.02) >= 0.95, errs


# ---- 8 faithfulness endpoints
def test_8_faithfulness_endpoints():
    task, view = "catsdogs", "mid"
    phi, base = get_phi(task, view), baseline_image(view)
    net = _linear(4)
    x = to_net_input(load_native(task, view, np.array([5]), _root(task)), task, view)[0]
    m64 = np.random.default_rng(0).normal(size=(64, 64))
    order = cell_order(m64, 1.0)
    dele, ins = variants(x, base, order)
    with torch.no_grad():
        gd, gi = net(phi(dele)).squeeze(1).numpy(), net(phi(ins)).squeeze(1).numpy()
        gx, gb = float(net(phi(x.unsqueeze(0)))), float(net(phi(base)))
    assert abs(gd[0] - gx) < 1e-5 and abs(gd[-1] - gb) < 1e-5 and abs(gi[0] - gb) < 1e-5 and abs(gi[-1] - gx) < 1e-5
    d, i = curves_from_scores(gd, gi, gx, gb)
    assert abs(d[0] - 1) < 1e-5 and abs(i[-1] - 1) < 1e-4 and len(KS) == 17


# ---- 9 map statistics
def test_9_map_statistics():
    assert abs(effective_area(np.ones((64, 64))) - 1) < 1e-12
    d = np.zeros((64, 64)); d[10, 20] = 3.0
    assert abs(effective_area(d) - 1 / 4096) < 1e-12
    assert abs(centre_mass(np.ones((64, 64))) - 0.5) < 1e-9


# ---- 11 alignment and orientation (runs on the actual overlay pipeline, including the display upsampling)
def _toy():
    R = 32
    x = torch.full((3, R, R), 0.5)
    x[:, 0:12, 18:30] = torch.tensor([1.0, 0.1, 0.1]).view(3, 1, 1)             # red square, top-RIGHT (asymmetric under x/y swap)
    w = torch.zeros(3, R, R); w[0, 0:16, 16:32] = 1.0                           # toy node = red-channel template of the top-right quadrant
    base = torch.full((1, 3, R, R), 0.5)
    phi = lambda im: im.reshape(im.shape[0], -1)                                 # identity "pipeline"
    node = lambda f: (f * w.reshape(1, -1)).sum(1)
    return x, base, phi, node


def _overlay_peak(bug=None):
    x, base, phi, node = _toy()
    R = x.shape[-1]
    wins = attrib.window_positions(R)
    xb = torch.cat([x.unsqueeze(0), attrib.occluded_batch(x, base, wins)])
    g = node(phi(xb))
    m = attrib.to_display(attrib.occ_pixel_map(float(g[0]), g[1:], R))
    img = np.asarray(x.permute(1, 2, 0).numpy(), dtype=np.float32)
    img256 = np.asarray(torch.nn.functional.interpolate(x[None], size=(256, 256), mode="nearest")[0].permute(1, 2, 0).numpy())
    up = display.upsample_map(m, 256, bug)
    r, c = np.unravel_index(np.argmax(up), up.shape)
    plain = display.overlay(img256, np.zeros((64, 64), np.float32), vmax=1.0, _bug="rgb" if bug == "rgb" else None)
    sq = plain[10:90, 140:240]                                                    # inside the red square (rows 0-96, cols 144-240 at 256)
    return (r, c), float(sq[..., 0].mean() - sq[..., 2].mean())


def test_11_alignment_and_orientation():
    (r, c), red_minus_blue = _overlay_peak()
    assert r < 128 and c >= 128, f"occlusion peak at ({r},{c}) is not in the top-right quadrant"
    assert red_minus_blue > 0, "the red square is not red in the display image"
    for bug in ("transpose", "flipv", "rgb"):
        (r2, c2), rb2 = _overlay_peak(bug)
        failed = not (r2 < 128 and c2 >= 128 and rb2 > 0)
        assert failed, f"test 11 did not catch the injected '{bug}' bug"


# ---- 13 determinism and cache fingerprints
def test_13_determinism_and_cache():
    from ttnn.rf.compute import fingerprint
    assert fingerprint("cifar_catdog", "mid") == fingerprint("cifar_catdog", "mid")
    assert fingerprint("cifar_catdog", "mid") != fingerprint("cifar_catdog", "sem")
    assert fingerprint("cifar_catdog", "mid") != fingerprint("cifar_catdog", "mid", extra="changed")
    task, view = "catsdogs", "mid"
    phi, base = get_phi(task, view), baseline_image(view)
    x = to_net_input(load_native(task, view, np.array([3]), _root(task)), task, view)[0]
    a, b = attrib.phi_with_occlusions(phi, x, base), attrib.phi_with_occlusions(phi, x, base)
    assert torch.equal(a, b)


# ---- 2, 3, 12 need the zoo and the saved image sets
def _zoo_models():
    """Z1-Z6 only: Z7 (forest) and Z8 (HOG) are Tier 2 and use their own file layout."""
    return sorted(f for f in (REPO / "results" / "rf" / "zoo").glob("*/*.pt") if f.parent.name in ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6"))


def test_2_zoo_reproduces_stored_runs():
    files = _zoo_models()
    if not files:
        pytest.skip("SKIPPED LOUDLY: zoo not built")
    n = 0
    for f in files:
        meta = zoo.load_model(f)["meta"]
        ref = zoo.stored_reference(meta)
        if ref is None:
            continue
        n += 1
        if meta["kind"] == "tree":
            assert ref["N"] == meta["N"] and ref["P"] == meta["P"], (f.name, ref["N"], meta["N"])
        assert ref["e_tr"] == meta["train_err"] and abs(ref["e_val"] - meta["val_err"]) < 1e-9 and abs(ref["e_test"] - meta["test_err"]) < 1e-9, f.name
    assert n > 100, f"only {n} zoo models matched a stored run"


@pytest.mark.parametrize("task", TASKS)
def test_3_scorer_agreement(task):
    f = zoo.ZOO_DIR / "Z2" / (zoo.spec_id(dict(zoo="Z2", task=task, view="mid", kind="tree", h=8, rho=0.0, seed=0)) + ".pt")
    if not f.exists():
        pytest.skip("SKIPPED LOUDLY: zoo not built")
    m = zoo.load_model(f)
    H = HeldOut(task)
    pos = np.random.default_rng(0).choice(len(H.pool_idx), 200, replace=False)
    x = to_net_input(load_native(task, "mid", H.pool_idx[pos], H.cache_root), task, "mid")
    with torch.no_grad():
        f_img = get_phi(task, "mid")(x)
    s_img, s_ref = score_ref(m["tree"], f_img), score_ref(m["tree"], H.feats("mid")[pos])
    assert torch.equal(s_img >= 0, s_ref >= 0)
    assert float((s_img - s_ref).abs().max()) < 1e-5


@pytest.mark.parametrize("task", TASKS)
def test_12_image_sets(task):
    p = RF_DIR / f"rf_display_ids_{task}.json"
    if not p.exists():
        pytest.skip("SKIPPED LOUDLY: image sets not drawn yet")
    check_sets(HeldOut(task), load_sets(task))
