"""Phase 0 gates (spec section 9, tests 1-5, 8, 9). Synthetic data only."""
import copy

import numpy as np
import pytest
import torch
from sklearn.datasets import make_moons

from ttnn.config import config_hash, load_config
from ttnn.evaluate import error_vs_m
from ttnn.node import build_net
from ttnn.size import P_cumulative, fallback_share, p_formula, p_node, tree_P
from ttnn.tree import best_first_order, grow_tree, score_ref


def cfg_for(width, L=1, mode="faithful", **node):
    cfg = load_config()
    cfg["node"].update(width=width, n_hidden=L, **node)
    cfg["tree"]["mode"] = mode
    return cfg


def gaussian_data(n=1000, d=20, flip=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    w = torch.randn(d, generator=g)
    y = (X @ w >= 0).long()
    k = int(round(flip * n))
    perm = torch.randperm(n, generator=g)[:k]
    y[perm] = 1 - y[perm]
    return X, y


def err(tree, X, y):
    return int(((score_ref(tree, X) >= 0) != (y == 1)).sum())


def test_1_toy():
    Xn, yn = make_moons(600, noise=0.35, random_state=0)
    X, y = torch.tensor(Xn, dtype=torch.float32), torch.tensor(yn)
    tree = grow_tree(X, y, cfg_for(2), 0, progress=False)
    assert tree.unresolved_count == 0, f"toy: {tree.unresolved_count} unresolved"
    assert err(tree, X, y) == 0


@pytest.mark.parametrize("L", [0, 1, 2])
@pytest.mark.parametrize("mode", ["faithful", "pruned"])
def test_2_invariant(L, mode):
    X, y = gaussian_data()
    tree = grow_tree(X, y, cfg_for(4 if L else 0, L, mode), 0, progress=False)
    if tree.unresolved_count == 0:
        assert err(tree, X, y) == 0
    else:  # not interpolating; the invariant says nothing, but the run must be flagged
        assert any(tree.unresolved)


def _split_data():
    X, y = gaussian_data(n=300, d=10, flip=0.1, seed=1)
    Xv, yv = gaussian_data(n=300, d=10, flip=0.0, seed=2)
    Xt, yt = gaussian_data(n=300, d=10, flip=0.0, seed=3)
    return X, y, Xv, yv, Xt, yt


@pytest.mark.parametrize("width,L", [(0, 0), (3, 1), (4, 2)])
def test_3_evaluator_equals_reference(width, L):
    X, y, Xv, yv, Xt, yt = _split_data()
    tree = grow_tree(X, y, cfg_for(width, L), 0, progress=False)
    N = len(tree)
    splits = {"train": (X, y), "val": (Xv, yv), "test": (Xt, yt)}
    res = error_vs_m(tree, splits)
    order = res["order"]
    assert order == best_first_order(tree)
    ms = sorted({1, 2, max(1, N // 2), N})
    for name, (Xs, ys) in splits.items():
        for m in ms:
            s = score_ref(tree, Xs, included=set(order[:m]))
            ref = float(((s >= 0) != (ys == 1)).float().mean())
            assert res["err"][name][m - 1] == ref, f"{name} m={m}: {res['err'][name][m-1]} != {ref}"
    # full tree equals included=None
    assert res["err"]["train"][-1] == float(((score_ref(tree, X) >= 0) != (y == 1)).float().mean())
    # error at m=1 is the root's own error
    root_err = float(((tree.net[0](X).squeeze(1) >= 0) != (y == 1)).float().mean()) if tree.net[0] is not None else None
    if root_err is not None:
        assert res["err"]["train"][0] == root_err


def test_4_best_first():
    X, y, *_ = _split_data()
    tree = grow_tree(X, y, cfg_for(0, 0), 0, progress=False)
    order = best_first_order(tree)
    pos = {n: i for i, n in enumerate(order)}
    assert sorted(order) == list(range(len(tree))) and order[0] == 0
    for n in order[1:]:
        assert pos[tree.parent[n]] < pos[n], f"node {n} before its parent"
    assert score_ref(tree, X, included=set(order)).equal(score_ref(tree, X))


@pytest.mark.parametrize("L,h", [(0, 0), (1, 1), (1, 8), (2, 5), (3, 4)])
def test_5_size_formula(L, h):
    d = 7
    n = sum(p.numel() for p in build_net(d, h, L).parameters())
    assert n == p_formula(d, h, L)
    if L == 1:
        assert n == h * (d + 2) + 1


def test_5_size_tree():
    X, y, *_ = _split_data()
    tree = grow_tree(X, y, cfg_for(3, 1), 0, progress=False)
    order = best_first_order(tree)
    Pm = P_cumulative(tree, order)
    assert Pm[-1] == tree_P(tree)
    assert all(b > a for a, b in zip(Pm, Pm[1:])), "P_m not strictly increasing"
    assert tree_P(tree) == sum(p_node(tree, i) for i in range(len(tree))) + len(tree) - 1
    const_nodes = [i for i in range(len(tree)) if tree.net[i] is None]
    assert all(p_node(tree, i) == 1 for i in const_nodes)
    assert 0.0 <= fallback_share(tree) <= 1.0


def test_8_determinism():
    X, y, *_ = _split_data()
    cfg = cfg_for(3, 1)
    a, b = grow_tree(X, y, cfg, 0, progress=False), grow_tree(X, y, cfg, 0, progress=False)
    assert (len(a), tree_P(a)) == (len(b), tree_P(b))
    assert a.n_err == b.n_err and a.edge_w == b.edge_w
    sp = {"train": (X, y)}
    assert np.array_equal(error_vs_m(a, sp)["err"]["train"], error_vs_m(b, sp)["err"]["train"])
    c = grow_tree(X, y, cfg, 1, progress=False)
    w0 = lambda t: t.net[0][0].weight.detach()
    assert not torch.equal(w0(a), w0(c)), "different seeds gave identical root init/weights"


def test_9_faithful_vs_pruned():
    X, y, *_ = _split_data()
    f = grow_tree(X, y, cfg_for(3, 1, "faithful"), 0, keep_idx=True, progress=False)
    p = grow_tree(X, y, cfg_for(3, 1, "pruned"), 0, keep_idx=True, progress=False)
    assert err(f, X, y) == 0 and err(p, X, y) == 0 or f.unresolved_count or p.unresolved_count
    # Root fit is identical (same data, same seed) so its children are comparable.
    assert f.n_err[0] == p.n_err[0]
    for side in ("child_A", "child_B"):
        cf, cp = getattr(f, side)[0], getattr(p, side)[0]
        assert (cf == -1) == (cp == -1)
        if cf != -1:
            sf, sp = set(f.node_idx[cf].tolist()), set(p.node_idx[cp].tolist())
            assert sp <= sf, f"pruned {side} subset not within faithful subset"
            assert f.edge_w[cf] == p.edge_w[cp]


def test_config_unknown_key_raises():
    with pytest.raises(KeyError):
        load_config(overrides={"node.widht": 3})
    a, b = load_config(), load_config(overrides={"node.width": 99})
    assert config_hash(a) != config_hash(b)
    c = load_config(overrides={"exp_name": "other"})
    assert config_hash(a) == config_hash(c)
