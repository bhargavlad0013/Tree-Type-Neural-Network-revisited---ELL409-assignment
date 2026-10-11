"""Gate tests 6, 7, 12, 13 (synthetic, no downloads)."""
import inspect

import numpy as np
import torch

from ttnn.data import split_indices, stratified_pick
from ttnn.features import build_views
from ttnn.forest import forest_error_vs_m, grow_forest, score_ref_forest, predict_forest
from ttnn.config import load_config


def test_6_splits_and_mapping():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 10, 6000)
    is_train = np.arange(6000) < 5000
    lab, train_pool, test, names = split_indices("cifar_catdog", labels, is_train, {"split_seed": 0})
    assert set(np.unique(lab[train_pool])) == {0, 1} and names == ["cat", "dog"]
    assert (lab[train_pool][labels[train_pool] == 3] == 0).all() and (lab[train_pool][labels[train_pool] == 5] == 1).all()
    assert set(labels[train_pool]) == {3, 5} and set(labels[test]) == {3, 5}
    tr = stratified_pick(lab, train_pool, 400, 0)
    va = stratified_pick(lab, np.setdiff1d(train_pool, tr), 150, 1)
    assert len(tr) == 400 and len(va) == 150
    assert not (set(tr) & set(va)) and not (set(tr) & set(test)) and not (set(va) & set(test))
    assert np.array_equal(tr, stratified_pick(lab, train_pool, 400, 0)), "stratified_pick not deterministic"
    # exact total + proportions within 1 sample of the pool proportion
    p = np.bincount(lab[train_pool]) / len(train_pool)
    assert (np.abs(np.bincount(lab[tr]) - 400 * p) <= 1).all()


def test_7_views_label_free_and_no_leak():
    assert "y" not in inspect.signature(build_views).parameters
    assert not any("label" in p or p.startswith("y") for p in inspect.signature(build_views).parameters)
    rng = np.random.default_rng(0)
    src = {"mid": rng.normal(size=(500, 40)).astype(np.float32), "low": rng.integers(0, 255, (500, 4, 4, 3)).astype(np.uint8)}
    tr, va = np.arange(0, 300), np.arange(300, 400)
    a = build_views(src, tr, va, np.arange(400, 450), d_max=8)
    b = build_views(src, tr, va, np.arange(450, 500), d_max=8)       # different test set
    for v in src:
        assert np.allclose(a.state[v]["pca_components"], b.state[v]["pca_components"], atol=1e-6)
        assert torch.allclose(a.train[v], b.train[v])
        C = a.state[v]["pca_components"]
        assert np.allclose(C @ C.T, np.eye(8), atol=1e-4)


def _three_class():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(240, 6, generator=g)
    y = ((X[:, 0] > 0.3).long() + (X[:, 1] > 0.0).long() * 2) % 3
    return X, y


def _cfg(width=3):
    c = load_config()
    c["node"].update(width=width, n_hidden=1)
    return c


def test_13_ovr_invariant():
    X, y = _three_class()
    forest = grow_forest(X, y, 3, _cfg(), 0, progress=False)
    if all(t.unresolved_count == 0 for t in forest):
        assert float((predict_forest(score_ref_forest(forest, X)) == y).float().mean()) == 1.0
    else:
        raise AssertionError("some tree unresolved on a tiny 3-class problem")


def test_12_forest_evaluator_equals_reference():
    X, y = _three_class()
    Xv, yv = X[:80] + 0.1, y[:80]
    forest = grow_forest(X, y, 3, _cfg(), 0, progress=False)
    splits = {"train": (X, y), "val": (Xv, yv), "test": (Xv + 0.05, yv)}
    ev = forest_error_vs_m(forest, splits)
    Nmax = max(len(t) for t in forest)
    assert ev["M"] == Nmax
    for m in sorted({1, 2, Nmax}):
        for name, (Xs, ys) in splits.items():
            ref = float((predict_forest(score_ref_forest(forest, Xs, budget=m)) != ys).float().mean())
            assert ev["err"][name][m - 1] == ref, f"{name} m={m}"
