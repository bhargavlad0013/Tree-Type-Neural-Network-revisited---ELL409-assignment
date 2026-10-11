"""Noise mechanisms N1-N4 (Section 2 spec, section 4). Deterministic, nested, training data only."""
from __future__ import annotations

import zlib

import numpy as np

KINDS = ("flip_uniform", "flip_ambiguity", "feat_gauss", "feat_t")
LABEL_KINDS = ("flip_uniform", "flip_ambiguity")


def noise_rng(task: str, seed: int, kind: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"noise|{task}|{seed}|{kind}".encode()))


def n_flips(rho: float, n: int) -> int:
    """Exact count k = round(rho * n)."""
    return int(round(rho * n))


class NoiseDraw:
    """All random numbers for one (task, seed, kind) are drawn once here, so strengths are nested.

    X: (n,d) training features (float32), y: (n,) CLEAN training labels in {0,1}.
    `apply(strength)` returns (X_tilde, y_tilde, flip_idx) -- never touches val/test.
    """

    def __init__(self, kind: str, task: str, seed: int, X: np.ndarray, y: np.ndarray):
        assert kind in KINDS, kind
        self.kind, self.X, self.y = kind, np.asarray(X), np.asarray(y)
        n, d = self.X.shape
        rng = noise_rng(task, seed, kind)
        if kind == "flip_uniform":
            self.order = np.argsort(rng.random(n), kind="stable")          # smallest u first
        elif kind == "flip_ambiguity":
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(self.X, self.y)   # CLEAN labels, train rows only
            z = clf.decision_function(self.X)
            self.abs_z = np.abs(z)
            q = 1.0 / (1.0 + np.exp(np.abs(z)))                              # sigmoid(-|z|)
            g = -np.log(-np.log(rng.random(n)))
            key = np.log(q) + g
            self.order = np.argsort(-key, kind="stable")                      # largest key first
        elif kind == "feat_gauss":
            self.eps = rng.standard_normal((n, d)).astype(np.float32)
        else:  # feat_t
            self.eps = (rng.standard_t(3, size=(n, d)) / np.sqrt(3.0)).astype(np.float32)

    def apply(self, strength: float):
        n = len(self.y)
        if self.kind in LABEL_KINDS:
            k = n_flips(strength, n)
            flip = np.sort(self.order[:k])
            yt = self.y.copy()
            yt[flip] = 1 - yt[flip]
            assert (yt != self.y).sum() == k, "flip count mismatch"
            return self.X, yt, flip
        Xt = (self.X + np.float32(strength) * self.eps).astype(np.float32)
        return Xt, self.y.copy(), np.array([], dtype=np.int64)


def class_flip_rates(y: np.ndarray, flip: np.ndarray) -> dict:
    """Fraction of each class (clean label) that was flipped."""
    out = {}
    for c in (0, 1):
        m = y == c
        out[int(c)] = float(np.isin(np.where(m)[0], flip).sum() / max(m.sum(), 1))
    return out


def nested_class_subset(y: np.ndarray, n: int, perm_seed: int = 0) -> np.ndarray:
    """DD-S subsets: with the fixed seed-0 permutation of each class, take the first n/2 per class.
    Nested across n and stratified; returns sorted row indices into the 5000 training rows."""
    rng = np.random.default_rng(perm_seed)
    out = []
    for c in (0, 1):
        idx = np.where(y == c)[0]
        perm = idx[rng.permutation(len(idx))]
        out.append(perm[: n // 2])
    return np.sort(np.concatenate(out))
