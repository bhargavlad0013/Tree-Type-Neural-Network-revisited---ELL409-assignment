"""Fast incremental evaluator. Must agree exactly with tree.score_ref (tested)."""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from .size import P_cumulative
from .tree import TTNN, best_first_order, own_score


def iter_root_scores(tree: TTNN, X: torch.Tensor, order: list[int] | None = None, desc: str | None = None):
    """Yield the root score s_root (n,) after inserting 1, 2, ..., N nodes in best-first order.

    Own scores are precomputed per node; when node c is inserted, the scores of its ancestors are
    recomputed from scratch with the same expression order as score_ref, stopping when the step
    vector 1[s>=0] of a node is unchanged.
    """
    order = best_first_order(tree) if order is None else order
    N = len(tree)
    with torch.no_grad():
        z = torch.stack([own_score(tree, i, X) for i in range(N)])
    s = z.clone()
    inc: set[int] = set()
    for c in tqdm(order, desc=desc, unit="node", disable=desc is None, leave=False):
        inc.add(c)
        s[c] = z[c]
        node = tree.parent[c]
        while node != -1:
            before = s[node] >= 0
            new = z[node].clone()
            A, B = tree.child_A[node], tree.child_B[node]
            if A != -1 and A in inc:
                new = new + tree.edge_w[A] * (s[A] >= 0).float()
            if B != -1 and B in inc:
                new = new - tree.edge_w[B] * (s[B] >= 0).float()
            s[node] = new
            if torch.equal(before, new >= 0):
                break
            node = tree.parent[node]
        yield s[0].clone()


def error_vs_m(tree: TTNN, splits: dict[str, tuple[torch.Tensor, torch.Tensor]], progress: bool = False) -> dict:
    """splits = {name: (X, y)}. Returns {'order', 'P_m' (N,), 'err': {name: (N,) array}}.

    err[name][m-1] is the misclassification rate of T^(m) (first m nodes in best-first order).
    Not necessarily monotone in m.
    """
    order = best_first_order(tree)
    out = {"order": order, "P_m": np.array(P_cumulative(tree, order)), "err": {}}
    for name, (X, y) in splits.items():
        yb = y == 1
        out["err"][name] = np.array([float(((s >= 0) != yb).float().mean())
                                     for s in iter_root_scores(tree, X, order, name if progress else None)])
    return out
