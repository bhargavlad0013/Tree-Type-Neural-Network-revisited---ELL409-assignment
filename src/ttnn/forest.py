"""One-vs-rest forest (spec 3, 6): K trees, prediction = argmax of root scores (ties -> lowest class)."""
from __future__ import annotations

import numpy as np
import torch

from .evaluate import iter_root_scores
from .size import P_cumulative
from .tree import TTNN, best_first_order, grow_tree, score_ref


def grow_forest(X: torch.Tensor, y: torch.Tensor, K: int, cfg: dict, run_seed: int,
                progress: bool = True, deadline: float | None = None) -> list[TTNN]:
    """Tree k is trained on labels 1[y == k]; node seeds are tagged with the class."""
    trees = [grow_tree(X, (y == k).long(), cfg, run_seed, progress=progress, tag=f"c{k}|", deadline=deadline)
             for k in range(K)]
    if all(t.unresolved_count == 0 for t in trees):
        acc = float((score_ref_forest(trees, X).argmax(1) == y).float().mean())
        assert acc == 1.0, f"One-vs-rest invariant violated: all trees exact but train accuracy {acc}"
    return trees


def score_ref_forest(forest: list[TTNN], X: torch.Tensor, budget: int | None = None) -> torch.Tensor:
    """(n, K) root scores; with `budget` m each tree keeps its first min(m, N_k) best-first nodes."""
    cols = []
    for t in forest:
        inc = None if budget is None else set(best_first_order(t)[:min(budget, len(t))])
        cols.append(score_ref(t, X, included=inc))
    return torch.stack(cols, 1)


def predict_forest(scores: torch.Tensor) -> torch.Tensor:
    """argmax over classes; torch.argmax returns the first maximal index (lowest class on ties)."""
    return scores.argmax(1)


def forest_P(forest: list[TTNN], m: int | None = None) -> int:
    out = 0
    for t in forest:
        Pm = P_cumulative(t, best_first_order(t))
        out += Pm[-1 if m is None else min(m, len(t)) - 1]
    return out


def forest_error_vs_m(forest: list[TTNN], splits: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> dict:
    """Per-tree budget m = 1..max_k N_k. err[split][m-1] = argmax error of the K budgeted root scores."""
    orders = [best_first_order(t) for t in forest]
    Ns = [len(t) for t in forest]
    M = max(Ns)
    Pk = [np.array(P_cumulative(t, o)) for t, o in zip(forest, orders)]
    P_m = np.array([sum(p[min(m, n) - 1] for p, n in zip(Pk, Ns)) for m in range(1, M + 1)])
    out = {"P_m": P_m, "M": M, "err": {}}
    for name, (X, y) in splits.items():
        gens = [iter_root_scores(t, X, o) for t, o in zip(forest, orders)]
        last: list[torch.Tensor | None] = [None] * len(forest)
        errs = []
        for m in range(1, M + 1):
            for k, g in enumerate(gens):
                if m <= Ns[k]:
                    last[k] = next(g)
            errs.append(float((predict_forest(torch.stack(last, 1)) != y).float().mean()))
        out["err"][name] = np.array(errs)
    return out
