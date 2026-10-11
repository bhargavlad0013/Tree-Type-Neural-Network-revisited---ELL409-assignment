"""Parameter counting. P(T) = sum_v p(v) + (N - 1); trunk reported separately."""
from __future__ import annotations


def p_formula(d: int, h: int, L: int) -> int:
    """Parameters of one node net. L=0: d+1. L>=1: (d+1)h + (L-1)(h+1)h + (h+1)."""
    if L == 0:
        return d + 1
    return (d + 1) * h + (L - 1) * (h + 1) * h + (h + 1)


def p_node(tree, i: int) -> int:
    """Parameters of node i (constant node = 1); asserts numel-sum == formula."""
    if tree.net[i] is None:
        return 1
    n = sum(p.numel() for p in tree.net[i].parameters())
    h, L = tree.arch[i]
    expect = p_formula(tree.d, h, L)
    assert n == expect, f"node {i}: numel {n} != formula {expect} for d={tree.d}, h={h}, L={L}"
    return n


def P_cumulative(tree, order: list[int]) -> list[int]:
    """P_m for m = 1..N: p(order[0]) + sum_{j>=1} (p(order[j]) + 1)."""
    out, tot = [], 0
    for j, i in enumerate(order):
        tot += p_node(tree, i) + (1 if j > 0 else 0)
        out.append(tot)
    return out


def tree_P(tree) -> int:
    N = len(tree.parent)
    return sum(p_node(tree, i) for i in range(N)) + N - 1


def fallback_share(tree) -> float:
    """(parameters in fallback nodes) / P."""
    fb = sum(p_node(tree, i) for i in range(len(tree.parent)) if tree.is_fallback[i])
    return fb / tree_P(tree)
