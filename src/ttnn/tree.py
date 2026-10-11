"""Tree growth (spec 5), reference scorer and best-first order (spec 6)."""
from __future__ import annotations

import time

import numpy as np
import torch
from tqdm import tqdm

from .node import NodeFit, build_net, fit_node, norm_arch
from .utils import node_seed

_FIELDS = ("parent", "side", "edge_w", "depth", "path", "arch", "const", "n_train", "n_pos",
           "n_err", "is_fallback", "unresolved", "child_A", "child_B",
           "steps_used", "hit_step_cap")


class TTNN:
    """Parallel lists indexed by preorder node id. One input matrix X (n,d) feeds every node."""

    def __init__(self, d: int):
        self.d = d
        for f in _FIELDS:
            setattr(self, f, [])
        self.net: list = []
        self.res_depth: np.ndarray | None = None
        self.node_idx: list | None = None        # only filled when grow_tree(keep_idx=True)

    def __len__(self) -> int:
        return len(self.parent)

    def add(self, fit: NodeFit, *, parent, side, edge_w, depth, path, n_train, n_pos,
            is_fallback, unresolved) -> int:
        i = len(self.parent)
        vals = dict(parent=parent, side=side, edge_w=edge_w, depth=depth, path=path, arch=fit.arch,
                    const=fit.const, n_train=n_train, n_pos=n_pos, n_err=fit.n_err,
                    is_fallback=is_fallback, unresolved=unresolved, child_A=-1, child_B=-1,
                    steps_used=fit.steps_used, hit_step_cap=fit.hit_step_cap)
        for f in _FIELDS:
            getattr(self, f).append(vals[f])
        self.net.append(fit.net)
        if parent != -1:
            (self.child_A if side == "A" else self.child_B)[parent] = i
        return i

    @property
    def unresolved_count(self) -> int:
        return int(sum(self.unresolved))

    def to_state(self) -> dict:
        s = {f: getattr(self, f) for f in _FIELDS}
        s.update(d=self.d, res_depth=self.res_depth,
                 net=[None if n is None else n.state_dict() for n in self.net])
        return s

    @classmethod
    def from_state(cls, s: dict) -> "TTNN":
        t = cls(s["d"])
        for f in _FIELDS:
            setattr(t, f, list(s[f]))
        t.arch = [tuple(a) for a in t.arch]
        t.res_depth = s["res_depth"]
        for sd, (h, L) in zip(s["net"], t.arch):
            if sd is None:
                t.net.append(None)
            else:
                net = build_net(t.d, h, L)
                net.load_state_dict(sd)
                t.net.append(net)
        return t


def grow_tree(X: torch.Tensor, y: torch.Tensor, cfg: dict, run_seed: int,
              keep_idx: bool = False, progress: bool = True, tag: str = "",
              deadline: float | None = None) -> TTNN:
    """Grow a full tree on training matrix X (n,d) with labels y (n,) in {0,1}.

    Why it is exact: C3 samples get z + wA >= margin > 0, C4 samples get z - wB <= -margin < 0;
    kept C1 samples force A = 0 and kept C2 samples force B = 0. In `pruned` mode the skipped C1
    samples satisfy z + wA < 0 even if A fires (B only lowers), and skipped C2 samples satisfy
    z - wB >= 0 even if B fires (A only raises). If every subtree is exact on its own subset,
    the parent is exact on all of its subset.
    """
    nc, tc = cfg["node"], cfg["tree"]
    assert tc["mode"] in ("faithful", "pruned"), tc["mode"]
    h0, L0 = norm_arch(nc["width"], nc["n_hidden"])
    tree = TTNN(X.shape[1])
    tree.res_depth = np.zeros(len(y), dtype=np.int64)
    if keep_idx:
        tree.node_idx = []
    pbar = tqdm(total=None, unit="node", desc="grow", disable=not progress, leave=False)

    def grow(idx, y_sub, depth, path, parent, side, edge_w):
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("max_seconds_per_run exceeded")
        last = depth >= tc["max_depth"]
        h, L = (max(nc["fallback_width"], h0), 1) if last else (h0, L0)
        fit = fit_node(X[idx], y_sub, h, L, node_seed(run_seed, tag + path), nc, fallback=last)
        if len(tree) >= tc["max_nodes"]:
            raise RuntimeError(f"max_nodes exceeded ({tc['max_nodes']})")
        unresolved = bool(last and fit.n_err > 0)
        me = tree.add(fit, parent=parent, side=side, edge_w=edge_w, depth=depth, path=path,
                      n_train=len(idx), n_pos=int((y_sub == 1).sum()), is_fallback=last,
                      unresolved=unresolved)
        if keep_idx:
            tree.node_idx.append(idx.numpy().copy())
        ii = idx.numpy()
        tree.res_depth[ii] = np.maximum(tree.res_depth[ii], depth)
        pbar.update(1)
        pbar.set_postfix(depth=depth, subset=len(idx), errs=fit.n_err, nodes=len(tree))
        if fit.n_err == 0 or last:
            return
        z, is1 = fit.z, y_sub == 1
        said1 = z >= 0
        C1, C2, C3, C4 = ~is1 & ~said1, is1 & said1, is1 & ~said1, ~is1 & said1
        if C3.any():
            wA = (-z[C3]).max().item() + nc["margin"]
            keep = (C1 | C3 | C4) if tc["mode"] == "faithful" else (C3 | C4 | (C1 & (z >= -wA)))
            grow(idx[keep], C3[keep].long(), depth + 1, path + "A", me, "A", wA)
        if C4.any():
            wB = z[C4].max().item() + nc["margin"]
            keep = (C2 | C3 | C4) if tc["mode"] == "faithful" else (C3 | C4 | (C2 & (z < wB)))
            grow(idx[keep], C4[keep].long(), depth + 1, path + "B", me, "B", wB)

    grow(torch.arange(len(y)), y.long(), 0, "R", -1, "R", 0.0)
    pbar.close()
    if tree.unresolved_count == 0:
        err = int(((score_ref(tree, X) >= 0) != (y == 1)).sum())
        assert err == 0, f"Invariant violated: unresolved == 0 but train errors = {err}"
    else:
        tqdm.write(f"WARN: {tree.unresolved_count} unresolved fallback leaves (run not interpolating)")
    return tree


def own_score(tree: TTNN, i: int, X: torch.Tensor) -> torch.Tensor:
    if tree.net[i] is None:
        return torch.full((X.shape[0],), tree.const[i])
    return tree.net[i](X).squeeze(1)


def score_ref(tree: TTNN, X: torch.Tensor, node: int = 0, included: set | None = None) -> torch.Tensor:
    """Reference scorer (ground truth). s_v = f_v + wA*1[s_A>=0] - wB*1[s_B>=0], A term first.

    `included` restricts to a node subset (None = all). X: (n,d); returns (n,).
    """
    with torch.no_grad():
        out = own_score(tree, node, X)
        A, B = tree.child_A[node], tree.child_B[node]
        if A != -1 and (included is None or A in included):
            out = out + tree.edge_w[A] * (score_ref(tree, X, A, included) >= 0).float()
        if B != -1 and (included is None or B in included):
            out = out - tree.edge_w[B] * (score_ref(tree, X, B, included) >= 0).float()
        return out


def best_first_order(tree: TTNN) -> list[int]:
    """Pop the frontier node with largest n_err (ties: smaller depth, then smaller id)."""
    order, frontier = [], [0]
    while frontier:
        frontier.sort(key=lambda i: (-tree.n_err[i], tree.depth[i], i))
        c = frontier.pop(0)
        order.append(c)
        frontier += [k for k in (tree.child_A[c], tree.child_B[c]) if k != -1]
    return order
