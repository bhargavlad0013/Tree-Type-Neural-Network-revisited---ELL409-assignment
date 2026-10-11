"""Node nets and node fitting (spec 5.1)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class NodeFit:
    net: nn.Module | None      # None => constant node
    const: float | None
    z: torch.Tensor            # own score on the subset, detached, shape (n,)
    n_err: int                 # own errors on the subset (final)
    steps_used: int
    hit_step_cap: bool         # loop ended by the cap while errors > 0
    arch: tuple[int, int]      # (h, L); (0, 0) for linear / constant


def norm_arch(h: int, L: int) -> tuple[int, int]:
    """h == 0 means a linear node (L = 0)."""
    return (0, 0) if h == 0 or L == 0 else (h, L)


def build_net(d: int, h: int, L: int) -> nn.Module:
    """L=0: Linear(d,1). L>=1: L hidden layers of width h with ReLU, then Linear(h,1)."""
    if L == 0:
        return nn.Linear(d, 1)
    layers: list[nn.Module] = [nn.Linear(d, h), nn.ReLU()]
    for _ in range(L - 1):
        layers += [nn.Linear(h, h), nn.ReLU()]
    layers.append(nn.Linear(h, 1))
    return nn.Sequential(*layers)


def n_steps(node_cfg: dict, h: int, fallback: bool) -> int:
    if fallback:
        return int(node_cfg["fallback_steps"] * node_cfg["steps_mult"])
    s = min(node_cfg["steps_cap"], node_cfg["steps_base"] + node_cfg["steps_per_h"] * h)
    return int(s * node_cfg["steps_mult"])


def fit_node(X: torch.Tensor, y: torch.Tensor, h: int, L: int, seed: int,
             node_cfg: dict, fallback: bool = False) -> NodeFit:
    """Fit one node on subset X (n,d) float32, y (n,) int64 in {0,1}.

    Full-batch Adam on class-balanced BCE-with-logits; stops at zero errors on the
    node's own subset (checked every `check_every` steps). Score convention: z >= 0 => 1.
    """
    n, d = X.shape
    if len(torch.unique(y)) == 1:
        c = 1.0 if int(y[0]) == 1 else -1.0
        return NodeFit(None, c, torch.full((n,), c), 0, 0, False, (0, 0))

    h, L = norm_arch(h, L)
    steps = n_steps(node_cfg, h, fallback)
    pos_weight = (y == 0).sum().float() / (y == 1).sum().float()
    yf, yb = y.float(), y == 1
    torch.manual_seed(seed)
    net = build_net(d, h, L)
    opt = torch.optim.Adam(net.parameters(), lr=node_cfg["lr"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    used = 0
    for step in range(steps):
        opt.zero_grad()
        loss_fn(net(X).squeeze(1), yf).backward()
        opt.step()
        used = step + 1
        if used % node_cfg["check_every"] == 0:
            with torch.no_grad():
                if int(((net(X).squeeze(1) >= 0) != yb).sum()) == 0:
                    break
    with torch.no_grad():
        z = net(X).squeeze(1)
        n_err = int(((z >= 0) != yb).sum())
    return NodeFit(net, None, z, n_err, used, bool(n_err > 0 and used >= steps), (h, L))
