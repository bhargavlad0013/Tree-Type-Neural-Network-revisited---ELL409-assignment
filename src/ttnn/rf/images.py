"""Image sets E (statistics), C (concept), D (display) - drawn once by seeded rules (spec section 5), held-out only."""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..config import REPO, load_config
from ..data import _p, make_task
from ..features import load_views
from ..tree import score_ref

RF_DIR = REPO / "results" / "rf"
GROUPS = ["conf_cat", "conf_dog", "err_cat", "err_dog", "random"]


class HeldOut:
    """Held-out pool H = validation then test (clean labels). Positions index the concatenated arrays."""

    def __init__(self, task: str):
        cfg = load_config(overrides={"task.name": task})
        self.cfg, self.task_name = cfg, task
        self.task = make_task(cfg)
        self.views = load_views(cfg, self.task)
        self.cache_root = _p(cfg, "cache")
        self.pool_idx = np.concatenate([self.task.val_idx, self.task.test_idx])
        self.labels = np.concatenate([self.task.y_val.numpy(), self.task.y_test.numpy()])
        self.n_val = len(self.task.val_idx)

    def feats(self, view: str, d: int = 64) -> torch.Tensor:
        return torch.cat([self.views.val[view][:, :d], self.views.test[view][:, :d]])

    def pos_of(self, pool_idx) -> np.ndarray:
        m = {int(p): k for k, p in enumerate(self.pool_idx)}
        return np.array([m[int(p)] for p in np.atleast_1d(pool_idx)])


def draw_sets(H: HeldOut, z2_mid_tree) -> dict:
    """E: 100 cats + 100 dogs; C: 2000 balanced containing E; D: 24 images in the fixed groups defined with the Z2 `mid` tree."""
    rng = np.random.default_rng(zlib.crc32(f"rf|images|{H.task_name}".encode()))
    lab = H.labels
    cats, dogs = np.where(lab == 0)[0], np.where(lab == 1)[0]
    E_c, E_d = rng.choice(cats, 100, replace=False), rng.choice(dogs, 100, replace=False)
    E = np.concatenate([E_c, E_d])
    C_c = np.concatenate([E_c, rng.choice(np.setdiff1d(cats, E_c), 900, replace=False)])
    C_d = np.concatenate([E_d, rng.choice(np.setdiff1d(dogs, E_d), 900, replace=False)])
    s = score_ref(z2_mid_tree, H.feats("mid")).numpy()
    pred = (s >= 0).astype(int)
    avail = np.setdiff1d(np.arange(len(lab)), E)
    take = {}
    cc = avail[(lab[avail] == 0) & (pred[avail] == 0)]
    cc = cc[np.abs(s[cc]) >= np.quantile(np.abs(s[cc]), 2 / 3)]                      # top third of |s_root| among correct cats
    take["conf_cat"] = rng.choice(cc, 6, replace=False)
    cd = avail[(lab[avail] == 1) & (pred[avail] == 1)]
    cd = cd[np.abs(s[cd]) >= np.quantile(np.abs(s[cd]), 2 / 3)]
    take["conf_dog"] = rng.choice(cd, 6, replace=False)
    take["err_cat"] = rng.choice(avail[(lab[avail] == 0) & (pred[avail] == 1)], 3, replace=False)
    take["err_dog"] = rng.choice(avail[(lab[avail] == 1) & (pred[avail] == 0)], 3, replace=False)
    used = np.concatenate(list(take.values()))
    take["random"] = rng.choice(np.setdiff1d(avail, used), 6, replace=False)
    out = dict(task=H.task_name, seed_rule=f"default_rng(crc32('rf|images|{H.task_name}'))",
               E=[int(H.pool_idx[i]) for i in E], E_labels=[int(lab[i]) for i in E],
               C=[int(H.pool_idx[i]) for i in np.concatenate([C_c, C_d])], C_labels=[int(lab[i]) for i in np.concatenate([C_c, C_d])],
               D={g: [int(H.pool_idx[i]) for i in v] for g, v in take.items()},
               D_labels={g: [int(lab[i]) for i in v] for g, v in take.items()},
               D_s_root={g: [float(s[i]) for i in v] for g, v in take.items()})
    return out


def save_sets(sets: dict, path: Path | None = None) -> Path:
    p = path or RF_DIR / f"rf_display_ids_{sets['task']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sets, indent=1))
    return p


def load_sets(task: str) -> dict:
    return json.loads((RF_DIR / f"rf_display_ids_{task}.json").read_text())


def check_sets(H: HeldOut, sets: dict) -> None:
    """Spec test 12: all ids are held-out; sizes, balance, disjointness."""
    held = set(int(i) for i in H.pool_idx)
    E, C = sets["E"], sets["C"]
    Dall = [i for v in sets["D"].values() for i in v]
    assert all(i in held for i in E + C + Dall), "an image id is not in the held-out pool"
    assert len(E) == 200 and sum(sets["E_labels"]) == 100 and len(set(E)) == 200
    assert len(C) == 2000 and sum(sets["C_labels"]) == 1000 and len(set(C)) == 2000 and set(E) <= set(C)
    assert [len(sets["D"][g]) for g in ("conf_cat", "conf_dog", "err_cat", "err_dog", "random")] == [6, 6, 3, 3, 6] and len(set(Dall)) == 24
    assert not (set(Dall) & set(E)), "D and E overlap"


def display_image(native_u8: np.ndarray, size: int = 256) -> np.ndarray:
    """The SAME crop the network sees, resized to size x size (bicubic), float RGB in [0,1]."""
    im = Image.fromarray(np.ascontiguousarray(native_u8))
    return np.asarray(im.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
