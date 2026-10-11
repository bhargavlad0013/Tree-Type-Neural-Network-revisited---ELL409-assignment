"""ResNet features (cached, verified per spec 4.3) and label-free views (spec 4.2)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from .config import REPO
from .data import Task, _p, file_sha1, pool_name

TAG = "resnet18_IMAGENET1K_V1"
SOURCE = {"low": "pix32", "mid": "resnet_l3", "sem": "resnet_l4"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _resnet():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    return m.eval()


def resnet_features(images: np.ndarray, R: int, model=None, batch: int = 128, progress: bool = False):
    """uint8 (n,H,W,3) -> (layer3 pooled (n,256), layer4 pooled (n,512)) float32."""
    model = model or _resnet()
    f3, f4 = [], []
    with torch.inference_mode():
        for i in tqdm(range(0, len(images), batch), disable=not progress, unit="batch"):
            x = torch.from_numpy(images[i:i + batch]).float().div(255).permute(0, 3, 1, 2)
            if x.shape[2] != R:
                x = F.interpolate(x, size=(R, R), mode="bilinear", align_corners=False, antialias=True)
            x = (x - MEAN) / STD
            x = model.layer2(model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x))))))
            x = model.layer3(x)
            f3.append(F.adaptive_avg_pool2d(x, 1).flatten(1))
            x = model.layer4(x)
            f4.append(F.adaptive_avg_pool2d(x, 1).flatten(1))
    return torch.cat(f3).numpy(), torch.cat(f4).numpy()


def feature_paths(cfg: dict, pool: str) -> dict[str, Path]:
    R = cfg["features"]["resolution"]
    d = _p(cfg, "cache") / "features" / pool
    return {"l3": d / f"{TAG}_R{R}_l3.npy", "l4": d / f"{TAG}_R{R}_l4.npy", "meta": d / f"{TAG}_R{R}_meta.json"}


def pool_images(cfg: dict, pool: str) -> np.ndarray:
    R = cfg["features"]["resolution"]
    d = _p(cfg, "cache") / "pools" / pool
    return np.load(d / (f"img{R}.npy" if pool == "catsdogs" else "pix32.npy"), mmap_mode="r")


def ensure_features(cfg: dict, pool: str, n_check: int = 64, tol: float = 1e-4) -> dict[str, Path]:
    """Return cached feature paths, after verifying (once; result stored next to the cache):
    row count, labels hash, and re-extraction of 64 random images within `tol` (max abs)."""
    R = cfg["features"]["resolution"]
    fp = feature_paths(cfg, pool)
    pdir = _p(cfg, "cache") / "pools" / pool
    stamp = fp["meta"].with_name(f"verified_s1_R{R}.json")
    imgs = pool_images(cfg, pool)
    if not (fp["l3"].exists() and fp["l4"].exists()):
        l3, l4 = resnet_features(np.asarray(imgs), R, batch=cfg["features"]["batch_size"], progress=True)
        fp["l3"].parent.mkdir(parents=True, exist_ok=True)
        np.save(fp["l3"], l3); np.save(fp["l4"], l4)
        fp["meta"].write_text(json.dumps({"N": len(imgs), "labels_fingerprint": file_sha1(pdir / "labels.npy")}))
    sha = file_sha1(pdir / "labels.npy")
    if stamp.exists() and json.loads(stamp.read_text()).get("labels_sha1") == sha:
        return fp
    meta = json.loads(fp["meta"].read_text())
    f3, f4 = np.load(fp["l3"], mmap_mode="r"), np.load(fp["l4"], mmap_mode="r")
    assert len(f3) == len(f4) == len(imgs) == meta["N"], "feature cache row count mismatch"
    assert meta.get("labels_fingerprint", sha) == sha, "feature cache labels hash mismatch"
    ids = np.sort(np.random.default_rng(0).choice(len(imgs), n_check, replace=False))
    r3, r4 = resnet_features(np.asarray(imgs[ids]), R)
    e3, e4 = float(np.abs(r3 - f3[ids]).max()), float(np.abs(r4 - f4[ids]).max())
    assert max(e3, e4) < tol, f"{pool}: cached features differ from re-extraction (l3 {e3:.2e}, l4 {e4:.2e})"
    stamp.write_text(json.dumps({"labels_sha1": sha, "max_abs_err_l3": e3, "max_abs_err_l4": e4, "n": n_check}))
    print(f"[verify] {pool}: cache OK, max abs err l3={e3:.2e} l4={e4:.2e}")
    return fp


@dataclass
class Views:
    train: dict[str, torch.Tensor]    # view -> (n, d_max)
    val: dict[str, torch.Tensor]
    test: dict[str, torch.Tensor]
    state: dict


def build_views(sources: dict[str, np.ndarray], train_idx: np.ndarray, val_idx: np.ndarray,
                test_idx: np.ndarray, d_max: int = 128) -> Views:
    """Label-free views. `sources` maps view -> array over the whole pool (n_pool, D).
    ResNet sources: StandardScaler on train rows only (std floored at 1e-6). All: PCA(d_max,
    svd_solver='full', whiten=True) fit on train rows only. Components are nested: slice [:, :d]."""
    tr, va, te, state = {}, {}, {}, {}
    for v, A in sources.items():
        if v == "low":
            mu = sd = None
            f = lambda i: np.asarray(A[i], dtype=np.float32).reshape(len(i), -1) / 255.0
            Xtr, Xva, Xte = f(train_idx), f(val_idx), f(test_idx)
        else:
            Xtr = np.asarray(A[train_idx], dtype=np.float64)
            mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-6)
            Xtr, Xva, Xte = (Xtr - mu) / sd, (A[val_idx] - mu) / sd, (A[test_idx] - mu) / sd
        pca = PCA(n_components=d_max, svd_solver="full", whiten=True).fit(Xtr)
        C = pca.components_
        assert np.allclose(C @ C.T, np.eye(d_max), atol=1e-4), f"{v}: PCA components not orthonormal"
        tr[v], va[v], te[v] = (torch.tensor(pca.transform(X).astype(np.float32)) for X in (Xtr, Xva, Xte))
        state[v] = dict(source=SOURCE[v], scaler_mean=mu, scaler_std=sd, pca_mean=pca.mean_,
                        pca_components=C, explained_variance=pca.explained_variance_,
                        cum_explained=float(pca.explained_variance_ratio_.sum()), source_dim=int(Xtr.shape[1]))
    return Views(tr, va, te, state)


def views_cache_path(cfg: dict) -> Path:
    t = cfg["task"]
    key = dict(task=t["name"], n_train=t["n_train"], n_val=t["n_val"], subsample_seed=t["subsample_seed"],
               split_seed=t["split_seed"], R=cfg["features"]["resolution"], d_max=cfg["views"]["d_max"],
               svd="full", v=2)
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
    return _p(cfg, "cache") / "views_s1" / f"{t['name']}_{h}.pt"


def load_views(cfg: dict, task: Task, probe: bool = False) -> Views:
    """Cached views for the task (built from verified feature caches on first use)."""
    path = views_cache_path(cfg)
    if path.exists():
        return torch.load(path, weights_only=False)
    pool = pool_name(task.name)
    fp = ensure_features(cfg, pool)
    src = {"low": pool_images_pix32(cfg, pool), "mid": np.load(fp["l3"], mmap_mode="r"),
           "sem": np.load(fp["l4"], mmap_mode="r")}
    views = build_views(src, task.train_idx, task.val_idx, task.test_idx, cfg["views"]["d_max"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(views, tmp)
    tmp.replace(path)
    for v in views.state:
        print(f"[views] {task.name}/{v}: cumulative explained variance (d_max) = {views.state[v]['cum_explained']:.4f}")
    return views


def pool_images_pix32(cfg: dict, pool: str) -> np.ndarray:
    return np.load(_p(cfg, "cache") / "pools" / pool / "pix32.npy", mmap_mode="r")


def sanity_probe(views: Views, task: Task, d: int) -> dict[str, float]:
    """Logistic regression (C=1, max_iter=1000) on train, accuracy on val, per view (binary tasks)."""
    out = {}
    for v in views.train:
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(views.train[v][:, :d].numpy(), task.y_train.numpy())
        out[v] = float(clf.score(views.val[v][:, :d].numpy(), task.y_val.numpy()))
        if out[v] < 0.6:
            print(f"WARN: sanity probe {task.name}/{v} val acc {out[v]:.3f} < 0.6")
    return out


def trunk_params(view: str, d: int) -> dict:
    """Frozen trunk parameters actually used by `view` (+ PCA matrix d x source_dim). Counted from the model."""
    m = _resnet()
    layers = {"low": [], "mid": ["conv1", "bn1", "layer1", "layer2", "layer3"],
              "sem": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]}[view]
    resnet = sum(p.numel() for n in layers for p in getattr(m, n).parameters())
    src_dim = {"low": 3072, "mid": 256, "sem": 512}[view]
    pca = d * src_dim
    return {"resnet": resnet, "pca": pca, "total": resnet + pca,
            "scaler_and_mean_vectors": (2 * src_dim if view != "low" else 0) + src_dim}
