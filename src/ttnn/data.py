"""Pools, tasks, splits (spec 4.1). Pools are cached arrays under <cache>/pools/<pool>/."""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .config import REPO

CIFAR_CAT, CIFAR_DOG = 3, 5


def _p(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else (REPO / p).resolve()


def file_sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- pools
def build_cifar10_pool(cfg: dict) -> Path:
    d = _p(cfg, "cache") / "pools" / "cifar10"
    if all((d / f).exists() for f in ("pix32.npy", "labels.npy", "is_official_train.npy")):
        return d
    import torchvision
    d.mkdir(parents=True, exist_ok=True)
    tr = torchvision.datasets.CIFAR10(root=str(_p(cfg, "data")), train=True, download=True)
    te = torchvision.datasets.CIFAR10(root=str(_p(cfg, "data")), train=False, download=True)
    np.save(d / "pix32.npy", np.concatenate([tr.data, te.data]))
    np.save(d / "labels.npy", np.array(tr.targets + te.targets, dtype=np.int64))
    np.save(d / "is_official_train.npy", np.r_[np.ones(len(tr), bool), np.zeros(len(te), bool)])
    return d


def _catsdogs_items(cfg: dict) -> list[dict]:
    """Local PetImages -> Hugging Face -> Microsoft zip; else raise with manual instructions."""
    root = _p(cfg, "data") / "catsdogs" / "PetImages"

    def local():
        return [{"path": f, "label": lab} for lab, c in enumerate(("Cat", "Dog"))
                for f in sorted((root / c).glob("*.jpg"))]

    if (root / "Cat").exists() and (root / "Dog").exists():
        return local()
    try:
        import datasets
        ds = datasets.load_dataset("microsoft/cats_vs_dogs", split="train")
        names = ds.features["labels"].names
        cat = next(i for i, n in enumerate(names) if "cat" in n.lower())
        dog = next(i for i, n in enumerate(names) if "dog" in n.lower())
        return [{"image": it["image"], "label": 0 if it["labels"] == cat else 1} for it in ds]
    except Exception as e:  # noqa: BLE001 - deliberate fallback chain, error is printed
        print(f"Hugging Face route failed ({e!r}); trying the Microsoft zip")
    try:
        import urllib.request
        url = ("https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/"
               "kagglecatsanddogs_3367a.zip")
        z = _p(cfg, "data") / "kagglecatsanddogs.zip"
        z.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(_p(cfg, "data") / "catsdogs")
        return local()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Cats-vs-Dogs download failed ({e!r}). Download the zip from "
                           "https://www.microsoft.com/en-us/download/details.aspx?id=54765 and unzip so "
                           "data/catsdogs/PetImages/Cat and .../Dog exist.") from e


def build_catsdogs_pool(cfg: dict) -> Path:
    R = cfg["features"]["resolution"]
    d = _p(cfg, "cache") / "pools" / "catsdogs"
    meta = d / "meta.json"
    if meta.exists() and (d / f"img{R}.npy").exists() and (d / "pix32.npy").exists():
        m = json.loads(meta.read_text())
        assert m["R"] == R and m["labels_sha1"] == file_sha1(d / "labels.npy"), "catsdogs pool cache mismatch"
        return d
    from PIL import Image
    d.mkdir(parents=True, exist_ok=True)
    p32, pR, lab, kept, dropped = [], [], [], [], 0
    for i, it in enumerate(tqdm(_catsdogs_items(cfg), desc="decode", unit="img")):
        try:
            im = (it["image"] if "image" in it else Image.open(it["path"])).convert("RGB")
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
            a32 = np.array(im.resize((32, 32), Image.Resampling.BICUBIC))
            aR = np.array(im.resize((R, R), Image.Resampling.BICUBIC))
        except (OSError, ValueError, SyntaxError):
            dropped += 1
            continue
        p32.append(a32); pR.append(aR); lab.append(it["label"]); kept.append(i)
    labels = np.array(lab, dtype=np.int64)
    counts = np.bincount(labels)
    print(f"Cats-vs-Dogs: dropped {dropped} corrupt images; class counts {counts.tolist()}")
    assert len(labels) > 20000 and len(counts) == 2 and counts.min() > 0
    np.save(d / "pix32.npy", np.stack(p32)); np.save(d / f"img{R}.npy", np.stack(pR))
    np.save(d / "labels.npy", labels); np.save(d / "kept_idx.npy", np.array(kept))
    meta.write_text(json.dumps({"N": len(labels), "R": R, "counts": counts.tolist(),
                                "labels_sha1": file_sha1(d / "labels.npy")}))
    return d


def pool_name(task: str) -> str:
    return "catsdogs" if task == "catsdogs" else "cifar10"


def build_pool(cfg: dict) -> Path:
    return build_catsdogs_pool(cfg) if cfg["task"]["name"] == "catsdogs" else build_cifar10_pool(cfg)


# ---------------------------------------------------------------- tasks
@dataclass
class Task:
    name: str
    n_classes: int
    class_names: list[str]
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    y_train: torch.Tensor
    y_val: torch.Tensor
    y_test: torch.Tensor


def stratified_pick(labels: np.ndarray, pool_idx: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Exactly n rows of pool_idx, per-class quotas by largest remainder; sorted indices."""
    labels, pool_idx = np.asarray(labels), np.asarray(pool_idx)
    classes, counts = np.unique(labels[pool_idx], return_counts=True)
    quota = counts * (n / len(pool_idx))
    q = np.floor(quota).astype(int)
    for i in np.argsort(-(quota - q), kind="stable")[: n - q.sum()]:
        q[i] += 1
    assert q.sum() == n, "quota bug"
    rng = np.random.default_rng(seed)
    out = []
    for c, k in zip(classes, q):
        ci = pool_idx[labels[pool_idx] == c]
        out.extend(ci[rng.permutation(len(ci))[:k]])
    return np.sort(np.array(out))


def split_indices(name: str, labels: np.ndarray, is_train: np.ndarray | None, tc: dict):
    """Return (labels_mapped, train_pool_idx, test_idx, class_names) per the spec table."""
    if name == "cifar_catdog":
        m = (labels == CIFAR_CAT) | (labels == CIFAR_DOG)
        lab = np.where(labels == CIFAR_DOG, 1, 0)
        return lab, np.where(m & is_train)[0], np.where(m & ~is_train)[0], ["cat", "dog"]
    if name == "catsdogs":
        allidx = np.arange(len(labels))
        test = stratified_pick(labels, allidx, int(0.2 * len(labels)), tc["split_seed"])
        return labels, np.setdiff1d(allidx, test), test, ["cat", "dog"]
    if name == "cifar10":
        return labels, np.where(is_train)[0], np.where(~is_train)[0], \
            ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    raise ValueError(f"unknown task {name}")


def make_task(cfg: dict) -> Task:
    tc = cfg["task"]
    pdir = build_pool(cfg)
    labels = np.load(pdir / "labels.npy")
    is_train = np.load(pdir / "is_official_train.npy") if (pdir / "is_official_train.npy").exists() else None
    lab, train_pool, test_idx, names = split_indices(tc["name"], labels, is_train, tc)
    train_idx = stratified_pick(lab, train_pool, tc["n_train"], tc["subsample_seed"])
    val_idx = stratified_pick(lab, np.setdiff1d(train_pool, train_idx), tc["n_val"], tc["subsample_seed"] + 1)
    for a, b in ((train_idx, val_idx), (train_idx, test_idx), (val_idx, test_idx)):
        assert len(np.intersect1d(a, b)) == 0, "splits overlap"
    t = lambda i: torch.tensor(lab[i], dtype=torch.long)
    return Task(tc["name"], len(names), names, train_idx, val_idx, test_idx, t(train_idx), t(val_idx), t(test_idx))
