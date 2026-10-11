"""Shared helpers for the Section 3 figures. They read only saved results (results/rf/res, zoo, image-set json)."""
from __future__ import annotations

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import REPO
from ..data import _p
from ..config import load_config
from ..rf import run as rfrun
from ..rf.attrib import gaussian_smooth, to_display
from ..rf.display import overlay
from ..rf.images import display_image, load_sets
from ..rf.pipeline import load_native
from ..runner import commit_hash

OUT3 = REPO / "section3 plots"
RES = rfrun.RES
TASKS = ["cifar_catdog", "catsdogs"]
TASK_LABEL = {"cifar_catdog": "CIFAR-10 (cat vs dog)", "catsdogs": "Cats-vs-Dogs"}
CLS = {0: "cat", 1: "dog"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7})

_IMG: dict = {}


def disp(task: str, idx: int) -> np.ndarray:
    """256 x 256 display image: the same crop as the network input (CIFAR 32x32 / Cats-vs-Dogs 64x64 centre crop), bicubic."""
    k = (task, int(idx))
    if k not in _IMG:
        root = _p(load_config(overrides={"task.name": task}), "cache")
        view = "mid"
        _IMG[k] = display_image(load_native(task, view, np.array([idx]), root)[0])
    return _IMG[k]


def label_of(task: str, idx: int) -> int:
    s = load_sets(task)
    for ids, labs in ((s["E"], s["E_labels"]), (s["C"], s["C_labels"])):
        if int(idx) in ids:
            return labs[ids.index(int(idx))]
    for g, v in s["D"].items():
        if int(idx) in v:
            return s["D_labels"][g][v.index(int(idx))]
    raise KeyError(idx)


def maps(task: str, tag: str = "occ") -> dict:
    return rfrun.load_maps(task, tag)


def show(ax, img, m=None, vmax=None, title=None, smooth=False):
    if m is None:
        ax.imshow(img)
    else:
        mm = to_display(m) if m.shape[-1] != 64 else m
        if smooth:
            mm = gaussian_smooth(mm, 1.5)
        ax.imshow(overlay(img, mm, vmax=vmax))
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=6.5)


def footer(fig, task: str, method: str, imgset: str, ids_used=None):
    fig.text(0.005, 0.003, f"task: {task} | method: {method} | image set: {imgset} | baseline: ImageNet-mean colour | commit {commit_hash()}",
             fontsize=5.5, color="0.35", ha="left", va="bottom")


def save3(fig, name: str, csv: pd.DataFrame, task: str, method: str, imgset: str, ids=None):
    OUT3.mkdir(parents=True, exist_ok=True)
    footer(fig, task, method, imgset)
    fig.savefig(OUT3 / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT3 / f"{name}.pdf", bbox_inches="tight")
    csv.to_csv(OUT3 / f"{name}.csv", index=False)
    (OUT3 / f"{name}.ids.txt").write_text("image ids: " + ",".join(str(i) for i in (ids or [])))
    plt.close(fig)
    assert len(pd.read_csv(OUT3 / f"{name}.csv")) == len(csv), f"{name}: CSV mismatch"
    print(f"[fig] {name}", flush=True)


def write_table(df: pd.DataFrame, name: str):
    OUT3.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT3 / f"{name}.csv", index=False)
    (OUT3 / f"{name}.tex").write_text(df.to_latex(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"[table] {name} ({len(df)} rows)", flush=True)


def zoo_meta() -> pd.DataFrame:
    return pd.read_csv(OUT3 / "RT1_zoo.csv")


def model_errors(task: str, spec: dict) -> tuple[float, float]:
    z = zoo_meta()
    r = z[(z.zoo == spec["zoo"]) & (z.task == spec["task"]) & (z.view == spec["view"]) & (z.kind == spec["kind"]) & (z.h == spec["h"]) &
          (z.rho == spec["rho"]) & (z.seed == spec["seed"])].iloc[0]
    return float(r.train_err), float(r.e_H)
