"""Seeding, atomic writes, stage markers, timers."""
from __future__ import annotations

import os
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

from tqdm import tqdm


def node_seed(run_seed: int, path: str) -> int:
    """Per-node seed, independent of traversal order. Never uses Python's hash()."""
    return zlib.crc32(f"{run_seed}|{path}".encode()) % 2**31


def atomic_write(filepath: str | Path, data: bytes) -> None:
    """Write bytes to `filepath` via a temporary file and os.replace."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp = filepath.with_name(filepath.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, filepath)


@contextmanager
def stage(i: int, n: int, msg: str):
    """Print `[STAGE i/n] msg ... done in X s`."""
    t0 = time.time()
    tqdm.write(f"[STAGE {i}/{n}] {msg} ...")
    yield
    tqdm.write(f"[STAGE {i}/{n}] {msg} ... done in {time.time() - t0:.1f} s")


class Timer:
    def __init__(self) -> None:
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0
