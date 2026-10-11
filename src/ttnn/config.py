"""YAML config: deep-merge base <- experiment <- CLI overrides; unknown keys raise."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
_HASH_EXCLUDE = ("paths", "exp_name", "num_threads", "limits")


def _merge(base: dict, new: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if k not in out:
            raise KeyError(f"Unknown config key '{where}{k}'")
        if isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v, f"{where}{k}.")
        else:
            out[k] = v
    return out


def set_dotted(cfg: dict, dotted: str, value) -> None:
    """In-place set of cfg['a']['b'] from 'a.b'; raises on unknown keys."""
    parts = dotted.split(".")
    d = cfg
    for p in parts[:-1]:
        if p not in d or not isinstance(d[p], dict):
            raise KeyError(f"Unknown config key '{dotted}'")
        d = d[p]
    if parts[-1] not in d:
        raise KeyError(f"Unknown config key '{dotted}'")
    d[parts[-1]] = yaml.safe_load(value) if isinstance(value, str) else value


def load_config(exp_yaml: str | Path | None = None, overrides: dict | None = None) -> dict:
    """base.yaml <- exp_yaml (a nested dict of overrides) <- dotted `overrides`."""
    with open(REPO / "configs" / "base.yaml") as f:
        cfg = yaml.safe_load(f)
    if exp_yaml is not None:
        with open(exp_yaml) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    for k, v in (overrides or {}).items():
        set_dotted(cfg, k, v)
    return cfg


def config_hash(cfg: dict) -> str:
    """First 8 hex of SHA-1 over canonical JSON, excluding paths/exp_name/threads/limits."""
    c = {k: v for k, v in cfg.items() if k not in _HASH_EXCLUDE}
    return hashlib.sha1(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:8]
