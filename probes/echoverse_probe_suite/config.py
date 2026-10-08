"""Probe configuration loading, with one level of inheritance.

A sweep that differs from another only in which partition CSVs it reads — the
relaxed-window sensitivity replicate, for instance — must not be a copy of it.
Copies drift: the model block, the seeds, the suite hyperparameters and the
gate-relevant ``suite_a.target_selection`` would all have to be changed in two
places, and a sensitivity check run under settings that no longer match its
primary is not a sensitivity check.

``extends:`` therefore names a parent config, resolved relative to the child,
and the child's keys are merged over it. Mappings merge key by key; anything
else, including the ``encoders`` list, replaces wholesale, since a sweep that
overrides the arm list means to replace it rather than append to it.

Only one level is followed. A chain of parents would make the effective settings
of a run something you have to compute rather than read.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml

# Repo root: probes/echoverse_probe_suite/config.py → repo root is two levels up
REPO_ROOT = Path(__file__).resolve().parents[2]


def _read(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} does not contain a YAML mapping.")
    return loaded


def _merge(parent: Dict[str, Any], child: Dict[str, Any]) -> Dict[str, Any]:
    """Child over parent, recursing into mappings only."""
    merged = deepcopy(parent)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a probe config, applying a single ``extends:`` parent if present."""
    child_path = Path(path)
    cfg = _read(child_path)

    parent_ref = cfg.pop("extends", None)
    if parent_ref is None:
        return cfg

    parent_path = Path(parent_ref)
    if not parent_path.is_absolute():
        parent_path = (child_path.parent / parent_path).resolve()
    if not parent_path.exists():
        raise FileNotFoundError(
            f"{child_path.name} extends {parent_ref!r}, which does not exist "
            f"(resolved to {parent_path})."
        )

    parent = _read(parent_path)
    if "extends" in parent:
        raise ValueError(
            f"{parent_path.name} itself uses `extends`. Only one level is "
            "followed, so that a run's effective settings can be read rather "
            "than computed. Flatten the chain."
        )

    merged = _merge(parent, cfg)
    merged["_extends"] = str(parent_path)
    return merged


def resolve_paths(cfg: Dict[str, Any], root: Path | None = None) -> Dict[str, Any]:
    """Resolve relative paths in *cfg* against *root* (defaults to REPO_ROOT).

    Handles ``data.train_csv``, ``data.val_csv``, ``data.npz_dir`` and each
    ``encoders[].checkpoint`` entry.  Paths that are already absolute or
    ``None`` are left unchanged.
    """
    root = root or REPO_ROOT

    data = cfg.get("data", {})
    for key in ("train_csv", "val_csv", "npz_dir"):
        val = data.get(key)
        if val and not Path(val).is_absolute():
            data[key] = str(root / val)

    for enc in cfg.get("encoders", []):
        ckpt = enc.get("checkpoint")
        if ckpt and not Path(ckpt).is_absolute():
            enc["checkpoint"] = str(root / ckpt)

    return cfg
