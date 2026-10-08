"""Run provenance records.

Training and evaluation entry points write ``run_provenance.json`` beside their
outputs, recording:

* dataset manifest name, SHA-256, split, fold, row and group counts
* SHA-256 and size of every checkpoint loaded or written
* package version, git commit and dirty flag
* the effective configuration after overrides, and the seed
* the PyTorch/CUDA environment
* the result of the split-isolation check

The record contains names, counts and hashes only, no record-level values.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from echoverse_mae.data.manifest import sha256_file

SCHEMA_VERSION = "1.0"


def _package_version() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("echoverse-mae")
        except PackageNotFoundError:
            return "not-installed"
    except Exception:  # pragma: no cover - importlib.metadata always present on 3.10+
        return "unknown"


def code_version() -> Dict[str, Any]:
    """Identify the running code.

    Git fields are best-effort and are ``None`` for a checkout with no ``.git``
    (e.g. a Zenodo tarball); the packaged version is always recorded.
    """
    info: Dict[str, Any] = {
        "package_version": _package_version(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": None,
        "git_dirty": None,
    }
    repo_root = Path(__file__).resolve().parents[3]
    if not (repo_root / ".git").exists():
        return info
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if commit.returncode == 0:
            info["git_commit"] = commit.stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if status.returncode == 0:
            info["git_dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def checkpoint_provenance(path: Optional[Path]) -> Dict[str, Any]:
    """Name, SHA-256 and size of a checkpoint file."""
    if path is None:
        return {"checkpoint_path": None, "checkpoint_sha256": None, "checkpoint_bytes": None}
    path = Path(path)
    if not path.exists():
        return {
            "checkpoint_path": str(path.name),
            "checkpoint_sha256": None,
            "checkpoint_bytes": None,
            "checkpoint_missing": True,
        }
    return {
        "checkpoint_path": path.name,
        "checkpoint_sha256": sha256_file(path),
        "checkpoint_bytes": int(path.stat().st_size),
    }


def torch_environment() -> Dict[str, Any]:
    try:
        import torch
    except ImportError:  # pragma: no cover
        return {"torch": None}
    env: Dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "exact_reproducibility": (
            "yes" if torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
            else "no: cuDNN autotuning enabled, kernel selection varies between sessions"
        ),
    }
    if torch.cuda.is_available():
        try:
            env["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            env["gpu_name"] = None
    return env


@dataclass
class RunProvenance:
    """Accumulates provenance fields and writes them as one JSON document."""

    stage: str
    seed: int
    effective_config: Dict[str, Any] = field(default_factory=dict)
    dataset: Dict[str, Any] = field(default_factory=dict)
    checkpoint: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def with_dataset(self, provenance: Dict[str, Any]) -> "RunProvenance":
        self.dataset.update(provenance)
        return self

    def with_checkpoint(self, path: Optional[Path], role: str = "model") -> "RunProvenance":
        """Record a checkpoint under a named role (``model``, ``source_checkpoint``, ...)."""
        self.checkpoint[role] = checkpoint_provenance(path)
        return self

    def add(self, **kwargs: Any) -> "RunProvenance":
        self.extra.update(kwargs)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "stage": self.stage,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": int(self.seed),
            "code": code_version(),
            "environment": torch_environment(),
            "dataset": self.dataset,
            "checkpoint": self.checkpoint,
            "effective_config": self.effective_config,
            **self.extra,
        }

    def write(self, out_dir: Path, filename: str = "run_provenance.json") -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / filename
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=False, default=str)
        return path


def provenance_columns(record: Dict[str, Any]) -> Dict[str, Any]:
    """Provenance fields stamped onto every prediction row.

    Lets a prediction CSV read in isolation identify its split, manifest,
    checkpoint, code version and seed.
    """
    dataset = record.get("dataset", {})
    checkpoint = record.get("checkpoint", {}).get("model", {})
    code = record.get("code", {})
    return {
        "prov_split": dataset.get("split"),
        "prov_fold": dataset.get("fold"),
        "prov_manifest_sha256": dataset.get("manifest_sha256"),
        "prov_n_rows": dataset.get("n_rows"),
        "prov_checkpoint_sha256": checkpoint.get("checkpoint_sha256"),
        "prov_code_version": code.get("git_commit") or code.get("package_version"),
        "prov_seed": record.get("seed"),
    }
