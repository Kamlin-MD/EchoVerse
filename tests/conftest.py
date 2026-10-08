"""Shared test fixtures.

Tests run on synthetic data generated on the fly. Nothing here reads
EchoNet-Dynamic, MIMIC-IV-ECHO or a trained checkpoint, so the suite runs in CI
without a data-use agreement or a GPU.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"

# Import the package from src/ so an editable install is not required.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def run_script(script: str, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Invoke a repository script in a subprocess.

    Returns the completed process so callers can assert on returncode and surface
    the script's own diagnostics on failure.
    """
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / script), *args]
    env = {
        **dict(__import__("os").environ),
        "PYTHONPATH": str(SRC),
        "WANDB_MODE": "disabled",
    }
    return subprocess.run(
        cmd, cwd=str(cwd or REPO_ROOT), env=env,
        capture_output=True, text=True, timeout=1800,
    )


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory) -> Path:
    """A small synthetic dataset: clips, flow sidecars and manifests.

    Session-scoped so every test shares one copy.
    """
    root = tmp_path_factory.mktemp("synthetic")
    result = run_script(
        "make_synthetic_dataset.py",
        "--out_dir", str(root),
        "--n_records", "8",
        "--seed", "0",
    )
    assert result.returncode == 0, f"synthetic generation failed:\n{result.stdout}\n{result.stderr}"
    assert (root / "manifests" / "synthetic_labelled.csv").exists()
    return root


@pytest.fixture(scope="session")
def labelled_manifest(synthetic_dataset: Path) -> Path:
    return synthetic_dataset / "manifests" / "synthetic_labelled.csv"


@pytest.fixture
def vol_norm():
    """Fixed z-score normaliser, giving predictable noise-scale conversions."""
    from echoverse_mae.utils.normalization import ZScoreNorm

    return ZScoreNorm(mean=100.0, std=40.0)
