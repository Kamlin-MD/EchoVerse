"""Release-manifest inventory and verification.

`RELEASE_MANIFEST.md` exists so that whoever downloads a release can confirm the
files are the ones that were published. An archive fetched from Zenodo carries no
Git metadata, so the verifier has to work without it, and the Git-based and
scan-based inventories have to agree — otherwise `--check` would pass in a clone
and fail on the archive users actually download.
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "generate_release_manifest.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_release_manifest", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generator():
    return _load_generator()


@pytest.fixture(scope="module")
def is_git_checkout(generator) -> bool:
    return generator._git_files() is not None


def test_inventory_is_not_empty(generator):
    files = generator.tracked_files()
    assert files, "the release inventory must not be empty"
    assert generator.SELF_EXCLUDED not in files


def test_git_and_scan_inventories_agree(generator, is_git_checkout):
    """The two modes must produce the same file list, or --check is mode-dependent."""
    if not is_git_checkout:
        pytest.skip("not a Git checkout; nothing to compare the scan against")

    from_git = sorted(f for f in generator._git_files() if f != generator.SELF_EXCLUDED)
    from_scan = sorted(f for f in generator._scanned_files() if f != generator.SELF_EXCLUDED)

    only_git = sorted(set(from_git) - set(from_scan))
    only_scan = sorted(set(from_scan) - set(from_git))
    assert not only_git, f"the scan misses tracked files: {only_git}"
    assert not only_scan, f"the scan picks up untracked files: {only_scan}"


def test_package_subdirectories_are_not_mistaken_for_data_directories(generator):
    """`src/echoverse_mae/data/` and `.../models/` are code, not excluded data."""
    files = generator.tracked_files()
    assert any(f.startswith("src/echoverse_mae/data/") for f in files)
    assert any(f.startswith("src/echoverse_mae/models/") for f in files)


def test_caches_and_build_artefacts_are_excluded(generator):
    for rel in generator._scanned_files():
        assert "__pycache__" not in rel
        assert not rel.startswith(".git/")
        assert not rel.endswith((".pyc", ".pyo"))


def test_manifest_is_current(generator):
    """Guards against editing a tracked file and forgetting to regenerate."""
    manifest = REPO_ROOT / "RELEASE_MANIFEST.md"
    assert manifest.exists()
    assert manifest.read_text() == generator.render(), (
        "RELEASE_MANIFEST.md is out of date; run "
        "`python scripts/generate_release_manifest.py`"
    )


def test_check_passes_without_git_metadata(generator, tmp_path):
    """The Zenodo case: a copy of the release with no .git directory."""
    export = tmp_path / "export"
    export.mkdir()

    for rel in generator.tracked_files() + [generator.SELF_EXCLUDED]:
        dst = export / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)

    assert not (export / ".git").exists()

    result = subprocess.run(
        [sys.executable, str(export / "scripts" / "generate_release_manifest.py"), "--check"],
        cwd=str(export), capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, (
        f"--check failed on a Git-free export:\n{result.stdout}\n{result.stderr}"
    )
    assert "is current" in result.stdout


def test_check_detects_a_modified_file_without_git_metadata(generator, tmp_path):
    """A tampered or truncated download must fail verification, not pass it."""
    export = tmp_path / "export"
    export.mkdir()

    for rel in generator.tracked_files() + [generator.SELF_EXCLUDED]:
        dst = export / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)

    tampered = export / "README.md"
    tampered.write_text(tampered.read_text() + "\nappended after publication\n")

    result = subprocess.run(
        [sys.executable, str(export / "scripts" / "generate_release_manifest.py"), "--check"],
        cwd=str(export), capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 1
    assert "out of date" in result.stdout
