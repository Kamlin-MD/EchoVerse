#!/usr/bin/env python3
"""Generate RELEASE_MANIFEST.md: every distributed artefact with its SHA-256.

RELEASE_MANIFEST.md is excluded from its own inventory, since a file cannot
contain the hash of its own final bytes. Verify it with ``--check``.

The inventory comes from ``git ls-files`` in a Git checkout, and from a filtered
scan of the release directory otherwise, so ``--check`` also works on an archive
downloaded from Zenodo, which carries no Git metadata. The two modes are required
to agree; ``tests/test_release_manifest.py`` pins that.

Usage
-----
    python scripts/generate_release_manifest.py           # write the file
    python scripts/generate_release_manifest.py --check   # verify it is current
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "RELEASE_MANIFEST.md"
SELF_EXCLUDED = "RELEASE_MANIFEST.md"

GROUPS: List[Tuple[str, Callable[[str], bool]]] = [
    ("Release metadata and documentation",
     lambda r: "/" not in r or r.startswith((".github/", "docs/"))),
    ("Package source (`src/echoverse_mae`)", lambda r: r.startswith("src/")),
    ("Scripts", lambda r: r.startswith("scripts/")),
    ("Configurations", lambda r: r.startswith("configs/")),
    ("Probe suite", lambda r: r.startswith("probes/")),
    ("Tests", lambda r: r.startswith("tests/")),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Exclusions for the Git-free scan. The scan has to reproduce `git ls-files`, so
# these cover everything that can appear in a release directory after a user
# installs the package, runs the tests or generates the synthetic fixture.
#
# Caches, build output and editor state are matched by directory name at any
# depth. The data/weights/output directories are matched at the repository root
# only, because the package itself contains `src/echoverse_mae/data/` and
# `src/echoverse_mae/models/`.
SCAN_EXCLUDED_DIR_NAMES = frozenset({
    ".git", ".hg", ".svn",
    ".venv", "venv", "env", "ENV", "env.bak", "venv.bak",
    "__pycache__", ".mypy_cache", ".ruff_cache", ".pytype", ".pyre",
    ".tox", ".nox", ".hypothesis", ".ipynb_checkpoints",
    ".idea", ".vscode", ".claude", "node_modules", "__MACOSX",
})

SCAN_EXCLUDED_ROOT_DIRS = frozenset({
    "data", "manifests", "checkpoints", "models", "outputs", "reports",
    "results", "logs", "wandb", "mlruns", "notebooks", "paper",
    "weights", "private",
    "build", "dist", "sdist", "wheels", "downloads", "eggs", ".eggs", "htmlcov",
})

# Suffixes and file names skipped by the scan, for the same reason.
SCAN_EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".pyd", ".so", ".log")
SCAN_EXCLUDED_NAMES = frozenset({".DS_Store", "Thumbs.db", ".coverage", SELF_EXCLUDED})


def _skip_dir(entry: Path) -> bool:
    if entry.is_symlink():
        return True
    name = entry.name
    if name in SCAN_EXCLUDED_DIR_NAMES:
        return True
    if name.startswith(".pytest") or name.endswith(".egg-info"):
        return True  # .pytest_cache, .pytest_smoke_*, *.egg-info
    return entry.parent == REPO_ROOT and name in SCAN_EXCLUDED_ROOT_DIRS


def _git_files() -> List[str] | None:
    """Files Git tracks, or None when this is not a Git checkout."""
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        return None
    return [ln for ln in result.stdout.splitlines() if ln]


def _scanned_files() -> List[str]:
    """Release files found by walking the directory, with exclusions applied."""
    out: List[str] = []
    stack = [REPO_ROOT]
    while stack:
        for entry in stack.pop().iterdir():
            if entry.is_dir():
                if not _skip_dir(entry):
                    stack.append(entry)
                continue
            if not entry.is_file():
                continue
            name = entry.name
            if name in SCAN_EXCLUDED_NAMES or name.startswith("._"):
                continue
            if name.endswith(SCAN_EXCLUDED_SUFFIXES):
                continue
            out.append(entry.relative_to(REPO_ROOT).as_posix())
    return out


def tracked_files() -> List[str]:
    """The release inventory, from Git when available and from a scan otherwise."""
    files = _git_files()
    if files is None:
        files = _scanned_files()
    return sorted(f for f in files if f and f != SELF_EXCLUDED)


def render() -> str:
    files = tracked_files()
    grouped: dict[str, List[Tuple[str, int, str]]] = {name: [] for name, _ in GROUPS}
    total_bytes = 0
    for rel in files:
        path = REPO_ROOT / rel
        size = path.stat().st_size
        total_bytes += size
        digest = sha256(path)
        for name, pred in GROUPS:
            if pred(rel):
                grouped[name].append((rel, size, digest))
                break

    L: List[str] = []
    w = L.append

    w("# Release manifest")
    w("")
    w("Every artefact distributed in this release, with its SHA-256.")
    w("")
    w("```bash")
    w("python scripts/check_release_hygiene.py                  # gate: no restricted material")
    w("python scripts/generate_release_manifest.py --check      # gate: this file is current")
    w("```")
    w("")
    w("`RELEASE_MANIFEST.md` is excluded from its own inventory: a file cannot carry the")
    w("hash of its own final bytes. Verify it with `--check`, which recomputes every")
    w("other hash and compares.")
    w("")
    w("## Contents at a glance")
    w("")
    largest = max((size for rows in grouped.values() for _, size, _ in rows), default=0)
    w(f"- **{len(files)} files** (excluding this manifest), {total_bytes / 1024:.0f} KiB total")
    w("- Every file is source code, configuration, documentation or release metadata")
    w("- **No** data, imaging, clinical text, record-level outputs or model weights")
    w(f"- Largest file is {largest / 1024:.0f} KiB")
    w("")
    w("## What is not in this release")
    w("")
    w("See [DATA_AND_MODEL_AVAILABILITY.md](DATA_AND_MODEL_AVAILABILITY.md) for how to")
    w("obtain each item.")
    w("")
    w("| Excluded | Reason |")
    w("|---|---|")
    w("| EchoNet-Dynamic and MIMIC-IV-ECHO data, in any form | Dataset licence / data-use agreement; obtain independently |")
    w("| Preprocessed clips, optical-flow sidecars, dataset manifests and fold files | Dataset derivatives; rebuilt locally by the scripts |")
    w("| Trained model weights | Trained on research-use data; available to reviewers and academic researchers on request |")
    w("| Record-level predictions, curves, attention maps and case figures | Dataset derivatives |")
    w("| Manuscript sources and figure-generation notebooks | Not part of the software release |")
    w("")
    w("## Licence")
    w("")
    w("All files listed below are distributed under the MIT licence (`LICENSE`).")
    w("The licence covers this repository's code and documentation only. It grants no")
    w("rights over EchoNet-Dynamic, MIMIC-IV-ECHO, any derivative of either, or any")
    w("model weights trained on them.")
    w("")
    w("## Third-party provenance")
    w("")
    w("| Component | Origin | Notes |")
    w("|---|---|---|")
    w("| ViViT-style encoder blocks | Original implementation in this repository, following the ViViT architecture (Arnab et al., 2021) | Independent implementation, not vendored code |")
    w("| MAE training scheme | Original implementation, following He et al. (2022) | Independent implementation |")
    w("| `requirements-lock.txt` pins | PyPI and the PyTorch CUDA 12.8 index | Each under its own upstream licence; not vendored here |")
    w("")
    w("No third-party source code is vendored into this repository.")
    w("")
    w("## File inventory")

    for name, _ in GROUPS:
        rows = grouped[name]
        if not rows:
            continue
        w("")
        w(f"### {name}")
        w("")
        w("| File | Bytes | SHA-256 |")
        w("|---|---:|---|")
        for rel, size, digest in rows:
            w(f"| `{rel}` | {size} | `{digest}` |")

    w("")
    w("## Referenced artefacts, not distributed")
    w("")
    w("These hashes identify the artefacts behind the reported results: the training")
    w("files recorded in each run's provenance, and the dataset manifest those runs")
    w("read. A copy of the weights supplied on request can be checked against them;")
    w("an independent retraining can be compared against the recorded metrics.")
    w("Full lineage: [docs/checkpoint_lineage.md](docs/checkpoint_lineage.md).")
    w("")
    w("| Artefact | Bytes | SHA-256 |")
    w("|---|---:|---|")
    w("| Pretrained encoder, uniform 90% masking (`final_encoder_only.pt`) | 340,672,364 | `aab5191fdcb85c52a1ac830170fed12f2d20d05e13f0a5359389f8118ebdabde` |")
    w("| Phase-1 selected checkpoint, run `v5t1w2vk` (`best_finetune.pt`) | 348,614,771 | `505ef4ade1874138db8c545af54e375b72de7b8fce4bfb1c52b0f40c62182926` |")
    w("| Phase-2 selected checkpoint, run `olm10c4l` (`best_finetune.pt`) | 1,029,979,223 | `1f5c82942bbca8821e75bd7200921fe60ed80990b211899bccafb56c284067dc` |")
    w("| Volume normalisation (`norms.pt`) | 1,313 | `14a06a587a630df8317e56951d50014524630fd7e18ad43f28bdc1e11934ee66` |")
    w("| EchoNet-Dynamic labelled manifest (`echonet_labelled.csv`, built by `scripts/build_manifest.py`) | — | `aa947265b33fbcd73420bc7c761a9e0dfcdeabfc61f4d8697fbf7b1929891e9e` |")
    w("")
    w("| Artefact | Status |")
    w("|---|---|")
    w("| Phase-3 fold-adapted checkpoints | Derived from credentialed data; not distributed |")
    w("| MIMIC manifests and fold files | Built locally from the credentialed dataset |")
    w("")
    w("## Verification")
    w("")
    w("`scripts/check_release_hygiene.py` checks that no tracked file is a prohibited")
    w("path or extension, contains an absolute local path, a credential pattern or a")
    w("record identifier, is an executed notebook, or exceeds the size limit.")
    w("`scripts/generate_release_manifest.py --check` verifies this file is current.")
    w("Both run in CI.")
    w("")
    w("Both take their inventory from `git ls-files` in a Git checkout and from a")
    w("filtered scan of this directory otherwise, so `--check` works on an archive")
    w("downloaded from Zenodo as well as on a clone. Caches, build output, virtual")
    w("environments and the ignored data/output directories are excluded either way.")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="Verify RELEASE_MANIFEST.md matches the tracked files; do not write.")
    args = ap.parse_args()

    rendered = render()
    if args.check:
        if not MANIFEST_PATH.exists():
            print("RELEASE_MANIFEST.md is missing.")
            return 1
        if MANIFEST_PATH.read_text() != rendered:
            print("RELEASE_MANIFEST.md is out of date. Regenerate with:")
            print("    python scripts/generate_release_manifest.py")
            return 1
        print("RELEASE_MANIFEST.md is current.")
        return 0

    MANIFEST_PATH.write_text(rendered)
    print(f"Wrote {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
