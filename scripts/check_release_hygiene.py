#!/usr/bin/env python3
"""Release hygiene check: fail if restricted material is tracked or about to be.

Inspects the files Git tracks, rather than relying on .gitignore alone, and fails
on anything that must not be published. ``--candidates`` adds untracked files
that are not ignored, i.e. everything a ``git add -A`` would stage, so the check
can run before a commit rather than after it.

What it checks
-------------
1. Prohibited paths       -- data, weights, outputs, notebooks, manuscript trees
2. Prohibited extensions  -- .npz, .pt, .ipynb, .pdf, .dcm, ...
3. Absolute local paths   -- /home/<user>/..., /Users/<user>/..., C:\\...
4. Credential patterns    -- API keys, private-key headers
5. Record identifiers     -- EchoNet and EchoNet-Pediatric file stems,
                             MIMIC subject and study ids
6. Notebook outputs       -- any tracked .ipynb with a non-empty outputs array
7. Large files            -- anything over the size limit, which usually means data

Usage
-----
    python scripts/check_release_hygiene.py              # tracked files
    python scripts/check_release_hygiene.py --candidates # tracked + untracked, not ignored
    python scripts/check_release_hygiene.py --all        # every file in the working tree
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB; source and docs are far smaller

# Repo-root-relative prefixes. Anchored, because the package contains
# `src/echoverse_mae/data/` and `.../models/` directories.
PROHIBITED_PATH_PREFIXES = (
    "data/", "manifests/", "outputs/", "reports/", "results/",
    "checkpoints/", "models/", "wandb/", "notebooks/",
    "paper/", ".vscode/", "__MACOSX/", "probes/outputs/",
    "configs/archive/", "docs/archive/", "weights/", "private/", ".claude/",
)

# Build artefacts; skipped rather than reported.
SKIP_PATH_PARTS = ("__pycache__/", ".pytest_cache/", ".egg-info/")

PROHIBITED_SUFFIXES = (
    ".npz", ".npy", ".pt", ".pth", ".ckpt", ".onnx", ".safetensors",
    ".ipynb", ".pdf", ".dcm", ".avi", ".mp4", ".nii", ".gz",
    ".tex", ".aux", ".bbl", ".blg",
)

PROHIBITED_NAMES = (
    "audit_report.md", "results.md", ".env",
    "predictions.csv", "metrics.json", "curves.npz",
)

# Files whose own purpose is to describe these rules, and which therefore
# contain the patterns below as patterns.
SELF_REFERENTIAL = (
    "scripts/check_release_hygiene.py",
    ".gitignore",
)

TEXT_SUFFIXES = {
    ".py", ".yaml", ".yml", ".json", ".md", ".txt", ".toml", ".cff", ".sh", ".cfg", ".ini",
}

ABSOLUTE_PATH_PATTERNS = (
    re.compile(r"/home/[a-zA-Z0-9._-]+/"),
    re.compile(r"/Users/[a-zA-Z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\\\Users\\\\"),
    re.compile(r"/mnt/[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+"),
)

CREDENTIAL_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9]{32,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_-]?key|auth[_-]?token|password)\s*[:=]\s*[\"'][^\"'\s]{8,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}"),
    re.compile(r"(?i)WANDB_API_KEY\s*=\s*\S{20,}"),
)

IDENTIFIER_PATTERNS = (
    # EchoNet-Dynamic record stems
    (re.compile(r"\b0X[0-9A-F]{12,}\b"), "EchoNet-style record identifier"),
    # MIMIC subject / hadm / study ids
    (re.compile(r"\b[ps]1[0-9]{7}\b"), "MIMIC-style subject/study identifier"),
    (re.compile(r"\bsubject_id\s*[:=]\s*\d{6,}"), "literal MIMIC subject_id"),
    # MIMIC-IV subject ids (1xxxxxxx) and MIMIC-IV-ECHO study ids (9xxxxxxx),
    # written bare. No legitimate eight-digit number with these leading digits
    # occurs in the source or documentation.
    (re.compile(r"(?<![\d.,])\b[19][0-9]{7}\b(?![.,]\d)"), "MIMIC-style subject/study identifier"),
    # EchoNet-Pediatric file stems
    (re.compile(r"\bCR[0-9a-f]{7}-"), "EchoNet-Pediatric record identifier"),
)


def tracked_files() -> List[str]:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        print("[warn] not a Git repository yet; falling back to the working tree")
        return worktree_files()
    return [ln for ln in result.stdout.splitlines() if ln]


def candidate_files() -> List[str]:
    """Tracked files plus untracked files that .gitignore does not exclude."""
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        print("[warn] not a Git repository yet; falling back to the working tree")
        return worktree_files()
    return sorted({ln for ln in result.stdout.splitlines() if ln})


def worktree_files() -> List[str]:
    out = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith((".git/", ".venv/")):
            continue
        out.append(rel)
    return sorted(out)


def _skip(rel: str) -> bool:
    return any(part in rel for part in SKIP_PATH_PARTS)


def check_paths(files: Iterable[str]) -> List[Tuple[str, str]]:
    problems = []
    for rel in files:
        if _skip(rel):
            continue
        if (REPO_ROOT / rel).is_symlink():
            problems.append((rel, "symbolic link (would publish a local path)"))
        for prefix in PROHIBITED_PATH_PREFIXES:
            if rel.startswith(prefix) or rel == prefix.rstrip("/"):
                problems.append((rel, f"prohibited path: under {prefix!r}"))
                break
        if Path(rel).name in PROHIBITED_NAMES and rel not in SELF_REFERENTIAL:
            problems.append((rel, f"prohibited filename: {Path(rel).name}"))
        suffix = Path(rel).suffix.lower()
        if suffix in PROHIBITED_SUFFIXES:
            problems.append((rel, f"prohibited extension: {suffix}"))
        if Path(rel).name.startswith("._") or Path(rel).name == ".DS_Store":
            problems.append((rel, "macOS resource-fork / metadata file"))
    return problems


def check_sizes(files: Iterable[str]) -> List[Tuple[str, str]]:
    problems = []
    for rel in files:
        if _skip(rel):
            continue
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            problems.append((rel, f"file is {size / 1024 / 1024:.1f} MiB (limit {MAX_FILE_BYTES // 1024 // 1024} MiB)"))
    return problems


def check_contents(files: Iterable[str]) -> List[Tuple[str, str]]:
    problems = []
    for rel in files:
        if _skip(rel):
            continue
        path = REPO_ROOT / rel
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        exempt = rel in SELF_REFERENTIAL

        for pattern in ABSOLUTE_PATH_PATTERNS:
            for match in pattern.finditer(text):
                if exempt:
                    continue
                line = text[: match.start()].count("\n") + 1
                problems.append((f"{rel}:{line}", f"absolute local path: {match.group(0)!r}"))

        for pattern in CREDENTIAL_PATTERNS:
            for match in pattern.finditer(text):
                line = text[: match.start()].count("\n") + 1
                problems.append((f"{rel}:{line}", "possible credential"))

        for pattern, label in IDENTIFIER_PATTERNS:
            for match in pattern.finditer(text):
                if exempt:
                    continue
                line = text[: match.start()].count("\n") + 1
                problems.append((f"{rel}:{line}", f"{label}: {match.group(0)!r}"))
    return problems


def check_notebook_outputs(files: Iterable[str]) -> List[Tuple[str, str]]:
    """Report tracked notebooks, noting how many cells carry executed output."""
    problems = []
    for rel in files:
        if not rel.endswith(".ipynb"):
            continue
        path = REPO_ROOT / rel
        try:
            nb = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append((rel, "tracked notebook (unparseable)"))
            continue
        with_output = sum(1 for c in nb.get("cells", []) if c.get("outputs"))
        problems.append((
            rel,
            f"tracked notebook with {with_output} cell(s) carrying executed output"
            if with_output else "tracked notebook",
        ))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    scope_group = ap.add_mutually_exclusive_group()
    scope_group.add_argument("--candidates", action="store_true",
                             help="Check tracked files and untracked files that are not ignored.")
    scope_group.add_argument("--all", action="store_true",
                             help="Check every file in the working tree, ignored or not.")
    args = ap.parse_args()

    if args.all:
        files, scope = worktree_files(), "working tree"
    elif args.candidates:
        files, scope = candidate_files(), "tracked and candidate files"
    else:
        files, scope = tracked_files(), "tracked files"
    print(f"Release hygiene check over {len(files)} {scope}\n")

    checks = (
        ("prohibited paths / names / extensions", check_paths),
        ("file sizes", check_sizes),
        ("file contents", check_contents),
        ("notebook outputs", check_notebook_outputs),
    )

    total = 0
    for label, fn in checks:
        problems = fn(files)
        if problems:
            total += len(problems)
            print(f"FAIL  {label}: {len(problems)} issue(s)")
            for where, why in problems[:40]:
                print(f"        {where}: {why}")
            if len(problems) > 40:
                print(f"        ... and {len(problems) - 40} more")
        else:
            print(f"ok    {label}")

    print()
    if total:
        print(f"{total} issue(s) found. This tree is NOT ready for publication.")
        return 1
    print("No restricted material detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
