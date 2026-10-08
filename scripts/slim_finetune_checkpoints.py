#!/usr/bin/env python3
"""Drop optimiser state from fine-tuning checkpoints, and optionally the final ones.

``save_checkpoint`` writes ``model``, ``opt`` and sometimes ``scaler`` into one
file so a run can resume. Once a run is finished the optimiser state is dead
weight: on this model it is roughly two thirds of a 1 GB file, and nothing
downstream loads it. A completed sweep therefore costs several times what its
results need.

This rewrites ``best_finetune.pt`` in place without ``opt``/``scaler``, keeping
every other key -- ``model``, ``cfg``, ``epoch``, ``step``, ``best_loss``,
``model_class`` -- so existing loaders read the slim file unchanged. Each
rewrite is verified before it replaces anything: the new file is loaded back
and its model tensors compared against the source's, key for key. A file that
does not reproduce its source is an error, and the original stays.

``--drop_final`` additionally deletes ``final_finetune.pt``. That is the
last-epoch weights, which no reported result loads when a selected checkpoint
exists beside it; it is off by default because "no result loads it" is a claim
about this repository at one moment, not a law.

Rewriting a file changes its SHA-256, and the run's ``run_provenance.json``
records the hash of the file it wrote. Rather than leave that chain broken, each
rewrite drops a ``<name>.slim.json`` sidecar carrying the original hash, the new
one and the keys removed, so a provenance check can still be followed through.
Slim a checkpoint an audit is going to verify by hash only if you are prepared
to follow that extra hop.

Provenance, metrics history and predictions are never touched, so a run stays
fully readable as a record even after its weights shrink.

    python scripts/slim_finetune_checkpoints.py --root outputs/mimic_adapt_nested --dry_run
    python scripts/slim_finetune_checkpoints.py --root outputs/mimic_adapt_nested --drop_final
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import sha256_file  # noqa: E402

DROP_KEYS = ("opt", "scaler")


def human(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024 or unit == "TB":
            return f"{x:.1f} {unit}"
        x /= 1024
    return f"{x:.1f} TB"


def slim_one(path: Path, dry_run: bool) -> tuple[int, int]:
    """Rewrite one checkpoint without optimiser state. Returns (before, after)."""
    before = path.stat().st_size
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model" not in payload:
        raise RuntimeError(f"{path} is not a training checkpoint (no 'model' key).")
    present = [k for k in DROP_KEYS if k in payload]
    if not present:
        return before, before

    source_hash = sha256_file(path)
    slim = {k: v for k, v in payload.items() if k not in DROP_KEYS}
    slim["slimmed"] = {
        "dropped": present,
        "tool": "scripts/slim_finetune_checkpoints.py",
        "source_sha256": source_hash,
    }
    if dry_run:
        return before, -1

    tmp = path.with_suffix(".pt.slim-tmp")
    torch.save(slim, tmp)

    # Verify before replacing. Dropping keys should be trivially safe; the point
    # is that "should be" is not the standard a checkpoint gets held to.
    reloaded = torch.load(tmp, map_location="cpu", weights_only=False)
    source, rewritten = payload["model"], reloaded["model"]
    if set(source) != set(rewritten):
        tmp.unlink()
        raise RuntimeError(f"{path}: slim copy has different model keys; original kept.")
    for key, tensor in source.items():
        if not torch.equal(tensor, rewritten[key]):
            tmp.unlink()
            raise RuntimeError(f"{path}: tensor {key} differs after rewrite; original kept.")
    for key in ("cfg", "epoch", "step", "best_loss", "model_class"):
        if key in payload and reloaded.get(key) != payload[key]:
            tmp.unlink()
            raise RuntimeError(f"{path}: metadata key {key} changed; original kept.")

    os.replace(tmp, path)
    path.with_suffix(".pt.slim.json").write_text(json.dumps({
        "path": path.name,
        "dropped": present,
        "source_sha256": source_hash,
        "slim_sha256": sha256_file(path),
        "source_bytes": before,
        "slim_bytes": path.stat().st_size,
        "note": ("run_provenance.json records source_sha256; this file is the link "
                 "from that record to the checkpoint now on disk."),
    }, indent=2))
    return before, path.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pattern", default="**/best_finetune.pt",
                    help="Checkpoints to slim, relative to --root.")
    ap.add_argument("--drop_final", action="store_true",
                    help="Also delete final_finetune.pt beside each slimmed checkpoint.")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    targets: List[Path] = sorted(args.root.glob(args.pattern))
    if not targets:
        raise SystemExit(f"no checkpoints matching {args.pattern} under {args.root}")

    verb = "would slim" if args.dry_run else "slimming"
    print(f"{verb} {len(targets)} checkpoint(s) under {args.root}")
    total_before = total_after = 0
    for path in targets:
        before, after = slim_one(path, args.dry_run)
        total_before += before
        if args.dry_run:
            print(f"  {path.relative_to(args.root)}  {human(before)} -> (dry run)")
        else:
            total_after += after
            print(f"  {path.relative_to(args.root)}  {human(before)} -> {human(after)}")

    finals = sorted(args.root.glob(args.pattern.replace("best_finetune", "final_finetune")))
    final_bytes = sum(p.stat().st_size for p in finals)
    if args.drop_final and finals:
        for path in finals:
            if not args.dry_run:
                path.unlink()
        print(f"{'would delete' if args.dry_run else 'deleted'} {len(finals)} "
              f"final_finetune.pt ({human(final_bytes)})")
    elif finals:
        print(f"{len(finals)} final_finetune.pt left in place ({human(final_bytes)}); "
              "pass --drop_final to remove them")

    if args.dry_run:
        print(f"\nbefore: {human(total_before)} in selected checkpoints"
              + (f" plus {human(final_bytes)} in final checkpoints" if finals else ""))
    else:
        reclaimed = total_before - total_after + (final_bytes if args.drop_final else 0)
        print(f"\n{human(total_before)} -> {human(total_after)}; reclaimed {human(reclaimed)}")


if __name__ == "__main__":
    main()
