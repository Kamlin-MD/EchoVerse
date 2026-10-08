"""Resolve the inference device, refusing a silent fall back to CPU.

``default="cuda" if torch.cuda.is_available() else "cpu"`` is the pattern this
replaces. When the CUDA driver is unavailable, a script carrying that pattern
keeps running on CPU in float32, at roughly twenty times the wall clock, without
any warning.

A run on CPU is legitimate; a run that *silently became* a run on CPU is not.
So CPU has to be asked for.
"""
from __future__ import annotations

from typing import Optional

import torch

_CUDA_UNAVAILABLE = (
    "CUDA is not available, so this would run on CPU: float32 instead of fp16 "
    "autocast, and hours instead of minutes. This is refused rather than done "
    "quietly.\n"
    "  - to accept CPU deliberately, pass --device cpu\n"
    "  - to diagnose, run: nvidia-smi\n"
    "A 'Driver/library version mismatch' there means the loaded kernel module "
    "and the userspace library have drifted apart, usually after a driver "
    "upgrade without a reboot. See REPRODUCIBILITY.md."
)


def resolve_device(requested: Optional[str]) -> str:
    """``requested`` as given, or ``cuda``; never CPU by accident.

    Pass the parsed ``--device`` value, whose default must be ``None`` so that
    "unset" is distinguishable from "the user asked for CPU".
    """
    if requested is not None:
        return requested
    if not torch.cuda.is_available():
        raise SystemExit(_CUDA_UNAVAILABLE)
    return "cuda"
