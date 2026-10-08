"""Resolve the inference device without silently falling back to CPU.

With the common pattern ``default="cuda" if torch.cuda.is_available() else
"cpu"``, a script whose CUDA driver is unavailable continues on CPU in float32,
at roughly twenty times the wall-clock time, without any warning. Here CPU is
used only when it is requested explicitly.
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
    """``requested`` as given, or ``cuda``; CPU only when requested.

    Pass the parsed ``--device`` value, whose default must be ``None`` so that
    "unset" is distinguishable from "the user asked for CPU".
    """
    if requested is not None:
        return requested
    if not torch.cuda.is_available():
        raise SystemExit(_CUDA_UNAVAILABLE)
    return "cuda"
