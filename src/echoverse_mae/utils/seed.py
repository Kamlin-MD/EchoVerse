import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch.

    Args:
        seed: Seed value.
        deterministic: When True, disable cuDNN autotuning and request
            deterministic kernels. Seeding alone does NOT make a CUDA run
            reproducible: with ``cudnn.benchmark=True`` the algorithm for each
            convolution is chosen by timing candidates at first use, and
            different algorithms give different floating-point results, so the
            same code and seed can diverge between sessions. Set this for runs
            whose exact numbers need to be reproducible by others; expect lower
            throughput.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
