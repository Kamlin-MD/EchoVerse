"""Suite C: does the chunk sequence trace the cardiac cycle?

Fits nothing. Reads the geometry of the frozen chunk embeddings against a
per-study cardiac period measured in pixel space by
``scripts/build_ssim_reference.py`` — never against the embeddings' own idea of
a period alone, because the encoder is handed a fixed sinusoidal positional code
and sinusoids are cyclic.

The measures and the reasoning behind them are in
:mod:`echoverse_probe_suite.cyclicality`. Two things that matter for reading the
numbers:

* An untrained encoder is not a null on the raw levels. It winds 0.74 laps and
  is perfectly monotone (``net_frac`` 1.00) because a smooth open arc is what a
  positional ramp draws. What it cannot do is *vary with the study*: its winding
  had a standard deviation of 0.0009 across 192 studies. Compare spreads, and
  compare against ``echoverse_random``, not against zero.
* ``cycle_return`` degrades at high heart rate. With 16 chunks a five-chunk
  period is roughly five samples per cycle, near the sampling limit, and
  ``net_frac`` falls accordingly. ``period_chunks`` is emitted per study so the
  analysis can stratify rather than average over it.

Every metric here is defined for every study that has a resolved pixel period;
studies without one are dropped and counted in ``extra``, so no NaN reaches the
bootstrap.
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd

from ..cyclicality import analyse_study

# A freely estimated period is counted as matching when it lands within this
# many chunks of the pixel-derived one. One chunk is the resolution the estimate
# has — it is an argmax over integer lags — so anything tighter would be
# measuring rounding.
PERIOD_MATCH_TOLERANCE = 1.0

_PERIOD_CACHE: Dict[str, Dict[str, float]] = {}


def load_period_reference(path: str) -> Dict[str, float]:
    """stem -> cardiac period in chunks, for studies the reference resolved."""
    if path not in _PERIOD_CACHE:
        df = pd.read_csv(path)
        ok = df[df["status"] == "ok"]
        _PERIOD_CACHE[path] = dict(zip(ok["stem"], ok["period_chunks"]))
    return _PERIOD_CACHE[path]


def _probe(caches, ctx) -> "list":
    from .registry import SuiteOutput

    cfg = ctx.block("suite_c")
    path = cfg.get("period_reference")
    if not path:
        raise ValueError(
            "suite_c.period_reference is not set. Suite C needs the pixel-space "
            "cardiac period; build it with scripts/build_ssim_reference.py and "
            "point this at its period_reference.csv."
        )
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"suite_c.period_reference: {path} does not exist. Run "
            "scripts/build_ssim_reference.py first."
        )
    periods = load_period_reference(path)

    cache = caches["val"]
    z_all = cache.z.detach().cpu().numpy()

    collected: Dict[str, List[float]] = {
        k: [] for k in ("cycle_return", "winding", "net_frac", "reversal_frac",
                        "ring_planarity", "free_period_resolved",
                        "free_period_matches", "period_chunks")
    }
    stems: List[str] = []
    dropped = 0
    for i, stem in enumerate(cache.stems):
        period = periods.get(stem)
        if period is None or not np.isfinite(period):
            dropped += 1
            continue
        r = analyse_study(stem, z_all[i], float(period))
        if r.cycle_return is None:
            # The clip cannot hold this period, so the return has no lag to be
            # measured at. Counted rather than imputed.
            dropped += 1
            continue
        resolved = r.free_period is not None
        collected["cycle_return"].append(r.cycle_return)
        collected["winding"].append(r.winding)
        collected["net_frac"].append(r.net_frac)
        collected["reversal_frac"].append(r.reversal_frac)
        collected["ring_planarity"].append(r.ring_planarity)
        collected["free_period_resolved"].append(float(resolved))
        collected["free_period_matches"].append(
            float(resolved and abs(r.free_period - period) <= PERIOD_MATCH_TOLERANCE))
        collected["period_chunks"].append(float(period))
        stems.append(stem)

    return [SuiteOutput(
        head="", per_sample=collected, stems=stems,
        extra={"n_scored": len(stems), "n_dropped_no_period": dropped,
               "period_match_tolerance": PERIOD_MATCH_TOLERANCE},
    )]
