"""The probe partition must be held out, and the same for every arm.

Three properties, each of which the suite previously lacked:

1. probe-train and probe-validation come from the EchoNet TRAIN and VAL splits,
   so no study the downstream evaluation holds out informs encoder selection;
2. early stopping reads a holdout carved out of probe-train, never the scored
   partition, so no reported number is the best of many evaluations of the set
   it is reported on;
3. that holdout is a deterministic function of the study identifiers, so two
   encoders differ by their weights and not by their partition.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "probes"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from echoverse_probe_suite.data import (  # noqa: E402
    _reject_legacy_pooled_config,
    inner_split_mask,
)


def _table(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "stem": [f"0X{i:08X}" for i in range(n)],
        "start_idx": 0,
        "stride": 2,
        "ED_chunk": rng.integers(0, 16, n),
        "ES_chunk": rng.integers(0, 16, n),
    })


# --------------------------------------------------------------------------
# The inner early-stopping holdout
# --------------------------------------------------------------------------

def test_inner_split_is_reproducible():
    df = _table()
    a = inner_split_mask(df, 0.15)
    b = inner_split_mask(df, 0.15)
    assert np.array_equal(a, b)


def test_inner_split_ignores_row_order():
    """A rebuilt candidate table with the same studies must partition the same.

    Were the mask drawn from an RNG over positions, reordering the CSV would
    move studies across the boundary and two runs of the same sweep would not
    be comparable.
    """
    df = _table()
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    chosen = set(df.loc[inner_split_mask(df, 0.15), "stem"])
    chosen_shuffled = set(shuffled.loc[inner_split_mask(shuffled, 0.15), "stem"])
    assert chosen == chosen_shuffled


def test_inner_split_does_not_depend_on_a_run_seed():
    """There is no seed to pass: every arm and every seed gets one boundary."""
    import inspect

    params = inspect.signature(inner_split_mask).parameters
    assert "seed" not in params, (
        "A seeded inner split would add partition variance to a comparison "
        "whose purpose is to attribute variance to pretraining."
    )


def test_inner_split_respects_the_requested_fraction():
    df = _table(n=1000)
    mask = inner_split_mask(df, 0.15)
    assert 0.10 < mask.mean() < 0.22, mask.mean()


def test_inner_split_leaves_the_fit_partition_non_empty_per_stratum():
    """A stratum of two contributes one study to each side, never zero to fit."""
    df = pd.DataFrame({
        "stem": [f"s{i}" for i in range(4)],
        "start_idx": 0, "stride": 2,
        "ED_chunk": [3, 3, 9, 9],
        "ES_chunk": [7, 7, 12, 12],
    })
    mask = inner_split_mask(df, 0.4)
    assert mask.sum() == 2          # one per ED-chunk stratum
    assert (~mask).sum() == 2


def test_inner_split_covers_the_label_space_on_both_sides():
    """Stratifying by ED chunk keeps the stopping signal from going blind.

    An unstratified hash would leave thin chunks out of the holdout entirely,
    making its loss a noisier stopping criterion than it needs to be.
    """
    df = _table(n=800)
    mask = inner_split_mask(df, 0.2)
    inner = set(df.loc[mask, "ED_chunk"])
    fit = set(df.loc[~mask, "ED_chunk"])
    assert inner == fit == set(range(16))


@pytest.mark.parametrize("frac", [0.0, -0.1, 0.5, 0.9])
def test_inner_split_rejects_a_degenerate_fraction(frac):
    with pytest.raises(ValueError, match="inner_val_frac"):
        inner_split_mask(_table(), frac)


def test_inner_split_is_disjoint_from_fit():
    df = _table()
    mask = inner_split_mask(df, 0.15)
    inner = set(df.loc[mask, "stem"])
    fit = set(df.loc[~mask, "stem"])
    assert not (inner & fit)
    assert inner | fit == set(df["stem"])


# --------------------------------------------------------------------------
# The retired pooled configuration
# --------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["csv_path", "train_ratio", "val_ratio"])
def test_pooled_split_configuration_is_refused(key):
    """The shape that re-partitioned the pool at random must not be silently reread."""
    with pytest.raises(ValueError, match="retired pooled-split keys"):
        _reject_legacy_pooled_config({key: "anything"})


def test_registry_configures_an_inner_holdout_and_scores_only_val():
    """The shipped registry must not stop on the partition it reports."""
    from echoverse_probe_suite.config import load_yaml

    cfg = load_yaml(str(REPO_ROOT / "probes/configs/registry.yaml"))
    assert 0.0 < float(cfg["data"]["inner_val_frac"]) < 0.5
    assert cfg["data"]["eval_split"] == "val"
    assert "csv_path" not in cfg["data"]
