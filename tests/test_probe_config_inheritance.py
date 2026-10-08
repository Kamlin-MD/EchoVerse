"""Derived sweep configs must inherit their parent, not copy it.

The relaxed-window sensitivity replicate and the two follow-up sweeps differ
from Sweep A in a handful of keys. Were they copies, the model block, the seeds,
the suite hyperparameters and the gate-relevant ``suite_a.target_selection``
would each have to be changed in several places, and a sensitivity check run
under settings that no longer match its primary checks nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "probes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "probes"))

from echoverse_probe_suite.config import load_yaml  # noqa: E402

CONFIGS = REPO_ROOT / "probes" / "configs"


def _write(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def test_mappings_merge_key_by_key(tmp_path):
    _write(tmp_path, "parent.yaml", {"data": {"a": 1, "b": 2}, "runner": {"seeds": [0]}})
    child = _write(tmp_path, "child.yaml",
                   {"extends": "parent.yaml", "data": {"b": 99}})

    cfg = load_yaml(str(child))
    assert cfg["data"] == {"a": 1, "b": 99}, "untouched keys must survive"
    assert cfg["runner"]["seeds"] == [0], "untouched blocks must survive"


def test_lists_replace_rather_than_append(tmp_path):
    """A sweep overriding the arm list means to replace it.

    Appending would silently re-probe the parent's arms under the child's name.
    """
    _write(tmp_path, "parent.yaml", {"encoders": [{"id": "a"}, {"id": "b"}]})
    child = _write(tmp_path, "child.yaml",
                   {"extends": "parent.yaml", "encoders": [{"id": "c"}]})

    assert load_yaml(str(child))["encoders"] == [{"id": "c"}]


def test_the_parent_is_recorded_on_the_merged_config(tmp_path):
    """The run manifest writes the config, so provenance must survive the merge."""
    _write(tmp_path, "parent.yaml", {"data": {"a": 1}})
    child = _write(tmp_path, "child.yaml", {"extends": "parent.yaml"})

    assert Path(load_yaml(str(child))["_extends"]).name == "parent.yaml"


def test_a_chain_of_parents_is_refused(tmp_path):
    """One level, so a run's effective settings can be read rather than computed."""
    _write(tmp_path, "grand.yaml", {"data": {"a": 1}})
    _write(tmp_path, "parent.yaml", {"extends": "grand.yaml", "data": {"a": 2}})
    child = _write(tmp_path, "child.yaml", {"extends": "parent.yaml"})

    with pytest.raises(ValueError, match="only one level|Only one level"):
        load_yaml(str(child))


def test_a_missing_parent_is_named_in_the_error(tmp_path):
    child = _write(tmp_path, "child.yaml", {"extends": "absent.yaml"})
    with pytest.raises(FileNotFoundError, match="absent.yaml"):
        load_yaml(str(child))


def test_a_config_without_extends_is_unchanged(tmp_path):
    plain = _write(tmp_path, "plain.yaml", {"data": {"a": 1}})
    cfg = load_yaml(str(plain))
    assert cfg == {"data": {"a": 1}}
    assert "_extends" not in cfg


# --------------------------------------------------------------------------
# The shipped configs
# --------------------------------------------------------------------------

def test_the_relaxed_replicate_overrides_only_the_partition_and_its_name():
    """Anything else diverging would make it a different experiment."""
    path = CONFIGS / "registry_sweep_a_relaxed.yaml"
    raw = yaml.safe_load(path.read_text())

    assert raw["extends"] == "registry.yaml"
    # runner/suite_a carry documented precision reductions (fewer seeds and
    # corruption draws) that buy the 6x larger study sample; nothing else.
    assert set(raw) <= {"extends", "data", "wandb", "runner", "suite_a"}
    assert set(raw["data"]) == {"train_csv", "val_csv"}
    assert set(raw.get("runner", {})) <= {"seeds"}
    assert set(raw.get("suite_a", {})) <= {"n_corruptions"}


def test_the_relaxed_replicate_inherits_the_gate_relevant_settings():
    primary = load_yaml(str(CONFIGS / "registry.yaml"))
    relaxed = load_yaml(str(CONFIGS / "registry_sweep_a_relaxed.yaml"))

    # What defines the gate criteria must match, or the replicate is checking a
    # different experiment rather than the same one on a different table.
    for block, key in [("suite_a", "target_selection"),
                       ("suite_a", "window_sizes"),
                       ("data", "inner_val_frac"),
                       ("data", "eval_split"),
                       ("model", "t_chunks"),
                       ("model", "tubelet")]:
        assert relaxed[block][key] == primary[block][key], f"{block}.{key} diverged"
    assert relaxed["encoders"] == primary["encoders"]
    assert relaxed["data"]["val_csv"] != primary["data"]["val_csv"]

    # Precision may be traded for sample size, but not below the point where the
    # across-seed spread stops meaning anything.
    assert len(relaxed["runner"]["seeds"]) >= 3
    assert relaxed["suite_a"]["n_corruptions"] >= 3


def test_the_relaxed_replicate_reads_the_relaxed_table():
    relaxed = load_yaml(str(CONFIGS / "registry_sweep_a_relaxed.yaml"))
    assert "relaxed" in relaxed["data"]["train_csv"]
    assert "relaxed" in relaxed["data"]["val_csv"]
