"""The CLI overrides carry a fine-tuning run's whole identity.

Which encoder is loaded, where the outputs go, and what the W&B run is called
all arrive through `--set` and `--wandb_tag`. If any of them is wrong, the two
arms of a comparison are written to the same place under one name, and the
metrics themselves give no sign of the error.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import train_finetune_curve_mil as ft  # noqa: E402

PHASE1 = REPO_ROOT / "configs" / "finetune_curve_mil_phase1.yaml"
PHASE2 = REPO_ROOT / "configs" / "finetune_curve_mil_phase2.yaml"


def _cfg(path=PHASE1):
    return yaml.safe_load(path.read_text())


def test_a_dotted_key_reaches_a_nested_value():
    cfg = ft.apply_cli_overrides(_cfg(), ["run.out_dir=outputs/x"], [])
    assert cfg["run"]["out_dir"] == "outputs/x"


def test_the_encoder_checkpoint_is_settable_and_is_what_distinguishes_the_arms():
    cfg = ft.apply_cli_overrides(
        _cfg(), ["run.pretrained_encoder_ckpt=outputs/pretrain/tmi/uniform_90/"
                 "checkpoints/final_encoder_only.pt"], [])
    assert "uniform_90" in cfg["run"]["pretrained_encoder_ckpt"]


def test_tags_stay_a_list_and_append():
    """A string handed to wandb.init(tags=...) is iterated character by
    character, so this must never collapse to one."""
    before = list(_cfg()["wandb"]["tags"])
    cfg = ft.apply_cli_overrides(_cfg(), [], ["uniform_90", "prediction_test"])
    assert isinstance(cfg["wandb"]["tags"], list)
    assert cfg["wandb"]["tags"] == before + ["uniform_90", "prediction_test"]
    assert all(isinstance(t, str) and len(t) > 1 for t in cfg["wandb"]["tags"])


def test_set_casts_tags_to_a_scalar_string():
    """--set casts a value to a scalar, which is why --wandb_tag exists."""
    cfg = ft.apply_cli_overrides(_cfg(), ["wandb.tags=uniform_90"], [])
    assert cfg["wandb"]["tags"] == "uniform_90"      # a string, not a list
    assert list(cfg["wandb"]["tags"])[0] == "u"      # which W&B would iterate


def test_phase1_config_carries_no_arm_specific_tag():
    """The shared Phase-1 config must not name a masking strategy in its tags."""
    tags = _cfg(PHASE1)["wandb"]["tags"]
    assert not any(t in ("flow_guided", "uniform", "flow") for t in tags)


def test_values_keep_their_type():
    cfg = ft.apply_cli_overrides(
        _cfg(), ["train.epochs=3", "optim.lr=0.0002", "train.freeze_encoder=false"], [])
    assert cfg["train"]["epochs"] == 3 and isinstance(cfg["train"]["epochs"], int)
    assert cfg["optim"]["lr"] == pytest.approx(0.0002)
    assert cfg["train"]["freeze_encoder"] is False


def test_a_malformed_override_is_refused():
    with pytest.raises(ValueError, match="KEY=VALUE"):
        ft.apply_cli_overrides(_cfg(), ["run.out_dir"], [])


def test_the_two_arms_cannot_collide_under_the_runner_s_settings():
    """The overrides run_finetune_pair.sh passes, for both arms."""
    runs = {}
    for arm in ("uniform_90", "flow_75"):
        cfg = ft.apply_cli_overrides(_cfg(), [
            f"run.out_dir=outputs/finetune_prediction_test/{arm}/phase1",
            "wandb.group=tmi-prediction-test",
            f"wandb.name={arm}_phase1",
            f"run.pretrained_encoder_ckpt=outputs/pretrain/tmi/{arm}/"
            "checkpoints/final_encoder_only.pt",
        ], [arm, "prediction_test"])
        runs[arm] = cfg
    a, b = runs["uniform_90"], runs["flow_75"]
    assert a["wandb"]["name"] != b["wandb"]["name"]
    assert a["run"]["out_dir"] != b["run"]["out_dir"]
    assert a["run"]["pretrained_encoder_ckpt"] != b["run"]["pretrained_encoder_ckpt"]
    # Same group and job_type, so W&B puts them side by side.
    assert a["wandb"]["group"] == b["wandb"]["group"]
    assert a["wandb"]["job_type"] == b["wandb"]["job_type"]


def test_phase2_differs_from_phase1_where_it_must():
    p1, p2 = _cfg(PHASE1), _cfg(PHASE2)
    assert p1["train"]["freeze_encoder"] is True
    assert p2["train"]["freeze_encoder"] is False
    assert p2["optim"]["llrd_decay"] is not None
    assert p1["wandb"]["job_type"] != p2["wandb"]["job_type"]
