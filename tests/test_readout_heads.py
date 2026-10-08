"""The read-out arms: output contracts, parameter partition, and the ordering property.

The shared-volume head's central structural claim is that it cannot predict an
end-diastolic volume below the end-systolic volume of the same quantile index,
for any input, with nothing in the loss asking for it. That is the part of the
read-out ablation a single training run can settle, so it is pinned here as a
property rather than checked once on a trained model's predictions.

The rest of the file guards the things that would make the ablation's arms
incomparable without an error: a head whose parameters the optimiser groups as if they
were encoder weights, a Phase-1 freeze that trains the wrong tensors, or a
normalisation payload that decodes to a different scale than it was fitted on.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from echoverse_mae.metrics.ordering import (  # noqa: E402
    ef_domain_statistics,
    ordering_statistics,
    sign_statistics,
    soft_extremum_pair,
    validity_report,
)
from echoverse_mae.models.readout_ablation import (  # noqa: E402
    ARM_ORDER,
    HEAD_SPECS,
    SHARED_MIL,
    build_readout_model,
    head_parameter_names,
    head_spec,
    spec_for_model,
)
from echoverse_mae.models.vivit_curve_mil import EchoVerseViViTQuantileCurveMIL  # noqa: E402
from echoverse_mae.utils.normalization import TargetNorms, ef_fraction  # noqa: E402

# A small encoder: this file tests structure, and a 768-dim 12-layer encoder
# would only make it slow.
SMALL = dict(
    tubelet=(4, 16, 16), input_shape=(1, 32, 112, 112),
    enc_dim=48, enc_depth=2, enc_heads=3, enc_mlp=96,
    enc_dropout=0.0, enc_attn_dropout=0.0, enc_mlp_dropout=0.0,
    enc_resid_dropout=0.0, head_hidden=24, head_dropout=0.0,
    num_quantiles=5, alpha_init=8.0,
)

EXPECTED_KEYS = {
    "shared_mil": {"v_q", "edv_q", "esv_q", "w_ed", "w_es"},
    "decoupled_selector": {"v_q", "edv_q", "esv_q", "w_ed", "w_es"},
    "independent_attn": {"edv_q", "esv_q", "w_edv_attn", "w_esv_attn"},
    "independent_cls": {"edv_q", "esv_q"},
    "ef_attn": {"ef_q", "w_ef_attn"},
    "ef_cls": {"ef_q"},
}


def _model(arm: str) -> torch.nn.Module:
    torch.manual_seed(0)
    return build_readout_model(head=arm, **SMALL)


def _video(batch: int = 2) -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(batch, 1, 32, 112, 112)


# ── the ordering property ────────────────────────────────────────────────────

@pytest.mark.parametrize("alpha", [0.01, 0.5, 2.0, 12.0, 50.0])
@pytest.mark.parametrize("scale", [1e-4, 1.0, 50.0])
def test_opposing_soft_extrema_never_invert(alpha: float, scale: float) -> None:
    """Soft-max pooling of a sequence is never below soft-min pooling of it.

    The two weightings are monotone transformations of the same values in
    opposite directions, so the first stochastically dominates the second with
    respect to their ordering. Checked across five sharpness values and three
    magnitudes because the claim is for every alpha and every input, not for the
    one the model was trained at.
    """
    rng = np.random.default_rng(0)
    v = rng.normal(0.0, scale, size=(4000, 16))
    hi, lo = soft_extremum_pair(v, alpha)
    gap = hi - lo
    # Floating-point slack only: the inequality is exact in real arithmetic.
    assert gap.min() > -1e-9, f"soft extrema inverted by {-gap.min():.3e}"


def test_constant_sequence_is_the_equality_case() -> None:
    hi, lo = soft_extremum_pair(np.full((8, 16), 3.7), alpha=12.0)
    assert np.allclose(hi, lo)
    assert np.allclose(hi, 3.7)


def test_shared_mil_model_orders_its_outputs() -> None:
    """The property survives the actual forward pass, not just the pooling maths."""
    model = _model(SHARED_MIL).eval()
    with torch.no_grad():
        out = model(_video(4))
    gap = (out["edv_q"] - out["esv_q"]).numpy()
    assert gap.min() > -1e-5, f"untrained shared_mil inverted by {-gap.min():.3e}"
    stats = ordering_statistics(out["edv_q"].numpy(), out["esv_q"].numpy())
    assert stats["ordering_violation_rate_levels"] == 0.0


def test_shared_mil_orders_outputs_for_extreme_alpha() -> None:
    model = _model(SHARED_MIL).eval()
    for alpha in (1e-6, 1.0, 100.0):
        model.set_alpha(alpha)
        with torch.no_grad():
            out = model(_video(2))
        assert (out["edv_q"] - out["esv_q"]).min().item() > -1e-5


def test_only_the_shared_head_claims_the_guarantee() -> None:
    """Every other arm declares that it does not order its outputs.

    Including ``decoupled_selector``, which keeps the shared value sequence and
    the temporal pooling and loses only the coupling. That is what makes the
    coupling, rather than the MIL structure, the thing the guarantee comes from.
    """
    guaranteed = {name for name, spec in HEAD_SPECS.items() if spec.ordering_guaranteed}
    assert guaranteed == {SHARED_MIL}


def test_decoupled_selector_can_invert_by_construction() -> None:
    """A free selector admits strict inversion; the shared one cannot.

    The selector head is set so that the ED scores are the *negated* values and
    the ES scores the values, which sends the ED selector to the minimum of the
    sequence and the ES selector to the maximum. The result is EDV strictly
    below ESV on a non-constant sequence — representable here precisely because
    the scores are not the values, and unrepresentable in the shared head for
    the same reason.
    """
    model = _model("decoupled_selector").eval()
    q = SMALL["num_quantiles"]
    with torch.no_grad():
        model.score_head.bias.zero_()
        model.score_head.weight[:q] = -model.v_head.weight
        model.score_head.weight[q:] = model.v_head.weight
        model.set_alpha(20.0)
        out = model(_video(4))

    v = out["v_q"].numpy()
    assert v.std(axis=-1).min() > 1e-6, "value sequence is constant; the check is vacuous"

    gap = (out["edv_q"] - out["esv_q"]).numpy()
    assert gap.max() < 0, "the decoupled selector failed to invert when told to"

    stats = ordering_statistics(out["edv_q"].numpy(), out["esv_q"].numpy())
    assert stats["ordering_violation_rate_studies"] == 1.0
    assert stats["ordering_violation_rate_levels"] == 1.0
    assert stats["ordering_violation_max_magnitude_ml"] > 0

    # The same weights in the shared head are not even expressible: it has no
    # score head, so this failure mode is removed rather than discouraged.
    assert not hasattr(_model(SHARED_MIL), "score_head")


# ── output contracts ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("arm", ARM_ORDER)
def test_output_contract(arm: str) -> None:
    model = _model(arm).eval()
    with torch.no_grad():
        out = model(_video(2))
    assert set(out) == EXPECTED_KEYS[arm], f"{arm} emitted {sorted(out)}"
    spec = spec_for_model(model)
    assert spec.name == arm
    for key in ("edv_q", "esv_q", "ef_q"):
        if key in out:
            assert out[key].shape == (2, SMALL["num_quantiles"])
    if spec.reports_components:
        assert {"edv_q", "esv_q"} <= set(out)
    else:
        assert "edv_q" not in out and "esv_q" not in out


def test_shared_mil_is_the_reported_class_not_a_copy() -> None:
    """The reference arm must be the model the manuscript reports.

    An ablation whose reference is a reimplementation measures the
    reimplementation.
    """
    assert isinstance(_model(SHARED_MIL), EchoVerseViViTQuantileCurveMIL)


@pytest.mark.parametrize("arm", ARM_ORDER)
def test_every_arm_accepts_set_alpha(arm: str) -> None:
    """The training loop schedules alpha unconditionally, so every arm takes it."""
    model = _model(arm)
    model.set_alpha(3.5)
    assert float(model.alpha) == pytest.approx(3.5)


def test_unknown_head_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown read-out head"):
        head_spec("pooled_mean")


# ── parameter partition ─────────────────────────────────────────────────────

@pytest.mark.parametrize("arm", ARM_ORDER)
def test_head_and_encoder_partition_the_parameters(arm: str) -> None:
    model = _model(arm)
    all_names = {n for n, _ in model.named_parameters()}
    head = set(head_parameter_names(model))
    encoder = {n for n in all_names if n.startswith("encoder_module.")}
    assert head | encoder == all_names
    assert not (head & encoder)
    assert head, f"{arm} has no head parameters; Phase 1 would train nothing"


@pytest.mark.parametrize("arm", ARM_ORDER)
def test_llrd_groups_assign_every_parameter_once(arm: str) -> None:
    """Layer-wise LR decay must not drop a head into the tubelet's group.

    The grouping keys on "outside encoder_module" rather than on the reported
    model's submodule names. Naming the submodules would put an ablation arm's
    head at the *lowest* learning rate in the schedule, which would look like a
    read-out that cannot learn.
    """
    from train_finetune_curve_mil import get_param_groups_llrd

    model = _model(arm)
    groups = get_param_groups_llrd(model, base_lr=1e-3, decay=0.8)
    seen = [id(p) for g in groups for p in g["params"]]
    assert len(seen) == len(set(seen)), "a parameter appears in two groups"
    assert set(seen) == {id(p) for p in model.parameters()}

    by_name = {g["layer_name"]: g for g in groups}
    head_groups = [g for name, g in by_name.items() if name.startswith("heads")]
    assert head_groups, f"{arm} produced no head parameter group"
    # The head must sit at the top of the schedule, not below the encoder.
    head_lr = max(g["lr"] for g in head_groups)
    encoder_lrs = [g["lr"] for name, g in by_name.items()
                   if not name.startswith("heads")]
    assert all(head_lr >= lr for lr in encoder_lrs)

    head_param_ids = {id(p) for n, p in model.named_parameters()
                      if not n.startswith("encoder_module.")}
    grouped_head_ids = {id(p) for g in head_groups for p in g["params"]}
    assert grouped_head_ids == head_param_ids


@pytest.mark.parametrize("arm", ARM_ORDER)
def test_phase1_freeze_trains_exactly_the_head(arm: str) -> None:
    model = _model(arm)
    head = set(head_parameter_names(model))
    for name, p in model.named_parameters():
        p.requires_grad = name in head
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == head
    assert not any(p.requires_grad for p in model.encoder_module.parameters())


# ── target coordinate systems ────────────────────────────────────────────────

def test_shared_normalisation_puts_both_volumes_on_one_scale() -> None:
    edv = np.array([100.0, 150.0, 200.0], dtype=np.float32)
    esv = np.array([40.0, 60.0, 80.0], dtype=np.float32)
    norms = TargetNorms.fit(edv, esv, mode="shared")
    assert norms.edv is norms.esv
    assert norms.is_shared
    assert "vol_norm" in norms.payload()


def test_independent_normalisation_separates_them() -> None:
    edv = np.array([100.0, 150.0, 200.0], dtype=np.float32)
    esv = np.array([40.0, 60.0, 80.0], dtype=np.float32)
    norms = TargetNorms.fit(edv, esv, mode="independent")
    assert norms.edv.mean != norms.esv.mean
    payload = norms.payload()
    assert set(payload) == {"edv_norm", "esv_norm"}
    # The evaluator's existing norms loader already reads this pair, so an
    # independent arm needs no new decoding path there.
    restored = TargetNorms.load(payload)
    assert restored.mode == "independent"
    assert restored.edv.mean == pytest.approx(norms.edv.mean)
    assert restored.esv.std == pytest.approx(norms.esv.std)


def test_ef_normalisation_roundtrips_and_keeps_the_volume_scale() -> None:
    edv = np.array([100.0, 150.0, 200.0], dtype=np.float32)
    esv = np.array([40.0, 60.0, 80.0], dtype=np.float32)
    norms = TargetNorms.fit(edv, esv, mode="ef")
    assert norms.ef is not None
    restored = TargetNorms.load(norms.payload())
    assert restored.mode == "ef"
    assert restored.ef.mean == pytest.approx(norms.ef.mean)
    encoded = norms.ef.encode(ef_fraction(edv, esv))
    assert np.allclose(norms.ef.decode(encoded), ef_fraction(edv, esv), atol=1e-5)


def test_ef_fraction_refuses_to_divide_by_a_collapsed_edv() -> None:
    ef = ef_fraction(np.array([0.0, 100.0]), np.array([10.0, 40.0]))
    assert np.isnan(ef[0])
    assert ef[1] == pytest.approx(0.6)


def test_unknown_normalisation_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown normalisation mode"):
        TargetNorms.fit(np.array([1.0]), np.array([1.0]), mode="minmax")


# ── the validity measurements ────────────────────────────────────────────────

def test_validity_report_says_when_ordering_is_not_checkable() -> None:
    """An EF-only arm has no pair whose order could be wrong.

    Reported as "not checkable" rather than as a clean zero, which would read as
    a structural guarantee the arm does not have.
    """
    report = validity_report(None, None, ef_pred=np.array([0.55, 1.20, -0.1]))
    assert report["components_reported"] is False
    assert report["ordering_checkable"] is False
    assert "ordering_violation_rate_studies" not in report
    assert report["ef_out_of_domain_rate"] == pytest.approx(2 / 3)


def test_validity_report_derives_ef_from_volumes_when_not_given_one() -> None:
    taus = np.array([0.25, 0.5, 0.75])
    edv = np.array([[90.0, 100.0, 110.0]])
    esv = np.array([[30.0, 40.0, 50.0]])
    report = validity_report(edv, esv, taus=taus)
    assert report["components_reported"] is True
    assert report["ordering_violation_rate_levels"] == 0.0
    assert report["ef_out_of_domain_rate"] == 0.0


def test_non_positive_volumes_are_counted() -> None:
    stats = sign_statistics(np.array([[-5.0, 10.0]]), np.array([[1.0, 2.0]]))
    assert stats["edv_nonpositive_rate_levels"] == 0.5
    assert stats["edv_nonpositive_rate_studies"] == 1.0
    assert stats["esv_nonpositive_rate_studies"] == 0.0


def test_ef_domain_counts_both_tails() -> None:
    stats = ef_domain_statistics(np.array([-0.2, 0.5, 1.0, 1.4]))
    assert stats["n_ef_out_of_domain"] == 3
    assert stats["ef_negative_rate"] == pytest.approx(0.25)


# ── the search each arm is given ─────────────────────────────────────────────

def test_selection_metric_matches_what_the_arm_can_compute() -> None:
    """An EF arm has no volume CRPS, so it cannot be selected on one."""
    from make_readout_sweep_configs import selection_metric_for

    for arm in ARM_ORDER:
        metric = selection_metric_for(arm)
        if head_spec(arm).is_ef_only:
            assert metric == "val/crps_ef"
        else:
            assert metric == "val/crps_vol_ml"


def test_every_arm_searches_the_same_space_where_it_applies() -> None:
    """Matched budgets are the premise of the comparison.

    The spaces may differ only by keys an arm has no counterpart for: selector
    sharpness and latent-sequence smoothness do not exist without a selector.
    """
    from make_readout_sweep_configs import build

    spaces = {
        arm: set(build(arm, 1, "out", "grp", 12, [], "proj")["parameters"])
        for arm in ARM_ORDER
    }
    common = set.intersection(*spaces.values())
    selector_only = {"mil.alpha.end", "mil.alpha.warmup_frac"}
    for arm, space in spaces.items():
        extra = space - common
        assert extra <= selector_only, f"{arm} searches {extra}, which others cannot"
        if head_spec(arm).has_selectors:
            assert extra == selector_only
        else:
            assert not extra
