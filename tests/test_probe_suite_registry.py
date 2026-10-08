"""Suites D and E measure properties the existing suites cannot, and the
registry has to keep them apart from the runner.

Suite D is not Suite B1 with a different head: B1 is a 16-way choice *over the
clip*, which relative comparison alone can win, while D classifies each chunk on
its own. Suite E is nearly guaranteed to succeed on level and is read for the
shape of its gap curve. The tests below fix those distinctions, and the
imbalance and antisymmetry guarantees the two rest on.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "probes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "probes"))

from echoverse_probe_suite import suites  # noqa: E402
from echoverse_probe_suite.suites import registry  # noqa: E402
from echoverse_probe_suite.suites import suite_d_phase_identity as sd  # noqa: E402
from echoverse_probe_suite.suites import suite_e_order as se  # noqa: E402

T = 16


# ── The registry ──────────────────────────────────────────────────────────

def test_every_suite_declares_a_valid_kind():
    for name, s in suites.SUITES.items():
        assert s.kind in ("frozen", "cached"), name
        assert callable(s.run) and s.summary


def test_an_unknown_suite_fails_loudly_and_lists_the_known_ones():
    with pytest.raises(KeyError, match="unknown suite"):
        registry.get("Z")
    try:
        registry.get("Z")
    except KeyError as exc:
        assert "A" in str(exc) and "B1" in str(exc)


def test_a_name_cannot_be_registered_twice():
    """Silently shadowing a suite would swap what a config means."""
    with pytest.raises(ValueError, match="already registered"):
        registry.register(registry.ProbeSuite(
            name="A", kind="cached", run=lambda *a: [], fits_head=False))


def test_resolve_preserves_the_configured_order():
    assert [s.name for s in registry.resolve(["B2", "A"])] == ["B2", "A"]


def test_only_the_fitting_suites_claim_to_fit():
    """A suite mislabelled as fitting nothing is skipped after the first seed,
    which would silently collapse its across-seed spread."""
    assert {n for n, s in suites.SUITES.items() if s.fits_head} == {"B1", "B2", "D", "E"}


# ── Suite D: phase identity ───────────────────────────────────────────────

def test_the_chunks_beside_a_phase_chunk_are_excluded_not_called_other():
    ed = torch.tensor([4]); es = torch.tensor([11])
    labels = sd.chunk_labels(ed, es, T, exclusion_radius=1)[0]
    assert labels[4].item() == sd.ED and labels[11].item() == sd.ES
    for near in (3, 5, 10, 12):
        assert labels[near].item() == -100, f"chunk {near} must be ignored"
    assert labels[0].item() == sd.OTHER


def test_a_zero_radius_keeps_the_neighbours_as_hard_negatives():
    labels = sd.chunk_labels(torch.tensor([4]), torch.tensor([11]), T,
                             exclusion_radius=0)[0]
    assert labels[3].item() == sd.OTHER and labels[5].item() == sd.OTHER
    assert (labels == -100).sum().item() == 0


def test_a_majority_classifier_scores_chance_not_eighty_seven_percent():
    """Always predicting "other" scores chance under balanced accuracy, which the suite uses."""
    labels = sd.chunk_labels(torch.tensor([4]), torch.tensor([11]), T, 1)
    logits = torch.zeros(1, T, 3)
    logits[..., sd.OTHER] = 10.0                     # predicts "other" always
    out = sd.per_sample_scores(logits, labels)
    assert out["balanced_accuracy"].item() == pytest.approx(1 / 3, abs=1e-6)
    assert out["recall_other"].item() == pytest.approx(1.0)


def test_a_perfect_classifier_scores_one():
    labels = sd.chunk_labels(torch.tensor([4]), torch.tensor([11]), T, 1)
    logits = torch.zeros(1, T, 3)
    for c, cls in enumerate((sd.OTHER, sd.ED, sd.ES)):
        logits[0, labels[0] == cls, cls] = 10.0
    out = sd.per_sample_scores(logits, labels)
    assert out["balanced_accuracy"].item() == pytest.approx(1.0)
    assert out["ed_es_confusion"].item() == 0.0


def test_swapping_ed_and_es_is_caught_as_confusion_not_as_success():
    """Phase salience without phase identity: it finds both extrema and gets
    which is which exactly backwards."""
    labels = sd.chunk_labels(torch.tensor([4]), torch.tensor([11]), T, 1)
    logits = torch.zeros(1, T, 3)
    logits[0, labels[0] == sd.OTHER, sd.OTHER] = 10.0
    logits[0, 4, sd.ES] = 10.0
    logits[0, 11, sd.ED] = 10.0
    out = sd.per_sample_scores(logits, labels)
    assert out["ed_es_confusion"].item() == pytest.approx(1.0)
    assert out["extremum_detected"].item() == pytest.approx(1.0)
    assert out["recall_ed"].item() == 0.0 and out["recall_es"].item() == 0.0


def test_ignored_chunks_do_not_enter_the_score():
    labels = sd.chunk_labels(torch.tensor([4]), torch.tensor([11]), T, 1)
    logits = torch.zeros(1, T, 3)
    logits[0, labels[0] == sd.OTHER, sd.OTHER] = 10.0
    logits[0, 4, sd.ED] = 10.0
    logits[0, 11, sd.ES] = 10.0
    logits[0, labels[0] == -100, sd.ED] = 50.0      # wrong, but ignored
    assert sd.per_sample_scores(logits, labels)["balanced_accuracy"].item() == \
        pytest.approx(1.0)


# ── Suite E: temporal order ───────────────────────────────────────────────

def test_the_head_is_antisymmetric_by_construction():
    """A pair scored one way must be the exact negative scored the other."""
    i, j, _ = se.pair_indices(T, torch.device("cpu"))
    scores = torch.randn(3, T)
    assert torch.allclose(se.pair_logits(scores, i, j),
                          -se.pair_logits(scores, j, i))


def test_a_monotone_score_orders_every_pair_correctly():
    i, j, gaps = se.pair_indices(T, torch.device("cpu"))
    ramp = torch.arange(T, dtype=torch.float32).unsqueeze(0)
    out = se.per_sample_scores(ramp, i, j, gaps, [1, 4, 8])
    assert out["order_acc"].item() == pytest.approx(1.0)
    assert all(out[f"order_acc_gap{g}"].item() == pytest.approx(1.0)
               for g in (1, 4, 8))


def test_a_reversed_score_gets_every_pair_wrong():
    i, j, gaps = se.pair_indices(T, torch.device("cpu"))
    out = se.per_sample_scores(-torch.arange(T, dtype=torch.float32).unsqueeze(0),
                               i, j, gaps, [1])
    assert out["order_acc"].item() == 0.0


def test_a_cyclic_score_fails_at_a_full_period_but_not_at_a_half():
    """The discriminator the suite exists for: a ramp never degrades with gap,
    a cycle does once the pair spans a whole period."""
    period = 8
    i, j, gaps = se.pair_indices(T, torch.device("cpu"))
    phase = 2 * np.pi * np.arange(T) / period
    cyclic = torch.tensor(np.sin(phase), dtype=torch.float32).unsqueeze(0)
    out = se.per_sample_scores(cyclic, i, j, gaps, [2, 4, 8])
    assert out["order_acc_gap8"].item() < out["order_acc_gap4"].item()


def test_every_pair_is_used_and_counted_once():
    i, j, gaps = se.pair_indices(T, torch.device("cpu"))
    assert len(i) == T * (T - 1) // 2
    assert bool((j > i).all())
    assert int(gaps.max()) == T - 1


def test_the_ed_es_asymmetry_is_signed_the_way_the_prediction_reads():
    """Positive means ED found and ES missed — the VideoMAE signature."""
    labels = sd.chunk_labels(torch.tensor([4]), torch.tensor([11]), T, 1)
    logits = torch.zeros(1, T, 3)
    logits[0, labels[0] == sd.OTHER, sd.OTHER] = 10.0
    logits[0, 4, sd.ED] = 10.0          # ED found
    logits[0, 11, sd.OTHER] = 10.0      # ES missed, called "other"
    out = sd.per_sample_scores(logits, labels)
    assert out["ed_minus_es_recall"].item() == pytest.approx(1.0)
    # Missed, not swapped: it is not being called the other phase.
    assert out["ed_es_confusion"].item() == 0.0
    assert out["extremum_detected"].item() == pytest.approx(0.5)


def test_a_symmetric_classifier_has_no_asymmetry():
    labels = sd.chunk_labels(torch.tensor([4]), torch.tensor([11]), T, 1)
    logits = torch.zeros(1, T, 3)
    logits[0, labels[0] == sd.OTHER, sd.OTHER] = 10.0
    logits[0, 4, sd.ED] = 10.0
    logits[0, 11, sd.ES] = 10.0
    assert sd.per_sample_scores(logits, labels)["ed_minus_es_recall"].item() == 0.0


# ── Suite E: position residualisation ─────────────────────────────────────
#
# Without this correction the suite saturated at 1.000 for every arm, including
# the untrained one. These tests check the correction's contract, not its
# outcome (in the reported runs, neither condition discriminates between arms).


class _Cache:
    """Minimal stand-in for EmbeddingCache: the fields residualise() touches."""

    def __init__(self, z):
        self.z = z
        self.ed = torch.zeros(len(z), dtype=torch.long)
        self.es = torch.ones(len(z), dtype=torch.long)
        self.stems = [f"s{i}" for i in range(len(z))]


def test_residualising_removes_a_shared_positional_component_exactly():
    """A code added identically to every study must vanish completely."""
    rng = torch.Generator().manual_seed(0)
    content = torch.randn(20, T, 8, generator=rng)
    code = torch.randn(T, 8, generator=rng) * 5.0
    cache = _Cache(content + code)
    out = se.residualise(cache, se.position_means(cache))
    assert torch.allclose(out.z, content - content.mean(dim=0, keepdim=True),
                          atol=1e-5)


def test_the_correction_is_fitted_on_the_fit_split_only():
    """Using the scored split's own mean would fit the correction to the data
    it is then evaluated on."""
    rng = torch.Generator().manual_seed(1)
    fit = _Cache(torch.randn(30, T, 8, generator=rng) + 3.0)
    val = _Cache(torch.randn(10, T, 8, generator=rng) + 3.0)
    means = se.position_means(fit)
    out = se.residualise(val, means)
    # Centred by fit's mean, so val's own per-index mean is *not* driven to zero.
    assert not torch.allclose(out.z.mean(dim=0), torch.zeros(T, 8), atol=1e-3)
    assert torch.allclose(se.residualise(fit, means).z.mean(dim=0),
                          torch.zeros(T, 8), atol=1e-5)


def test_residualising_leaves_the_labels_and_stems_untouched():
    cache = _Cache(torch.randn(5, T, 8))
    out = se.residualise(cache, se.position_means(cache))
    assert out.stems == cache.stems
    assert torch.equal(out.ed, cache.ed) and torch.equal(out.es, cache.es)


def test_an_encoder_that_is_only_position_residualises_to_nothing():
    """A code that depends only on position is removed entirely. In the
    reported runs, echoverse_random lost 99.9% of its variance this way."""
    code = torch.randn(T, 8)
    cache = _Cache(code.unsqueeze(0).expand(12, -1, -1).clone())
    out = se.residualise(cache, se.position_means(cache))
    assert out.z.abs().max().item() < 1e-5
