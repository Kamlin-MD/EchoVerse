"""Suite A's contrasts must measure the properties they are named for.

The suite used to rank encoders on ``csp_auc``, a *level* of representational
shift. A level cannot distinguish an encoder that integrates temporal context
from one that is merely unstable, and it carried no phase-versus-arbitrary
comparison at all, so it could not speak to specificity even in principle.

These tests drive the suite with synthetic encoders whose context dependence is
known by construction, and assert that each contrast separates the cases it is
supposed to separate. If a future change breaks that, the metric stops meaning
what docs/probe_suite_design.md says it means.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "probes"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from echoverse_probe_suite.suites.suite_a_context import (  # noqa: E402
    edge_distance,
    get_window_indices,
    run_suite_a,
    select_control_chunk,
)

# A small geometry, so the suite runs on CPU in under a second.
T_CHUNKS = 8
TOKENS_PER_CHUNK = 2
FRAMES_PER_CHUNK = 2
DIM = 8
MODEL_CFG = {
    "t_chunks": T_CHUNKS,
    "tokens_per_chunk": TOKENS_PER_CHUNK,
    "frames_per_chunk": FRAMES_PER_CHUNK,
}
WINDOWS = (0, 1, 2)   # over 8 chunks, w=3 would shuffle as few as 1


# --------------------------------------------------------------------------
# Synthetic encoders
# --------------------------------------------------------------------------

class _Base(nn.Module):
    """Emits (B, T*S, D) tokens built from per-chunk scalar summaries."""

    def __init__(self):
        super().__init__()
        # Suite A reads the device off a parameter, so there has to be one.
        self.scale = nn.Parameter(torch.ones(1), requires_grad=False)

    def chunk_summaries(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T): the mean intensity of each temporal chunk."""
        B, C, T, H, W = x.shape
        return x.reshape(B, C, T // FRAMES_PER_CHUNK, FRAMES_PER_CHUNK, H, W) \
                .mean(dim=(1, 3, 4, 5))

    def tokens_from(self, value: torch.Tensor) -> torch.Tensor:
        """Broadcast a (B, T) code into (B, T*S, D) tokens.

        The code drives the *direction* of the token, not its length: cosine
        distance ignores length, so a token of the form ``code * basis`` points
        the same way whatever the code and every shift would read as zero.
        Mapping the code through sinusoids at distinct frequencies and phases
        makes the direction rotate with it, so a change in context produces a
        cosine distance in the range the suite is built to measure.
        """
        B, T = value.shape
        freqs = torch.linspace(1.0, 4.0, DIM, device=value.device).view(1, 1, DIM)
        phases = (torch.arange(DIM, device=value.device, dtype=value.dtype)
                  * 0.7).view(1, 1, DIM)
        tok = torch.sin(value.unsqueeze(-1) * freqs * 3.0 + phases)
        return tok.unsqueeze(2).expand(B, T, TOKENS_PER_CHUNK, DIM) \
                  .reshape(B, T * TOKENS_PER_CHUNK, DIM)


class ContextBlind(_Base):
    """Chunk t's token depends only on chunk t. Shuffling context changes nothing."""

    def forward(self, x):
        return self.tokens_from(self.chunk_summaries(x))


class UniformPositional(_Base):
    """Order-sensitive, but every position influences every chunk equally.

    Context-dependent, so the raw decay is positive; not local, so the
    normalised locality contrast should be near zero.
    """

    def forward(self, x):
        s = self.chunk_summaries(x)                       # (B, T)
        weights = torch.arange(1, s.shape[1] + 1, dtype=s.dtype, device=s.device)
        mixed = (s * weights).sum(dim=1, keepdim=True) / weights.sum()
        return self.tokens_from(s + mixed.expand_as(s))


class LocalNeighbourhood(_Base):
    """Chunk t's token depends on t and its immediate neighbours only."""

    def forward(self, x):
        s = self.chunk_summaries(x)
        padded = torch.nn.functional.pad(s.unsqueeze(1), (1, 1), mode="replicate")
        # Asymmetric weights, so a neighbour swap is visible rather than cancelling.
        kernel = torch.tensor([[[0.7, 0.1, 0.2]]], dtype=s.dtype, device=s.device)
        local = torch.nn.functional.conv1d(padded, kernel).squeeze(1)
        return self.tokens_from(local)


class PhaseSpecific(_Base):
    """Context-dependent only where the clip is bright.

    The fixtures below put a bright marker on the ED and ES chunks, so "bright"
    stands in for "carries phase" without the encoder being told the labels.
    """

    def forward(self, x):
        s = self.chunk_summaries(x)
        weights = torch.arange(1, s.shape[1] + 1, dtype=s.dtype, device=s.device)
        mixed = (s * weights).sum(dim=1, keepdim=True) / weights.sum()
        gate = (s > 0.6).to(s.dtype)
        return self.tokens_from(s + gate * mixed.expand_as(s))


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

def _batch(n: int = 6, seed: int = 0):
    """Clips with a bright marker on the ED and ES chunks."""
    rng = np.random.default_rng(seed)
    frames = T_CHUNKS * FRAMES_PER_CHUNK
    video = rng.uniform(0.05, 0.35, size=(n, 1, frames, 4, 4)).astype(np.float32)

    ed, es = [], []
    for i in range(n):
        # Kept away from the ends so the mirror control is a genuine non-phase
        # chunk rather than a displaced fallback.
        a, b = 2, 5
        ed.append(a)
        es.append(b)
        for c in (a, b):
            video[i, :, c * FRAMES_PER_CHUNK:(c + 1) * FRAMES_PER_CHUNK] = 0.95
    return {
        "video": torch.from_numpy(video),
        "ED_chunk": torch.tensor(ed),
        "ES_chunk": torch.tensor(es),
    }


def _run(model: nn.Module, batch=None):
    out = run_suite_a(
        model=model, batch=batch or _batch(), model_cfg=MODEL_CFG,
        window_sizes=WINDOWS, n_corruptions=4,
        target_selection="phase_vs_control", global_offset=0, micro_batch=32,
    )
    return {k: float(np.mean(v)) for k, v in out.items()}


# --------------------------------------------------------------------------
# Position matching
# --------------------------------------------------------------------------

def test_mirror_control_preserves_the_shuffled_chunk_count():
    """The control must differ from the target in phase, not in position.

    A target at the clip edge has more of the clip corrupted at every radius,
    so an unmatched control would confound phase with position.
    """
    for t0 in range(T_CHUNKS):
        mirror = T_CHUNKS - 1 - t0
        for w in WINDOWS:
            assert (len(get_window_indices(t0, w, T_CHUNKS)[1])
                    == len(get_window_indices(mirror, w, T_CHUNKS)[1]))


def test_control_is_never_a_phase_chunk_or_its_neighbour():
    for ed in range(16):
        for es in range(16):
            for t0 in {ed, es}:
                c, _ = select_control_chunk(t0, (ed, es), 16)
                if c < 0:
                    continue
                assert abs(c - ed) > 1 and abs(c - es) > 1


def test_control_prefers_the_exact_mirror_when_it_is_available():
    c, exact = select_control_chunk(3, (3, 7), 16)
    assert (c, exact) == (12, True)
    assert edge_distance(3, 16) == edge_distance(12, 16)


def test_control_selection_is_deterministic():
    assert select_control_chunk(7, (7, 8), 16) == select_control_chunk(7, (7, 8), 16)


# --------------------------------------------------------------------------
# The contrasts
# --------------------------------------------------------------------------

def test_context_blind_encoder_registers_no_context_sensitivity():
    """The level, and therefore every contrast, must vanish."""
    r = _run(ContextBlind())
    assert r["csp_auc"] == pytest.approx(0.0, abs=1e-6)
    assert r["csp_spec_frac"] == pytest.approx(0.0, abs=1e-6)
    assert r["csp_local_frac"] == pytest.approx(0.0, abs=1e-6)


def test_context_dependent_encoders_register_a_shift():
    """Otherwise the contrasts below would be ratios of noise."""
    for model in (UniformPositional(), LocalNeighbourhood()):
        assert _run(model)["csp_auc"] > 1e-4, type(model).__name__


def test_locality_contrast_separates_local_from_uniform_dependence():
    """The point of normalising by the shuffled-chunk count.

    Both encoders read context, so both show a positive *raw* decay. Only the
    local one concentrates its influence near the target, and only the
    normalised contrast says so.
    """
    uniform = _run(UniformPositional())
    local = _run(LocalNeighbourhood())

    assert uniform["csp_decay_frac"] > 0.05, "raw decay is positive for both"
    assert local["csp_local_frac"] > uniform["csp_local_frac"], (
        f"local={local['csp_local_frac']:.3f} "
        f"uniform={uniform['csp_local_frac']:.3f}"
    )


def test_specificity_contrast_is_near_zero_without_phase_specificity():
    """A uniformly context-dependent encoder must not look phase-specific."""
    assert abs(_run(UniformPositional())["csp_spec_frac"]) < 0.1


def test_specificity_contrast_is_positive_for_a_phase_specific_encoder():
    assert _run(PhaseSpecific())["csp_spec_frac"] > 0.3


def test_edge_match_is_reported_so_an_unmatched_control_is_visible():
    """Where the mirror is unusable the control is displaced, and it says so.

    Over 8 chunks with ED=2 and ES=5 the mirrors land on the phase chunks
    themselves, so both controls are displaced and the audit reads 0. The value
    is a property of the label geometry, identical across encoders, and exists
    so that an imperfectly matched study is not silent.
    """
    assert _run(UniformPositional())["csp_ctrl_edge_match"] == pytest.approx(0.0)


def test_levels_and_contrasts_are_both_recorded():
    """The levels stay in the output as diagnostics even though nothing ranks them."""
    r = _run(LocalNeighbourhood())
    for key in ("csp_auc", "csp_ctrl_auc", "csp_decay_frac", "csp_local_frac",
                "csp_spec_frac", "csp_spec_auc", "csp_ctrl_edge_match"):
        assert key in r
    for w in WINDOWS:
        assert f"csp_w{w}" in r and f"csp_ctrl_w{w}" in r


def test_legacy_target_selection_yields_no_specificity_contrast():
    """The old setting must not silently produce a contrast it cannot support."""
    out = run_suite_a(
        model=LocalNeighbourhood(), batch=_batch(), model_cfg=MODEL_CFG,
        window_sizes=WINDOWS, n_corruptions=2, target_selection="mixed",
        global_offset=0, micro_batch=32,
    )
    assert "csp_spec_frac" not in out
    assert "csp_auc" in out


def test_a_single_window_size_is_refused():
    """The locality contrast needs two radii; one would silently give zero."""
    with pytest.raises(ValueError, match="two window sizes"):
        run_suite_a(model=ContextBlind(), batch=_batch(), model_cfg=MODEL_CFG,
                    window_sizes=(0,), n_corruptions=1)


def test_a_degenerate_largest_radius_is_refused():
    """The defect in the shipped configuration.

    At a radius that preserves the whole clip nothing is shuffled, the shift is
    zero by construction, and the locality contrast reads as perfect for every
    encoder. Over 8 chunks a radius of 4 does that.
    """
    with pytest.raises(ValueError, match="degenerate"):
        run_suite_a(model=ContextBlind(), batch=_batch(), model_cfg=MODEL_CFG,
                    window_sizes=(0, 4), n_corruptions=1)


def test_the_shipped_registry_uses_non_degenerate_radii():
    from echoverse_probe_suite.config import load_yaml
    from echoverse_probe_suite.suites.suite_a_context import validate_window_sizes

    cfg = load_yaml(str(REPO_ROOT / "probes/configs/registry.yaml"))
    validate_window_sizes(cfg["suite_a"]["window_sizes"], cfg["model"]["t_chunks"])


def test_corruption_seeds_differ_across_batches():
    """global_offset must reach the seed, or every batch reuses one corruption."""
    batch = _batch(n=4, seed=3)
    first = run_suite_a(model=LocalNeighbourhood(), batch=batch, model_cfg=MODEL_CFG,
                        window_sizes=WINDOWS, n_corruptions=2, global_offset=0)
    offset = run_suite_a(model=LocalNeighbourhood(), batch=batch, model_cfg=MODEL_CFG,
                         window_sizes=WINDOWS, n_corruptions=2, global_offset=100)
    assert not np.allclose(first["csp_w0"], offset["csp_w0"])
