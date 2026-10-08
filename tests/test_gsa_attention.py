"""Gated structural attention read-out and its descriptors.

The read-out is one slice into a large matrix, and getting it wrong is silent:
attention matrices are ``(heads, 1 + N, 1 + N)`` with CLS at column 0, so slicing
a chunk as ``t*S : (t+1)*S`` shifts every map one patch in raster order and drops
the chunk's last patch, while still producing a plausible-looking heatmap. These
tests pin the offset against hand-built matrices and against the model's own
attention width.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from echoverse_mae.interpretability import (
    N_PREFIX_TOKENS,
    apex_band,
    centre_bias,
    chunk_attention_map,
    gated_attention_maps,
    normalise_gate_weights,
    normalised_spatial_entropy,
    rank_heads,
    spatial_entropy,
    token_layout,
    total_variation,
)

T_CHUNKS = 4
GRID = (3, 3)
S_TOKENS = GRID[0] * GRID[1]
WIDTH = token_layout(T_CHUNKS, S_TOKENS)


def _attention_with_marked_chunks() -> torch.Tensor:
    """Attention whose every chunk carries a distinct, recognisable column pattern.

    Chunk ``t`` gets mass ``t + 1`` on its own first spatial position and 1
    elsewhere, so a one-patch slice error moves the peak to a different cell.
    """
    a = torch.ones((WIDTH, WIDTH), dtype=torch.float32)
    for t in range(T_CHUNKS):
        a[:, N_PREFIX_TOKENS + t * S_TOKENS] = float(t + 2)
    return a


def test_read_out_selects_the_chunks_own_columns():
    a = _attention_with_marked_chunks()
    for t in range(T_CHUNKS):
        m = chunk_attention_map(a, t, T_CHUNKS, S_TOKENS, GRID)
        assert m.shape == GRID
        assert m.sum() == pytest.approx(1.0, abs=1e-6)
        # The marked cell is the chunk's first spatial position, at (0, 0).
        assert np.argmax(m) == 0, f"chunk {t} peak landed at {np.argmax(m)}"
        others = np.delete(m.ravel(), 0)
        assert np.allclose(others, others[0]), "unmarked positions should be flat"


def test_cls_column_never_enters_a_chunk_map():
    """Column 0 belongs to no chunk; the first chunk starts at column 1."""
    a = torch.ones((WIDTH, WIDTH), dtype=torch.float32)
    a[:, 0] = 1000.0  # a dominant CLS column, if it were ever read
    for t in range(T_CHUNKS):
        m = chunk_attention_map(a, t, T_CHUNKS, S_TOKENS, GRID)
        assert np.allclose(m, 1.0 / S_TOKENS), (
            f"chunk {t} map is not uniform, so the CLS column leaked in"
        )


def test_last_patch_of_each_chunk_is_kept():
    """An off-by-one drops the chunk's final position; mark it and check."""
    a = torch.ones((WIDTH, WIDTH), dtype=torch.float32)
    for t in range(T_CHUNKS):
        a[:, N_PREFIX_TOKENS + (t + 1) * S_TOKENS - 1] = 5.0
    for t in range(T_CHUNKS):
        m = chunk_attention_map(a, t, T_CHUNKS, S_TOKENS, GRID).ravel()
        assert np.argmax(m) == S_TOKENS - 1, f"chunk {t} lost its last patch"


def test_cls_query_is_explicit_and_distinct_from_cls_key():
    attention = torch.ones((WIDTH, WIDTH))
    attention[0, 1] = 1000.0
    historical = chunk_attention_map(attention, 0, T_CHUNKS, S_TOKENS, GRID)
    patch_only = chunk_attention_map(
        attention, 0, T_CHUNKS, S_TOKENS, GRID, query_tokens="patch"
    )
    assert historical[0, 0] > 0.5
    assert np.allclose(patch_only, 1.0 / S_TOKENS)
    gated = gated_attention_maps(
        [attention[None, None]], [{"layer": 0, "head": 0}],
        T_CHUNKS, S_TOKENS, GRID, query_tokens="patch",
    )
    assert np.allclose(gated, 1.0 / S_TOKENS)
    with pytest.raises(ValueError, match="query_tokens"):
        chunk_attention_map(attention, 0, T_CHUNKS, S_TOKENS, GRID, "invalid")


def test_non_square_attention_is_refused():
    with pytest.raises(ValueError, match="attention matrix"):
        chunk_attention_map(torch.ones(2, WIDTH), 0, T_CHUNKS, S_TOKENS, GRID)


@pytest.mark.parametrize("layer, head", [(-1, 0), (0, -1), (0, 2), (2, 0)])
def test_invalid_layer_and_head_indices_are_refused(layer, head):
    with pytest.raises(IndexError):
        gated_attention_maps(
            [torch.ones(1, 2, WIDTH, WIDTH)], [{"layer": layer, "head": head}],
            T_CHUNKS, S_TOKENS, GRID,
        )


def test_batched_attention_is_refused():
    with pytest.raises(ValueError, match="one study"):
        gated_attention_maps(
            [torch.ones(2, 2, WIDTH, WIDTH)], [{"layer": 0, "head": 0}],
            T_CHUNKS, S_TOKENS, GRID,
        )


def test_a_cls_stripped_matrix_is_refused():
    """Silently accepting width N would shift every map by one patch."""
    stripped = torch.ones((T_CHUNKS * S_TOKENS, T_CHUNKS * S_TOKENS))
    with pytest.raises(ValueError, match="CLS column"):
        chunk_attention_map(stripped, 0, T_CHUNKS, S_TOKENS, GRID)


def test_out_of_range_chunk_and_bad_grid_are_refused():
    a = _attention_with_marked_chunks()
    with pytest.raises(ValueError, match="out of range"):
        chunk_attention_map(a, T_CHUNKS, T_CHUNKS, S_TOKENS, GRID)
    with pytest.raises(ValueError, match="does not hold"):
        chunk_attention_map(a, 0, T_CHUNKS, S_TOKENS, (2, 2))


def test_gated_maps_are_the_weighted_sum_of_head_maps():
    layers = [torch.rand((1, 2, WIDTH, WIDTH)) for _ in range(3)]
    heads = [
        {"layer": 0, "head": 1, "gate_weight_norm": 0.25},
        {"layer": 2, "head": 0, "gate_weight_norm": 0.75},
    ]
    gated = gated_attention_maps(layers, heads, T_CHUNKS, S_TOKENS, GRID)
    assert gated.shape == (T_CHUNKS, *GRID)

    for t in range(T_CHUNKS):
        expected = (
            0.25 * chunk_attention_map(layers[0].squeeze(0)[1], t, T_CHUNKS, S_TOKENS, GRID)
            + 0.75 * chunk_attention_map(layers[2].squeeze(0)[0], t, T_CHUNKS, S_TOKENS, GRID)
        )
        assert np.allclose(gated[t], expected, atol=1e-6)
        # Weights sum to one, so each chunk map does too.
        assert gated[t].sum() == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(IndexError):
        gated_attention_maps(layers, [{"layer": 9, "head": 0}], T_CHUNKS, S_TOKENS, GRID)


def test_entropy_spans_focused_to_uniform():
    focused = np.zeros(GRID); focused[1, 1] = 1.0
    uniform = np.full(GRID, 1.0 / S_TOKENS)
    assert normalised_spatial_entropy(focused) == pytest.approx(0.0, abs=1e-6)
    assert normalised_spatial_entropy(uniform) == pytest.approx(1.0, abs=1e-9)
    assert spatial_entropy(uniform) == pytest.approx(np.log(S_TOKENS), abs=1e-9)


def test_centre_bias_and_apex_band_have_the_stated_sign():
    grid = (14, 14)
    centred = np.zeros(grid); centred[4:10, 4:10] = 1.0
    peripheral = np.ones(grid); peripheral[3:11, 3:11] = 0.0
    assert centre_bias(centred) > 0
    assert centre_bias(peripheral) < 0

    top_heavy = np.zeros(grid); top_heavy[:2, :] = 1.0
    assert apex_band(top_heavy, n_rows=2) == pytest.approx(1.0)
    assert apex_band(top_heavy, n_rows=2) > apex_band(np.ones(grid) * 0.5, n_rows=2)
    with pytest.raises(ValueError):
        apex_band(top_heavy, n_rows=0)


def test_total_variation_is_bounded_and_zero_for_identical_maps():
    a = np.random.default_rng(0).random(GRID)
    assert total_variation(a, a) == pytest.approx(0.0, abs=1e-12)

    disjoint_a = np.zeros(GRID); disjoint_a[0, 0] = 1.0
    disjoint_b = np.zeros(GRID); disjoint_b[2, 2] = 1.0
    assert total_variation(disjoint_a, disjoint_b) == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError, match="shape mismatch"):
        total_variation(a, np.zeros((2, 2)))


def test_head_ranking_prefers_focused_and_discriminative_heads():
    entropy = np.array([[0.9, 0.2], [0.9, 0.9]])       # (0,1) is the focused head
    discrim = np.array([[0.1, 0.8], [0.1, 0.1]])       # (0,1) also discriminates
    ranked = rank_heads(entropy, discrim, top_k=4)
    assert (ranked[0]["layer"], ranked[0]["head"]) == (0, 1)
    assert [h["rank"] for h in ranked] == [1, 2, 3, 4]
    assert all(ranked[i]["combined_score"] >= ranked[i + 1]["combined_score"]
               for i in range(len(ranked) - 1))


def test_depth_bonus_shifts_selection_toward_later_layers():
    """With a shallow layer marginally ahead, a large enough bonus overturns it."""
    # Layer 0 is the most focused and most discriminative on the raw criteria.
    entropy = np.array([[0.10], [0.20], [0.30], [0.40]])
    discrim = np.array([[1.00], [0.95], [0.90], [0.85]])

    without = rank_heads(entropy, discrim, top_k=4, layer_depth_bonus=0.0)
    assert without[0]["layer"] == 0

    with_bonus = rank_heads(entropy, discrim, top_k=4, layer_depth_bonus=2.0)
    assert with_bonus[0]["layer"] == 3
    # The bonus is monotone in depth, so the ranking reverses outright.
    assert [h["layer"] for h in with_bonus] == [3, 2, 1, 0]


def test_gate_weights_are_non_negative_and_sum_to_one():
    entropy = np.array([[0.1, 0.5, 0.9]])
    discrim = np.array([[0.9, 0.5, 0.1]])
    weighted = normalise_gate_weights(rank_heads(entropy, discrim, top_k=3))
    weights = [h["gate_weight_norm"] for h in weighted]
    assert all(w >= 0.0 for w in weights), "a negative gate would subtract attention"
    assert sum(weights) == pytest.approx(1.0, abs=1e-9)
    assert weights[0] >= weights[-1]


def test_model_attention_has_exactly_one_prefix_token():
    """The convention is checked against the model, not assumed.

    A tiny configuration keeps the attention matrices small enough to
    materialise on CPU; the token layout is what matters, not the size.
    """
    from echoverse_mae.models import EchoVerseViViTQuantileCurveMIL

    t_frames, size = 4, 16
    tubelet = (2, 8, 8)
    model = EchoVerseViViTQuantileCurveMIL(
        tubelet=tubelet, input_shape=(1, t_frames, size, size),
        enc_dim=32, enc_depth=2, enc_heads=2, enc_mlp=64,
        head_hidden=16, num_quantiles=5, return_pool_weights=True,
    ).eval()

    t_chunks = t_frames // tubelet[0]
    grid_hw = (size // tubelet[1], size // tubelet[2])
    s_tokens = grid_hw[0] * grid_hw[1]

    with torch.no_grad():
        clip = torch.rand(1, 1, t_frames, size, size)
        ordinary = model(clip)
        out = model(clip, return_attn=True)

    assert "attn" in out, "the model must expose attention for the audit to exist"
    assert len(out["attn"]) == 2
    for key in ("v_q", "edv_q", "esv_q", "w_ed", "w_es"):
        torch.testing.assert_close(out[key], ordinary[key], atol=1e-6, rtol=1e-5)
    for layer, attn in enumerate(out["attn"]):
        assert attn.shape[:2] == (1, 2)
        torch.testing.assert_close(attn.sum(dim=-1), torch.ones_like(attn[..., 0]))
        width = attn.shape[-1]
        assert width == token_layout(t_chunks, s_tokens), (
            f"layer {layer} attention width {width} != "
            f"{token_layout(t_chunks, s_tokens)}; the read-out offset assumes "
            f"{N_PREFIX_TOKENS} prefix token(s)"
        )
        # The read-out must accept the model's own matrices unmodified.
        m = chunk_attention_map(attn.squeeze(0)[0], 0, t_chunks, s_tokens, grid_hw)
        assert m.shape == grid_hw
        assert m.sum() == pytest.approx(1.0, abs=1e-5)
