"""Positional-embedding conditions, and the ablation interface that selects them.

The pretrained positional code is one sinusoid over the flattened ``t*h*w``
sequence, which collapses the three axes into a single index: a 196-token
spatial displacement and a one-chunk temporal displacement produce the same code
change, and an ``h`` neighbour reads as 14 index steps where a ``w`` neighbour
reads as 1. For a suite whose subject is temporal structure that matters, and it
makes the all-or-nothing no-PE ablation ambiguous — a drop could mean the
read-out needs *time*, or merely that it needs *position*.

The factorised grid code separates the axes, which makes a sharper ablation
expressible: suppress temporal position while leaving spatial position intact.
These tests pin the code's properties, the fact that the pretrained forward path
is untouched, and the ablation interface.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "probes"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from echoverse_mae.models.blocks import (  # noqa: E402
    sinusoidal_pos_embed,
    sinusoidal_pos_embed_grid,
)
from echoverse_mae.models.encoder import EchoVerseEncoder  # noqa: E402
from echoverse_probe_suite.encoders.echoverse_builder import (  # noqa: E402
    build_echoverse_encoder,
)

T, H, W, DIM = 16, 14, 14, 768

# Small enough to run on CPU; tubelet (4,16,16) over 32x112x112 gives 8x7x7.
TINY = dict(
    tubelet=(4, 16, 16), input_shape=(1, 32, 112, 112),
    enc_dim=48, enc_depth=2, enc_heads=3, enc_mlp=96,
    enc_dropout=0.0, enc_attn_dropout=0.0, enc_mlp_dropout=0.0,
    enc_resid_dropout=0.0, enc_droplayer=0.0,
    include_cls=True, use_cls_in_sequence=True,
)


def tiny_encoder() -> EchoVerseEncoder:
    torch.manual_seed(0)
    return EchoVerseEncoder(**TINY).eval()


def fixed_input(batch: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(1234)
    return torch.randn(batch, *TINY["input_shape"], generator=g)


# --------------------------------------------------------------------------
# The grid code
# --------------------------------------------------------------------------

def test_grid_code_has_the_flattened_token_shape():
    pe = sinusoidal_pos_embed_grid(T, H, W, DIM)
    assert tuple(pe.shape) == (1, T * H * W, DIM)


def test_grid_code_factorises_by_axis():
    """Each axis owns a contiguous slice and varies only along its own axis."""
    pe = sinusoidal_pos_embed_grid(T, H, W, DIM).reshape(T, H, W, DIM)
    base = (DIM // 3) - ((DIM // 3) % 2)
    d_t = DIM - 2 * base

    temporal = pe[..., :d_t]
    assert torch.allclose(temporal, temporal[:, :1, :1].expand_as(temporal)), \
        "the temporal slice must not depend on spatial position"
    assert not torch.allclose(pe[0, 0, 0, :d_t], pe[1, 0, 0, :d_t])
    assert not torch.allclose(pe[0, 0, 0, d_t:d_t + base], pe[0, 1, 0, d_t:d_t + base])
    assert not torch.allclose(pe[0, 0, 0, d_t + base:], pe[0, 0, 1, d_t + base:])


def test_grid_code_treats_the_axes_commensurately():
    """One step along any axis is the same distance; in the flat code it is not.

    This is the defect the grid code exists to remove, so the contrast is
    asserted rather than described.
    """
    flat = sinusoidal_pos_embed(T * H * W, DIM)[0]
    grid = sinusoidal_pos_embed_grid(T, H, W, DIM)[0]

    def dist(pe, a, b):
        return float(1 - F.cosine_similarity(pe[a:a + 1], pe[b:b + 1]))

    # In the flat code a one-chunk move (H*W apart) dwarfs a one-column move.
    flat_w, flat_t = dist(flat, 0, 1), dist(flat, 0, H * W)
    assert flat_t > 10 * flat_w

    # In the grid code the two are equal, and an h move matches a w move.
    # Equal to float32's precision on a cosine of two near-parallel vectors;
    # a tighter tolerance tests the arithmetic, not the design.
    grid_w, grid_t, grid_h = dist(grid, 0, 1), dist(grid, 0, H * W), dist(grid, 0, W)
    assert grid_t == pytest.approx(grid_w, rel=1e-4)
    assert grid_h == pytest.approx(grid_w, rel=1e-4)


def test_grid_code_can_suppress_time_alone():
    """The ablation the flat code cannot express."""
    pe = sinusoidal_pos_embed_grid(T, H, W, DIM, include_time=False).reshape(T, H, W, DIM)
    base = (DIM // 3) - ((DIM // 3) % 2)
    d_t = DIM - 2 * base

    assert pe[..., :d_t].abs().max() == 0.0, "temporal slice must be zeroed"
    assert torch.allclose(pe[0], pe[T - 1]), "code must not vary with time"
    assert not torch.allclose(pe[0, 0, 0], pe[0, 1, 0]), "spatial position must survive"
    assert not torch.allclose(pe[0, 0, 0], pe[0, 0, 1])


def test_grid_code_refuses_an_odd_width():
    with pytest.raises(ValueError, match="even dim"):
        sinusoidal_pos_embed_grid(T, H, W, 767)


# --------------------------------------------------------------------------
# The encoder
# --------------------------------------------------------------------------

def test_the_pretrained_forward_path_is_unchanged():
    """Every checkpoint was pretrained with the flat code applied over CLS+tokens.

    The default path must stay bit-identical through any refactor of the
    positional logic, or loaded weights are being evaluated under an input
    distribution they never saw.
    """
    model = tiny_encoder()
    x = fixed_input()

    with torch.no_grad():
        tokens = model.tubelet(x)
        expected = torch.cat([model.cls_token.expand(x.shape[0], -1, -1), tokens], dim=1)
        expected = expected + sinusoidal_pos_embed(
            model.N + 1, model.enc_dim, device=expected.device)
        for block in model.encoder:
            expected = block(expected)
        assert torch.equal(model(x), expected)


def test_the_default_mode_is_the_pretrained_one():
    model = tiny_encoder()
    assert model.use_pos_embed is True
    assert model.pos_embed_mode == "flat"


@pytest.mark.parametrize("mode", ["flat", "grid", "grid_no_time"])
def test_every_mode_produces_the_same_token_shape(mode):
    model = tiny_encoder()
    model.pos_embed_mode = mode
    with torch.no_grad():
        out = model(fixed_input())
    assert out.shape[1] == model.N + 1


def test_the_modes_are_distinguishable():
    """Four positional conditions that must not silently coincide."""
    model, x = tiny_encoder(), fixed_input()
    outputs = {}
    with torch.no_grad():
        for mode in ("flat", "grid", "grid_no_time"):
            model.pos_embed_mode = mode
            outputs[mode] = model(x).clone()
        model.pos_embed_mode, model.use_pos_embed = "flat", False
        outputs["off"] = model(x).clone()

    for a in outputs:
        for b in outputs:
            if a < b:
                assert not torch.allclose(outputs[a], outputs[b]), f"{a} == {b}"


def test_the_cls_token_gets_no_grid_position():
    """It has no place in the (t, h, w) grid, so it takes a zero row."""
    model = tiny_encoder()
    model.pos_embed_mode = "grid"
    with torch.no_grad():
        tokens = model.tubelet(fixed_input())
        with_cls = torch.cat([model.cls_token.expand(2, -1, -1), tokens], dim=1)
        pe = model._positional_embedding(tokens.device, tokens.dtype)
        pe = torch.cat([torch.zeros_like(pe[:, :1]), pe], dim=1)
    assert pe[0, 0].abs().max() == 0.0
    assert pe.shape[1] == with_cls.shape[1]


def test_an_unknown_mode_raises_rather_than_falling_back():
    model = tiny_encoder()
    model.pos_embed_mode = "axial"
    with pytest.raises(ValueError, match="Unknown pos_embed_mode"):
        model(fixed_input())


# --------------------------------------------------------------------------
# The ablation interface
# --------------------------------------------------------------------------

PROBE_CFG = {"model": {"embed_dim": 48, "enc_depth": 2, "enc_heads": 3,
                       "enc_mlp": 96, "tubelet": [4, 16, 16],
                       "input_shape": [1, 32, 112, 112]}}


@pytest.mark.parametrize("setting,expect_on,expect_mode", [
    (False, False, "flat"),
    (True, True, "flat"),
    ("flat", True, "flat"),
    ("grid", True, "grid"),
    ("grid_no_time", True, "grid_no_time"),
])
def test_the_ablation_selects_the_requested_condition(setting, expect_on, expect_mode):
    wrapper = build_echoverse_encoder(
        PROBE_CFG, checkpoint=None,
        ablation={"positional_embedding": setting},
    )
    encoder = wrapper.base.encoder
    assert encoder.use_pos_embed is expect_on
    assert encoder.pos_embed_mode == expect_mode


def test_an_unrecognised_condition_is_refused():
    """A misspelling must not quietly produce an unablated run under its name."""
    with pytest.raises(ValueError, match="positional_embedding must be"):
        build_echoverse_encoder(PROBE_CFG, checkpoint=None,
                                ablation={"positional_embedding": "axial"})
