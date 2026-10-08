"""Weight transfer into the probe encoder must be complete, or refused.

Every arm of the probe suite is the same architecture carrying different
weights, so a checkpoint that fails to populate part of it does not raise — it
leaves those parameters at their random or zero initialisation and the sweep
still produces a ranking. That is what happened to the external comparison: a
converter that could not find VideoMAE's BEiT-style attention bias emitted 132
of 144 block keys, so both VideoMAE arms ran with a zero query/value bias while
ViT and ViViT received theirs.

These tests pin the two halves of the fix: the conversion reconstructs the bias
the way the source model does, and the builder refuses a checkpoint that does
not carry every parameter its transfer mode promises.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "probes", REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import convert_external_encoders as conv  # noqa: E402
from echoverse_probe_suite.encoders.echoverse_builder import (  # noqa: E402
    assert_transfer_coverage,
    block_keys,
    build_echoverse_encoder,
)

PROBE_MODEL_CFG = {
    "model": {
        "embed_dim": 768, "enc_depth": 12, "enc_heads": 12, "enc_mlp": 3072,
        "tubelet": [2, 8, 8], "input_shape": [1, 32, 112, 112],
    }
}


@pytest.fixture(scope="module")
def encoder():
    """The encoder the probe suite builds, for its key and shape contract."""
    return build_echoverse_encoder(PROBE_MODEL_CFG, checkpoint=None).base.encoder


# --------------------------------------------------------------------------
# The contract
# --------------------------------------------------------------------------

def test_block_contract_is_twelve_parameters_per_layer(encoder):
    """144 block keys: 12 layers x 12 parameters, attention bias included."""
    expected = conv.expected_block_keys()
    assert len(expected) == 12 * 12 == 144
    assert set(expected) == set(block_keys(encoder.state_dict()))
    # The parameter whose absence caused the defect.
    assert "encoder.0.attn.in_proj_bias" in expected


def test_coverage_check_accepts_a_complete_block_transfer(encoder):
    sd = {k: v.clone() for k, v in encoder.state_dict().items()
          if k.startswith("encoder.")}
    report = assert_transfer_coverage(encoder, sd, "blocks_only", "complete.pt")
    assert report["n_block_keys"] == 144
    # blocks_only leaves these random by design, and says so rather than
    # reporting them as a failure.
    assert report["tubelet_transferred"] is False
    assert report["cls_transferred"] is False


@pytest.mark.parametrize("mode", ["blocks_only", "full", "native"])
def test_missing_attention_bias_is_refused(encoder, mode):
    """The exact defect that shipped: no in_proj_bias in any layer."""
    sd = {k: v.clone() for k, v in encoder.state_dict().items()
          if "in_proj_bias" not in k}
    with pytest.raises(RuntimeError, match="in_proj_bias"):
        assert_transfer_coverage(encoder, sd, mode, "degraded.pt")


def test_full_transfer_requires_the_tubelet(encoder):
    """Under full transfer an absent tubelet is a failure, not a random init."""
    sd = {k: v.clone() for k, v in encoder.state_dict().items()
          if not k.startswith("tubelet.")}
    with pytest.raises(RuntimeError, match="tubelet"):
        assert_transfer_coverage(encoder, sd, "full", "no_tubelet.pt")


def test_full_transfer_tolerates_an_absent_cls_token(encoder):
    """VideoMAE has no CLS token. Its absence is recorded, not required."""
    sd = {k: v.clone() for k, v in encoder.state_dict().items() if k != "cls_token"}
    report = assert_transfer_coverage(encoder, sd, "full", "no_cls.pt")
    assert report["cls_transferred"] is False
    assert report["tubelet_transferred"] is True


def test_native_transfer_requires_everything(encoder):
    """A native export is the whole encoder; a missing CLS is a broken export."""
    sd = {k: v.clone() for k, v in encoder.state_dict().items() if k != "cls_token"}
    with pytest.raises(RuntimeError, match="cls_token"):
        assert_transfer_coverage(encoder, sd, "native", "native_no_cls.pt")


def test_shape_mismatch_is_refused(encoder):
    sd = {k: v.clone() for k, v in encoder.state_dict().items()
          if k.startswith("encoder.")}
    sd["encoder.0.attn.in_proj_bias"] = torch.zeros(7)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        assert_transfer_coverage(encoder, sd, "blocks_only", "wrong_shape.pt")


def test_absent_checkpoint_raises_rather_than_silently_randomising(tmp_path):
    """A pretrained arm whose checkpoint is missing must not become random."""
    with pytest.raises(FileNotFoundError, match="checkpoint: null"):
        build_echoverse_encoder(
            PROBE_MODEL_CFG, checkpoint=str(tmp_path / "absent.pt"),
            transfer_mode="native",
        )


# --------------------------------------------------------------------------
# The conversion
# --------------------------------------------------------------------------

def test_beit_bias_is_reconstructed_as_query_zero_value():
    """VideoMAE stores q_bias and v_bias with a structurally zero key bias.

    Materialising that zero is what the source model does at runtime, so the
    reconstruction is faithful rather than a substitution. Getting the order
    wrong would be worse than dropping it, so the layout is pinned.
    """
    q = torch.arange(768, dtype=torch.float32)
    v = torch.arange(768, dtype=torch.float32) * -1.0
    raw = {
        "encoder.layer.0.attention.attention.q_bias": q,
        "encoder.layer.0.attention.attention.v_bias": v,
    }
    bias = conv.convert_attention_bias(raw, "encoder.layer.0.", "beit")

    assert bias.shape == (3 * 768,)
    torch.testing.assert_close(bias[:768], q)
    torch.testing.assert_close(bias[768:1536], torch.zeros(768))
    torch.testing.assert_close(bias[1536:], v)


def test_split_bias_is_concatenated_in_qkv_order():
    parts = {name: torch.full((768,), i + 1.0) for i, name in enumerate("qkv")}
    raw = {
        "encoder.layer.0.attention.attention.query.bias": parts["q"],
        "encoder.layer.0.attention.attention.key.bias": parts["k"],
        "encoder.layer.0.attention.attention.value.bias": parts["v"],
    }
    bias = conv.convert_attention_bias(raw, "encoder.layer.0.", "split")
    assert bias[0] == 1.0 and bias[768] == 2.0 and bias[1536] == 3.0


def test_conversion_of_a_beit_source_yields_the_full_contract():
    """End to end: a VideoMAE-shaped source converts to all 144 block keys."""
    raw = _synthetic_hf_source(qkv_bias="beit")
    blocks = conv.convert_blocks(
        raw, {"qkv_bias": "beit"}, "synthetic_videomae"
    )
    assert set(blocks) == set(conv.expected_block_keys())


def test_conversion_rejects_a_source_whose_bias_it_cannot_find():
    """A layout the converter does not understand must fail, not drop the bias."""
    raw = _synthetic_hf_source(qkv_bias="beit")
    for i in range(12):
        del raw[f"encoder.layer.{i}.attention.attention.q_bias"]
        del raw[f"encoder.layer.{i}.attention.attention.v_bias"]
    with pytest.raises(SystemExit, match="incomplete"):
        conv.convert_blocks(raw, {"qkv_bias": "beit"}, "synthetic_broken")


def test_patch_embedding_adaptation_reaches_the_target_shape():
    """A 2D RGB 16x16 kernel becomes a 1-channel (2, 8, 8) tubelet."""
    weight = torch.randn(768, 3, 16, 16)
    bias = torch.randn(768)
    w, b, notes = conv.adapt_patch_embed(weight, bias, is_2d=True)

    assert tuple(w.shape) == conv.TARGET_TUBELET_SHAPE
    assert tuple(b.shape) == conv.TARGET_BIAS_SHAPE
    assert "replicated" in notes["temporal"]
    # Halving on replication keeps the response scale: summing the two identical
    # temporal slices reproduces the single-frame magnitude.
    torch.testing.assert_close(w[:, :, 0], w[:, :, 1])


def _synthetic_hf_source(qkv_bias: str) -> dict:
    """A minimal HF-layout state dict with the keys the converter reads."""
    d, mlp = 768, 3072
    raw: dict = {
        conv.PATCH_WEIGHT_KEY: torch.randn(768, 3, 2, 16, 16),
        conv.PATCH_BIAS_KEY: torch.randn(768),
    }
    for i in range(12):
        p = f"encoder.layer.{i}."
        attn = f"{p}attention.attention."
        raw.update({
            f"{attn}query.weight": torch.randn(d, d),
            f"{attn}key.weight": torch.randn(d, d),
            f"{attn}value.weight": torch.randn(d, d),
            f"{p}attention.output.dense.weight": torch.randn(d, d),
            f"{p}attention.output.dense.bias": torch.randn(d),
            f"{p}intermediate.dense.weight": torch.randn(mlp, d),
            f"{p}intermediate.dense.bias": torch.randn(mlp),
            f"{p}output.dense.weight": torch.randn(d, mlp),
            f"{p}output.dense.bias": torch.randn(d),
            f"{p}layernorm_before.weight": torch.randn(d),
            f"{p}layernorm_before.bias": torch.randn(d),
            f"{p}layernorm_after.weight": torch.randn(d),
            f"{p}layernorm_after.bias": torch.randn(d),
        })
        if qkv_bias == "beit":
            raw[f"{attn}q_bias"] = torch.randn(d)
            raw[f"{attn}v_bias"] = torch.randn(d)
        else:
            raw[f"{attn}query.bias"] = torch.randn(d)
            raw[f"{attn}key.bias"] = torch.randn(d)
            raw[f"{attn}value.bias"] = torch.randn(d)
    return raw
