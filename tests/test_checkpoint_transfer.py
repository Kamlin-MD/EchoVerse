"""Checkpoint export/import must be the single safe path, and must be equivalent.

Background
----------
The MAE previously kept two copies of the tubelet embedding and CLS token: the
top-level ``self.tubelet``/``self.cls_token`` (used by ``forward``, therefore
trained) and ``encoder_module``'s own copies (never used, therefore untrained).
Encoder export patched over the discrepancy, but a downstream trainer could also
scrape ``encoder_module.*`` keys straight out of a full checkpoint -- picking up
the untrained copies while printing a success message.

``encoder_module`` is now the sole owner of those parameters, so these tests
assert the invariants that make transfer trustworthy:

1. the MAE trains exactly one tubelet/CLS, and it is ``encoder_module``'s;
2. a fresh encoder loaded from an export reproduces the source embeddings
   *exactly*;
3. handing a full checkpoint to the encoder loader is refused, with instructions;
4. legacy two-copy checkpoints can still be loaded, via an explicit remap.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from echoverse_mae.models.encoder import EchoVerseEncoder
from echoverse_mae.models.mae import EchoVerseMAE, remap_legacy_mae_state_dict
from echoverse_mae.utils.checkpointing import (
    ENCODER_ONLY_FORMAT,
    encoder_embeddings,
    load_encoder_checkpoint,
    read_encoder_only_checkpoint,
    save_checkpoint,
    save_encoder_only_checkpoint,
)

# Same structure as the published model at a smaller size. Tubelet [4,16,16] over
# 32x112x112 gives 8x7x7 = 392 tokens, which is cheap on CPU.
TINY = dict(
    tubelet=(4, 16, 16),
    input_shape=(1, 32, 112, 112),
    enc_dim=48,
    enc_depth=2,
    enc_heads=3,
    enc_mlp=96,
    enc_dropout=0.0,
    enc_attn_dropout=0.0,
    enc_droplayer=0.0,
)


def tiny_mae() -> EchoVerseMAE:
    torch.manual_seed(0)
    return EchoVerseMAE(
        mask_ratio=0.75,
        dec_dim=24, dec_depth=1, dec_heads=2, dec_mlp=48,
        dec_dropout=0.0, dec_attn_dropout=0.0, dec_droplayer=0.0,
        recon_latent=16,
        **TINY,
    )


def tiny_encoder() -> EchoVerseEncoder:
    torch.manual_seed(1)  # different init from tiny_mae, so a failed load shows up
    return EchoVerseEncoder(include_cls=True, use_cls_in_sequence=True, **TINY)


def fixed_input(batch: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(1234)
    return torch.randn(batch, *TINY["input_shape"], generator=g)


# --------------------------------------------------------------------------
# 1. Single ownership of the encoder parameters
# --------------------------------------------------------------------------

def test_mae_has_no_duplicate_tubelet_or_cls():
    keys = set(tiny_mae().state_dict())
    duplicates = [k for k in keys if k == "cls_token" or k.startswith("tubelet.")]
    assert not duplicates, (
        f"MAE holds top-level {duplicates}, duplicating encoder_module's parameters. "
        "The duplicate copies do not receive gradients and make encoder export unsafe."
    )
    assert "encoder_module.cls_token" in keys
    assert any(k.startswith("encoder_module.tubelet.") for k in keys)


def test_mae_training_updates_the_encoder_module_tubelet():
    """The exported tubelet must be the one that receives gradient."""
    mae = tiny_mae()
    before = mae.encoder_module.tubelet.proj.weight.detach().clone()

    video = fixed_input(2)
    flow = torch.rand(2, TINY["input_shape"][1], TINY["input_shape"][2], TINY["input_shape"][3])
    loss, _ = mae(video, flow, score_noise_std=0.0)
    loss.backward()

    grad = mae.encoder_module.tubelet.proj.weight.grad
    assert grad is not None, "encoder_module.tubelet received no gradient"
    assert grad.abs().sum() > 0, "encoder_module.tubelet gradient is identically zero"

    opt = torch.optim.SGD(mae.parameters(), lr=1.0)
    opt.step()
    after = mae.encoder_module.tubelet.proj.weight.detach()
    assert not torch.allclose(before, after), "encoder_module.tubelet did not update"


# --------------------------------------------------------------------------
# 2. Export/import equivalence
# --------------------------------------------------------------------------

def test_exported_encoder_reproduces_source_embeddings_exactly(tmp_path):
    mae = tiny_mae()
    # Move the weights away from initialisation so a wrong load cannot coincide.
    with torch.no_grad():
        for param in mae.parameters():
            param.add_(torch.randn_like(param) * 0.05)
    mae.eval()

    x = fixed_input(2)
    reference = encoder_embeddings(mae.encoder_module, x)

    path = tmp_path / "encoder_only.pt"
    save_encoder_only_checkpoint(path, mae, meta={"stage": "test"})

    fresh = tiny_encoder()
    assert not torch.allclose(encoder_embeddings(fresh, x), reference), (
        "fresh encoder matches the reference before loading; check the test setup"
    )

    load_encoder_checkpoint(path, fresh, strict=True)
    roundtrip = encoder_embeddings(fresh, x)

    assert roundtrip.shape == reference.shape
    assert torch.equal(roundtrip, reference), (
        f"embeddings differ after export/import; max |diff| = "
        f"{(roundtrip - reference).abs().max().item():.3e}"
    )


def test_export_then_import_survives_a_second_round_trip(tmp_path):
    """Export then import must leave every tensor unchanged."""
    mae = tiny_mae()
    first = tmp_path / "a.pt"
    save_encoder_only_checkpoint(first, mae)

    enc = tiny_encoder()
    load_encoder_checkpoint(first, enc, strict=True)

    sd_a = read_encoder_only_checkpoint(first)["encoder"]
    sd_b = enc.state_dict()
    assert set(sd_a) == set(sd_b)
    for key in sd_a:
        assert torch.equal(sd_a[key], sd_b[key]), f"tensor {key} changed on import"


def test_export_records_its_format_and_metadata(tmp_path):
    path = tmp_path / "enc.pt"
    save_encoder_only_checkpoint(path, tiny_mae(), meta={"mask_ratio": 0.75, "epoch": 7})
    blob = torch.load(path, map_location="cpu", weights_only=False)
    assert blob["format"] == ENCODER_ONLY_FORMAT
    assert blob["meta"]["mask_ratio"] == 0.75
    assert blob["meta"]["epoch"] == 7

    meta = load_encoder_checkpoint(path, tiny_encoder(), strict=True)
    assert meta["epoch"] == 7


# --------------------------------------------------------------------------
# 3. Unsafe transfer paths are refused
# --------------------------------------------------------------------------

def test_full_checkpoint_is_refused_by_the_encoder_loader(tmp_path):
    mae = tiny_mae()
    full = tmp_path / "full.pt"
    save_checkpoint(
        full, epoch=1, step=1, best_loss=0.5, model=mae,
        optimizer=torch.optim.SGD(mae.parameters(), lr=0.1), cfg={"model": {}},
    )
    with pytest.raises(ValueError) as exc:
        read_encoder_only_checkpoint(full)
    message = str(exc.value)
    assert "FULL model checkpoint" in message
    assert "export_encoder_checkpoint.py" in message, (
        "the error must name the conversion script"
    )


def test_export_refuses_a_model_without_an_encoder_module(tmp_path):
    with pytest.raises(ValueError, match="no 'encoder_module'"):
        save_encoder_only_checkpoint(tmp_path / "x.pt", torch.nn.Linear(4, 4))


def test_trainer_does_not_scrape_encoder_keys_from_full_checkpoints():
    """The key-extraction fallback must not be reintroduced."""
    source = (Path(__file__).resolve().parents[1] / "scripts" / "train_finetune_curve_mil.py").read_text()
    assert 'k.replace("encoder_module.", "")' not in source, (
        "the trainer extracts encoder_module.* from a full checkpoint; encoder "
        "transfer must go through load_encoder_checkpoint"
    )
    assert "load_encoder_checkpoint" in source


# --------------------------------------------------------------------------
# 4. Two-copy checkpoints
# --------------------------------------------------------------------------

def test_legacy_remap_folds_trained_toplevel_copies_onto_encoder_module():
    mae = tiny_mae()
    current = mae.state_dict()

    # Rebuild a pre-consolidation state dict: trained top-level copies plus
    # encoder_module duplicates holding untrained values.
    legacy = {}
    for key, value in current.items():
        if key == "encoder_module.cls_token" or key.startswith("encoder_module.tubelet."):
            bare = key[len("encoder_module."):]
            legacy[bare] = value                      # trained copy
            legacy[key] = torch.zeros_like(value)     # untrained duplicate
        else:
            legacy[key] = value

    remapped = remap_legacy_mae_state_dict(legacy)

    assert set(remapped) == set(current), "remap did not reproduce the current key set"
    assert torch.equal(remapped["encoder_module.cls_token"], current["encoder_module.cls_token"]), (
        "remap kept the untrained duplicate rather than the top-level copy"
    )
    fresh = tiny_mae()
    result = fresh.load_state_dict(remapped, strict=True)
    assert result is not None


def test_legacy_remap_is_a_no_op_for_current_checkpoints():
    current = tiny_mae().state_dict()
    remapped = remap_legacy_mae_state_dict(current)
    assert set(remapped) == set(current)
    for key in current:
        assert torch.equal(remapped[key], current[key])
