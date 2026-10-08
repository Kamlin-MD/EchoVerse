"""Persisted chunk embeddings must be reused only when they are still valid.

The cache exists because the encoder forward over 3,136 tokens dominates the
suite, and every head-fitting probe reuses the same tensors. That makes a false
cache hit expensive in the worst way: the run succeeds and reports another
encoder's numbers. Each test here fixes one condition under which the cache must
miss, plus the round-trip that makes a hit worth having.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "probes", REPO_ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from echoverse_probe_suite import heads as rp  # noqa: E402
from echoverse_probe_suite import run_probes  # noqa: E402

N_STUDIES, N_CHUNKS, DIM = 7, 16, 8


def _cache(seed: int = 0) -> rp.EmbeddingCache:
    g = torch.Generator().manual_seed(seed)
    return rp.EmbeddingCache(
        torch.randn(N_STUDIES, N_CHUNKS, DIM, generator=g),
        torch.randint(0, N_CHUNKS, (N_STUDIES,), generator=g),
        torch.randint(0, N_CHUNKS, (N_STUDIES,), generator=g),
        [f"0X{i:04X}" for i in range(N_STUDIES)],
    )


def _spec(**over) -> dict:
    base = {"format": rp.EMBEDDING_CACHE_FORMAT, "checkpoint": None,
            "transfer_mode": "native", "ablation": {}, "model": {"tubelet": [2, 8, 8]},
            "data": {"npz_dir": "d"}}
    base.update(over)
    return base


def test_round_trip_preserves_every_field(tmp_path):
    src, path = _cache(), str(tmp_path / "c.pt")
    src.save(path)
    got = rp.EmbeddingCache.load(path, torch.device("cpu"))
    assert torch.equal(got.z, src.z)
    assert torch.equal(got.ed, src.ed) and torch.equal(got.es, src.es)
    assert got.stems == src.stems


def test_a_partial_write_leaves_no_loadable_file(tmp_path):
    """Renamed last, so a killed run cannot leave a short file that reads as whole."""
    path = tmp_path / "c.pt"
    _cache().save(str(path))
    assert path.exists() and not list(tmp_path.glob("*.partial"))


def test_a_stale_format_is_refused(tmp_path):
    path = tmp_path / "c.pt"
    torch.save({"z": torch.zeros(1), "ed": torch.zeros(1), "es": torch.zeros(1),
                "stems": ["a"], "format": "something-older"}, path)
    with pytest.raises(ValueError, match="format"):
        rp.EmbeddingCache.load(str(path), torch.device("cpu"))


@pytest.mark.parametrize("changed", [
    {"checkpoint": {"path": "b.pt", "size": 1, "mtime_ns": 2}},
    {"transfer_mode": "blocks_only"},
    {"ablation": {"positional_embedding": False}},
    {"model": {"tubelet": [2, 16, 16]}},
    {"data": {"npz_dir": "other"}},
])
def test_anything_that_changes_the_embedding_changes_the_path(tmp_path, changed):
    base = rp._embedding_cache_path(str(tmp_path), "enc", "val", None, _spec())
    assert base != rp._embedding_cache_path(
        str(tmp_path), "enc", "val", None, _spec(**changed))


def test_a_rebuilt_checkpoint_at_the_same_path_misses(tmp_path):
    """Overwriting a checkpoint in place keeps its path; size and mtime catch it."""
    ckpt = tmp_path / "final_encoder_only.pt"
    ckpt.write_bytes(b"a" * 100)
    first = rp._checkpoint_fingerprint(str(ckpt))
    ckpt.write_bytes(b"b" * 200)
    assert rp._checkpoint_fingerprint(str(ckpt)) != first


def test_a_missing_checkpoint_is_recorded_not_crashed(tmp_path):
    fp = rp._checkpoint_fingerprint(str(tmp_path / "absent.pt"))
    assert fp["missing"] is True


def test_seeds_share_one_file_only_when_the_encoder_is_seed_invariant(tmp_path):
    shared = [rp._embedding_cache_path(str(tmp_path), "e", "val", None, _spec())
              for _ in range(2)]
    assert shared[0] == shared[1]
    per_seed = [rp._embedding_cache_path(str(tmp_path), "e", "val", s, _spec())
                for s in (0, 1)]
    assert per_seed[0] != per_seed[1]
    assert shared[0] not in per_seed


def test_splits_never_collide(tmp_path):
    paths = {rp._embedding_cache_path(str(tmp_path), "e", s, None, _spec())
             for s in ("fit", "inner_val", "val")}
    assert len(paths) == 3


class _CountingEncoder:
    """Stands in for the real forward, and counts how often it is asked to run."""

    def __init__(self):
        self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        return _cache()


def _encode_or_load(monkeypatch, enc, tmp_path, **over):
    monkeypatch.setattr(rp, "_encode_split", enc)
    kwargs = dict(cache_dir=str(tmp_path), enc_id="e", split="val",
                  seed=None, spec=_spec())
    kwargs.update(over)
    return rp._encode_or_load(None, None, torch.device("cpu"), N_CHUNKS, 4, 2, 0,
                              "desc", **kwargs)


def test_the_second_call_does_not_re_encode(monkeypatch, tmp_path):
    enc = _CountingEncoder()
    first = _encode_or_load(monkeypatch, enc, tmp_path)
    second = _encode_or_load(monkeypatch, enc, tmp_path)
    assert enc.calls == 1
    assert torch.equal(first.z, second.z)


def test_a_changed_spec_re_encodes(monkeypatch, tmp_path):
    enc = _CountingEncoder()
    _encode_or_load(monkeypatch, enc, tmp_path)
    _encode_or_load(monkeypatch, enc, tmp_path,
                    spec=_spec(transfer_mode="blocks_only"))
    assert enc.calls == 2


def test_an_unreadable_cache_is_a_miss_not_a_failure(monkeypatch, tmp_path):
    enc = _CountingEncoder()
    _encode_or_load(monkeypatch, enc, tmp_path)
    for f in tmp_path.glob("*.pt"):
        f.write_bytes(b"truncated garbage")
    got = _encode_or_load(monkeypatch, enc, tmp_path)
    assert enc.calls == 2 and got is not None


def test_without_a_cache_dir_nothing_is_written(monkeypatch, tmp_path):
    enc = _CountingEncoder()
    _encode_or_load(monkeypatch, enc, tmp_path, cache_dir=None)
    _encode_or_load(monkeypatch, enc, tmp_path, cache_dir=None)
    assert enc.calls == 2
    assert not list(tmp_path.iterdir())


def test_the_runner_still_exposes_the_cache_api():
    """Notebooks and scripts import these from run_probes; the move must not
    break them."""
    for name in ("EmbeddingCache", "_encode_or_load", "_embedding_cache_path",
                 "_checkpoint_fingerprint", "EMBEDDING_CACHE_FORMAT", "_fit_head"):
        assert getattr(run_probes, name) is getattr(rp, name), name
