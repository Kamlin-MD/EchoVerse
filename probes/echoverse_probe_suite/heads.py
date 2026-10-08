"""Frozen-encoder embeddings and the small heads fitted on them.

Split out of ``run_probes`` so that suite modules can fit a head without
importing the runner that calls them. The runner re-exports these names, so
existing callers and the notebooks are unaffected.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List

import torch
from tqdm import tqdm

from .tokens import chunk_embed_mean, reshape_tokens


@torch.no_grad()
def _embed(model, x, t_chunks: int, tokens_per_chunk: int) -> torch.Tensor:
    tokens = model(x)
    tokens = reshape_tokens(tokens, t_chunks, tokens_per_chunk)
    return chunk_embed_mean(tokens)


# Bumped whenever the stored layout or the meaning of the tensors changes, so a
# stale cache is rejected rather than silently mixed with fresh embeddings.
EMBEDDING_CACHE_FORMAT = "echoverse-probe-embeddings-v1"


def _checkpoint_fingerprint(ckpt: str | None) -> Any:
    """Identify a checkpoint without hashing hundreds of MB of weights.

    Path alone is not enough — a checkpoint overwritten in place by a re-run of
    pretraining keeps its path — so size and mtime come along. That is the same
    staleness contract make(1) works under, and it is the right one here: the
    cost of a false hit is a silently wrong probe result.
    """
    if ckpt is None:
        return None
    try:
        st = os.stat(ckpt)
    except OSError:
        return {"path": ckpt, "missing": True}
    return {"path": ckpt, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _embedding_cache_path(
    cache_dir: str, enc_id: str, split: str, seed: int | None, spec: Dict[str, Any],
) -> str:
    """Where this encoder/split/seed's embeddings live.

    *seed* is None for an encoder whose output cannot vary with it, so all seeds
    share one file — that is the whole saving for a fully loaded arm.
    """
    digest = hashlib.sha256(
        json.dumps(spec, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    stem = f"{enc_id}__{split}" + ("" if seed is None else f"__s{seed}")
    return os.path.join(cache_dir, f"{stem}__{digest}.pt")


class EmbeddingCache:
    """Chunk embeddings for one split under one frozen encoder.

    Suites B1 and B2 fit small heads on top of a frozen encoder for tens of
    epochs. Running the encoder inside the epoch loop recomputes an output that
    cannot change, and for a ViT over 3,136 tokens that forward dominates the
    entire suite. Encoding each split once and training the heads on the cached
    features gives identical results for a fraction of the time.

    The whole probe partition is ~70 MB at (1,425 studies x 16 chunks x 768), so
    it stays resident on the accelerator.
    """

    def __init__(self, z: torch.Tensor, ed: torch.Tensor, es: torch.Tensor,
                 stems: List[str]):
        self.z = z
        self.ed = ed
        self.es = es
        self.stems = stems

    def __len__(self) -> int:
        return self.z.shape[0]

    def save(self, path: str) -> None:
        """Persist to *path*, on the CPU so the file is portable across devices."""
        tmp = f"{path}.partial"
        torch.save({"z": self.z.cpu(), "ed": self.ed.cpu(), "es": self.es.cpu(),
                    "stems": self.stems, "format": EMBEDDING_CACHE_FORMAT}, tmp)
        # Rename last: a run killed mid-write must not leave a short file that
        # the next run would load as though it were complete.
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, device) -> "EmbeddingCache":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("format") != EMBEDDING_CACHE_FORMAT:
            raise ValueError(
                f"{path}: cache format {blob.get('format')!r}, expected "
                f"{EMBEDDING_CACHE_FORMAT!r}. Delete the cache directory to rebuild."
            )
        return cls(blob["z"].to(device), blob["ed"].to(device),
                   blob["es"].to(device), list(blob["stems"]))

    def batches(self, batch_size: int, generator: torch.Generator | None = None):
        """Iterate (z, ed, es) minibatches, shuffled when a generator is given."""
        n = len(self)
        order = (torch.randperm(n, generator=generator, device="cpu")
                 if generator is not None else torch.arange(n))
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size].to(self.z.device)
            yield self.z[idx], self.ed[idx], self.es[idx]


@torch.no_grad()
def _encode_split(model, dataset, device, t_chunks: int, tokens_per_chunk: int,
                  batch_size: int, num_workers: int, desc: str) -> EmbeddingCache:
    """Run the frozen encoder over a split once, in a fixed order."""
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    zs, eds, ess, stems = [], [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        zs.append(_embed(model, batch["video"].to(device), t_chunks, tokens_per_chunk))
        eds.append(batch["ED_chunk"])
        ess.append(batch["ES_chunk"])
        stems.extend(batch["stem"])
    return EmbeddingCache(
        torch.cat(zs).to(device),
        torch.cat(eds).to(device),
        torch.cat(ess).to(device),
        stems,
    )


def _encode_or_load(
    model, dataset, device, t_chunks: int, tokens_per_chunk: int,
    batch_size: int, num_workers: int, desc: str,
    *, cache_dir: str | None, enc_id: str, split: str,
    seed: int | None, spec: Dict[str, Any],
) -> EmbeddingCache:
    """Encode *split*, or load it if an identical encoding is already on disk.

    A frozen encoder's chunk embeddings are a pure function of its weights and
    the clips, so they are worth keeping: the forward over 3,136 tokens is what
    makes this suite expensive, and every head-fitting probe downstream reuses
    the same tensors. With no cache directory configured the behaviour is
    unchanged, so this stays opt-in.
    """
    if cache_dir is None:
        return _encode_split(model, dataset, device, t_chunks, tokens_per_chunk,
                             batch_size, num_workers, desc)

    os.makedirs(cache_dir, exist_ok=True)
    path = _embedding_cache_path(cache_dir, enc_id, split, seed, spec)
    if os.path.exists(path):
        try:
            cache = EmbeddingCache.load(path, device)
            print(f"[probe] {desc}: loaded {len(cache)} studies from cache")
            return cache
        except Exception as exc:  # noqa: BLE001
            # Deliberately broad: torch.load raises anything from UnpicklingError
            # to OSError on a truncated or half-written file, and the fallback —
            # recompute — is always correct. A cache that cannot be read is a
            # cache miss, never a reason to lose a multi-hour run.
            print(f"[probe] {desc}: cache unreadable "
                  f"({type(exc).__name__}: {exc}); re-encoding")

    cache = _encode_split(model, dataset, device, t_chunks, tokens_per_chunk,
                          batch_size, num_workers, desc)
    cache.save(path)
    print(f"[probe] {desc}: cached to {path}")
    return cache


def _fit_head(
    head: torch.nn.Module,
    fit_cache: EmbeddingCache,
    inner_cache: EmbeddingCache,
    *,
    epochs: int,
    patience: int,
    batch_size: int,
    optimizer,
    scheduler,
    loss_fn,
    generator: torch.Generator,
    desc: str,
) -> torch.nn.Module:
    """Fit a probe head on cached embeddings, early-stopping on *inner_cache*.

    ``inner_cache`` is a holdout carved out of probe-train, never the scored
    probe-validation partition. Stopping on the scored partition would report
    the best of up to ``epochs`` evaluations *of the evaluation set*, and the
    resulting optimism differs per encoder, so it would bias the ranking rather
    than merely inflate it. See ``echoverse_probe_suite.data``.
    """
    best_val = float("inf")
    best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
    waited = 0

    for _ in tqdm(range(epochs), desc=desc, leave=False):
        head.train()
        for z, ed, es in fit_cache.batches(batch_size, generator=generator):
            loss = loss_fn(head, z, ed, es)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        head.eval()
        # Sample-weighted inner-holdout loss: weight each batch by its size, so
        # the short final batch does not shift the early-stopping decision.
        total, count = 0.0, 0
        with torch.no_grad():
            for z, ed, es in inner_cache.batches(batch_size):
                total += loss_fn(head, z, ed, es).item() * z.shape[0]
                count += z.shape[0]
        val_loss = total / max(count, 1)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                break

    head.load_state_dict(best_state)
    head.eval()
    return head
