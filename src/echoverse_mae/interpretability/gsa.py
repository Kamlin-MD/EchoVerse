"""Gated structural attention: spatial attention read-out and its descriptors.

The encoder emits one CLS token followed by ``t_chunks * s_tokens`` patch tokens,
so attention matrices are ``(heads, 1 + N, 1 + N)``. Column 0 is CLS. Slicing a
chunk's columns as ``t*S : (t+1)*S`` therefore shifts every map one patch in
raster order and drops the chunk's last patch; the correct slice starts at
``1 + t*S``. The off-by-one error still produces plausible-looking maps, so
``chunk_attention_map`` derives the offset from the token layout and rejects a
matrix whose width does not match, rather than relying on the caller.

Read-out convention: a chunk's map is the attention *received* by each of its
spatial positions, averaged over all query tokens, then normalised to sum to one
within the chunk. Per-chunk normalisation means maps are comparable across chunks
but their absolute scale is not; in particular, do not compare a normalised map
before and after adding or removing tokens, since renormalisation moves every
remaining cell regardless of mechanism.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

# The encoder prepends a single CLS token to the patch sequence.
N_PREFIX_TOKENS = 1

EPS = 1e-8


def token_layout(t_chunks: int, s_tokens: int) -> int:
    """Attention matrix width for this token grid, including the CLS column."""
    return N_PREFIX_TOKENS + t_chunks * s_tokens


def chunk_attention_map(
    attn_head: torch.Tensor,
    chunk: int,
    t_chunks: int,
    s_tokens: int,
    grid_hw: Tuple[int, int],
    query_tokens: str = "all",
) -> np.ndarray:
    """Normalised spatial attention received by one temporal chunk.

    Args:
        attn_head: ``(1 + N, 1 + N)`` attention for a single layer and head.
        chunk: temporal chunk index in ``[0, t_chunks)``.
        t_chunks, s_tokens: token grid, used to locate the chunk's columns.
        grid_hw: spatial grid the ``s_tokens`` columns reshape to.
        query_tokens: ``all`` averages over every query token including CLS
            (the default read-out); ``patch`` excludes the CLS query.Neither reads the CLS key column.
            CLS still participates in the encoder in both cases.

    Returns:
        ``grid_hw`` array summing to one.
    """
    expected = token_layout(t_chunks, s_tokens)
    if attn_head.ndim != 2 or attn_head.shape != (expected, expected):
        raise ValueError(
            f"expected a ({expected}, {expected}) attention matrix for a "
            f"{t_chunks}x{s_tokens} token grid with {N_PREFIX_TOKENS} prefix "
            f"token(s), got {tuple(attn_head.shape)}. A matrix sized "
            f"{t_chunks * s_tokens} has had its CLS column stripped; slicing it "
            "with this function would shift every map by one patch."
        )
    if not 0 <= chunk < t_chunks:
        raise ValueError(f"chunk {chunk} out of range for {t_chunks} chunks")
    if grid_hw[0] * grid_hw[1] != s_tokens:
        raise ValueError(f"grid {grid_hw} does not hold {s_tokens} tokens")
    if query_tokens not in {"all", "patch"}:
        raise ValueError(f"unknown query_tokens {query_tokens!r}; use 'all' or 'patch'")

    start = N_PREFIX_TOKENS + chunk * s_tokens
    query_start = N_PREFIX_TOKENS if query_tokens == "patch" else 0
    received = attn_head[query_start:, start:start + s_tokens].mean(dim=0)
    received = received / received.sum().clamp_min(EPS)
    return received.reshape(*grid_hw).detach().cpu().numpy().astype(np.float32)


def gated_attention_maps(
    attn_layers: Sequence[torch.Tensor],
    heads: Iterable[Dict[str, float]],
    t_chunks: int,
    s_tokens: int,
    grid_hw: Tuple[int, int],
    query_tokens: str = "all",
) -> np.ndarray:
    """Gate-weighted sum of per-head maps, for every chunk.

    Args:
        attn_layers: per-layer attention, each ``(1, heads, 1 + N, 1 + N)`` or
            ``(heads, 1 + N, 1 + N)``.
        heads: dicts with ``layer``, ``head`` and ``gate_weight_norm``.

    Returns:
        ``(t_chunks, *grid_hw)``. Each chunk sums to the total gate weight, which
        is one when the weights are normalised.
    """
    selected = list(heads)
    if not selected:
        raise ValueError("no heads given")

    maps = np.zeros((t_chunks, *grid_hw), dtype=np.float32)
    for spec in selected:
        layer, head = int(spec["layer"]), int(spec["head"])
        weight = float(spec.get("gate_weight_norm", 1.0 / len(selected)))
        if not 0 <= layer < len(attn_layers):
            raise IndexError(f"layer {layer} requested but only {len(attn_layers)} available")
        attn = attn_layers[layer]
        if attn.ndim == 4:
            if attn.shape[0] != 1:
                raise ValueError("GSA expects one study, not a batched attention tensor")
            attn = attn.squeeze(0)
        if attn.ndim != 3:
            raise ValueError(f"expected (heads, tokens, tokens), got {tuple(attn.shape)}")
        if not 0 <= head < attn.shape[0]:
            raise IndexError(f"head {head} requested but only {attn.shape[0]} available")
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("gate weights must be finite and non-negative")
        for chunk in range(t_chunks):
            maps[chunk] += weight * chunk_attention_map(
                attn[head], chunk, t_chunks, s_tokens, grid_hw, query_tokens
            )
    return maps


def spatial_entropy(attention_map: np.ndarray) -> float:
    """Shannon entropy in nats of a map treated as a distribution."""
    p = np.asarray(attention_map, dtype=np.float64).ravel()
    p = p / max(p.sum(), EPS)
    p = np.clip(p, EPS, None)
    return float(-(p * np.log(p)).sum())


def normalised_spatial_entropy(attention_map: np.ndarray) -> float:
    """Entropy divided by that of the uniform map: 0 focused, 1 diffuse."""
    n = int(np.asarray(attention_map).size)
    if n < 2:
        return 0.0
    return float(spatial_entropy(attention_map) / np.log(n))


def centre_bias(attention_map: np.ndarray, inner: int = 8) -> float:
    """Mean attention inside a centred ``inner`` square minus the surrounding ring.

    Positive when attention concentrates centrally, where the ventricular cavity
    sits after the ROI stage; negative when it favours the periphery.
    """
    m = np.asarray(attention_map, dtype=np.float64)
    h, w = m.shape
    if inner >= min(h, w):
        raise ValueError(f"inner {inner} must be smaller than the {h}x{w} grid")
    top, left = (h - inner) // 2, (w - inner) // 2
    mask = np.ones((h, w), dtype=bool)
    mask[top:top + inner, left:left + inner] = False
    return float(m[top:top + inner, left:left + inner].mean() - m[mask].mean())


def apex_band(attention_map: np.ndarray, n_rows: int = 2) -> float:
    """Mean attention in the top rows: the near-field / apex region."""
    m = np.asarray(attention_map, dtype=np.float64)
    if not 0 < n_rows <= m.shape[0]:
        raise ValueError(f"n_rows {n_rows} out of range for {m.shape[0]} rows")
    return float(m[:n_rows, :].mean())


def total_variation(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Total-variation distance between two maps, each renormalised to sum to one."""
    a = np.asarray(map_a, dtype=np.float64).ravel()
    b = np.asarray(map_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a = a / max(a.sum(), EPS)
    b = b / max(b.sum(), EPS)
    return float(0.5 * np.abs(a - b).sum())


def rank_heads(
    mean_entropy: np.ndarray,
    mean_discriminativeness: np.ndarray,
    top_k: int,
    layer_depth_bonus: float = 0.0,
) -> List[Dict[str, float]]:
    """Rank ``(layer, head)`` pairs by focus x ED/ES discriminativeness.

    Both inputs are ``(layers, heads)`` and are min-max normalised before
    combining, so the score is ``(1 - entropy_norm) * discriminativeness_norm``
    plus a linear bonus rising with depth. The bonus breaks ties toward later
    layers, whose representations are task-adapted; set it to 0 to disable.
    """
    if mean_entropy.shape != mean_discriminativeness.shape:
        raise ValueError("entropy and discriminativeness must share a shape")
    n_layers, n_heads = mean_entropy.shape

    def _minmax(x: np.ndarray) -> np.ndarray:
        lo, hi = float(x.min()), float(x.max())
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

    focus = 1.0 - _minmax(mean_entropy)
    discrim = _minmax(mean_discriminativeness)
    bonus = np.linspace(0.0, layer_depth_bonus, n_layers)[:, None]
    combined = focus * discrim + bonus

    order = np.argsort(combined.ravel())[::-1][:max(0, top_k)]
    ranked = []
    for rank, flat in enumerate(order, start=1):
        layer, head = divmod(int(flat), n_heads)
        ranked.append({
            "rank": rank,
            "layer": layer,
            "head": head,
            "combined_score": float(combined[layer, head]),
            "mean_entropy": float(mean_entropy[layer, head]),
            "mean_discriminativeness": float(mean_discriminativeness[layer, head]),
        })
    return ranked


def normalise_gate_weights(ranked: Sequence[Dict[str, float]]) -> List[Dict[str, float]]:
    """Attach gate weights proportional to combined score, summing to one.

    Scores are shifted to be non-negative first: the combined score can be zero
    for a head at the bottom of both scales, and a negative weight would subtract
    attention rather than downweight it.
    """
    if not ranked:
        return []
    scores = np.array([h["combined_score"] for h in ranked], dtype=np.float64)
    scores = scores - min(scores.min(), 0.0)
    total = scores.sum()
    weights = scores / total if total > 0 else np.full(len(ranked), 1.0 / len(ranked))
    return [{**h, "gate_weight_norm": float(w)} for h, w in zip(ranked, weights)]
