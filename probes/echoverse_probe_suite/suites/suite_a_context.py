"""Suite A: Context Sensitivity Probe (CSP).

Measures whether an encoder's representation of a temporal chunk depends on
the temporal context of that chunk, and whether that dependence is
concentrated at the chunks that carry cardiac phase.

The measurement
---------------
For a target chunk ``t0`` and a preservation radius ``w``, chunks within
``|t - t0| <= w`` are left alone and the rest are shuffled. The shift is the
mean cosine distance between the encoder's tokens at ``t0`` before and after,
averaged over corruption seeds. Nothing is fitted, so this suite measures the
frozen representation directly.

Contrasts rather than levels
----------------------------
The level ``csp_auc``, the shift summed over radii, is not a measure of the
intended property. A shift is large either because the encoder integrates
context or because its representation is unstable under any input
perturbation, and a randomly initialised encoder can score highly on it.
Averaging the ED, ES and mid-clip targets together (the ``mixed`` setting)
likewise gives no phase-versus-control comparison and so cannot measure
specificity.

The suite therefore reports dimensionless contrasts, so that an encoder with
globally larger representational change gains nothing from scale alone. Two
are used by the gates and one is a diagnostic:

``csp_local_frac``  (locality)
    ``1 - influence_per_chunk(w_max) / influence_per_chunk(w_min)``, where
    ``influence_per_chunk(w)`` is the shift divided by the number of chunks the
    corruption actually shuffled at that radius.

    The normalisation is essential. A raw ``shift(w_max) / shift(w_min)`` ratio
    falls as the window widens for any context-dependent encoder, because a
    wider preserved window leaves fewer chunks to shuffle, so an encoder that
    weights every position equally would appear local. Dividing by the number
    of shuffled chunks removes this effect; the result falls only if the chunks
    near the target are the influential ones. This is the gated locality
    criterion.

``csp_decay_frac``  (diagnostic)
    The unnormalised ``1 - shift(w_max) / shift(w_min)``. Comparing it with
    ``csp_local_frac`` shows how much of the decay is due to the shuffled-chunk
    count alone. Not used by the gates, for the reason above.

``csp_spec_frac``  (phase specificity)
    ``(shift_phase - shift_control) / (shift_phase + shift_control)``, where the
    control is a position-matched chunk that is not ED or ES. A positive value
    means that context matters more at the chunks where the cardiac phase turns
    over, which is the property predicted by the flow-guided masking
    hypothesis.

Sensitivity of the corruption: shuffling the outside chunks permutes them
rather than replacing them, so a representation that depends on the multiset
of other chunks but not on their order is unaffected. Suite A therefore
measures order-sensitive temporal context, which cardiac phase requires.

Position matching
-----------------
The number of chunks left to shuffle depends on the target position: a target
at the clip edge has a one-sided neighbourhood, so more of the clip is
corrupted and the shift is larger for reasons unrelated to phase. Because ED
and ES are not uniformly distributed over the clip, comparing them with an
arbitrary chunk would confound phase with position.

Each phase target is therefore paired with its own mirror ``num_chunks-1-t0``,
which has an identical preserved-chunk count at every radius. Where the mirror
lands on or beside a phase chunk it is displaced to the nearest chunk that does
not, and ``csp_ctrl_edge_match`` records the fraction of targets whose control
kept the exact edge-distance match, so imperfectly matched studies are
reported.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..tokens import reshape_tokens

# Chunks this close to ED or ES are treated as carrying phase, so a control
# chunk may not be drawn from them.
PHASE_EXCLUSION_RADIUS = 1

# Below this shift, an encoder has no measurable context dependence, and the
# contrasts (ratios with the shift in the denominator) are undefined. They are
# reported as 0 rather than as a ratio of round-off values.
#
# The threshold is large relative to float32 round-off on a mean cosine
# distance (order 1e-7) and small relative to real effects: a pretrained
# encoder that uses temporal context shifts by 1e-2 or more. Without it, a
# context-insensitive arm can produce values such as csp_spec_frac = 3.0, which
# would enter the bootstrap as measurements.
MIN_MEASURABLE_SHIFT = 1e-6

# The corruption permutes the chunks outside the preserved window, so it needs
# at least this many of them: a permutation of one chunk is the identity, and
# of two it is the identity half the time.
#
# This constrains large radii. With 16 chunks and a mid-clip target, a radius
# of 8 preserves the entire clip and shuffles nothing, so the shift is zero by
# construction, and any contrast with that zero in its numerator reports a
# perfect result for every encoder. Radii [0, 1, 2, 4, 8] are therefore
# degenerate at their largest radius; [0, 1, 2, 3, 4] leaves at least 7 chunks
# shuffled for every target.
MIN_SHUFFLED_CHUNKS = 2


def get_window_indices(t0: int, w: int, num_chunks: int = 16) -> Tuple[List[int], List[int]]:
    """Preserved (within radius *w* of *t0*) and corrupted chunk indices."""
    preserved, outside = [], []
    for t in range(num_chunks):
        (preserved if abs(t - t0) <= w else outside).append(t)
    return preserved, outside


def min_shuffled_chunks(w: int, num_chunks: int) -> int:
    """Fewest chunks the corruption shuffles at radius *w*, over all targets.

    The minimum is used because a radius that is informative for an edge target
    can shuffle nothing for a mid-clip one, and the suite averages over both.
    """
    return min(len(get_window_indices(t0, w, num_chunks)[1])
               for t0 in range(num_chunks))


def validate_window_sizes(window_sizes: Sequence[int], num_chunks: int) -> None:
    """Refuse radii at which the corruption cannot corrupt.

    The function raises rather than dropping the offending radius, because the
    radii define the locality contrast and changing them would change the
    meaning of the reported metric.
    """
    degenerate = {
        w: min_shuffled_chunks(w, num_chunks)
        for w in window_sizes
        if min_shuffled_chunks(w, num_chunks) < MIN_SHUFFLED_CHUNKS
    }
    if degenerate:
        detail = ", ".join(f"w={w} shuffles as few as {n} chunk(s)"
                           for w, n in sorted(degenerate.items()))
        raise ValueError(
            f"suite_a.window_sizes {tuple(window_sizes)} is degenerate over "
            f"{num_chunks} chunks: {detail}. At such a radius the preserved "
            "window covers the clip, so the shift is zero by construction and "
            "any contrast using it reports a perfect result for every encoder. "
            f"Keep every radius below {num_chunks // 2 - 1} — for 16 chunks, "
            "[0, 1, 2, 3, 4]."
        )


def edge_distance(t: int, num_chunks: int) -> int:
    """Chunks between *t* and the nearer end of the clip."""
    return min(t, num_chunks - 1 - t)


def select_control_chunk(
    t0: int,
    phase_chunks: Sequence[int],
    num_chunks: int,
    exclusion_radius: int = PHASE_EXCLUSION_RADIUS,
) -> Tuple[int, bool]:
    """A non-phase chunk matched to *t0*'s distance from the clip edge.

    The mirror ``num_chunks-1-t0`` is preferred: it has, at every radius, exactly
    the same number of preserved and corrupted chunks as ``t0``, so the control
    differs from the target only in phase content, as far as the corruption is
    concerned.

    When the mirror falls on or next to a phase chunk it cannot serve as a
    non-phase control, so the search widens to the candidate whose edge distance
    is closest to ``t0``'s, ties broken by distance from the mirror and then by
    index for determinism.

    Returns:
        ``(chunk, exact_match)`` where *exact_match* is whether the chosen chunk
        kept ``t0``'s edge distance.
    """
    def is_phase(c: int) -> bool:
        return any(abs(c - p) <= exclusion_radius for p in phase_chunks)

    target_edge = edge_distance(t0, num_chunks)
    mirror = num_chunks - 1 - t0

    if not is_phase(mirror):
        return mirror, edge_distance(mirror, num_chunks) == target_edge

    candidates = [c for c in range(num_chunks) if not is_phase(c)]
    if not candidates:
        # Every chunk is within the exclusion radius of ED or ES. Nothing can
        # serve as a control; the caller drops the contrast for this study.
        return -1, False

    best = min(
        candidates,
        key=lambda c: (abs(edge_distance(c, num_chunks) - target_edge),
                       abs(c - mirror), c),
    )
    return best, edge_distance(best, num_chunks) == target_edge


def make_corrupted_clip_shuffle(
    x: torch.Tensor,
    t0: int,
    w: int,
    seed: int,
    frames_per_chunk: int = 2,
) -> torch.Tensor:
    """Shuffle the chunks outside the preserved window, leaving frames intact.

    Args:
        x: (B, C, T_frames, H, W) input clip.
        t0: Target chunk index.
        w: Preservation radius.
        seed: Corruption seed, so a condition is reproducible.
        frames_per_chunk: Frames per temporal chunk.
    """
    B, C, T_frames, H, W = x.shape
    num_chunks = T_frames // frames_per_chunk

    preserved, outside = get_window_indices(t0, w, num_chunks)
    if not outside:
        return x.clone()

    rng = np.random.RandomState(seed)
    outside_perm = rng.permutation(outside).tolist()

    # destination chunk -> source chunk
    chunk_mapping = {t: t for t in preserved}
    for i, t in enumerate(outside):
        chunk_mapping[t] = outside_perm[i]

    x_corrupted = torch.empty_like(x)
    for dst in range(num_chunks):
        src = chunk_mapping[dst]
        d0, s0 = dst * frames_per_chunk, src * frames_per_chunk
        x_corrupted[:, :, d0:d0 + frames_per_chunk] = x[:, :, s0:s0 + frames_per_chunk]
    return x_corrupted


def compute_token_cosine_shift(
    tokens_orig: torch.Tensor,
    tokens_corrupt: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean per-token cosine distance between two (B, S, D) token blocks.

    Clamped at zero. Cosine distance cannot be negative, so a negative value is
    round-off on a similarity that is numerically 1. Unclamped, these round-off
    signs would propagate into the contrast ratios and could place a
    dimensionless quantity outside [-1, 1].
    """
    orig_norm = F.normalize(tokens_orig, p=2, dim=-1, eps=eps)
    corr_norm = F.normalize(tokens_corrupt, p=2, dim=-1, eps=eps)
    per_token_cosine = (orig_norm * corr_norm).sum(dim=-1)  # (B, S)
    return (1 - per_token_cosine).clamp_min(0.0).mean(dim=1)  # (B,)


def _safe_ratio(numer: float, denom: float,
                eps: float = MIN_MEASURABLE_SHIFT) -> float:
    """Ratio guarded against a denominator below the measurement floor.

    A denominator under *eps* means the encoder barely responds to context, so
    the contrast is undefined rather than large. Returning 0 indicates no
    measurable structure and keeps NaN, inf and out-of-range ratios out of the
    bootstrap.
    """
    return float(numer / denom) if denom > eps else 0.0


@torch.no_grad()
def run_suite_a(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    model_cfg: Dict[str, Any],
    window_sizes: Tuple[int, ...] = (0, 1, 2, 4, 8),
    n_corruptions: int = 5,
    target_selection: str = "phase_vs_control",
    global_offset: int = 0,
    micro_batch: int = 16,
) -> Dict[str, np.ndarray]:
    """Run the Context Sensitivity Probe on a batch, one value per study.

    Each study contributes exactly one value per metric: shifts are averaged over
    that study's corruption seeds, then over its target chunks. Averaging within
    a study first is necessary: a study contributes one or two phase targets
    depending on whether ED and ES fall in the same chunk, so pooling
    target-level values would weight studies by the separation of their phases.

    Args:
        model: Frozen encoder, forward returning (B, N, D).
        batch: Dict with ``video``, ``ED_chunk``, ``ES_chunk``.
        model_cfg: Needs ``t_chunks``, ``tokens_per_chunk``, ``frames_per_chunk``.
        window_sizes: Preservation radii. At least two are required for the
            locality contrast; the smallest and largest define it.
        n_corruptions: Corruption seeds per condition.
        target_selection: ``phase_vs_control`` (default) probes ED and ES against
            position-matched non-phase controls and yields both contrasts. The
            legacy values ``ED``, ``ES``, ``random`` and ``mixed`` probe a single
            target family and yield levels only, with no specificity contrast.
        global_offset: Index of this batch's first study within the split, so
            corruption seeds stay distinct across batches. Leaving it at the
            default makes every batch reuse the same seeds.
        micro_batch: Corrupted clips forwarded at once. Trades memory for speed
            and does not affect the result.

    Returns:
        Dict of (B,) float arrays. Always ``csp_w{w}`` per radius, ``csp_auc``,
        ``csp_decay``, ``csp_decay_frac`` and ``csp_local_frac``. Under
        ``phase_vs_control`` also
        ``csp_ctrl_w{w}``, ``csp_ctrl_auc``, ``csp_spec_auc``, ``csp_spec_frac``
        and ``csp_ctrl_edge_match``.
    """
    device = next(model.parameters()).device
    x = batch["video"].to(device)
    ed_chunks = batch["ED_chunk"]
    es_chunks = batch["ES_chunk"]

    B = x.shape[0]
    t_chunks = model_cfg.get("t_chunks", 16)
    tokens_per_chunk = model_cfg.get("tokens_per_chunk", 196)
    frames_per_chunk = model_cfg.get("frames_per_chunk", 2)

    window_sizes = tuple(window_sizes)
    if len(window_sizes) < 2:
        raise ValueError(
            f"Suite A needs at least two window sizes to measure locality; got "
            f"{window_sizes}. The locality contrast is shift(w_min) - shift(w_max)."
        )
    validate_window_sizes(window_sizes, t_chunks)
    w_min, w_max = min(window_sizes), max(window_sizes)
    contrastive = target_selection == "phase_vs_control"

    results: Dict[str, np.ndarray] = {
        f"csp_w{w}": np.zeros(B, dtype=float) for w in window_sizes
    }
    results["csp_decay"] = np.zeros(B, dtype=float)
    results["csp_decay_frac"] = np.zeros(B, dtype=float)
    results["csp_local_frac"] = np.zeros(B, dtype=float)
    if contrastive:
        results.update({f"csp_ctrl_w{w}": np.zeros(B, dtype=float) for w in window_sizes})
        results["csp_spec_auc"] = np.zeros(B, dtype=float)
        results["csp_spec_frac"] = np.zeros(B, dtype=float)
        results["csp_ctrl_edge_match"] = np.zeros(B, dtype=float)

    for b in range(B):
        x_b = x[b:b + 1]
        ed_chunk = int(ed_chunks[b].item())
        es_chunk = int(es_chunks[b].item())
        study_idx = global_offset + b

        # Sorted and de-duplicated so the target list cannot depend on set
        # iteration order.
        if target_selection == "ED":
            phase_targets = [ed_chunk]
        elif target_selection == "ES":
            phase_targets = [es_chunk]
        elif target_selection == "random":
            phase_targets = [int(np.random.RandomState(study_idx).randint(0, t_chunks))]
        elif target_selection == "mixed":
            phase_targets = sorted({ed_chunk, es_chunk, t_chunks // 2})
        elif contrastive:
            phase_targets = sorted({ed_chunk, es_chunk})
        else:
            raise ValueError(f"Unknown target_selection: {target_selection!r}")

        control_targets: List[int] = []
        edge_matches: List[bool] = []
        if contrastive:
            for t0 in phase_targets:
                ctrl, exact = select_control_chunk(
                    t0, (ed_chunk, es_chunk), t_chunks
                )
                if ctrl >= 0:
                    control_targets.append(ctrl)
                    edge_matches.append(exact)

        # The uncorrupted representation does not depend on the target chunk, so
        # it is computed once per study and indexed per target.
        tokens_orig = reshape_tokens(model(x_b), t_chunks, tokens_per_chunk)  # (1,T,S,D)

        # Build every corrupted clip this study needs, then forward them in
        # micro-batches, instead of more than 100 single-sample forward passes per
        # study.
        clips, keys = [], []
        for t0 in list(phase_targets) + control_targets:
            for w in window_sizes:
                for k in range(n_corruptions):
                    seed = study_idx * 100000 + t0 * 1000 + w * 10 + k
                    clips.append(make_corrupted_clip_shuffle(
                        x_b, t0=t0, w=w, seed=seed,
                        frames_per_chunk=frames_per_chunk,
                    ))
                    keys.append((t0, w))

        shifts_by_key: Dict[Tuple[int, int], List[float]] = {}
        for start in range(0, len(clips), micro_batch):
            stop = min(start + micro_batch, len(clips))
            stacked = torch.cat(clips[start:stop], dim=0)  # (m, C, T, H, W)
            tokens_corrupt = reshape_tokens(model(stacked), t_chunks, tokens_per_chunk)
            for offset in range(stop - start):
                t0, w = keys[start + offset]
                shift = compute_token_cosine_shift(
                    tokens_orig[:, t0, :, :],
                    tokens_corrupt[offset:offset + 1, t0, :, :],
                )
                shifts_by_key.setdefault((t0, w), []).append(shift.item())

        def mean_over(targets: Sequence[int], w: int) -> float:
            """Average corruption seeds within a target, then targets."""
            per_target = [float(np.mean(shifts_by_key[(t0, w)])) for t0 in targets]
            return float(np.mean(per_target)) if per_target else 0.0

        def mean_per_shuffled_chunk(targets: Sequence[int], w: int) -> float:
            """As :func:`mean_over`, divided by the chunks actually shuffled.

            The count depends on the target's position, so it is applied per
            target before averaging rather than to the average.
            """
            per_target = []
            for t0 in targets:
                n_shuffled = len(get_window_indices(t0, w, t_chunks)[1])
                if n_shuffled == 0:
                    continue
                per_target.append(float(np.mean(shifts_by_key[(t0, w)])) / n_shuffled)
            return float(np.mean(per_target)) if per_target else 0.0

        for w in window_sizes:
            results[f"csp_w{w}"][b] = mean_over(phase_targets, w)
            if contrastive:
                results[f"csp_ctrl_w{w}"][b] = mean_over(control_targets, w)

        # ── Locality: is the influence concentrated near the target? ──
        near, far = results[f"csp_w{w_min}"][b], results[f"csp_w{w_max}"][b]
        results["csp_decay"][b] = near - far
        results["csp_decay_frac"][b] = _safe_ratio(near - far, near)

        # Guarded on the raw shift, not on the per-chunk value: dividing by the
        # shuffled-chunk count scales the denominator down by up to t_chunks, so
        # applying the raw floor here would reject real effects.
        near_pc = mean_per_shuffled_chunk(phase_targets, w_min)
        far_pc = mean_per_shuffled_chunk(phase_targets, w_max)
        results["csp_local_frac"][b] = (
            _safe_ratio(near_pc - far_pc, near_pc, eps=0.0)
            if near > MIN_MEASURABLE_SHIFT else 0.0
        )

        # ── Specificity: is context dependence concentrated at phase chunks? ──
        if contrastive:
            phase_auc = float(sum(results[f"csp_w{w}"][b] for w in window_sizes))
            ctrl_auc = float(sum(results[f"csp_ctrl_w{w}"][b] for w in window_sizes))
            results["csp_spec_auc"][b] = phase_auc - ctrl_auc
            results["csp_spec_frac"][b] = _safe_ratio(
                phase_auc - ctrl_auc, phase_auc + ctrl_auc
            )
            results["csp_ctrl_edge_match"][b] = (
                float(np.mean(edge_matches)) if edge_matches else 0.0
            )

    # Reported as the level behind the contrasts. It is not a quality score;
    # see the module docstring.
    results["csp_auc"] = np.sum([results[f"csp_w{w}"] for w in window_sizes], axis=0)
    if contrastive:
        results["csp_ctrl_auc"] = np.sum(
            [results[f"csp_ctrl_w{w}"] for w in window_sizes], axis=0
        )
    return results


# ── Registry adapter ──────────────────────────────────────────────────────

def _probe(model, loader, ctx) -> "list":
    """Suite A over live clips. Fits nothing, so seed-invariant when loaded."""
    from collections import defaultdict

    from tqdm import tqdm

    from .registry import SuiteOutput

    a_cfg = ctx.block("suite_a")
    window_sizes = tuple(a_cfg.get("window_sizes", [0, 1, 2, 4, 8]))
    collected: Dict[str, List[float]] = defaultdict(list)
    stems: List[str] = []
    offset = 0
    for batch in tqdm(loader, desc=f"{ctx.enc_id} s{ctx.seed} Suite A", leave=False):
        out = run_suite_a(
            model=model, batch=batch, model_cfg=ctx.model_cfg,
            window_sizes=window_sizes,
            n_corruptions=a_cfg.get("n_corruptions", 5),
            target_selection=a_cfg.get("target_selection", "mixed"),
            global_offset=offset,
            micro_batch=a_cfg.get("micro_batch", 16),
        )
        for key, values in out.items():
            collected[key].extend(values.tolist())
        stems.extend(batch["stem"])
        offset += len(batch["stem"])
    return [SuiteOutput(head="", per_sample=dict(collected), stems=stems)]
