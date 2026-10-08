"""Do the model's candidate cardiac cycles contain the traced ED/ES pair?

The fine-tuned model is supervised on two volumes per study and never on a frame
index, so where it places end-diastole and end-systole is an unsupervised
by-product. ``scripts/eval_temporal_localisation.py`` measures that as a distance
from the argmax and argmin of the latent volume curve. This script asks the
sharper question: decompose the curve into its descending limbs, enumerate each
as a candidate ``(ED, ES)`` pair, and record *how* the traced pair was recovered
-- by the top-ranked candidate, by a lower-ranked one, a whole beat away, half of
it, or not at all.

That distinction exists because of the window geometry. A 32-frame window at
stride 4 spans 124 original frames, several beats, so the curve legitimately
holds several systolic limbs and the annotator traced one. A single argmax/argmin
readout cannot express "found a real cycle, one beat over", and charges it as a
localisation error.

What makes the number reportable
--------------------------------
A match rate over an enumerated candidate set rises for free with the size of
that set, so the rate alone says nothing. Four things are therefore computed
beside it, and the summary is not interpretable without them:

  candidate counts   the per-study number of candidates, and the match rate
                     stratified by it.
  three nulls        a uniform combinatorial reference; a label permutation
                     within (window mode, stride) strata, which is the strict
                     one because it preserves the positional prior in the
                     annotations; and a circular shift of the curve, which
                     preserves curve shape statistics while destroying phase.
  a prominence sweep every match class recomputed across the grid of the two
                     free parameters of the derivation, so the headline can be
                     seen not to be a threshold artefact.
  an annotation-free corroboration  the EF implied by the top-ranked pair,
                     correlated with true EF. Real limbs track EF; artefacts do
                     not. This uses no frame annotation at all.

Split discipline
----------------
The probe candidate tables ship with TRAIN and VAL rows only, and probe-VAL is
the set the encoder was *selected* on using ED/ES chunk position as the
criterion. A match rate there is circular. Build a TEST table with the same
window rule for the headline:

    python scripts/build_probe_dataset.py \
      --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
      --filelist        data/echonet_dynamic/FileList.csv \
      --out_dir         data/echonet_dynamic \
      --prefix          cycle_candidates_test \
      --splits TEST --split_mode none

Running on TRAIN or VAL rows needs ``--allow_seen_data``, which stamps
``seen_data: true`` into the metrics and provenance. It is for the ceiling
number and for fixing the prominence thresholds, never for the headline.

Outputs
-------
    study_matches.csv           one row per study: match class per tolerance
    cycle_pairs.csv             one row per candidate pair
    cycle_curves.npz            per study the decoded curve and its window, so
                                the nulls and the sweep can be recomputed with
                                no GPU and no model
    nulls.json                  the three nulls with p-values and bootstrap CIs
    prominence_sensitivity.csv  match classes across the threshold grid
    metrics.json                cohort summary
    run_provenance.json         hashes, split isolation, effective config

Interpretation limits
---------------------
  - One chunk is two sampled frames, so ``tubelet_t * stride`` original frames.
    At stride 4 a tolerance of one chunk is eight original frames. Nothing here
    resolves finer than a chunk.
  - The relaxed candidate table's own labels carry up to two frames of error,
    which is up to one chunk, so on that table only the zero-tolerance column
    sits above the label noise floor.
  - The curve is the model's latent volume-time representation, not its pooled
    EDV/ESV prediction. A pair's implied EF is not the reported EF.
  - This is a post-hoc measurement. It changes no prediction and selects nothing.

Example
-------
    python scripts/eval_cycle_pairs.py \
      --candidates data/echonet_dynamic/cycle_candidates_test.csv \
      --ckpt     outputs/.../phase2/checkpoints/<run>/best_finetune.pt \
      --norms    outputs/.../phase2/checkpoints/<run>/norms.pt \
      --npz_dir  data/echonet_dynamic_npz \
      --manifest manifests/echonet_labelled.csv \
      --labels_csv data/echonet_dynamic/echonet_ed_es_with_filelist.csv \
      --out_dir  outputs/paper/cycle_pairs/test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import load_manifest, sha256_file  # noqa: E402
from echoverse_mae.inference.cycles import (  # noqa: E402
    MATCH_CLASSES,
    classify_match,
    combinatorial_null,
    decompose,
)
from echoverse_mae.inference.forward import forward_windows, load_clip  # noqa: E402
from echoverse_mae.inference.windows import frame_to_tubelet  # noqa: E402
from echoverse_mae.models.loading import load_curve_mil_model  # noqa: E402
from echoverse_mae.utils.normalization import ZScoreNorm  # noqa: E402
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402
from echoverse_mae.utils.seed import set_global_seed  # noqa: E402

L = 32
TUBELET_T = 2
N_CHUNKS = L // TUBELET_T
HIT_CLASSES = ("solid", "derived")

#: Both candidate statistics get their own null, because they are different
#: claims. ``solid_rate`` is "the top-ranked limb is the traced pair" and
#: ``hit_rate`` is "some enumerated limb is". Quoting one against the other's
#: null overstates the case, since admitting k candidates raises the hit-rate
#: null well above the rank-1 null.
NULLED_STATISTICS: Dict[str, Tuple[str, ...]] = {
    "solid_rate": ("solid",),
    "hit_rate": HIT_CLASSES,
}


# --------------------------------------------------------------------------
# Candidate rows
# --------------------------------------------------------------------------

def candidate_window(start_idx: int, stride: int) -> List[int]:
    """The deterministic window a candidate row names."""
    return [int(start_idx) + i * int(stride) for i in range(L)]


def check_row_geometry(row: Any, indices: Sequence[int]) -> Optional[str]:
    """Re-derive a candidate row's own geometry, or say why it does not hold.

    The table was written by ``build_probe_dataset.py`` under this repo's
    sampler. Recomputing the window from ``start_idx`` and ``stride`` and
    checking that it still lands where the row says it does catches a table
    built under a different sampler, which would otherwise show up as a
    mysterious loss of match rate rather than as an error.
    """
    if int(indices[-1]) != int(row.end_idx):
        return f"end_idx {row.end_idx} != start_idx + 31*stride ({indices[-1]})"
    for label, position, frame, recorded in (
        ("ED", int(row.ED_t), int(row.EDFrame), int(row.ED_match_err)),
        ("ES", int(row.ES_t), int(row.ESFrame), int(row.ES_match_err)),
    ):
        if not 0 <= position < L:
            return f"{label}_t {position} outside the 32-frame window"
        offset = abs(int(indices[position]) - frame)
        if offset != recorded:
            return (f"{label} sampled frame {indices[position]} is {offset} from the "
                    f"traced frame {frame}, but the row records {recorded}")
    for label, position, chunk in (("ED", int(row.ED_t), int(row.ED_chunk)),
                                   ("ES", int(row.ES_t), int(row.ES_chunk))):
        if position // TUBELET_T != chunk:
            return f"{label}_chunk {chunk} != {label}_t // {TUBELET_T}"
    return None


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------

def collect_curves(candidates: pd.DataFrame, args: argparse.Namespace,
                   device: torch.device) -> Tuple[Dict[str, np.ndarray],
                                                  Dict[str, Dict[str, Any]],
                                                  List[Tuple[str, str]]]:
    """Decoded volume curves for every candidate row, by running the model."""
    model = load_curve_mil_model(args.ckpt, device)
    model.eval()
    norms = torch.load(args.norms, map_location="cpu")
    if "vol_norm" not in norms:
        raise SystemExit(f"{args.norms.name} has no 'vol_norm'; this needs the MIL norms.")
    vol_norm = ZScoreNorm(**norms["vol_norm"])

    curves: Dict[str, np.ndarray] = {}
    extras: Dict[str, Dict[str, Any]] = {}
    skipped: List[Tuple[str, str]] = []
    pending: List[Tuple[Any, List[int], np.ndarray]] = []

    def flush() -> None:
        if not pending:
            return
        outputs = forward_windows(model, [clip for _, _, clip in pending], device,
                                  batch_size=len(pending),
                                  keys=("v_q", "edv_q", "esv_q"))
        for (row, indices, _), out in zip(pending, outputs):
            stem = str(row.stem)
            curve_q = np.asarray(vol_norm.decode(out["v_q"]), dtype=np.float32)
            if curve_q.shape != (curve_q.shape[0], N_CHUNKS):
                raise SystemExit(f"expected a (quantiles, {N_CHUNKS}) curve, "
                                 f"got {curve_q.shape}")
            curves[stem] = curve_q
            extras[stem] = {
                "indices": np.asarray(indices, dtype=np.int32),
                "edv_pooled_ml": float(vol_norm.decode(out["edv_q"])[args.median_q_idx]),
                "esv_pooled_ml": float(vol_norm.decode(out["esv_q"])[args.median_q_idx]),
            }
        pending.clear()

    total = len(candidates)
    for n, row in enumerate(candidates.itertuples(index=False), start=1):
        stem = str(row.stem)
        indices = candidate_window(row.start_idx, row.stride)
        problem = check_row_geometry(row, indices)
        if problem:
            skipped.append((stem, problem))
            continue
        npz_path = args.npz_dir / f"{stem}.npz"
        if not npz_path.exists():
            skipped.append((stem, "no npz"))
            continue
        try:
            video = load_clip(npz_path)
        except Exception as exc:  # one corrupt clip must not end the run
            skipped.append((stem, f"load failed: {exc}"))
            continue
        if indices[-1] >= video.shape[0]:
            skipped.append((stem, f"window ends at frame {indices[-1]} but the clip "
                                  f"has {video.shape[0]}"))
            continue

        pending.append((row, indices, video[indices]))
        if len(pending) >= args.batch_size:
            flush()
        if n % 200 == 0 or n == total:
            flush()
            print(f"  {n}/{total} studies")
    flush()
    return curves, extras, skipped


def load_exported_curves(args: argparse.Namespace,
                         candidates: pd.DataFrame) -> Tuple[Dict[str, np.ndarray],
                                                            Dict[str, Dict[str, Any]],
                                                            List[Tuple[str, str]]]:
    """Reuse curves already exported by eval_temporal_localisation.py.

    That script writes the decoded curve and the sampled frame indices per study
    and protocol, so the same decomposition can be applied to the deployed
    entropy-ranked window with no second inference pass and no GPU. Chunk labels
    are then derived here from the traced frames by nearest tubelet, and the
    residual of that mapping is recorded per study.
    """
    archive = np.load(args.curves_npz)
    protocol = args.curves_protocol
    curves: Dict[str, np.ndarray] = {}
    extras: Dict[str, Dict[str, Any]] = {}
    skipped: List[Tuple[str, str]] = []

    for row in candidates.itertuples(index=False):
        stem = str(row.stem)
        keys = (f"{stem}/{protocol}/v_ml", f"{stem}/{protocol}/indices")
        if any(key not in archive for key in keys):
            skipped.append((stem, f"not in {args.curves_npz.name} under {protocol}"))
            continue
        indices = [int(i) for i in archive[keys[1]]]
        ed_chunk, ed_residual = frame_to_tubelet(int(row.EDFrame), indices, TUBELET_T)
        es_chunk, es_residual = frame_to_tubelet(int(row.ESFrame), indices, TUBELET_T)
        curves[stem] = np.asarray(archive[keys[0]], dtype=np.float32)
        extras[stem] = {
            "indices": np.asarray(indices, dtype=np.int32),
            "ed_chunk_override": ed_chunk,
            "es_chunk_override": es_chunk,
            "ed_map_residual_frames": ed_residual,
            "es_map_residual_frames": es_residual,
            "edv_pooled_ml": float("nan"),
            "esv_pooled_ml": float("nan"),
        }
    return curves, extras, skipped


# --------------------------------------------------------------------------
# Per-study records
# --------------------------------------------------------------------------

def period_bounds(stride: int, fps: float, hr_lo: float,
                  hr_hi: float) -> Tuple[float, float]:
    """Plausible beat length in chunks, from frame rate and sampling stride.

    A beat at ``hr`` bpm lasts ``60 * fps / hr`` original frames, and one chunk
    is ``tubelet_t * stride`` of them. Outside this band a peak-to-peak spacing
    is ripple being read as a beat -- the unrestricted estimator produced
    "periods" of 2 to 3 chunks on real curves, which is 125 to 190 bpm.
    """
    frames_per_chunk = TUBELET_T * max(int(stride), 1)
    return (60.0 * fps / (hr_hi * frames_per_chunk),
            60.0 * fps / (hr_lo * frames_per_chunk))


def study_record(row: Any, curve_q: np.ndarray, extra: Dict[str, Any],
                 args: argparse.Namespace,
                 bounds: Optional[Tuple[float, float]] = None,
                 ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """One study's match classes, plus a row per candidate pair."""
    curve = curve_q[args.median_q_idx]
    ed_chunk = int(extra.get("ed_chunk_override", row.ED_chunk))
    es_chunk = int(extra.get("es_chunk_override", row.ES_chunk))

    result = decompose(curve, args.min_prominence_ml, args.min_prominence_frac,
                       rank_by=args.rank_by, period_bounds=bounds)

    record: Dict[str, Any] = {
        "stem": str(row.stem),
        "echonet_split": getattr(row, "echonet_split", ""),
        "K_mode": getattr(row, "K_mode", ""),
        "stride": int(getattr(row, "stride", 0)),
        "start_idx": int(getattr(row, "start_idx", -1)),
        "NumFrames": int(getattr(row, "NumFrames", -1)),
        "ed_chunk_label": ed_chunk,
        "es_chunk_label": es_chunk,
        "ed_match_err_frames": int(getattr(row, "ED_match_err", 0)),
        "es_match_err_frames": int(getattr(row, "ES_match_err", 0)),
        # An annotated pair with ED at or after ES cannot match a descending
        # limb. Kept in the denominator; reported separately.
        "label_ed_before_es": bool(ed_chunk < es_chunk),
        "n_extrema": len(result.extrema),
        "n_candidates": len(result.pairs),
        "n_boundary_candidates": sum(1 for p in result.pairs if p.boundary_anchored),
        "period_chunks": result.period.chunks,
        "period_intervals": result.period.n_intervals,
        "period_cv": result.period.cv,
        "period_admissible": result.period.admissible,
        "period_reason": result.period.reason,
        "period_bounds_chunks": (None if bounds is None
                                 else f"{bounds[0]:.2f}-{bounds[1]:.2f}"),
        "curve_range_ml": result.curve_range,
        "selector_ed_chunk": int(np.argmax(curve)),
        "selector_es_chunk": int(np.argmin(curve)),
        "selector_pair_is_limb": result.selector_pair_is_limb,
        "selector_pair_rank": (None if result.selector_pair_index is None
                               else result.selector_pair_index + 1),
        "edv_pooled_ml": extra["edv_pooled_ml"],
        "esv_pooled_ml": extra["esv_pooled_ml"],
    }
    for key in ("ed_map_residual_frames", "es_map_residual_frames"):
        if key in extra:
            record[key] = extra[key]

    if result.pairs:
        top = result.pairs[0]
        record.update({
            "rank1_ed_chunk": top.ed_chunk,
            "rank1_es_chunk": top.es_chunk,
            "rank1_amplitude_ml": top.amplitude,
            "rank1_boundary_anchored": top.boundary_anchored,
            "rank1_ef_latent": (100.0 * top.amplitude / top.ed_value
                                if top.ed_value > 0 else np.nan),
        })

    # The deployed readout, scored the old way, so the two are comparable.
    for tolerance in args.tolerances:
        record[f"selector_hit_tol{tolerance}"] = bool(
            abs(record["selector_ed_chunk"] - ed_chunk) <= tolerance
            and abs(record["selector_es_chunk"] - es_chunk) <= tolerance
        )

    for tolerance in args.tolerances:
        for suffix, allow_boundary in (("", True), ("_noboundary", False)):
            match = classify_match(result, ed_chunk, es_chunk, tolerance,
                                   allow_boundary=allow_boundary)
            prefix = f"tol{tolerance}{suffix}"
            record[f"{prefix}_class"] = match["match_class"]
            record[f"{prefix}_rank"] = match["match_rank"]
            record[f"{prefix}_beat_offset"] = match["beat_offset"]
            if not suffix:
                record[f"{prefix}_ed_delta"] = match["ed_delta"]
                record[f"{prefix}_es_delta"] = match["es_delta"]
                record[f"{prefix}_matched_event"] = match["matched_event"]
        record[f"tol{tolerance}_combinatorial_null"] = combinatorial_null(
            N_CHUNKS, ed_chunk, es_chunk, tolerance, len(result.pairs)
        )

    # Do the extrema sit still across the predicted quantiles? If the curve's
    # turning points move with the quantile, the localisation is not a property
    # of the study.
    arg_max = [int(np.argmax(curve_q[q])) for q in range(curve_q.shape[0])]
    arg_min = [int(np.argmin(curve_q[q])) for q in range(curve_q.shape[0])]
    record["quantile_ed_spread_chunks"] = max(arg_max) - min(arg_max)
    record["quantile_es_spread_chunks"] = max(arg_min) - min(arg_min)

    pair_rows = [
        {
            "stem": str(row.stem),
            "rank": rank,
            "ed_chunk": pair.ed_chunk,
            "es_chunk": pair.es_chunk,
            "ed_value_ml": pair.ed_value,
            "es_value_ml": pair.es_value,
            "amplitude_ml": pair.amplitude,
            "ed_prominence_ml": pair.ed_prominence,
            "es_prominence_ml": pair.es_prominence,
            "boundary_anchored": pair.boundary_anchored,
            "ed_chunk_label": ed_chunk,
            "es_chunk_label": es_chunk,
            "ed_delta": pair.ed_chunk - ed_chunk,
            "es_delta": pair.es_chunk - es_chunk,
        }
        for rank, pair in enumerate(result.pairs, start=1)
    ]
    return record, pair_rows


# --------------------------------------------------------------------------
# Nulls and intervals
# --------------------------------------------------------------------------

def json_ready(value: Any) -> Any:
    """Recursively replace non-finite floats with null.

    An empty stratum gives a NaN rate, and a NaN in a metrics file is both
    invalid JSON and easy to mistake for zero downstream. ``null`` says "this
    was not measured", which is what it means.
    """
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _rate(classes: Sequence[str], wanted: Sequence[str] = HIT_CLASSES) -> float:
    if not len(classes):
        return float("nan")
    return float(np.mean([c in wanted for c in classes]))


def bootstrap_ci(values: np.ndarray, draws: int, rng: np.random.Generator,
                 alpha: float = 0.05) -> Dict[str, float]:
    """Percentile interval over a study-level resample."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lo": float(np.quantile(means, alpha / 2)),
        "hi": float(np.quantile(means, 1 - alpha / 2)),
    }


def permutation_null(records: pd.DataFrame, decompositions: Dict[str, Any],
                     tolerance: int, draws: int,
                     rng: np.random.Generator) -> Dict[str, Any]:
    """Match rate when each study is scored against another study's label.

    Labels are permuted *within* strata of (window mode, stride), so the
    positional prior in the annotations survives the permutation. That is the
    point: annotated ED clusters near the window start and near chunk 8, and a
    model that merely shares that bias would beat a uniform null while carrying
    no phase information. It cannot beat this one.

    Singleton strata cannot be permuted and are excluded from the null; their
    count is reported so the two denominators can be compared.
    """
    strata = records.groupby(["K_mode", "stride"], sort=True).indices
    usable = {key: index for key, index in strata.items() if len(index) > 1}
    excluded = int(len(records) - sum(len(index) for index in usable.values()))
    stems = records["stem"].to_numpy()
    labels = records[["ed_chunk_label", "es_chunk_label"]].to_numpy(dtype=int)

    rates: Dict[str, List[float]] = {name: [] for name in NULLED_STATISTICS}
    for _ in range(draws):
        classes: List[str] = []
        for index in usable.values():
            order = rng.permutation(len(index))
            # Rotate any fixed point onto its neighbour: a study scored against
            # its own label is not a null draw.
            fixed = np.flatnonzero(order == np.arange(len(index)))
            for position in fixed:
                other = (position + 1) % len(index)
                order[position], order[other] = order[other], order[position]
            for position, source in zip(index, order):
                ed_chunk, es_chunk = labels[index[source]]
                classes.append(classify_match(
                    decompositions[stems[position]], int(ed_chunk), int(es_chunk),
                    tolerance)["match_class"])
        for name, wanted in NULLED_STATISTICS.items():
            rates[name].append(_rate(classes, wanted))
    return {"draws": draws, "n_excluded_singleton_strata": excluded,
            "rates": {name: np.asarray(values, dtype=float)
                      for name, values in rates.items()}}


def circular_shift_null(records: pd.DataFrame, curves: Dict[str, np.ndarray],
                        args: argparse.Namespace, tolerance: int, draws: int,
                        rng: np.random.Generator,
                        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
                        ) -> Dict[str, Any]:
    """Match rate when each curve is rolled by a random non-zero offset.

    Keeps every shape statistic of the curve -- amplitude, number of limbs,
    prominences -- and destroys only its alignment to the clip. A match rate
    that survives this is a match rate earned by curve shape alone.

    The roll introduces a discontinuity at the wrap point, which can manufacture
    a turning point the curve did not have. This null therefore carries slightly
    more candidates than the curves it is drawn from, which over-states the
    chance level rather than under-stating it.
    """
    rates: Dict[str, List[float]] = {name: [] for name in NULLED_STATISTICS}
    for _ in range(draws):
        classes: List[str] = []
        for row in records.itertuples(index=False):
            curve = curves[row.stem][args.median_q_idx]
            offset = int(rng.integers(1, N_CHUNKS))
            shifted = decompose(np.roll(curve, offset), args.min_prominence_ml,
                                args.min_prominence_frac, rank_by=args.rank_by,
                                period_bounds=(bounds or {}).get(row.stem))
            classes.append(classify_match(
                shifted, int(row.ed_chunk_label), int(row.es_chunk_label),
                tolerance)["match_class"])
        for name, wanted in NULLED_STATISTICS.items():
            rates[name].append(_rate(classes, wanted))
    return {"draws": draws, "rates": {name: np.asarray(values, dtype=float)
                                      for name, values in rates.items()}}


def _null_summary(observed: float, rates: np.ndarray) -> Dict[str, float]:
    """Null mean, upper tail and a one-sided empirical p-value."""
    rates = np.asarray(rates, dtype=float)
    if not len(rates):
        return {}
    exceed = int(np.sum(rates >= observed))
    return {
        "null_mean": float(rates.mean()),
        "null_p95": float(np.quantile(rates, 0.95)),
        "null_max": float(rates.max()),
        "observed_minus_null": float(observed - rates.mean()),
        "p_value": float((1 + exceed) / (len(rates) + 1)),
    }


def prominence_sweep(candidates: pd.DataFrame, curves: Dict[str, np.ndarray],
                     extras: Dict[str, Dict[str, Any]],
                     args: argparse.Namespace,
                     bounds: Optional[Dict[str, Tuple[float, float]]] = None,
                     ) -> pd.DataFrame:
    """Every match class recomputed over the grid of the two free parameters.

    The absolute and relative prominence gates are the only knobs in the
    derivation, and the match rate moves with them. Publishing one cell of this
    grid without the grid invites the reader to assume the cell was not chosen
    for its number.
    """
    rows: List[Dict[str, Any]] = []
    by_stem = {str(row.stem): row for row in candidates.itertuples(index=False)}
    for absolute in args.sweep_prominence_ml:
        for fraction in args.sweep_prominence_frac:
            for tolerance in args.tolerances:
                classes: List[str] = []
                counts: List[int] = []
                for stem, curve_q in curves.items():
                    row = by_stem[stem]
                    extra = extras[stem]
                    result = decompose(curve_q[args.median_q_idx], absolute, fraction,
                                       rank_by=args.rank_by,
                                       period_bounds=(bounds or {}).get(stem))
                    match = classify_match(
                        result,
                        int(extra.get("ed_chunk_override", row.ED_chunk)),
                        int(extra.get("es_chunk_override", row.ES_chunk)),
                        tolerance)
                    classes.append(match["match_class"])
                    counts.append(len(result.pairs))
                entry = {
                    "min_prominence_ml": absolute,
                    "min_prominence_frac": fraction,
                    "tolerance_chunks": tolerance,
                    "n_studies": len(classes),
                    "mean_n_candidates": float(np.mean(counts)) if counts else np.nan,
                    "hit_rate": _rate(classes),
                    "is_default": (absolute == args.min_prominence_ml
                                   and fraction == args.min_prominence_frac),
                }
                for name in MATCH_CLASSES:
                    entry[f"frac_{name}"] = _rate(classes, (name,))
                rows.append(entry)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--candidates", required=True, type=Path,
                    help="Candidate table from build_probe_dataset.py: per study a "
                         "deterministic window and the traced ED/ES as chunk indices.")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path, help="Fine-tuned curve-MIL checkpoint.")
    ap.add_argument("--norms", type=Path, help="Matching norms.pt, for vol_norm.")
    ap.add_argument("--npz_dir", type=Path, help="Preprocessed clips.")
    ap.add_argument("--curves_npz", type=Path,
                    help="Reuse curves from eval_temporal_localisation.py instead of "
                         "running the model. No GPU needed; chunk labels are then "
                         "derived by nearest tubelet from the traced frames.")
    ap.add_argument("--curves_protocol", default="gt_win", choices=["gt_win", "ent_win"],
                    help="Which protocol's curves to read from --curves_npz.")
    ap.add_argument("--manifest", type=Path,
                    help="Downstream manifest, for the split-isolation check.")
    ap.add_argument("--labels_csv", type=Path,
                    help="CSV with an EF column per stem, for the annotation-free "
                         "corroboration. Optional; the check is skipped without it.")
    ap.add_argument("--split", default=None,
                    help="Keep only rows with this echonet_split (e.g. TEST).")
    ap.add_argument("--allow_seen_data", action="store_true",
                    help="Permit TRAIN/VAL rows. Required for them, and stamps "
                         "seen_data into metrics.json and the provenance.")
    ap.add_argument("--min_prominence_ml", type=float, default=2.0,
                    help="Absolute prominence gate on turning points, in mL. The "
                         "default is calibrated label-free: it puts the candidate "
                         "count per stride on the beats implied by window duration "
                         "and FPS at 70-85 bpm (docs/temporal_analyses.md 9.2).")
    ap.add_argument("--min_prominence_frac", type=float, default=0.10,
                    help="Prominence gate as a fraction of the curve's range. Both "
                         "gates must be cleared. Changing either moves the any-rank "
                         "hit rate substantially and the rank-1 rate barely.")
    ap.add_argument("--rank_by", default="amplitude", choices=["amplitude", "position"])
    ap.add_argument("--filelist", type=Path,
                    help="EchoNet FileList.csv, for the per-study frame rate used to "
                         "bound a plausible beat length. Without it --assume_fps is "
                         "used and that is recorded in the provenance.")
    ap.add_argument("--assume_fps", type=float, default=50.0,
                    help="Frame rate to assume where --filelist gives none.")
    ap.add_argument("--hr_bounds", default="40,150",
                    help="Heart-rate band in bpm defining an admissible beat length. "
                         "A peak-to-peak spacing outside it is ripple, not a beat.")
    ap.add_argument("--tolerances", default="0,1",
                    help="Match tolerances in chunks. One chunk is tubelet_t*stride "
                         "original frames.")
    ap.add_argument("--sweep_prominence_ml", default="0,1,2,4")
    ap.add_argument("--sweep_prominence_frac", default="0,0.05,0.10,0.20")
    ap.add_argument("--permutation_draws", type=int, default=1000)
    ap.add_argument("--shift_draws", type=int, default=200)
    ap.add_argument("--bootstrap_draws", type=int, default=2000)
    ap.add_argument("--median_q_idx", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_studies", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.tolerances = [int(t) for t in str(args.tolerances).split(",") if str(t).strip()]
    args.sweep_prominence_ml = [
        float(v) for v in str(args.sweep_prominence_ml).split(",") if str(v).strip()
    ]
    args.sweep_prominence_frac = [
        float(v) for v in str(args.sweep_prominence_frac).split(",") if str(v).strip()
    ]
    hr = [float(v) for v in str(args.hr_bounds).split(",") if str(v).strip()]
    if len(hr) != 2 or not 0 < hr[0] < hr[1]:
        ap.error("--hr_bounds expects 'low,high' bpm with 0 < low < high")
    args.hr_bounds = (hr[0], hr[1])
    if args.curves_npz is None and not all((args.ckpt, args.norms, args.npz_dir)):
        ap.error("either --curves_npz, or all of --ckpt, --norms and --npz_dir")
    return args


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    candidates = pd.read_csv(args.candidates)
    candidates["stem"] = candidates["stem"].astype(str)
    required = ["stem", "EDFrame", "ESFrame", "ED_chunk", "ES_chunk"]
    missing = [column for column in required if column not in candidates.columns]
    if missing:
        raise SystemExit(f"{args.candidates.name} is missing columns: {missing}")
    if args.split:
        if "echonet_split" not in candidates.columns:
            raise SystemExit("--split given but the table has no echonet_split column")
        candidates = candidates[
            candidates["echonet_split"].astype(str).str.upper() == args.split.upper()
        ].reset_index(drop=True)
    if args.max_studies:
        candidates = candidates.head(args.max_studies)
    if candidates.empty:
        raise SystemExit("No candidate row selected.")

    # ---- split discipline -------------------------------------------------
    seen_splits = sorted(
        set(candidates.get("echonet_split", pd.Series(dtype=str)).astype(str).str.upper())
        - {"", "NAN"}
    )
    seen_data = bool({"TRAIN", "VAL"} & set(seen_splits))
    if seen_data and not args.allow_seen_data:
        raise SystemExit(
            f"The table carries {seen_splits}. TRAIN trained the model and VAL both "
            "selected the encoder on ED/ES chunk position and early-stopped the "
            "fine-tune, so a match rate there is circular. Build a TEST table "
            "(build_probe_dataset.py --splits TEST --split_mode none), or pass "
            "--allow_seen_data to report it as a ceiling."
        )
    split_isolation: Dict[str, Any] = {
        "candidate_splits": seen_splits,
        "seen_data": seen_data,
        "allow_seen_data": bool(args.allow_seen_data),
    }
    manifest_provenance: Dict[str, Any] = {}
    if args.manifest:
        # No split selected: only the TRAIN membership of the manifest matters
        # here, and requiring a particular split to exist would be incidental.
        manifest = load_manifest(args.manifest)
        manifest_provenance = manifest.provenance()
        train_stems = set(manifest.stems_for_split("TRAIN"))
        overlap = sorted(set(candidates["stem"]) & train_stems)
        split_isolation.update({
            "manifest": args.manifest.name,
            "n_train_rows_in_manifest": len(train_stems),
            "n_evaluated_rows_also_in_train": len(overlap),
        })
        if overlap and not args.allow_seen_data:
            raise SystemExit(
                f"{len(overlap)} candidate stems are in {args.manifest.name} TRAIN; "
                f"refusing to write. First few: {overlap[:5]}"
            )

    print(f"Candidates: {len(candidates)} studies  splits={seen_splits or ['unlabelled']}"
          f"{'  [SEEN DATA]' if seen_data else ''}")

    # ---- plausible beat length, per study ---------------------------------
    fps_by_stem: Dict[str, float] = {}
    if args.filelist:
        filelist = pd.read_csv(args.filelist)
        name_column = next((c for c in ("FileName", "Filename", "stem")
                            if c in filelist.columns), None)
        if name_column and "FPS" in filelist.columns:
            stems = filelist[name_column].astype(str).str.replace(".avi", "", regex=False)
            fps_by_stem = dict(zip(stems, pd.to_numeric(filelist["FPS"],
                                                        errors="coerce")))
    bounds_by_stem: Dict[str, Tuple[float, float]] = {}
    for row in candidates.itertuples(index=False):
        fps = fps_by_stem.get(str(row.stem))
        if fps is None or not np.isfinite(fps) or fps <= 0:
            fps = float(args.assume_fps)
        bounds_by_stem[str(row.stem)] = period_bounds(
            int(getattr(row, "stride", 2) or 2), float(fps), *args.hr_bounds)
    print(f"Beat length admissible in {args.hr_bounds[0]:.0f}-{args.hr_bounds[1]:.0f} bpm"
          f"; frame rate from {'FileList' if fps_by_stem else f'--assume_fps {args.assume_fps:g}'}")

    # ---- curves -----------------------------------------------------------
    device = torch.device(args.device)
    if args.curves_npz:
        print(f"Reusing curves from {args.curves_npz} ({args.curves_protocol})")
        curves, extras, skipped = load_exported_curves(args, candidates)
    else:
        curves, extras, skipped = collect_curves(candidates, args, device)
    if not curves:
        raise SystemExit("No study produced a curve.")

    # ---- per-study classification ----------------------------------------
    records: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []
    decompositions: Dict[str, Any] = {}
    for row in candidates.itertuples(index=False):
        stem = str(row.stem)
        if stem not in curves:
            continue
        bounds = bounds_by_stem.get(stem)
        record, pairs = study_record(row, curves[stem], extras[stem], args, bounds)
        records.append(record)
        pair_rows.extend(pairs)
        decompositions[stem] = decompose(
            curves[stem][args.median_q_idx], args.min_prominence_ml,
            args.min_prominence_frac, rank_by=args.rank_by, period_bounds=bounds
        )

    results = pd.DataFrame(records)
    kept = candidates[candidates["stem"].isin(set(results["stem"]))].reset_index(drop=True)
    results.to_csv(args.out_dir / "study_matches.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(args.out_dir / "cycle_pairs.csv", index=False)
    np.savez_compressed(
        args.out_dir / "cycle_curves.npz",
        **{f"{stem}/curve_q_ml": curve for stem, curve in curves.items()},
        **{f"{stem}/indices": extras[stem]["indices"] for stem in curves},
    )

    # ---- summary ----------------------------------------------------------
    metrics: Dict[str, Any] = {
        "n_studies": int(len(results)),
        "n_skipped": int(len(skipped)),
        "seen_data": seen_data,
        "candidate_splits": seen_splits,
        "source": ("exported_curves:" + args.curves_protocol if args.curves_npz
                   else "model_forward"),
        "rank_by": args.rank_by,
        "min_prominence_ml": args.min_prominence_ml,
        "min_prominence_frac": args.min_prominence_frac,
        "n_candidates": {
            "mean": float(results["n_candidates"].mean()),
            "median": float(results["n_candidates"].median()),
            "distribution": {str(int(k)): int(v) for k, v in
                             results["n_candidates"].value_counts().sort_index().items()},
        },
        "selector_pair_is_limb_frac": float(results["selector_pair_is_limb"].mean()),
        "label_ed_after_es": {
            "n": int((~results["label_ed_before_es"]).sum()),
            "note": "cannot match a descending limb; kept in the denominator",
        },
        "period": {
            "hr_bounds_bpm": list(args.hr_bounds),
            "fps_source": "FileList" if args.filelist else f"assumed {args.assume_fps:g}",
            "admissible_frac": float(results["period_admissible"].mean()),
            "mean_intervals": float(results["period_intervals"].mean()),
            "intervals_distribution": {
                str(int(k)): int(v) for k, v in
                results["period_intervals"].value_counts().sort_index().items()},
            "cv_median_where_two_or_more_intervals": float(
                results.loc[results["period_intervals"] >= 2, "period_cv"].median()),
            "inadmissible_reasons": {
                str(k): int(v) for k, v in
                results.loc[~results["period_admissible"], "period_reason"]
                .value_counts().head(8).items()},
            "note": "phase_shifted is the only class that consumes a period; every "
                    "other class is period-free, so beat-to-beat variability does "
                    "not affect them",
        },
        "quantile_stability": {
            "ed_spread_chunks_mean": float(results["quantile_ed_spread_chunks"].mean()),
            "es_spread_chunks_mean": float(results["quantile_es_spread_chunks"].mean()),
        },
        "chunk_resolution_frames": {
            str(int(stride)): int(TUBELET_T * stride)
            for stride in sorted(results["stride"].unique()) if stride > 0
        },
    }

    for tolerance in args.tolerances:
        classes = results[f"tol{tolerance}_class"].to_numpy()
        hits = np.array([c in HIT_CLASSES for c in classes], dtype=float)
        block: Dict[str, Any] = {
            "classes": {name: _rate(classes, (name,)) for name in MATCH_CLASSES},
            "hit_rate": bootstrap_ci(hits, args.bootstrap_draws, rng),
            "solid_rate": bootstrap_ci(
                np.array([c == "solid" for c in classes], dtype=float),
                args.bootstrap_draws, rng),
            "selector_hit_rate": bootstrap_ci(
                results[f"selector_hit_tol{tolerance}"].to_numpy(dtype=float),
                args.bootstrap_draws, rng),
            "hit_rate_excluding_boundary_pairs": _rate(
                results[f"tol{tolerance}_noboundary_class"].to_numpy()),
            "hit_rate_by_n_candidates": {
                str(int(count)): _rate(group[f"tol{tolerance}_class"].to_numpy())
                for count, group in results.groupby("n_candidates")
            },
            "hit_rate_label_ed_after_es": _rate(
                results.loc[~results["label_ed_before_es"],
                            f"tol{tolerance}_class"].to_numpy()),
            "derived_ranks": {
                str(int(k)): int(v) for k, v in
                results.loc[results[f"tol{tolerance}_class"] == "derived",
                            f"tol{tolerance}_rank"].value_counts().sort_index().items()
            },
        }
        observed = float(hits.mean())
        block["combinatorial_null_mean"] = float(
            results[f"tol{tolerance}_combinatorial_null"].mean())
        block["observed_minus_combinatorial_null"] = (
            observed - block["combinatorial_null_mean"])
        metrics[f"tolerance_{tolerance}"] = block

    # ---- nulls ------------------------------------------------------------
    nulls: Dict[str, Any] = {}
    for tolerance in args.tolerances:
        classes = results[f"tol{tolerance}_class"].to_numpy()
        observed = {name: _rate(classes, wanted)
                    for name, wanted in NULLED_STATISTICS.items()}
        entry: Dict[str, Any] = {f"observed_{name}": value
                                 for name, value in observed.items()}
        if args.permutation_draws > 0:
            print(f"  permutation null, tol={tolerance} "
                  f"({args.permutation_draws} draws)")
            permutation = permutation_null(results, decompositions, tolerance,
                                           args.permutation_draws, rng)
            entry["label_permutation"] = {
                "draws": permutation["draws"],
                "n_excluded_singleton_strata": permutation["n_excluded_singleton_strata"],
                **{name: _null_summary(observed[name], permutation["rates"][name])
                   for name in NULLED_STATISTICS},
            }
        if args.shift_draws > 0:
            print(f"  circular-shift null, tol={tolerance} ({args.shift_draws} draws)")
            shift = circular_shift_null(results, curves, args, tolerance,
                                        args.shift_draws, rng, bounds_by_stem)
            entry["circular_shift"] = {
                "draws": shift["draws"],
                **{name: _null_summary(observed[name], shift["rates"][name])
                   for name in NULLED_STATISTICS},
            }
        entry["combinatorial"] = {
            "null_mean": float(results[f"tol{tolerance}_combinatorial_null"].mean()),
            "note": "uniform ordered chunk pairs; ignores the positional prior in "
                    "the annotations, so it is a reference and not the test",
        }
        nulls[f"tolerance_{tolerance}"] = entry
    (args.out_dir / "nulls.json").write_text(
        json.dumps(json_ready(nulls), indent=2) + "\n")
    metrics["nulls"] = nulls

    # ---- annotation-free corroboration ------------------------------------
    if args.labels_csv and "rank1_ef_latent" in results.columns:
        labels = pd.read_csv(args.labels_csv)
        labels["stem"] = labels["stem"].astype(str)
        if "EF" in labels.columns:
            merged = results.merge(labels[["stem", "EF"]], on="stem", how="inner")
            merged = merged.dropna(subset=["rank1_ef_latent", "EF"])
            if len(merged) > 2:
                rho, p_value = spearmanr(merged["rank1_ef_latent"], merged["EF"])
                metrics["latent_ef_corroboration"] = {
                    "n": int(len(merged)),
                    "spearman_rho": float(rho),
                    "p_value": float(p_value),
                    "note": "the top-ranked pair's latent excursion against true EF; "
                            "uses no frame annotation. Real limbs track EF, artefacts "
                            "do not. This is the latent curve, not the reported EF.",
                }
        else:
            metrics["latent_ef_corroboration"] = {"skipped": "no EF column"}

    # ---- threshold sensitivity -------------------------------------------
    print("  prominence sweep")
    sweep = prominence_sweep(kept, curves, extras, args, bounds_by_stem)
    sweep.to_csv(args.out_dir / "prominence_sensitivity.csv", index=False)
    for tolerance in args.tolerances:
        rows = sweep[sweep["tolerance_chunks"] == tolerance]
        metrics[f"tolerance_{tolerance}"]["sweep_hit_rate_range"] = [
            float(rows["hit_rate"].min()), float(rows["hit_rate"].max())
        ]

    (args.out_dir / "metrics.json").write_text(
        json.dumps(json_ready(metrics), indent=2) + "\n")

    provenance = (
        RunProvenance(stage="eval_cycle_pairs", seed=args.seed,
                      effective_config={
                          "candidates": args.candidates.name,
                          "split": args.split,
                          "source": metrics["source"],
                          "rank_by": args.rank_by,
                          "tolerances": args.tolerances,
                          "min_prominence_ml": args.min_prominence_ml,
                          "min_prominence_frac": args.min_prominence_frac,
                          "median_q_idx": args.median_q_idx,
                          "hr_bounds_bpm": list(args.hr_bounds),
                          "assume_fps": args.assume_fps,
                          "filelist": args.filelist.name if args.filelist else None,
                          "permutation_draws": args.permutation_draws,
                          "shift_draws": args.shift_draws,
                          "bootstrap_draws": args.bootstrap_draws,
                      })
        .with_dataset(manifest_provenance)
        .with_dataset({
            "candidates_csv": args.candidates.name,
            "candidates_sha256": sha256_file(args.candidates),
            "n_candidate_rows": int(len(candidates)),
            "curves_npz": args.curves_npz.name if args.curves_npz else None,
        })
        .with_checkpoint(args.ckpt, role="model")
        .with_checkpoint(args.norms, role="norms")
        .add(n_studies=int(len(results)),
             n_skipped=int(len(skipped)),
             skipped=[{"stem": stem, "reason": reason} for stem, reason in skipped[:50]],
             split_isolation=split_isolation)
    )
    provenance.write(args.out_dir)

    # ---- console ----------------------------------------------------------
    print(f"\nStudies: {len(results)}  skipped: {len(skipped)}"
          f"  candidates/study: {results['n_candidates'].mean():.2f} mean")
    for tolerance in args.tolerances:
        block = metrics[f"tolerance_{tolerance}"]
        print(f"\ntolerance {tolerance} chunk(s)")
        for name in MATCH_CLASSES:
            print(f"  {name:>14}: {block['classes'][name] * 100:5.1f}%")
        print(f"  {'hit rate':>14}: {block['hit_rate']['mean'] * 100:5.1f}% "
              f"[{block['hit_rate']['lo'] * 100:.1f}, "
              f"{block['hit_rate']['hi'] * 100:.1f}]  "
              f"argmax/argmin readout {block['selector_hit_rate']['mean'] * 100:.1f}%")
        permutation = nulls[f"tolerance_{tolerance}"].get("label_permutation")
        if permutation:
            for name, label in (("solid_rate", "perm null rank-1"),
                                ("hit_rate", "perm null any")):
                print(f"  {label:>14}: {permutation[name]['null_mean'] * 100:5.1f}% "
                      f"(p={permutation[name]['p_value']:.4f})")
        print(f"  {'sweep range':>14}: "
              f"{block['sweep_hit_rate_range'][0] * 100:.1f}-"
              f"{block['sweep_hit_rate_range'][1] * 100:.1f}% across thresholds")
    if seen_data:
        print("\n[SEEN DATA] TRAIN/VAL rows: a ceiling, not a headline number.")
    print(f"\nWrote {args.out_dir}")


if __name__ == "__main__":
    main()
