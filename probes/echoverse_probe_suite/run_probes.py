"""Probe-suite runner.

Scores each frozen encoder on the probe-validation partition and ranks them.

What the runner guarantees
--------------------------
*Sample weighting.* Every suite returns one value per study; means are taken
over studies, not over mini-batches, so a short final batch cannot over-weight
the studies that happen to fall in it.

*Uncertainty.* Every reported mean carries a percentile bootstrap interval over
studies, and every encoder is compared to the best-scoring one with a paired
bootstrap on the shared study set. A ranking on a few hundred studies is not
meaningful without them.

*Seeds.* Probe heads are refit under each seed in ``runner.seeds``. Bootstrap
intervals describe uncertainty from the finite study sample; the across-seed
spread describes uncertainty from head initialisation and data order. Both are
reported, and they are not interchangeable.

*Early stopping is not scored.* Heads take gradient steps on ``fit``, stop on
``inner_val`` and are reported on ``val``, all three disjoint. The first two come
from probe-train, so no reported number is the maximum of a sequence of
evaluations of the partition it is reported on.

*Provenance.* Per-study values are written to ``per_sample.csv.gz`` so rankings
and intervals can be recomputed, or new comparisons drawn, without re-running
the encoders.

Run::

    PYTHONPATH=probes python -m echoverse_probe_suite.run_probes \\
        --config probes/configs/registry.yaml \\
        --outdir outputs/probe_results/tier1
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from typing import Any, Dict, List

import pandas as pd
import torch

from .config import load_yaml, resolve_paths
# Re-exported: callers and notebooks import EmbeddingCache from here.
from .heads import (  # noqa: F401
    EMBEDDING_CACHE_FORMAT,
    EmbeddingCache,
    _checkpoint_fingerprint,
    _embed,
    _embedding_cache_path,
    _encode_or_load,
    _encode_split,
    _fit_head,
)
from .data import get_dataloaders, with_chunk_shuffle
from .encoders.echoverse_builder import build_echoverse_encoder
from .stats import (
    DEFAULT_ALPHA,
    DEFAULT_N_BOOT,
    across_seed_summary,
    rank_encoders,
    summarise_per_sample,
)
from .suites import SuiteContext, resolve as resolve_suites
from .utils import append_jsonl, now_iso, write_json

# Direction of improvement per metric stem, for ranking and for reading the
# paired differences the right way round.
HIGHER_IS_BETTER = {
    "top1": True, "top3": True, "soft_pm1": True, "soft_pm2": True, "mae": False,
    "argmax_acc": True, "top3_acc": True,
    "combined_mae": False, "combined_top1": True,
    # Suite A contrasts. Only the contrasts are rankable; see NOT_RANKABLE.
    "csp_spec_frac": True, "csp_spec_auc": True,
    "csp_local_frac": True,
}

# Metrics that are reported but never ranked, because ordering encoders on them
# would reward the wrong thing.
#
# csp_auc / csp_w* / csp_ctrl_*
#     Levels of representational shift. A large shift means either genuine
#     context integration or plain instability under perturbation, and a random
#     encoder can produce the largest shift of all. The ranking quantities are
#     the contrasts ``csp_spec_frac`` and ``csp_decay_frac``, which are
#     dimensionless and so cannot be won on scale alone.
# entropy_bits
#     Sharpness of the soft-extrema weights. Ranking it lower-is-better would
#     prefer a confidently wrong read-out over a hedged correct one. It is a
#     diagnostic to read next to the accuracy, not a criterion.
# csp_ctrl_edge_match
#     An audit of how often the control chunk kept its position match. A
#     property of the label geometry, identical across encoders by construction.
# csp_decay / csp_decay_frac
#     The unnormalised decay of the shift with the preserved-window radius. It
#     falls for any context-dependent encoder simply because a wider window
#     leaves fewer chunks to shuffle, so ranking it would reward context
#     dependence of any shape as though it were locality. ``csp_local_frac``
#     divides out the shuffled-chunk count and is the ranked quantity.
NOT_RANKABLE = ("csp_auc", "csp_ctrl_auc", "csp_ctrl_edge_match", "entropy_bits",
                "csp_decay", "csp_decay_frac")
NOT_RANKABLE_PREFIXES = ("csp_w", "csp_ctrl_w")


def seed_all(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _suite_a_seed_invariant(checkpoint: str | None, transfer_mode: str,
                            ablation: Dict[str, Any] | None = None) -> bool:
    """Whether Suite A's result for this encoder is fixed across seeds.

    Suite A fits nothing: it compares an encoder's own output on a clip against
    its output on deterministically corrupted versions of that clip. The seed
    therefore reaches it only through encoder weights that are randomly
    initialised rather than loaded. Under ``native`` or ``full`` transfer the
    whole encoder comes from the checkpoint, so repeating the suite per seed
    recomputes an identical answer — the expensive part of the run, for nothing.

    Under ``blocks_only`` the tubelet embedding and CLS token stay random, and
    with no checkpoint the entire encoder is random, so both genuinely vary. So
    does any ablation that re-randomises a component, which is why the ablation
    block is inspected rather than assumed inert.
    """
    if checkpoint is None or transfer_mode not in ("native", "full"):
        return False
    if ablation and ablation.get("cls_token") == "random":
        return False
    return True


def _metric_direction(metric: str) -> bool | None:
    """Whether higher is better for *metric*, or None if it is not rankable."""
    if metric in NOT_RANKABLE or metric.startswith(NOT_RANKABLE_PREFIXES):
        return None
    if any(metric.endswith(f"_{stem}") for stem in NOT_RANKABLE):
        return None  # e.g. ed_entropy_bits, es_entropy_bits
    if metric in HIGHER_IS_BETTER:
        return HIGHER_IS_BETTER[metric]
    for stem, higher in HIGHER_IS_BETTER.items():
        if metric.endswith(f"_{stem}"):
            return higher
    return None


def run(cfg_path: str, outdir: str, embedding_cache: str | None = None) -> None:
    cfg = resolve_paths(load_yaml(cfg_path))
    os.makedirs(outdir, exist_ok=True)
    metrics_path = os.path.join(outdir, "metrics.jsonl")
    # Truncate rather than append: a re-run into the same directory would
    # otherwise interleave old and new rows into the summary.
    if os.path.exists(metrics_path):
        os.replace(metrics_path, metrics_path + ".bak")
        print(f"[probe] previous metrics moved to {metrics_path}.bak")

    runner_cfg = cfg.get("runner", {})
    seeds: List[int] = list(runner_cfg.get("seeds", [42]))
    suites = runner_cfg.get("suites", ["A", "B1", "B2"])
    # Resolved before anything expensive happens: a misspelled suite name should
    # fail in the first second, not after an hour of encoding.
    active_suites = resolve_suites(suites)
    print("[probe] suites: " + ", ".join(f"{s_.name}({s_.kind})"
                                         for s_ in active_suites))
    n_boot = int(runner_cfg.get("n_boot", DEFAULT_N_BOOT))
    alpha = float(runner_cfg.get("ci_alpha", DEFAULT_ALPHA))
    boot_seed = int(runner_cfg.get("bootstrap_seed", 0))
    # CLI wins over config so a one-off run can borrow, or skip, a shared cache.
    cache_dir = embedding_cache or runner_cfg.get("embedding_cache")
    if cache_dir:
        print(f"[probe] embedding cache: {cache_dir}")

    if len(seeds) < 3:
        print(f"[probe] warning: {len(seeds)} seed(s) configured. Encoder rankings "
              "should rest on at least 3 so the across-seed spread is meaningful.")

    write_json(os.path.join(outdir, "run_manifest.json"),
               {"created_at": now_iso(), "config_path": cfg_path, "config": cfg,
                "seeds": seeds, "n_boot": n_boot, "ci_alpha": alpha})

    loaders = get_dataloaders(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = cfg.get("model", {})
    t_chunks = int(model_cfg.get("t_chunks", 16))
    tokens_per_chunk = int(model_cfg.get("tokens_per_chunk", 196))
    embed_dim = int(model_cfg.get("embed_dim", 768))

    tracker = _make_tracker(cfg, outdir, cfg_path)

    # encoder_id -> what the checkpoint actually supplied. Written out with the
    # results: a sweep whose external arms silently lost a parameter block is
    # not comparable, and the only way to know afterwards is to have recorded it.
    transfer_reports: Dict[str, Any] = {}

    # (suite, head, metric) -> encoder_id -> stem -> [value per seed]
    store: Dict[tuple, Dict[str, Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    # (suite, head, metric, encoder_id) -> seed -> mean
    seed_means: Dict[tuple, Dict[int, float]] = defaultdict(dict)

    def record(suite: str, head: str, enc_id: str, seed: int,
               per_sample: Dict[str, Any], stems: List[str], extra: Dict[str, Any]) -> None:
        """Store per-study values and emit one summary row for this (encoder, seed)."""
        for metric, values in per_sample.items():
            for stem, value in zip(stems, values):
                store[(suite, head, metric)][enc_id][stem].append(float(value))
            seed_means[(suite, head, metric, enc_id)][seed] = float(
                sum(map(float, values)) / max(len(values), 1)
            )
        row = {
            "encoder_id": enc_id, "seed": seed, "suite": suite, "head": head,
            **extra,
            **summarise_per_sample(per_sample, n_boot=n_boot, alpha=alpha, seed=boot_seed),
        }
        append_jsonl(metrics_path, row)
        tracker.log({f"{enc_id}/{suite}{('/' + head) if head else ''}/{k}": v
                     for k, v in row.items() if isinstance(v, (int, float))})

    for enc in cfg["encoders"]:
        enc_id = enc["id"]
        ckpt = enc.get("checkpoint")
        transfer_mode = enc.get("transfer_mode", "auto")

        # Ablations split by where they act: the encoder builder removes model
        # components, the dataset reorders the input.
        ablation = dict(enc.get("ablation") or {})
        shuffle_chunks = bool(ablation.pop("shuffle_chunks", False))
        shuffle_seed = int(ablation.pop("shuffle_seed", 0))
        if shuffle_chunks:
            print(f"[probe] {enc_id}: input chunk order permuted "
                  f"(seed {shuffle_seed}); ED/ES labels follow their chunks.")
        datasets = {
            name: (with_chunk_shuffle(loaders[name].dataset, shuffle_seed)
                   if shuffle_chunks else loaders[name].dataset)
            for name in ("fit", "inner_val", "val")
        }

        # Everything an embedding depends on. Anything omitted here is something
        # that could change while a stale cache is still served, so the model and
        # data blocks go in whole rather than field by field.
        cache_spec = {
            "format": EMBEDDING_CACHE_FORMAT,
            "checkpoint": _checkpoint_fingerprint(ckpt),
            "transfer_mode": transfer_mode,
            "ablation": dict(enc.get("ablation") or {}),
            "shuffle_chunks": [shuffle_chunks, shuffle_seed],
            "model": cfg.get("model", {}),
            "data": {k: cfg["data"].get(k) for k in
                     ("train_csv", "val_csv", "npz_dir", "inner_val_frac",
                      "eval_split")},
        }
        # A fully loaded encoder gives the same embeddings under every seed, so
        # its cache is shared across them; anything with randomly initialised
        # parts keeps one file per seed.
        seed_invariant = _suite_a_seed_invariant(ckpt, transfer_mode, ablation)

        for seed in seeds:
            # Seeds the encoder's randomly-initialised parts (all of them for the
            # random baseline, the tubelet and CLS under blocks_only transfer) as
            # well as head initialisation. Head-training order is shuffled from a
            # separate generator below.
            seed_all(seed)

            model = build_echoverse_encoder(
                cfg, checkpoint=ckpt, transfer_mode=transfer_mode, ablation=ablation,
            ).to(device)
            model.eval()
            transfer_reports[enc_id] = {
                "checkpoint": ckpt,
                "requested_mode": transfer_mode,
                "ablation": dict(enc.get("ablation") or {}),
                **getattr(model, "transfer_report", {}),
            }

            ctx = SuiteContext(
                cfg=cfg, model_cfg=model_cfg, device=device, embed_dim=embed_dim,
                t_chunks=t_chunks, enc_id=enc_id, seed=seed,
                head_batch=int(cfg["data"].get("batch_size", 16)),
            )

            # A suite that fits nothing gives the same answer under every seed
            # once the encoder is fully loaded, so it runs once rather than per
            # seed. This is the expensive half of the run.
            def wanted(suite) -> bool:
                if suite.fits_head or seed == seeds[0] or not seed_invariant:
                    return True
                print(f"[probe] {enc_id} seed {seed}: suite {suite.name} skipped "
                      f"(fits nothing, fully loaded encoder, identical to seed "
                      f"{seeds[0]}).")
                return False

            todo = [s_ for s_ in active_suites if wanted(s_)]

            for suite in [s_ for s_ in todo if s_.kind == "frozen"]:
                from torch.utils.data import DataLoader
                loader = DataLoader(
                    datasets["val"], batch_size=ctx.head_batch, shuffle=False,
                    num_workers=int(cfg["data"].get("num_workers", 4)),
                    pin_memory=True,
                )
                for out in suite.run(model, loader, ctx):
                    record(suite.name, out.head, enc_id, seed, out.per_sample,
                           out.stems, out.extra)

            cached_todo = [s_ for s_ in todo if s_.kind == "cached"]
            caches = None
            if cached_todo:
                enc_batch = int(cfg["data"].get("encode_batch_size",
                                                cfg["data"].get("batch_size", 16)))
                workers = int(cfg["data"].get("num_workers", 4))
                cache_seed = None if seed_invariant else seed
                caches = {
                    split: _encode_or_load(
                        model, datasets[split], device, t_chunks, tokens_per_chunk,
                        enc_batch, workers, f"{enc_id} s{seed} encode {split}",
                        cache_dir=cache_dir, enc_id=enc_id, split=split,
                        seed=cache_seed, spec=cache_spec)
                    for split in ("fit", "inner_val", "val")
                }
                for suite in cached_todo:
                    for out in suite.run(caches, ctx):
                        record(suite.name, out.head, enc_id, seed, out.per_sample,
                               out.stems, out.extra)

            del model, caches
            torch.cuda.empty_cache()

    write_json(os.path.join(outdir, "transfer_report.json"), transfer_reports)
    _write_outputs(outdir, metrics_path, store, seed_means, n_boot, alpha, boot_seed, tracker)
    tracker.finish()


def _make_tracker(cfg: Dict[str, Any], outdir: str, cfg_path: str):
    """Build a RunTracker, falling back to a local-only stub if src/ is unavailable."""
    try:
        from echoverse_mae.utils.tracking import RunTracker
    except Exception as exc:  # noqa: BLE001
        print(f"[probe] tracking unavailable ({type(exc).__name__}: {exc}); "
              "metrics still go to metrics.jsonl.")

        class _Stub:
            def log(self, *a, **k): pass
            def set_summary(self, *a, **k): pass
            def finish(self): pass
        return _Stub()

    wcfg = cfg.get("wandb", {}) or {}
    return RunTracker(
        outdir,
        use_wandb=bool(wcfg.get("enable", False)),
        project=wcfg.get("project", "echoverse-probes"),
        name=wcfg.get("name", os.path.basename(outdir.rstrip("/"))),
        group=wcfg.get("group"),
        job_type=wcfg.get("job_type", "probe"),
        tags=wcfg.get("tags", []),
        config={"config_path": cfg_path, **cfg},
    )


def _write_outputs(outdir, metrics_path, store, seed_means, n_boot, alpha, boot_seed,
                   tracker) -> None:
    """Write metrics.csv, per_sample.csv.gz, summary.csv and rankings.csv."""
    df = pd.read_json(metrics_path, lines=True)
    df.to_csv(os.path.join(outdir, "metrics.csv"), index=False)

    # Per-study values, so intervals and comparisons can be recomputed later.
    rows = []
    for (suite, head, metric), by_enc in store.items():
        for enc_id, by_stem in by_enc.items():
            for stem, values in by_stem.items():
                rows.append({
                    "suite": suite, "head": head, "metric": metric,
                    "encoder_id": enc_id, "stem": stem,
                    "value": sum(values) / len(values), "n_seeds": len(values),
                })
    per_sample = pd.DataFrame(rows)
    per_sample.to_csv(os.path.join(outdir, "per_sample.csv.gz"),
                      index=False, compression="gzip")

    # Across-seed spread per (metric, encoder).
    seed_rows = []
    for (suite, head, metric, enc_id), by_seed in seed_means.items():
        seed_rows.append({
            "suite": suite, "head": head, "metric": metric, "encoder_id": enc_id,
            **across_seed_summary(by_seed),
        })
    pd.DataFrame(seed_rows).to_csv(os.path.join(outdir, "summary.csv"), index=False)

    # Rankings with paired bootstrap against the best encoder.
    ranking_rows = []
    for (suite, head, metric), by_enc in store.items():
        higher = _metric_direction(metric)
        if higher is None or len(by_enc) < 2:
            continue
        pooled = {
            enc_id: {stem: sum(v) / len(v) for stem, v in by_stem.items()}
            for enc_id, by_stem in by_enc.items()
        }
        for row in rank_encoders(pooled, metric, higher_is_better=higher,
                                 n_boot=n_boot, alpha=alpha, seed=boot_seed):
            ranking_rows.append({"suite": suite, "head": head,
                                 "higher_is_better": higher, **row})
    rankings = pd.DataFrame(ranking_rows)
    rankings.to_csv(os.path.join(outdir, "rankings.csv"), index=False)

    if not rankings.empty:
        for _, r in rankings[rankings["rank"] == 1].iterrows():
            tracker.set_summary(
                f"best/{r['suite']}{('_' + r['head']) if r['head'] else ''}/{r['metric']}",
                r["encoder_id"],
            )
        _print_headline(rankings)

    print(f"\n[probe] wrote metrics.csv, per_sample.csv.gz, summary.csv, rankings.csv "
          f"to {outdir}")


def _print_headline(rankings: pd.DataFrame) -> None:
    """Print the ED/ES localisation ranking, the suite the encoder choice rests on."""
    # Filtered by head as well as metric. With both heads probed there are two
    # rank-1 rows, and printing them interleaved makes the headline unreadable —
    # the same defect that once let an unfiltered read pick the wrong winner.
    key = rankings[(rankings["suite"] == "B1")
                   & (rankings["metric"] == "combined_top1")
                   & (rankings["head"] == "linear")]
    if key.empty:
        return
    print("\n  Suite B1 combined top-1 (higher is better), vs the best encoder:")
    for _, r in key.sort_values("rank").iterrows():
        line = (f"    {int(r['rank'])}. {r['encoder_id']:<34s} "
                f"{r['mean']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")
        if pd.notna(r.get("diff_vs_reference")):
            verdict = "distinguishable" if r.get("distinguishable") else "within noise"
            line += (f"   diff {r['diff_vs_reference']:+.4f} "
                     f"[{r['diff_ci_lo']:+.4f}, {r['diff_ci_hi']:+.4f}]  {verdict}")
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config file")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--embedding_cache", default=None,
                    help="Directory for persisted chunk embeddings. Reused across "
                         "runs and across probes; omit to encode every time.")
    args = ap.parse_args()
    run(args.config, args.outdir, embedding_cache=args.embedding_cache)


if __name__ == "__main__":
    main()
