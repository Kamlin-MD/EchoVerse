#!/usr/bin/env python3
"""Derive the follow-up probe sweeps from the selection sweep's winner.

Sweep A (``probes/configs/registry.yaml``) probes every encoder as it would be
used; ``scripts/evaluate_probe_cascade.py`` then applies fixed pass criteria
and records any arm that satisfies all of them in ``cascade_selection.json``.
This script reads the base encoder from there, or from ``ECHOVERSE_PROBE_CARRY``
in ``scripts/run_probe_grid.sh``, and writes the two sweeps that depend on it, so
the base encoder is never typed into the configs by hand.

``--rankings`` remains as a fallback for reading a raw ``rankings.csv``, but it
reflects only the Gate 3 ordering and not the gates, so a winner obtained that
way may not have passed Gates 1 and 2. The selection metric is read on the
*linear* head specifically: with both heads probed, ``rankings.csv`` holds two
rank-1 rows for ``combined_top1`` and an unfiltered read would pick whichever
came first.

Sweep B — external fairness
    The four external checkpoints, plus the winner, transferred blocks-only.
    External embeddings must be adapted to fit 1-channel 112x112 clips, and that
    adaptation is lossy; probing blocks-only removes it by giving every encoder
    the same randomly-initialised tokenisation. Sweep A and Sweep B handicap the
    external models in opposite directions, so a claim that holds in both is
    worth more than either alone.

Sweep C — component ablation on the winner
    Four arms that each remove one thing the checkpoint supplied, to attribute
    the phase signal:

    random tubelet   Pretrained blocks, randomly-initialised tubelet. Did
                     pretraining put phase information into the tokeniser or
                     into the blocks? (Identical to the winner's Sweep B arm,
                     and read from there rather than recomputed.)
    no PE            Suppress the fixed sinusoidal positional embedding. Is
                     chunk identity recoverable from content alone? This is a
                     test-time intervention, not a transfer ablation: the
                     encoder is pretrained with these embeddings either way, so
                     a drop shows the read-out leans on position, not that
                     pretraining ignored it.
    random CLS       Re-randomise the CLS token. The probe reads patch tokens,
                     so this should be inert; it is a control on that.
    shuffled chunks  Permute each study's temporal chunks, carrying the ED/ES
                     labels along. Frames are untouched and the task stays
                     answerable, so a drop separates genuine temporal dynamics
                     from per-frame appearance.

Usage
-----
    python scripts/make_probe_followup_configs.py \\
        --rankings outputs/probe_results/sweep_a_selection/rankings.csv

    # or name the encoder to carry forward, bypassing the cascade entirely.
    # This is the supported route when the gates name no winner: the follow-up
    # sweeps probe variants of one encoder and do not test the gate hypotheses.
    python scripts/make_probe_followup_configs.py \\
        --carry_forward echoverse_uniform_90 \\
        --rationale "probe profile, attention inspection, Phase-1/2 CRPS"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO_ROOT / "probes" / "configs" / "registry.yaml"

# Suite, head, metric. The head matters: see the module docstring.
SELECTION_METRIC = ("B1", "linear", "combined_top1")

EXTERNAL_BLOCKS_ONLY = [
    "videomae_base_ssv2_blocks_only",
    "videomae_base_k400_blocks_only",
    "vivit_base_kinetics_blocks_only",
    "vit_base_imagenet_blocks_only",
]


def read_cascade_winner(cascade_path: Path) -> str:
    """The encoder the cascade selected, with its gate history."""
    payload = json.loads(cascade_path.read_text())
    winner = payload.get("winner")
    if not winner:
        raise SystemExit(
            f"{cascade_path} names no winner: {payload.get('reason', 'unknown')}. "
            "The gates therefore select nothing, and that null is a result to "
            "report rather than to work around by picking the best-looking arm "
            "here.\n"
            "The follow-up sweeps are a separate matter. They probe variants of "
            "one encoder and do not test the gate hypotheses, so a gate outcome "
            "was never a precondition for running them; requiring one was a "
            "defect in this script. Name the encoder and say why:\n"
            "  --carry_forward <encoder_id> --rationale '<why>'\n"
            "or set ECHOVERSE_PROBE_CARRY (and ECHOVERSE_PROBE_CARRY_WHY) for "
            "scripts/run_probe_grid.sh."
        )

    print(f"Winner from the cascade: {winner}")
    for stage in payload.get("stages", []):
        eliminated = stage.get("eliminated") or []
        print(f"  {stage['gate']}: {len(stage.get('entering', []))} entered, "
              f"{len(stage.get('survivors', []))} passed"
              + (f"; eliminated {', '.join(eliminated)}" if eliminated else ""))
    if payload.get("ties"):
        print(f"  [note] the selection metric does not separate {payload['ties']} "
              "from the winner. Say so in the write-up rather than presenting the "
              "ordering as a measured difference.")
    return str(winner)


def read_winner(rankings_path: Path, restrict_to: str | None) -> str:
    """The top-ranked encoder on the selection metric, ignoring the gates."""
    df = pd.read_csv(rankings_path)
    suite, head, metric = SELECTION_METRIC
    if "head" in df.columns:
        df["head"] = df["head"].fillna("")
        sel = df[(df["suite"] == suite) & (df["head"] == head)
                 & (df["metric"] == metric)]
    else:
        sel = df[(df["suite"] == suite) & (df["metric"] == metric)]
    if sel.empty:
        raise SystemExit(
            f"{rankings_path} has no {suite}/{head}/{metric} rows; that is the "
            "metric the Gate 3 ordering is defined on. Was Suite B1 run with a "
            "linear head?"
        )
    print("[warn] reading a raw ranking: this reflects the Gate 3 ordering only. "
          "The gates are applied by scripts/evaluate_probe_cascade.py, and an "
          "arm that tops this ordering may have failed Gate 1 or Gate 2.")
    if restrict_to:
        sel = sel[sel["encoder_id"].str.startswith(restrict_to)]
        if sel.empty:
            raise SystemExit(f"No encoder id starts with {restrict_to!r}.")
    sel = sel.sort_values("rank")
    winner = str(sel.iloc[0]["encoder_id"])

    print(f"Winner on {suite}/{head}/{metric}: {winner}")
    top = sel.head(3)
    for _, r in top.iterrows():
        line = (f"  {int(r['rank'])}. {r['encoder_id']:<32s} {r['mean']:.4f} "
                f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")
        if pd.notna(r.get("distinguishable")):
            line += "  distinguishable" if r["distinguishable"] else "  within noise"
        print(line)
    if len(sel) > 1:
        runner_up = sel.iloc[1]
        if pd.notna(runner_up.get("distinguishable")) and not runner_up["distinguishable"]:
            print(f"  [note] {runner_up['encoder_id']} is not distinguishable from the "
                  "winner. The choice between them is not supported by this metric; "
                  "say so, or break the tie on a stated secondary criterion.")
    return winner


# The masking strategies, as they appear in encoder ids. The matched control for
# a winner is the other strategy at the *same* mask ratio: holding the ratio
# fixed is what makes the pair a controlled comparison of the masking strategy
# rather than a comparison of two arbitrary encoders.
STRATEGIES = ("flow", "uniform")


def matched_control(winner: str) -> Optional[str]:
    """The winner's ratio-matched counterpart under the other masking strategy.

    ``echoverse_flow_75`` -> ``echoverse_uniform_75``, and back. Returns None
    when the winner's id does not name a strategy — an external arm, or an
    encoder whose id does not follow the grid's convention — in which case the
    ablation sweep runs on the winner alone and says so.
    """
    for strategy in STRATEGIES:
        token = f"_{strategy}_"
        if token in winner:
            other = STRATEGIES[1 - STRATEGIES.index(strategy)]
            return winner.replace(token, f"_{other}_", 1)
    return None


def ablation_arms(encoder_id: str, checkpoint: str) -> List[dict]:
    """The seven arms probed for one base encoder.

    One arm per thing the checkpoint or the input supplied, so each drop
    attributes the phase signal to that component. Run identically for the
    winner and for its matched control, because an ablation on one encoder shows
    only that the component matters *for that encoder* — it is the difference
    between the two encoders' drops that says whether the masking strategy put
    the signal there.
    """
    native = {"checkpoint": checkpoint, "transfer_mode": "native"}
    return [
        {"id": f"{encoder_id}_intact", **native},
        {"id": f"{encoder_id}_pe_grid", **native,
         "ablation": {"positional_embedding": "grid"}},
        {"id": f"{encoder_id}_pe_grid_no_time", **native,
         "ablation": {"positional_embedding": "grid_no_time"}},
        {"id": f"{encoder_id}_no_pe", **native,
         "ablation": {"positional_embedding": False}},
        {"id": f"{encoder_id}_random_cls", **native,
         "ablation": {"cls_token": "random"}},
        # Pretrained blocks, randomly initialised tokeniser: did pretraining put
        # the phase signal into the tubelet or into the blocks?
        {"id": f"{encoder_id}_random_tubelet", "checkpoint": checkpoint,
         "transfer_mode": "blocks_only"},
        {"id": f"{encoder_id}_shuffled_chunks", **native,
         "ablation": {"shuffle_chunks": True, "shuffle_seed": 0}},
    ]


def checkpoint_for(base_cfg: dict, encoder_id: str) -> str:
    for enc in base_cfg["encoders"]:
        if enc["id"] == encoder_id:
            ckpt = enc.get("checkpoint")
            if not ckpt:
                raise SystemExit(
                    f"{encoder_id} has no checkpoint in {BASE_CONFIG.name}; the "
                    "follow-up sweeps need a loaded encoder."
                )
            return ckpt
    raise SystemExit(f"{encoder_id} is not listed in {BASE_CONFIG.name}.")


def derived_config(overrides: dict) -> dict:
    """A config that inherits Sweep A and overrides only what differs.

    Emitting `extends: registry.yaml` rather than a full copy means the model
    block, the seeds, the partition CSVs and the suite hyperparameters of a
    follow-up sweep are the primary sweep's by construction. A copy would let
    them drift, and a follow-up run under settings that no longer match Sweep A
    cannot be read against it.
    """
    cfg = {"extends": BASE_CONFIG.name}
    cfg.update(yaml.safe_load(yaml.safe_dump(overrides)))
    return cfg


def write_config(path: Path, cfg: dict, header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False, width=100))
    try:
        shown = path.relative_to(REPO_ROOT)
    except ValueError:  # --out_dir outside the repo, e.g. a scratch directory
        shown = path
    print(f"  wrote {shown}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascade", type=Path,
                    default=REPO_ROOT / "outputs/probe_results/sweep_a_selection"
                                        "/cascade/cascade_selection.json",
                    help="cascade_selection.json written by "
                         "scripts/evaluate_probe_cascade.py. This is the "
                         "selection decision; prefer it.")
    ap.add_argument("--rankings", type=Path, default=None,
                    help="Fallback: read the Gate 3 ordering straight out of a "
                         "Sweep A rankings.csv, without applying the gates.")
    ap.add_argument("--carry_forward", "--winner", type=str, default=None,
                    dest="carry_forward",
                    help="Name the encoder to carry forward, instead of reading "
                         "one out of the cascade. This is the route to use when "
                         "the gates name no winner: the follow-up sweeps probe "
                         "variants of one encoder and do not themselves test the "
                         "gate hypotheses, so a gate outcome is not a "
                         "precondition for running them.")
    ap.add_argument("--rationale", type=str, default=None,
                    help="Why this encoder was carried forward. Stamped into the "
                         "generated config headers so the derived sweeps record "
                         "the judgement they rest on rather than implying a gate "
                         "decision that was not made.")
    ap.add_argument("--restrict_to", type=str, default="echoverse_",
                    help="Only consider encoders whose id starts with this when "
                         "picking a winner (default: the EchoVerse encoders, since "
                         "an external model is not a candidate to carry forward).")
    ap.add_argument("--out_dir", type=Path,
                    default=REPO_ROOT / "probes" / "configs",
                    help="Where to write the generated configs.")
    args = ap.parse_args()

    base_cfg = yaml.safe_load(BASE_CONFIG.read_text())

    # The generated configs inherit via `extends: registry.yaml`, which the probe
    # loader resolves relative to the child. Written elsewhere, they would look
    # for a parent that is not there.
    if args.out_dir.resolve() != BASE_CONFIG.parent.resolve():
        print(f"[warn] --out_dir is not {BASE_CONFIG.parent}, so the generated "
              f"`extends: {BASE_CONFIG.name}` will not resolve from there. Copy "
              f"{BASE_CONFIG.name} alongside them, or write them to the default "
              "directory.")

    if args.carry_forward:
        winner = args.carry_forward
        origin = "carried forward by hand"
        print(f"Carried forward (given): {winner}")
        if args.rationale:
            print(f"  rationale: {args.rationale}")
        else:
            print("  [warn] no --rationale given. The generated configs will say "
                  "the encoder was named by hand without saying why, which is the "
                  "part a reader needs in order to disagree with it.")
    elif args.rankings is not None:
        if not args.rankings.exists():
            ap.error(f"rankings not found: {args.rankings}")
        winner = read_winner(args.rankings, args.restrict_to)
        origin = f"top of the Gate 3 ordering in {args.rankings.name}, gates not applied"
    elif args.cascade.exists():
        winner = read_cascade_winner(args.cascade)
        origin = "selected by the cascade gates"
    else:
        ap.error(
            f"cascade selection not found: {args.cascade}. Run Sweep A, then "
            "scripts/evaluate_probe_cascade.py; or pass --carry_forward / "
            "--rankings."
        )

    winner_ckpt = checkpoint_for(base_cfg, winner)
    # Recorded in both generated headers. A derived sweep that does not say how
    # its base encoder was chosen invites the reader to assume a gate decision.
    provenance = f"# Base encoder: {winner} ({origin})."
    if args.rationale:
        provenance += f"\n# Rationale: {args.rationale}"

    # ── Sweep B ────────────────────────────────────────────────────────
    cfg_b = derived_config({
        "wandb": {
            "name": "tmi_sweep_b_blocks_only",
            "tags": ["tmi", "probe", "sweep_b", "blocks_only", "split_honest"],
        },
    })
    cfg_b["encoders"] = (
        [{"id": "echoverse_random", "checkpoint": None},
         {"id": f"{winner}_blocks_only", "checkpoint": winner_ckpt,
          "transfer_mode": "blocks_only"}]
        + [{"id": e, "checkpoint": f"checkpoints/converted/{e}.pt",
            "transfer_mode": "blocks_only"} for e in EXTERNAL_BLOCKS_ONLY]
    )
    write_config(
        args.out_dir / "registry_sweep_b_blocks_only.yaml", cfg_b,
        f"""# ── Sweep B: blocks-only transfer, for a fair external comparison ──────
#
# Generated by scripts/make_probe_followup_configs.py. Do not hand-edit;
# regenerate.
{provenance}
#
# Transformer blocks are loaded and the tubelet embedding and CLS token stay
# randomly initialised, so every encoder is read out through the same
# tokenisation. That removes the lossy embedding adaptation the external models
# need under full transfer, at the cost of discarding the tokeniser they
# learned. Sweep A handicaps them the other way; a conclusion that survives both
# is the one to report.
#
# Run
#   PYTHONPATH=probes python -m echoverse_probe_suite.run_probes \\
#       --config probes/configs/registry_sweep_b_blocks_only.yaml \\
#       --outdir outputs/probe_results/sweep_b_blocks_only

""")

    # ── Sweep C ────────────────────────────────────────────────────────
    cfg_c = derived_config({
        "wandb": {
            "name": "tmi_sweep_c_ablation",
            "tags": ["tmi", "probe", "sweep_c", "ablation", "split_honest"],
        },
    })
    control = matched_control(winner)
    control_ckpt = None
    if control is not None:
        try:
            control_ckpt = checkpoint_for(base_cfg, control)
        except SystemExit:
            print(f"  [warn] no checkpoint listed for the matched control "
                  f"{control}; the ablation sweep will run on {winner} alone. "
                  "Every ablation drop is then uninterpretable as evidence about "
                  "the masking strategy, since there is nothing to compare it to.")
            control = None

    cfg_c["encoders"] = [
        # The cascade gates every arm against a randomly initialised encoder, so
        # an ablation arm can be asked whether it still *has* each probed
        # property rather than only how far it falls behind the intact arm.
        # rankings.csv answers the second question, against the intact arm.
        {"id": "echoverse_random", "checkpoint": None},
        *ablation_arms(winner, winner_ckpt),
    ]
    if control is not None:
        cfg_c["encoders"] += ablation_arms(control, control_ckpt)
        print(f"  ablations on {winner} and its matched control {control}")
    else:
        print(f"  ablations on {winner} only (no matched control)")
    write_config(
        args.out_dir / "registry_sweep_c_ablation.yaml", cfg_c,
        f"""# ── Sweep C: component ablation, base encoder against matched control ──
#
# Generated by scripts/make_probe_followup_configs.py. Do not hand-edit;
# regenerate.
{provenance}
#
# Each arm removes or replaces one thing the checkpoint or the input supplied,
# so the drop attributes the phase signal to that component. The intact arm
# repeats the Sweep A entry and is the reference the others are read against.
#
# Run on the winner AND on its ratio-matched counterpart under the other masking
# strategy. An ablation on one encoder shows only that a component matters for
# that encoder; it is the DIFFERENCE BETWEEN THE TWO ENCODERS' DROPS that says
# whether the masking strategy is what put the signal there. Holding the mask
# ratio fixed is what makes the pair a controlled comparison.
#
#   _pe_grid           Positional code re-parameterised as independent
#                      sinusoids over t, h and w. The pretrained code is a
#                      single sinusoid over the flattened t*h*w sequence, which
#                      collapses the three axes into one index: a 196-token
#                      spatial displacement and a one-chunk temporal
#                      displacement produce the same code change, and an h
#                      neighbour reads as 14 steps where a w neighbour reads as
#                      1. The factorised code separates them.
#   _pe_grid_no_time   The same factorised code with the temporal slice zeroed.
#                      Spatial position survives, temporal position does not —
#                      an ablation the flat code cannot express at all.
#                      _pe_grid vs _pe_grid_no_time is the informative contrast:
#                      same parameterisation, differing only in whether the
#                      model is told *when*. Either against _intact also
#                      changes the parameterisation, so read that pair first.
#   _no_pe             Positional embedding suppressed entirely.
#   _random_cls        CLS token re-randomised. The probe reads patch tokens, so
#                      this should be inert; it is a control on that claim.
#   _random_tubelet    Pretrained blocks with a randomly initialised tokeniser.
#                      Did pretraining put phase information into the tubelet or
#                      into the transformer blocks?
#   _shuffled_chunks   Temporal chunk order permuted per study, with the ED/ES
#                      labels carried along so the task stays answerable. Frames
#                      are untouched, so a drop separates genuine temporal
#                      dynamics from per-frame appearance.
#
# EVERY POSITIONAL ARM IS A TEST-TIME INTERVENTION, not a transfer ablation. All
# checkpoints are pretrained with the flat code, so a drop shows the read-out
# depends on the code it was trained with — not that pretraining failed to
# encode position. Describe them that way.
#
# Run
#   PYTHONPATH=probes python -m echoverse_probe_suite.run_probes \\
#       --config probes/configs/registry_sweep_c_ablation.yaml \\
#       --outdir outputs/probe_results/sweep_c_ablation
#
#   python scripts/evaluate_probe_cascade.py \\
#       --sweep   outputs/probe_results/sweep_c_ablation \\
#       --val_csv data/echonet_dynamic/probe_candidates_split_honest_val.csv \\
#       --no_selection

""")


if __name__ == "__main__":
    main()
