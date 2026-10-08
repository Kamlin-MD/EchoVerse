"""Paired single-window EDV/ESV Integrated Gradients with numerical diagnostics."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from echoverse_mae.data.manifest import load_manifest, assert_disjoint_from_training, sha256_file
from echoverse_mae.interpretability.integrated_gradients import attribute_volume, aggregate_tubelets, make_baseline
from echoverse_mae.interpretability.study import select_study_window
from echoverse_mae.models.loading import load_curve_mil_model
from echoverse_mae.utils.provenance import RunProvenance
from echoverse_mae.utils.seed import set_global_seed


def safe_name(value):
    if not value or Path(value).name != value or value in {".", ".."}:
        raise ValueError("names and stems must be single filename components")
    return value


def export(args):
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("use a new output directory; attribution caches are not silently overwritten")
    if args.steps < 2 or args.internal_batch_size < 1 or not np.isfinite(args.alpha) or args.alpha <= 0:
        raise ValueError("positive alpha/batch size and at least two integration steps required")
    names = [safe_name(spec[0]) for spec in args.checkpoint]
    if len(set(names)) != len(names):
        raise ValueError("checkpoint names must be unique")
    manifest = load_manifest(args.manifest, split=args.split, fold=args.fold, require_labels=True)
    stems = list(args.stems) if args.stems else [manifest.stems[0]]
    if len(stems) != len(set(stems)) or not set(stems).issubset(manifest.stems):
        raise ValueError("explicit stems must be unique members of the selected held-out split")
    isolation = assert_disjoint_from_training(manifest, stems)
    if "group_id" in manifest.rows:
        groups = manifest.rows.set_index("stem").loc[stems, "group_id"]
        training = manifest.all_rows[manifest.all_rows.stem.isin(manifest.stems_for_split("TRAIN"))]
        if groups.isna().any() or set(groups) & set(training.group_id.dropna()):
            raise ValueError("missing group IDs or selected patients overlap TRAIN")
    fixed_windows = json.loads(args.windows_json.read_text()) if args.windows_json else {}
    if args.windows_json and not set(stems).issubset(fixed_windows):
        raise ValueError("explicit window file must cover all selected stems")
    set_global_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    provenance = RunProvenance(stage="export_volume_ig", seed=args.seed, effective_config=config)
    provenance.with_dataset(manifest.provenance()).add(
        split_isolation=isolation, complete=False,
        example_rule="explicit predeclared stems" if args.stems else "first selected manifest study",
        window_rule="explicit indices" if args.windows_json else "first checkpoint's best entropy window, fixed for all models",
        target="single-window decoded median EDV and ESV; selectors differentiated, selection held fixed",
    )
    for name, checkpoint, norms in args.checkpoint:
        provenance.with_checkpoint(Path(checkpoint), role=name).with_checkpoint(Path(norms), role=f"{name}_norms")
    provenance.write(args.out_dir)
    diagnostics = []
    metadata = []
    for name, checkpoint, norms in args.checkpoint:
        model = load_curve_mil_model(Path(checkpoint), device).float().eval()
        model.set_alpha(args.alpha)
        model.requires_grad_(False)
        if not 0 <= args.median_index < model.num_quantiles:
            raise ValueError("median index outside checkpoint outputs")
        normalization = torch.load(norms, map_location="cpu")["vol_norm"]
        mean, std = float(normalization["mean"]), float(normalization["std"])
        for stem in stems:
            safe_name(stem)
            source = args.npz_dir / f"{stem}.npz"
            with np.load(source) as archive:
                video = archive["video"] if "video" in archive else archive["frames"]
            clip, indices, score = select_study_window(model, video, device, args.median_index, fixed_windows.get(stem))
            fixed_windows[stem] = indices.tolist()
            clip = clip.detach().clone().float()
            with torch.no_grad():
                output = model(clip)
            folder = args.out_dir / name / stem
            folder.mkdir(parents=True)
            payload = {"frames": clip[0, 0].cpu().numpy(), "frame_indices": indices,
                       "tubelet": np.array(model.tubelet_cfg), "median_index": args.median_index,
                       "v_q_ml": (output["v_q"][0] * std + mean).cpu().numpy(),
                       "edv_q_ml": (output["edv_q"][0] * std + mean).cpu().numpy(),
                       "esv_q_ml": (output["esv_q"][0] * std + mean).cpu().numpy(),
                       "w_ed": output["w_ed"][0].cpu().numpy(), "w_es": output["w_es"][0].cpu().numpy()}
            del output
            for baseline_name in args.baselines:
                baseline = make_baseline(clip, baseline_name)
                payload[f"baseline_{baseline_name}"] = baseline[0, 0].cpu().numpy()
                for target in ("edv", "esv"):
                    attribution, result = attribute_volume(
                        model, clip, baseline, mean, std, target, args.median_index,
                        steps=args.steps, internal_batch_size=args.internal_batch_size)
                    signed, mass = aggregate_tubelets(attribution, model.tubelet_cfg)
                    key = f"{baseline_name}_{target}"
                    payload[f"ig_{key}"] = attribution
                    payload[f"signed_{key}"] = signed
                    payload[f"mass_{key}"] = mass
                    diagnostics.append({"checkpoint": name, "stem": stem, "baseline": baseline_name, **result})
                    print(f"{name} {stem} {key}: residual={result['completeness_residual_ml']:.5f}mL "
                          f"step_L1={result['relative_l1_change']:.3f}", flush=True)
            np.savez_compressed(folder / "attributions.npz", **payload)
            metadata.append({"checkpoint": name, "stem": stem, "source_sha256": sha256_file(source),
                             "archive_sha256": sha256_file(folder / "attributions.npz"),
                             "frame_indices": indices.tolist(), "selector_score": score,
                             "norm_mean": mean, "norm_std": std,
                             "ed_chunk": int(payload["w_ed"][args.median_index].argmax()),
                             "es_chunk": int(payload["w_es"][args.median_index].argmax())})
        del model, clip, baseline
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(diagnostics).to_csv(args.out_dir / "diagnostics.csv", index=False)
    provenance.add(complete=True, exports=metadata, matched_windows=fixed_windows,
                   all_completeness_pass=all(row["completeness_pass"] for row in diagnostics),
                   all_step_stability_pass=all(row["step_stability_pass"] for row in diagnostics)).write(args.out_dir)
    (args.out_dir / "matched_windows.json").write_text(json.dumps(fixed_windows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs=3, action="append", required=True, metavar=("NAME", "CKPT", "NORMS"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["VAL", "TEST"], required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--npz_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--stems", nargs="+")
    parser.add_argument("--windows_json", type=Path)
    parser.add_argument("--baselines", nargs="+", choices=["black", "temporal_mean"], default=["black", "temporal_mean"])
    parser.add_argument("--steps", type=int, default=32, help="Also compute 2x steps; save the finer attribution")
    parser.add_argument("--internal_batch_size", type=int, default=1)
    parser.add_argument("--median_index", type=int, default=2, help="Must match trained tau=0.5 output")
    parser.add_argument("--alpha", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    export(parser.parse_args())


if __name__ == "__main__":
    main()