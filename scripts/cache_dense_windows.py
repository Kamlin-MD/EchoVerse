"""Run the MIL model on every admissible window start, at several frame strides.

This is the only GPU step of the volume-time consilience study
(``docs/volume_time_consilience.md``). It caches, per study and per frame stride
``s``, the latent volume curve of the window starting at *every* source frame.
Any coarser window step is a subsample of this cache, so the whole
stride x step x aggregation sweep afterwards runs on the CPU without another
forward pass.

Window geometry is deliberately the training geometry with two parameters freed:
32 sampled frames, 2-frame tubelets, a fixed ``s`` inside the window. Training
chose ``s`` from clip length (2 or 4 for nearly all EchoNet clips) and aligned
starts to even frames; here ``s`` is swept and starts are dense. A clip shorter
than the span at ``s`` simply has no windows at that ``s`` — it is not silently
re-strided, because that would make two configurations evaluate different
objects under one label. The evaluator handles the common-subset bookkeeping.

Also stored: the per-frame mean pixel intensity of the model's own input. It is
the trivial image statistic the consilience test is benchmarked against. The
evaluator scores it by |r| so that its sign does not have to be guessed. (The
sign turned out to be positive in 81% of TEST studies, opposite to the naive
"dark blood pool" expectation; |r| is the conservative choice either way.)

Output, one ``<stem>.npz`` per study under ``--out_dir/windows``:
    T                          clip length used
    frame_mean_intensity       (T,)
    s{s}_starts                (n,) window starts
    s{s}_v_q_ml                (n, Q, 16) decoded latent curve, all quantiles
    s{s}_edv_q_ml, s{s}_esv_q_ml  (n, Q) soft-pooled volumes per window
    s{s}_entropy               (n,) selector-entropy score (median quantile)
    taus, frame_strides

Resumable: an existing study file is skipped. Run provenance (checkpoint and
manifest hashes, split isolation) is written at the end.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.eval_dataset import preprocess_video_spatial  # noqa: E402
from echoverse_mae.data.manifest import load_manifest  # noqa: E402
from echoverse_mae.inference.stitch import dense_starts  # noqa: E402
from echoverse_mae.inference.windows import compute_entropy_score  # noqa: E402
from echoverse_mae.models.loading import load_curve_mil_model  # noqa: E402
from echoverse_mae.utils.normalization import ZScoreNorm  # noqa: E402
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402
from echoverse_mae.utils.seed import set_global_seed  # noqa: E402

L = 32


def load_video(npz_path: Path) -> np.ndarray:
    with np.load(npz_path) as z:
        video = np.asarray(z["video"] if "video" in z else z["frames"])
    if video.ndim == 3:
        video = video[..., None]
    return preprocess_video_spatial(video, target_size=112)


@torch.inference_mode()
def run_windows(model, video_gpu: torch.Tensor, starts: List[int], s: int,
                batch_size: int):
    """Forward every start at stride ``s``; ``video_gpu`` is (C, T, H, W)."""
    offsets = torch.arange(L, device=video_gpu.device) * s
    out = {k: [] for k in ("v_q", "edv_q", "esv_q", "w_ed", "w_es")}
    for b in range(0, len(starts), batch_size):
        st = torch.tensor(starts[b:b + batch_size], device=video_gpu.device)
        idx = st[:, None] + offsets[None, :]                       # (B, L)
        clips = video_gpu[:, idx].permute(1, 0, 2, 3, 4)            # (B, C, L, H, W)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=video_gpu.is_cuda):
            o = model(clips.contiguous())
        for k in out:
            out[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--norms", required=True, type=Path)
    ap.add_argument("--npz_dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--frame_strides", default="1,2,3,4")
    ap.add_argument("--median_q_idx", type=int, default=2)
    ap.add_argument("--taus", default="0.05,0.25,0.5,0.75,0.95",
                    help="Quantile levels of the model head (as in eval_window_policies).")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_studies", type=int, default=None)
    ap.add_argument("--stems", default=None,
                    help="Comma-separated stems to restrict to (pilots).")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_global_seed(args.seed)
    strides = [int(x) for x in args.frame_strides.split(",")]
    win_dir = args.out_dir / "windows"
    win_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type != "cuda":
        print("WARNING: running on CPU; this stage is ~100x slower.", flush=True)

    manifest = load_manifest(args.manifest, split=args.split.upper())
    train = set(manifest.stems_for_split("TRAIN"))
    stems = list(manifest.stems)
    if set(stems) & train:
        raise SystemExit("evaluated stems overlap TRAIN; refusing to run")
    if args.stems:
        keep = set(args.stems.split(","))
        stems = [s for s in stems if s in keep]
    if args.max_studies:
        stems = stems[: args.max_studies]

    model = load_curve_mil_model(args.ckpt, device).eval()
    norms = torch.load(args.norms, map_location="cpu")
    vol_norm = ZScoreNorm(**norms["vol_norm"])
    taus = np.array([float(t) for t in args.taus.split(",")], dtype=np.float32)
    if len(taus) != model.num_quantiles or abs(taus[args.median_q_idx] - 0.5) > 1e-6:
        raise SystemExit(f"--taus {args.taus} does not match the model's "
                         f"{model.num_quantiles} quantiles / median index")

    failures, n_done, n_windows, t0 = [], 0, 0, time.time()
    for i, stem in enumerate(stems, start=1):
        dst = win_dir / f"{stem}.npz"
        if dst.exists():
            continue
        try:
            video = load_video(args.npz_dir / f"{stem}.npz")
        except Exception as exc:  # one corrupt clip must not end a long run
            failures.append({"stem": stem, "reason": f"load: {exc}"})
            continue
        T = int(video.shape[0])
        rec = {"T": np.int64(T), "taus": taus, "frame_strides": np.array(strides),
               "frame_mean_intensity": video.reshape(T, -1).mean(axis=1).astype(np.float32)}
        vg = torch.from_numpy(video).permute(3, 0, 1, 2).contiguous().to(device)
        for s in strides:
            starts = dense_starts(T, s, L)
            rec[f"s{s}_starts"] = np.asarray(starts, dtype=np.int32)
            if not starts:
                continue
            o = run_windows(model, vg, starts, s, args.batch_size)
            rec[f"s{s}_v_q_ml"] = vol_norm.decode(o["v_q"]).astype(np.float32)
            rec[f"s{s}_edv_q_ml"] = vol_norm.decode(o["edv_q"]).astype(np.float32)
            rec[f"s{s}_esv_q_ml"] = vol_norm.decode(o["esv_q"]).astype(np.float32)
            rec[f"s{s}_entropy"] = np.array(
                [compute_entropy_score(o["w_ed"][j], o["w_es"][j], med_idx=args.median_q_idx)
                 for j in range(len(starts))], dtype=np.float32)
            n_windows += len(starts)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **rec)
        tmp.rename(dst)
        n_done += 1
        if n_done % 25 == 0 or i == len(stems):
            el = time.time() - t0
            print(f"[{i}/{len(stems)}] {n_done} cached, {n_windows} windows, "
                  f"{el/60:.1f} min, {1e3*el/max(n_windows,1):.1f} ms/window", flush=True)

    pd.DataFrame(failures, columns=["stem", "reason"]).to_csv(args.out_dir / "failures.csv", index=False)
    (RunProvenance(stage="cache_dense_windows", seed=args.seed,
                   effective_config={"split": args.split.upper(), "frame_strides": strides,
                                     "median_q_idx": args.median_q_idx, "L": L,
                                     "window_starts": "dense (every frame)"})
     .with_dataset(manifest.provenance())
     .with_checkpoint(args.ckpt, role="model")
     .with_checkpoint(args.norms, role="norms")
     .add(n_studies_requested=len(stems), n_cached_this_run=n_done,
          n_failures=len(failures),
          split_isolation={"split_isolation_checked": True, "n_evaluated_rows_also_in_train": 0})
     ).write(args.out_dir)
    print(f"done: {n_done} new, {len(failures)} failures -> {win_dir}")


if __name__ == "__main__":
    main()
