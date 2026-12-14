"""Per-frame LV cavity area from the EchoNet-Dynamic segmentation model.

The reference trajectory for the volume-time consilience study
(``docs/volume_time_consilience.md``). It reproduces EchoNet-Dynamic's own
inference as closely as practical, so that the reference is *their* model's
area curve and not a re-implementation of it:

* weights: ``deeplabv3_resnet50_random.pt`` from the EchoNet-Dynamic release
  (torchvision DeepLabV3-ResNet50, no auxiliary head, one output logit). They
  are third-party and not redistributed here. Download them from
  ``WEIGHTS_URL`` to ``weights/third_party/echonet_dynamic/``; the script
  checks the file against ``WEIGHTS_SHA256`` and refuses any other file
  unless ``--allow_unverified_weights`` is given;
* input: the original 112x112 RGB AVI, read with OpenCV and converted BGR->RGB,
  normalised per channel with a mean/std estimated from 128 random EchoNet TRAIN
  videos — the procedure of ``echonet.utils.get_mean_and_std``, re-seeded here
  and recorded in the provenance;
* area: number of pixels with logit > 0, per frame — EchoNet's ``size``.

What this reference is and is not
---------------------------------
It is a second model's estimate, not ground truth. It was trained on the
EchoNet TRAIN tracings, which were drawn only at ED and ES, so its behaviour on
intermediate frames is itself an extrapolation. It measures *area* in pixels;
volume scales roughly as area^1.5 under the area-length model, which is why the
evaluator reports a rank correlation next to Pearson. Our splits match
EchoNet's ``FileList.csv`` exactly, so VAL and TEST were never seen by this
model's training (its checkpoint selection used VAL loss; TEST is clean).

Output: ``--out_dir/lv_area.npz`` with one ``(T,)`` float32 array per stem
(pixel counts), plus ``lv_area_summary.csv`` (frame counts, area at the traced
ED/ES frames, the traced-area proxy) and run provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import load_manifest  # noqa: E402
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = REPO / "weights/third_party/echonet_dynamic/deeplabv3_resnet50_random.pt"
WEIGHTS_URL = ("https://github.com/douyang/EchoNetDynamic/releases/download/v1.0.0/"
               "deeplabv3_resnet50_random.pt")
# SHA-256 of the file the reported analysis used; identical to WEIGHTS_URL.
WEIGHTS_SHA256 = "b32ea45b8200e11298ff4021166ff8d187204fb0c27a937bcdb4c518ffcbe1ed"


def verify_weights(path: Path, allow_unverified: bool) -> str:
    """Return the file's SHA-256; stop unless it is the published EchoNet file."""
    if not path.exists():
        raise SystemExit(f"segmentation weights not found: {path}\n"
                         f"download them with:\n  mkdir -p {path.parent} && "
                         f"curl -L -o {path} {WEIGHTS_URL}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256 and not allow_unverified:
        raise SystemExit(f"{path} has SHA-256 {digest}, expected {WEIGHTS_SHA256} "
                         f"(the EchoNet-Dynamic release). Pass --allow_unverified_weights "
                         f"to proceed anyway; results will not match the reported analysis.")
    return digest


def load_avi(path: Path) -> np.ndarray:
    """(T, H, W, 3) float32 RGB in [0, 255], as ``echonet.utils.loadvideo``."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"no frames read from {path}")
    return np.stack(frames).astype(np.float32)


def build_model(weights: Path, device: torch.device) -> torch.nn.Module:
    model = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=None, weights_backbone=None, aux_loss=False)
    model.classifier[-1] = torch.nn.Conv2d(
        model.classifier[-1].in_channels, 1, kernel_size=model.classifier[-1].kernel_size)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def estimate_mean_std(video_dir: Path, train_stems, n: int, seed: int):
    rng = np.random.default_rng(seed)
    pick = rng.choice(sorted(train_stems), size=min(n, len(train_stems)), replace=False)
    s1 = np.zeros(3)
    s2 = np.zeros(3)
    count = 0
    for stem in pick:
        v = load_avi(video_dir / f"{stem}.avi").reshape(-1, 3).astype(np.float64)
        s1 += v.sum(0)
        s2 += (v * v).sum(0)
        count += v.shape[0]
    mean = s1 / count
    std = np.sqrt(s2 / count - mean ** 2)
    return mean.astype(np.float32), std.astype(np.float32), [str(s) for s in pick]


@torch.inference_mode()
def segment(model, video: np.ndarray, mean, std, device, batch: int) -> np.ndarray:
    x = (video - mean) / std
    x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
    areas = []
    for b in range(0, x.shape[0], batch):
        xb = x[b:b + batch].to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=xb.is_cuda):
            logit = model(xb)["out"][:, 0]
        areas.append((logit > 0).sum(dim=(1, 2)).float().cpu().numpy())
    return np.concatenate(areas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video_dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--ed_es_csv", required=True, type=Path)
    ap.add_argument("--splits", default="VAL,TEST")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--allow_unverified_weights", action="store_true")
    ap.add_argument("--norm_samples", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_studies", type=int, default=None)
    ap.add_argument("--stems", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    weights_sha = verify_weights(args.weights, args.allow_unverified_weights)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    full = load_manifest(args.manifest)
    train = set(full.stems_for_split("TRAIN"))
    stems = []
    for split in args.splits.split(","):
        stems += list(load_manifest(args.manifest, split=split.strip().upper()).stems)
    if set(stems) & train:
        raise SystemExit("requested stems overlap TRAIN")
    if args.stems:
        keep = set(args.stems.split(","))
        stems = [s for s in stems if s in keep]
    if args.max_studies:
        stems = stems[: args.max_studies]

    mean, std, norm_stems = estimate_mean_std(args.video_dir, train, args.norm_samples, args.seed)
    print(f"EchoNet-style normalisation from {len(norm_stems)} TRAIN videos: "
          f"mean {mean.round(2)}, std {std.round(2)}", flush=True)
    model = build_model(args.weights, device)

    ann = pd.read_csv(args.ed_es_csv)
    ann["stem"] = ann["stem"].astype(str)
    ann = ann.set_index("stem")

    areas, rows, failures, t0 = {}, [], [], time.time()
    for i, stem in enumerate(stems, start=1):
        try:
            video = load_avi(args.video_dir / f"{stem}.avi")
        except Exception as exc:
            failures.append({"stem": stem, "reason": str(exc)})
            continue
        a = segment(model, video, mean, std, device, args.batch_size)
        areas[stem] = a.astype(np.float32)
        row = {"stem": stem, "T_avi": len(a)}
        if stem in ann.index:
            r = ann.loc[stem]
            for ev in ("ED", "ES"):
                f = int(r[f"{ev}Frame"])
                row[f"{ev}_frame"] = f
                row[f"seg_area_{ev}"] = float(a[f]) if 0 <= f < len(a) else np.nan
                row[f"traced_area_proxy_{ev}"] = float(r[f"{ev}_area_proxy"])
        rows.append(row)
        if i % 100 == 0 or i == len(stems):
            print(f"[{i}/{len(stems)}] {(time.time()-t0)/60:.1f} min", flush=True)

    np.savez_compressed(args.out_dir / "lv_area.npz", **areas)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out_dir / "lv_area_summary.csv", index=False)
    pd.DataFrame(failures, columns=["stem", "reason"]).to_csv(args.out_dir / "failures.csv", index=False)

    sanity = {}
    for ev in ("ED", "ES"):
        cols = [f"seg_area_{ev}", f"traced_area_proxy_{ev}"]
        if set(cols) <= set(summary.columns):
            d = summary[cols].dropna()
            sanity[f"pearson_seg_vs_traced_{ev}"] = float(d.corr().iloc[0, 1]) if len(d) > 2 else None
    if {"seg_area_ED", "seg_area_ES"} <= set(summary.columns):
        sanity["frac_seg_ED_gt_ES"] = float((summary.seg_area_ED > summary.seg_area_ES).mean())
    print("sanity:", sanity)

    (RunProvenance(stage="segment_lv_area", seed=args.seed,
                   effective_config={"splits": args.splits, "weights": str(args.weights),
                                     "norm_samples": args.norm_samples,
                                     "area_definition": "pixels with logit > 0 (EchoNet 'size')"})
     .with_dataset(full.provenance())
     .with_checkpoint(args.weights, role="echonet_segmentation")
     .add(weights_sha256=weights_sha, weights_verified=weights_sha == WEIGHTS_SHA256,
          norm_mean=mean.tolist(), norm_std=std.tolist(), norm_stems=norm_stems,
          n_studies=len(areas), n_failures=len(failures), sanity=sanity)
     ).write(args.out_dir)


if __name__ == "__main__":
    main()
