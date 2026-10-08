"""Dataset and dataloaders for the probe suite.

Partitioning
------------
The probe partition is given by two explicit CSVs, ``data.train_csv`` and
``data.val_csv``, written by ``scripts/build_probe_dataset.py``. Under that
script's default the two files are the EchoNet-Dynamic TRAIN and VAL splits, so
probe heads are fitted on studies the encoder pretrained on and scored on
studies held out from pretraining, and no study from the downstream TEST split
takes part in encoder selection.

Earlier revisions took a single pooled ``csv_path`` and re-partitioned it with
``random_split(train_ratio, val_ratio)``. That discarded the partition the
builder had written, and drew probe-training and probe-validation studies from
the same pool, so official TEST studies landed on both sides. Configurations in
that shape are rejected rather than silently reinterpreted; see
``_reject_legacy_pooled_config``.

Three partitions, not two
-------------------------
Probe heads early-stop on a loss, and that loss must not come from the studies
the encoder is then scored on. It previously did: heads were fitted with
early stopping on probe-validation loss and then evaluated on those same
studies, so every reported number was the best of up to 50 epochs *as measured
on the evaluation set*. The optimism that buys is not constant across encoders
— an encoder whose head overfits sooner harvests more of it — so it biases the
very comparison the suite exists to make.

``probe-train`` is therefore split once into:

``fit``        the studies gradient steps are taken on;
``inner_val``  the studies early stopping reads, held out from fitting;
``val``        untouched, and the only partition any metric is reported on.

The fit/inner_val boundary is a deterministic function of the study identifiers
(see :func:`inner_split_mask`), not of a run seed, so every encoder and every
seed sees exactly the same partition. If it were drawn per run, two encoders
would differ by their partition as well as by their weights.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# Preprocessed clips are written by scripts/preprocess_to_npz.py as float32 in
# [0, 1]. Anything outside this band means the wrong NPZ tree is configured.
_MAX_EXPECTED_VALUE = 1.5

REQUIRED_COLUMNS = ("stem", "start_idx", "ED_chunk", "ES_chunk")


class ProbeDataset(Dataset):
    """ED/ES chunk-annotated clips for the probe suite.

    Each sample provides:
        - video    : (1, 32, 112, 112) float32, in the encoder's native [0, 1] scale
        - ED_chunk : int in [0, num_chunks)
        - ES_chunk : int in [0, num_chunks)
        - stem     : str identifier

    The clip is cut at the row's ``start_idx``/``stride``, which the builder chose
    so that both annotated frames fall on sampled positions. Scaling is *not*
    applied here: the NPZ already holds float32 in [0, 1], the same values the
    encoder saw during pretraining, and dividing again by 255 would present it
    with inputs two orders of magnitude below its training distribution.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        npz_dir: Path,
        num_chunks: int = 16,
        frames_per_chunk: int = 2,
        shuffle_chunks: bool = False,
        shuffle_seed: int = 0,
    ):
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"Probe CSV is missing required column(s) {missing}. "
                "Rebuild it with scripts/build_probe_dataset.py."
            )
        self.df = df.reset_index(drop=True)
        self.npz_dir = Path(npz_dir)
        self.num_chunks = num_chunks
        self.frames_per_chunk = frames_per_chunk
        self.total_frames = num_chunks * frames_per_chunk
        self.shuffle_chunks = shuffle_chunks
        self.shuffle_seed = shuffle_seed

    def __len__(self) -> int:
        return len(self.df)

    def _permute_chunks(self, clip: np.ndarray, ed_chunk: int, es_chunk: int,
                        idx: int) -> tuple[np.ndarray, int, int]:
        """Reorder the clip's temporal chunks, carrying the labels along.

        The ablation asks whether the encoder's phase signal comes from genuine
        temporal dynamics or from per-frame appearance. Permuting the chunks
        destroys the cardiac sequence while leaving every frame intact, so an
        encoder that recognises "large cavity" frame by frame is unaffected and
        one that reads the cycle is not.

        The labels move with the content. Permuting the clip and keeping the
        original indices would instead make the task unanswerable, which
        measures nothing. The permutation is a fixed property of each study, so
        probe-training and scoring see the same reordering.
        """
        rng = np.random.default_rng([self.shuffle_seed, idx])
        perm = rng.permutation(self.num_chunks)

        chunked = clip.reshape(self.num_chunks, self.frames_per_chunk, *clip.shape[1:])
        chunked = chunked[perm]
        clip = chunked.reshape(self.total_frames, *clip.shape[1:])

        # clip_new[i] holds the chunk that was at perm[i], so the chunk formerly
        # at position `old` now sits at argsort(perm)[old].
        new_position = np.argsort(perm)
        return clip, int(new_position[ed_chunk]), int(new_position[es_chunk])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        stem = str(row["stem"]).strip()

        npz_path = self.npz_dir / f"{stem}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing: {npz_path}")

        z = np.load(npz_path, allow_pickle=False)
        video = z["video"].astype(np.float32)

        start_idx = int(row["start_idx"])
        stride = int(row.get("stride", 1))
        indices = start_idx + np.arange(self.total_frames) * stride
        indices = np.clip(indices, 0, len(video) - 1)

        clip = video[indices]
        if clip.ndim == 4:  # (T, H, W, C)
            clip = clip.squeeze(-1)

        peak = float(clip.max()) if clip.size else 0.0
        if peak > _MAX_EXPECTED_VALUE:
            raise ValueError(
                f"{npz_path.name} holds values up to {peak:.1f}; the probe suite "
                f"expects preprocessed float32 clips in [0, 1]. Point data.npz_dir "
                "at the output of scripts/preprocess_to_npz.py."
            )

        ed_chunk = max(0, min(self.num_chunks - 1, int(row["ED_chunk"])))
        es_chunk = max(0, min(self.num_chunks - 1, int(row["ES_chunk"])))

        if self.shuffle_chunks:
            clip, ed_chunk, es_chunk = self._permute_chunks(clip, ed_chunk, es_chunk, idx)

        clip = torch.from_numpy(np.ascontiguousarray(clip)).float().unsqueeze(0)  # (1,T,H,W)

        return {
            "video": clip,
            "ED_chunk": ed_chunk,
            "ES_chunk": es_chunk,
            "stem": stem,
        }


def _reject_legacy_pooled_config(data_cfg: Dict[str, Any]) -> None:
    """Refuse the pooled-CSV + ratio configuration that re-partitioned at random."""
    legacy = [k for k in ("csv_path", "train_ratio", "val_ratio") if k in data_cfg]
    if legacy:
        raise ValueError(
            "Probe config uses the retired pooled-split keys "
            f"{sorted(legacy)}. That path re-partitioned the candidate pool with "
            "random_split, so probe heads trained on studies from the downstream "
            "TEST split and encoder selection was informed by them. Replace those "
            "keys with:\n"
            "    data:\n"
            "      train_csv: <..._train.csv>\n"
            "      val_csv:   <..._val.csv>\n"
            "built by scripts/build_probe_dataset.py."
        )


def inner_split_mask(df: pd.DataFrame, frac: float, salt: str = "echoverse-probe-inner") -> np.ndarray:
    """Boolean mask selecting the early-stopping studies out of probe-train.

    Assignment is a deterministic hash of the study identifier, stratified by ED
    chunk. Two properties matter and neither survives an RNG draw:

    *Identical across arms.* Every encoder and seed gets the same fit/inner_val
    boundary, so a difference between two encoders is a difference between
    encoders. A per-run draw would add partition variance to a comparison whose
    whole purpose is to attribute variance to pretraining.

    *Independent of input order.* The mask depends on the stems present, not on
    the row order of the CSV, so a rebuilt candidate table with the same studies
    reproduces the same partition.

    Stratifying by ED chunk keeps the 16-way label space covered on both sides;
    a plain hash would leave thin chunks absent from ``inner_val`` and make its
    loss a noisier stopping signal than it needs to be.
    """
    if not 0.0 < frac < 0.5:
        raise ValueError(
            f"data.inner_val_frac must be in (0, 0.5); got {frac}. Early stopping "
            "needs a real holdout, and taking half of probe-train for it wastes "
            "the studies the head is meant to learn from."
        )

    def rank(stem: str) -> int:
        return int.from_bytes(
            hashlib.blake2b(f"{salt}:{stem}".encode(), digest_size=8).digest(), "big"
        )

    mask = np.zeros(len(df), dtype=bool)
    stratify_by = "ED_chunk" if "ED_chunk" in df.columns else None
    groups = ([df.index] if stratify_by is None
              else [idx for _, idx in df.groupby(stratify_by, sort=True).groups.items()])

    positions = {label: i for i, label in enumerate(df.index)}
    for members in groups:
        ordered = sorted(members, key=lambda i: rank(str(df.at[i, "stem"])))
        # At least one study per stratum once the stratum has two, so no ED chunk
        # is represented on only one side of the boundary.
        n_inner = min(len(ordered) - 1, max(1, int(round(len(ordered) * frac)))) \
            if len(ordered) > 1 else 0
        for i in ordered[:n_inner]:
            mask[positions[i]] = True
    return mask


def _load_partition(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Probe {name} CSV not found: {path}. Build it with "
            "scripts/build_probe_dataset.py."
        )
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Probe {name} CSV is empty: {path}")
    return df


def get_dataloaders(cfg: Dict[str, Any]) -> Dict[str, DataLoader]:
    """Build the fit, early-stopping and evaluation loaders from partition CSVs.

    Expected config::

        data:
          train_csv: path to the probe-train CSV
          val_csv:   path to the probe-validation CSV
          npz_dir:   directory of {stem}.npz preprocessed clips
          batch_size: int
          num_workers: int
          inner_val_frac: 0.15    # of probe-train, for early stopping
          eval_split: "val"
        model:
          t_chunks: int
          frames_per_chunk: int

    Returns loaders keyed ``fit``, ``inner_val`` and ``val``. Only ``val`` is
    ever scored; see the module docstring for why the third partition exists.
    """
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})

    _reject_legacy_pooled_config(data_cfg)

    for key in ("train_csv", "val_csv", "npz_dir"):
        if not data_cfg.get(key):
            raise ValueError(f"Probe config is missing required data.{key}.")

    eval_split = data_cfg.get("eval_split", "val")
    if eval_split != "val":
        raise ValueError(
            f"data.eval_split must be 'val' (got {eval_split!r}). The probe suite "
            "scores encoders on the held-out probe-validation partition only."
        )

    npz_dir = Path(data_cfg["npz_dir"])
    batch_size = int(data_cfg.get("batch_size", 16))
    num_workers = int(data_cfg.get("num_workers", 4))
    num_chunks = int(model_cfg.get("t_chunks", 16))
    frames_per_chunk = int(model_cfg.get("frames_per_chunk", 2))
    inner_frac = float(data_cfg.get("inner_val_frac", 0.15))

    probe_train = _load_partition(Path(data_cfg["train_csv"]), "train")
    probe_val = _load_partition(Path(data_cfg["val_csv"]), "val")

    overlap = set(probe_train["stem"]) & set(probe_val["stem"])
    if overlap:
        raise ValueError(
            f"{len(overlap)} study/studies appear in both probe partitions "
            f"(e.g. {sorted(overlap)[:5]}). The partition must be disjoint."
        )

    inner_mask = inner_split_mask(probe_train, inner_frac)
    partitions = {
        "fit": probe_train[~inner_mask].reset_index(drop=True),
        "inner_val": probe_train[inner_mask].reset_index(drop=True),
        "val": probe_val,
    }
    if partitions["inner_val"].empty:
        raise ValueError(
            f"The inner early-stopping split is empty at inner_val_frac="
            f"{inner_frac} over {len(probe_train)} probe-train studies."
        )

    seed = int(cfg.get("runner", {}).get("seeds", [42])[0])
    generator = torch.Generator().manual_seed(seed)

    loaders: Dict[str, DataLoader] = {}
    for name, df in partitions.items():
        dataset = ProbeDataset(
            df=df,
            npz_dir=npz_dir,
            num_chunks=num_chunks,
            frames_per_chunk=frames_per_chunk,
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "fit"),
            num_workers=num_workers,
            pin_memory=True,
            generator=generator if name == "fit" else None,
        )

    print(
        f"[probe data] fit={len(partitions['fit'])}  "
        f"inner_val={len(partitions['inner_val'])} (early stopping)  "
        f"val={len(partitions['val'])} (scored)   "
        f"— fit/inner_val split deterministically from probe-train"
    )
    return loaders


def with_chunk_shuffle(dataset: ProbeDataset, shuffle_seed: int = 0) -> ProbeDataset:
    """A copy of *dataset* that permutes each study's temporal chunks.

    Used by the winner-only component ablation; see
    :meth:`ProbeDataset._permute_chunks`.
    """
    return ProbeDataset(
        df=dataset.df,
        npz_dir=dataset.npz_dir,
        num_chunks=dataset.num_chunks,
        frames_per_chunk=dataset.frames_per_chunk,
        shuffle_chunks=True,
        shuffle_seed=shuffle_seed,
    )
