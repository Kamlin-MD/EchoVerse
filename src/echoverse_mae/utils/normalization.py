from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np


@dataclass
class ZScoreNorm:
    mean: float
    std: float

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + 1e-8)

    def decode(self, x: np.ndarray) -> np.ndarray:
        return x * (self.std + 1e-8) + self.mean


def fit_zscore(values: np.ndarray) -> ZScoreNorm:
    values = np.asarray(values, dtype=np.float32)
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    if std < 1e-6:
        std = 1.0
    return ZScoreNorm(mean=mean, std=std)


# ── target coordinate systems ────────────────────────────────────────────────
# The reported model normalises EDV and ESV together, which is what puts both
# on one coordinate and is a precondition for the shared-value read-out. The
# read-out ablation needs the alternatives as first-class options, because an
# independent-head arm that inherited the shared scaling would still share the
# coordinate and so would not be the control it claims to be. Kept here, beside
# ZScoreNorm, so the trainer and the evaluator cannot disagree about how a
# checkpoint's outputs decode. See docs/ablations.md.

SHARED = "shared"
INDEPENDENT = "independent"
EF = "ef"
NORMALISATION_MODES = (SHARED, INDEPENDENT, EF)

# Volumes below this are not a usable EF denominator; a training label at or
# under it indicates a broken manifest row rather than a small ventricle.
_MIN_EDV_ML = 1e-6


def ef_fraction(edv_ml: np.ndarray, esv_ml: np.ndarray) -> np.ndarray:
    """EF as a fraction, NaN where EDV cannot be divided by."""
    edv = np.asarray(edv_ml, dtype=np.float64)
    esv = np.asarray(esv_ml, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(edv > _MIN_EDV_ML, (edv - esv) / edv, np.nan)


@dataclass
class TargetNorms:
    """The normalisers a read-out arm trains and predicts in.

    ``mode`` is one of:

    ``shared``       one mean and standard deviation fitted to the EDV and ESV
                     labels concatenated. Both outputs live in one coordinate.
                     This is the reported model.
    ``independent``  EDV and ESV each get their own. Nothing relates the two
                     output scales.
    ``ef``           a single normaliser fitted to the EF fractions. The volume
                     normaliser is still recorded, unused, so a reader can see
                     the label scale the arm declined to predict.
    """

    mode: str
    edv: ZScoreNorm
    esv: ZScoreNorm
    ef: Optional[ZScoreNorm] = None

    def __post_init__(self) -> None:
        if self.mode not in NORMALISATION_MODES:
            raise ValueError(
                f"unknown normalisation mode {self.mode!r}; expected one of {NORMALISATION_MODES}"
            )
        if self.mode == EF and self.ef is None:
            raise ValueError("mode 'ef' requires an EF normaliser")

    @classmethod
    def fit(cls, edv_ml: np.ndarray, esv_ml: np.ndarray, mode: str = SHARED) -> "TargetNorms":
        edv_ml = np.asarray(edv_ml, dtype=np.float32)
        esv_ml = np.asarray(esv_ml, dtype=np.float32)
        if mode == SHARED:
            shared = fit_zscore(np.concatenate([edv_ml, esv_ml], axis=0))
            return cls(mode=SHARED, edv=shared, esv=shared)
        if mode == INDEPENDENT:
            return cls(mode=INDEPENDENT, edv=fit_zscore(edv_ml), esv=fit_zscore(esv_ml))
        if mode == EF:
            shared = fit_zscore(np.concatenate([edv_ml, esv_ml], axis=0))
            ef = ef_fraction(edv_ml, esv_ml)
            ef = ef[np.isfinite(ef)]
            if ef.size == 0:
                raise ValueError("no finite EF labels to fit an EF normaliser on")
            return cls(mode=EF, edv=shared, esv=shared, ef=fit_zscore(ef))
        raise ValueError(f"unknown normalisation mode {mode!r}")

    @property
    def is_shared(self) -> bool:
        return self.mode == SHARED

    @property
    def volume_std(self) -> float:
        """A single volume scale, for reporting a normalised volume score.

        Under ``independent`` there is no single scale, so the mean of the two
        is used and the choice is recorded in provenance. A normalised score
        built this way is comparable across arms only because the denominator
        is a property of the labels, not of the model.
        """
        if self.is_shared:
            return float(self.edv.std)
        return float(0.5 * (self.edv.std + self.esv.std))

    def payload(self) -> Dict[str, Dict[str, float]]:
        """What gets written to ``norms.pt``.

        ``shared`` writes the ``vol_norm`` key the existing evaluator already
        reads, and ``independent`` writes the ``edv_norm``/``esv_norm`` pair it
        already falls back to, so no arm needs a new decoding path there.
        """
        if self.mode == SHARED:
            return {"vol_norm": dict(self.edv.__dict__)}
        if self.mode == INDEPENDENT:
            return {
                "edv_norm": dict(self.edv.__dict__),
                "esv_norm": dict(self.esv.__dict__),
            }
        return {
            "ef_norm": dict(self.ef.__dict__),  # type: ignore[union-attr]
            "vol_norm": dict(self.edv.__dict__),
        }

    @classmethod
    def load(cls, blob: Dict[str, Dict[str, float]]) -> "TargetNorms":
        """Reconstruct from a ``norms.pt`` payload, including legacy files."""
        if "ef_norm" in blob:
            shared = ZScoreNorm(**blob["vol_norm"]) if "vol_norm" in blob else ZScoreNorm(0.0, 1.0)
            return cls(mode=EF, edv=shared, esv=shared, ef=ZScoreNorm(**blob["ef_norm"]))
        if "edv_norm" in blob and "esv_norm" in blob and "vol_norm" not in blob:
            return cls(
                mode=INDEPENDENT,
                edv=ZScoreNorm(**blob["edv_norm"]),
                esv=ZScoreNorm(**blob["esv_norm"]),
            )
        if "vol_norm" in blob:
            shared = ZScoreNorm(**blob["vol_norm"])
            return cls(mode=SHARED, edv=shared, esv=shared)
        raise ValueError(
            f"norms payload has none of vol_norm, edv_norm/esv_norm, ef_norm. Keys: {sorted(blob)}"
        )

    def describe(self) -> Dict[str, object]:
        """Provenance record of the coordinate system actually used."""
        record: Dict[str, object] = {
            "mode": self.mode,
            "edv": {"mean": float(self.edv.mean), "std": float(self.edv.std)},
            "esv": {"mean": float(self.esv.mean), "std": float(self.esv.std)},
            "volume_std_for_normalised_score": self.volume_std,
        }
        if self.ef is not None:
            record["ef"] = {"mean": float(self.ef.mean), "std": float(self.ef.std)}
        return record
