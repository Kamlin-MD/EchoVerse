"""Probe suite definition and registry.

Each suite is registered once and the runner iterates over the registry, so a
new suite is added by registration rather than by editing the runner loop.

A suite declares two properties and supplies one function.

``kind``
    ``"frozen"`` suites receive the model and a loader over live clips, because
    they perturb the input and cannot use cached forward passes (Suite A
    shuffles chunks). ``"cached"`` suites receive the three ``EmbeddingCache``
    splits; this covers every suite that fits a head on frozen features or
    reads the geometry of the embeddings.

``fits_head``
    Whether the suite trains anything. A suite that fits nothing gives the same
    result under every seed when the encoder is fully loaded, so the runner
    runs it once instead of once per seed. For a suite that does fit a head,
    declaring this wrongly would collapse the across-seed spread, so it is
    declared explicitly rather than inferred.

The function returns a list of :class:`SuiteOutput`, one per head. A suite with
no head returns a single entry with ``head=""``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass
class SuiteContext:
    """Everything a suite needs that is not the model or the embeddings."""

    cfg: Dict[str, Any]
    model_cfg: Dict[str, Any]
    device: Any
    embed_dim: int
    t_chunks: int
    enc_id: str
    seed: int
    head_batch: int

    def block(self, name: str) -> Dict[str, Any]:
        """The suite's own config block, empty when absent."""
        return self.cfg.get(name, {}) or {}


@dataclass
class SuiteOutput:
    """One head's per-study measurements.

    ``per_sample`` maps metric name to a sequence with one value per study, in
    the same order as ``stems``. ``extra`` carries scalars that describe the run
    rather than measure it — a temperature, a class balance — and is written
    into the summary row.
    """

    head: str
    per_sample: Dict[str, Sequence[float]]
    stems: List[str]
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeSuite:
    name: str
    kind: str
    run: Callable[..., List[SuiteOutput]]
    fits_head: bool
    summary: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("frozen", "cached"):
            raise ValueError(f"{self.name}: kind must be 'frozen' or 'cached', "
                             f"got {self.kind!r}")


SUITES: Dict[str, ProbeSuite] = {}


def register(suite: ProbeSuite) -> ProbeSuite:
    """Add *suite* to the registry, refusing to shadow an existing name."""
    if suite.name in SUITES:
        raise ValueError(f"suite {suite.name!r} is already registered")
    SUITES[suite.name] = suite
    return suite


def get(name: str) -> ProbeSuite:
    if name not in SUITES:
        raise KeyError(
            f"unknown suite {name!r}. Registered: {', '.join(sorted(SUITES))}. "
            "A suite is registered by importing its module in suites/__init__.py."
        )
    return SUITES[name]


def resolve(names: Sequence[str]) -> List[ProbeSuite]:
    """Registered suites for *names*, in the order given, refusing unknowns."""
    return [get(n) for n in names]


def needs_embeddings(suites: Sequence[ProbeSuite]) -> bool:
    return any(s.kind == "cached" for s in suites)
