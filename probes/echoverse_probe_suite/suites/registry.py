"""What a probe suite is, so that adding one is a registration.

Before this, every suite was inlined in ``run_probes.run`` — 257 lines of a
645-line file — and adding one meant editing that loop in three places: the
enable check, the body, and the teardown. Three suites were tolerable; the
cyclicality, phase-discrimination and order probes are not.

A suite declares two things about itself and supplies one function.

``kind``
    ``"frozen"`` suites see the model and a loader over live clips, because they
    perturb the *input* and their forwards cannot come from a cache — Suite A
    shuffles chunks. ``"cached"`` suites see the three ``EmbeddingCache``
    splits, which is everything that fits a head on frozen features, and
    everything that reads the geometry of the embeddings.

``fits_head``
    Whether the suite trains anything. A suite that fits nothing gives an
    identical answer under every seed when the encoder is fully loaded, so the
    runner runs it once instead of once per seed. Getting this wrong is
    expensive rather than incorrect, except for a suite that *does* fit, where
    it would silently collapse the across-seed spread — hence a declaration
    rather than a guess.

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
