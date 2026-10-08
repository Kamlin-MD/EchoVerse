"""Probe suites, registered on import.

Importing this package populates :data:`registry.SUITES`. A new suite must be
imported and registered here; otherwise the runner does not see it.
"""
from . import (
    suite_a_context,
    suite_b1_discriminator,
    suite_b2_soft_extrema,
)
from .registry import (  # noqa: F401
    SUITES,
    ProbeSuite,
    SuiteContext,
    SuiteOutput,
    get,
    needs_embeddings,
    register,
    resolve,
)

register(ProbeSuite(
    name="A", kind="frozen", run=suite_a_context._probe, fits_head=False,
    summary="Context sensitivity: does the representation of a chunk depend on "
            "its temporal context, and specifically at the phase chunks?",
))
register(ProbeSuite(
    name="B1", kind="cached", run=suite_b1_discriminator._probe, fits_head=True,
    summary="ED/ES chunk discriminator: can a read-out recover which chunk is "
            "ED and which is ES, out of 16?",
))
register(ProbeSuite(
    name="B2", kind="cached", run=suite_b2_soft_extrema._probe, fits_head=True,
    summary="Soft extrema: does one shared scalar read-out place its maximum "
            "at ED and its minimum at ES?",
))
