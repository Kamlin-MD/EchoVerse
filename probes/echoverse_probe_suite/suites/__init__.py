"""Probe suites, registered on import.

Importing this package is what populates :data:`registry.SUITES`. A suite that
is not imported here does not exist as far as the runner is concerned, which is
the one thing to remember when adding one.
"""
from . import (
    suite_a_context,
    suite_b1_discriminator,
    suite_b2_soft_extrema,
    suite_c_cyclicality,
    suite_d_phase_identity,
    suite_e_order,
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
register(ProbeSuite(
    name="C", kind="cached", run=suite_c_cyclicality._probe, fits_head=False,
    summary="Cyclicality: does the chunk trajectory trace the cardiac cycle, "
            "keyed on a period measured in pixel space?",
))
register(ProbeSuite(
    name="D", kind="cached", run=suite_d_phase_identity._probe, fits_head=True,
    summary="Phase identity: can a single chunk embedding be classified ED, ES "
            "or neither, in absolute terms rather than by comparison?",
))
register(ProbeSuite(
    name="E", kind="cached", run=suite_e_order._probe, fits_head=True,
    summary="Temporal order: which of two chunks came first, and how does that "
            "vary with their separation?",
))
