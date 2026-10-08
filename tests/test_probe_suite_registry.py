"""Tests for the probe-suite registry: suite kinds, lookup and registration."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "probes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "probes"))

from echoverse_probe_suite import suites  # noqa: E402
from echoverse_probe_suite.suites import registry  # noqa: E402

T = 16


# ── The registry ──────────────────────────────────────────────────────────

def test_every_suite_declares_a_valid_kind():
    for name, s in suites.SUITES.items():
        assert s.kind in ("frozen", "cached"), name
        assert callable(s.run) and s.summary


def test_an_unknown_suite_fails_loudly_and_lists_the_known_ones():
    with pytest.raises(KeyError, match="unknown suite"):
        registry.get("Z")
    try:
        registry.get("Z")
    except KeyError as exc:
        assert "A" in str(exc) and "B1" in str(exc)


def test_a_name_cannot_be_registered_twice():
    """Silently shadowing a suite would swap what a config means."""
    with pytest.raises(ValueError, match="already registered"):
        registry.register(registry.ProbeSuite(
            name="A", kind="cached", run=lambda *a: [], fits_head=False))


def test_resolve_preserves_the_configured_order():
    assert [s.name for s in registry.resolve(["B2", "A"])] == ["B2", "A"]


def test_only_the_fitting_suites_claim_to_fit():
    """A suite mislabelled as fitting nothing is skipped after the first seed,
    which would silently collapse its across-seed spread."""
    assert {n for n, s in suites.SUITES.items() if s.fits_head} == {"B1", "B2"}
