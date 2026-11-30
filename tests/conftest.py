"""Shared helpers: build a synthetic pair and measure it with its own truth boxes."""

from __future__ import annotations

import numpy as np
import pytest

from dustlab.synth import SynthPair, SynthParams, make_pair


def synth(**knobs) -> SynthPair:
    return make_pair(SynthParams(**knobs))


def as_float(pair: SynthPair) -> tuple[np.ndarray, np.ndarray]:
    return pair.before.astype(np.float64), pair.after.astype(np.float64)


def run(pair: SynthPair, use_ref: bool = False, **kwargs):
    """Measure a synthetic pair inside its ROI, optionally with the gray patch."""
    from dustlab.measure import measure_arrays

    before, after = as_float(pair)
    ref = tuple(pair.truth["ref"]) if use_ref else None
    return measure_arrays(before, after, roi=tuple(pair.truth["roi"]), ref=ref, **kwargs)


def codes(result) -> set[str]:
    return {flag.code for flag in result.flags}


@pytest.fixture(scope="session")
def plain() -> SynthPair:
    """Regression case 1: plain removal, true 79.7%."""
    return synth(remove=0.797)


@pytest.fixture(scope="session")
def smear() -> SynthPair:
    """Regression case 2: half the mass left, spread over twice the area."""
    return synth(remove=0.5, smear=2.0)


@pytest.fixture(scope="session")
def clump() -> SynthPair:
    """Dust piled into half the area. Dimmer dust so the pile does not clip."""
    return synth(remove=0.3, clump=2.0, brightness=110.0)


@pytest.fixture(scope="session")
def drift() -> SynthPair:
    """Regression case 3: AFTER photo 10% darker."""
    return synth(remove=0.797, drift=0.9)
