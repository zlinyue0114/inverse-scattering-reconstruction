"""Forward-model tests.

These render, so they use a deliberately coarse setup: a handful of wide pixels
and few samples.  They check behaviour that must hold at any sample count - the
limits, the ordering, the geometry - never a specific radiance value, which
would only pin down the noise.
"""

import numpy as np
import pytest

from isr import Medium, Setup, profile_axis_mm, render_profile

FAST = Setup(width_px=24, height_px=2, spp=48, max_depth=128)


def _halves(profile):
    n = len(profile) // 4
    return profile[:n].mean(), profile[-n:].mean()


def test_profile_shape_and_axis():
    profile = render_profile(Medium(1.0, 0.8, 0.0), FAST, seed=1)
    axis = profile_axis_mm(FAST)
    assert profile.shape == (FAST.width_px,)
    assert axis.shape == (FAST.width_px,)
    assert axis[0] < 0 < axis[-1]
    assert np.isfinite(profile).all()


def test_transparent_medium_reproduces_the_bare_target():
    """With no medium the profile must be the calibration step itself."""
    profile = render_profile(Medium(1e-8, 0.5, 0.0), FAST, seed=2)
    dark, bright = _halves(profile)
    assert dark == pytest.approx(FAST.r_dark, abs=0.02)
    assert bright == pytest.approx(FAST.r_bright, abs=0.05)


def test_scattering_reduces_contrast_monotonically():
    """Denser media blur the edge, so the two sides must move together."""
    contrasts = []
    for sigma_t in (0.5, 2.0, 8.0):
        dark, bright = _halves(render_profile(Medium(sigma_t, 0.85, 0.0), FAST, seed=3))
        contrasts.append((bright - dark) / (bright + dark))
    assert contrasts[0] > contrasts[1] > contrasts[2]


def test_bright_side_stays_brighter():
    """Only asserted inside the regime where the edge is resolvable at all.

    Past roughly tau = 2 the remaining contrast is smaller than the Monte-Carlo
    noise of this deliberately cheap setup, so the ordering stops being a
    testable claim and becomes a coin flip - which is itself the subject of
    ``experiments/e3_envelope.py``.
    """
    for sigma_t in (0.25, 1.0, 2.0):
        dark, bright = _halves(render_profile(Medium(sigma_t, 0.85, 0.0), FAST, seed=4))
        assert bright > dark


def test_radiance_is_bounded_by_the_illumination():
    """Nothing in the scene amplifies: a unit-radiance source bounds the result."""
    profile = render_profile(Medium(2.0, 0.99, 0.0), FAST, seed=5)
    assert profile.min() >= 0.0
    assert profile.max() <= 1.0 + 1e-6


def test_absorption_darkens_the_image():
    low = render_profile(Medium(2.0, 0.40, 0.0), FAST, seed=6).mean()
    high = render_profile(Medium(2.0, 0.95, 0.0), FAST, seed=6).mean()
    assert high > low


def test_seeds_change_noise_but_not_the_signal():
    a = render_profile(Medium(1.0, 0.85, 0.0), FAST, seed=7)
    b = render_profile(Medium(1.0, 0.85, 0.0), FAST, seed=8)
    assert not np.array_equal(a, b)
    assert a.mean() == pytest.approx(b.mean(), abs=0.05)
