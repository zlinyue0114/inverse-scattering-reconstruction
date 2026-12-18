"""Inversion tests, on a synthetic dictionary.

No rendering here: the profiles are analytic sigmoids whose width and level are
driven by the two parameters the way rendered profiles are.  That keeps the
tests deterministic and fast, and it isolates the matching arithmetic from the
Monte-Carlo noise of the forward model, which ``test_forward.py`` covers.
"""

import numpy as np
import pytest

from isr import Grid, Setup, fit_profile, residual_grid
from isr.dictionary import Dictionary

SETUP = Setup(width_px=48, height_px=4, spp=16)
GRID = Grid(
    sigma_t_min=0.4, sigma_t_max=6.0, n_sigma_t=10, albedo_min=0.5, albedo_max=0.95, n_albedo=6
)


def synthetic_dictionary() -> Dictionary:
    sigma_t = GRID.sigma_t_values()
    albedo = GRID.albedo_values()
    x = np.linspace(-3.0, 3.0, SETUP.width_px)
    profiles = np.empty((len(sigma_t), len(albedo), SETUP.width_px))
    for i, st in enumerate(sigma_t):
        for j, al in enumerate(albedo):
            # Wider blur with more scattering, higher level with more albedo.
            blur = np.tanh(x * 2.0 / st)
            profiles[i, j] = 0.2 + 0.6 * al * (0.5 + 0.5 * blur)
    return Dictionary(
        sigma_t=sigma_t,
        albedo=albedo,
        profiles=profiles,
        setup=SETUP,
        grid=GRID,
        seed=0,
        variant="synthetic",
        mitsuba_version="n/a",
    )


@pytest.fixture(scope="module")
def dictionary() -> Dictionary:
    return synthetic_dictionary()


def test_exact_entry_is_recovered(dictionary):
    i, j = 4, 3
    fit = fit_profile(dictionary.profiles[i, j], dictionary, noise_sigma=1e-6)
    assert fit.sigma_t_grid == pytest.approx(dictionary.sigma_t[i])
    assert fit.albedo_grid == pytest.approx(dictionary.albedo[j])
    assert fit.residual == pytest.approx(0.0, abs=1e-12)
    assert fit.gain == pytest.approx(1.0, rel=1e-9)


def test_profiled_gain_matches_an_explicit_minimisation(dictionary):
    measurement = 1.37 * dictionary.profiles[2, 1]
    ssd, gains = residual_grid(measurement, dictionary, fit_gain=True)
    i, j = 5, 4
    candidates = np.linspace(0.1, 3.0, 4001)
    brute = min(((g * dictionary.profiles[i, j] - measurement) ** 2).sum() for g in candidates)
    assert ssd[i, j] == pytest.approx(brute, rel=1e-4)
    assert gains[2, 1] == pytest.approx(1.37, rel=1e-9)


def test_profiled_fit_is_invariant_to_the_measurement_scale(dictionary):
    base = dictionary.profiles[6, 2]
    first = fit_profile(base, dictionary, noise_sigma=1e-4, fit_gain=True)
    scaled = fit_profile(2.5 * base, dictionary, noise_sigma=2.5e-4, fit_gain=True)
    assert scaled.sigma_t_grid == pytest.approx(first.sigma_t_grid)
    assert scaled.albedo_grid == pytest.approx(first.albedo_grid)
    assert scaled.gain == pytest.approx(2.5 * first.gain, rel=1e-9)


def test_fixed_gain_fit_is_not_scale_invariant(dictionary):
    """The counterpart: holding the gain fixed makes the absolute level matter."""
    base = dictionary.profiles[6, 2]
    first = fit_profile(base, dictionary, noise_sigma=1e-4, fit_gain=False)
    scaled = fit_profile(1.4 * base, dictionary, noise_sigma=1.4e-4, fit_gain=False)
    assert scaled.albedo_grid != first.albedo_grid


def test_plausible_set_grows_with_noise(dictionary):
    base = dictionary.profiles[5, 3]
    tight = fit_profile(base, dictionary, noise_sigma=1e-5)
    loose = fit_profile(base, dictionary, noise_sigma=5e-2)
    assert loose.n_plausible > tight.n_plausible
    assert tight.n_plausible >= 1
    assert loose.sigma_t_range[0] <= tight.sigma_t_range[0]
    assert loose.sigma_t_range[1] >= tight.sigma_t_range[1]


def test_refined_estimate_stays_inside_the_grid(dictionary):
    for i in (0, 4, len(dictionary.sigma_t) - 1):
        fit = fit_profile(dictionary.profiles[i, 2], dictionary, noise_sigma=1e-4)
        assert dictionary.sigma_t[0] <= fit.sigma_t <= dictionary.sigma_t[-1]
        assert dictionary.albedo[0] <= fit.albedo <= dictionary.albedo[-1]


def test_dictionary_round_trips_through_disk(tmp_path, dictionary):
    path = dictionary.save(tmp_path / "dict.npz")
    loaded = Dictionary.load(path)
    assert np.allclose(loaded.profiles, dictionary.profiles)
    assert loaded.setup == dictionary.setup
    assert loaded.grid == dictionary.grid
