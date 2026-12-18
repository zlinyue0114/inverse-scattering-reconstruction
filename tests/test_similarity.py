import pytest

from isr import Medium, ReducedMedium, from_reduced, optical_depth, to_reduced


def test_isotropic_medium_is_its_own_reduction():
    medium = Medium(sigma_t=2.0, albedo=0.8, g=0.0)
    reduced = to_reduced(medium)
    assert reduced.sigma_t == pytest.approx(medium.sigma_t)
    assert reduced.albedo == pytest.approx(medium.albedo)


@pytest.mark.parametrize("g", [-0.3, 0.0, 0.2, 0.5, 0.8, 0.95])
@pytest.mark.parametrize("albedo", [0.3, 0.7, 0.99])
def test_round_trip(g, albedo):
    target = ReducedMedium(sigma_t=1.7, albedo=albedo)
    medium = from_reduced(target, g)
    back = to_reduced(medium)
    assert back.sigma_t == pytest.approx(target.sigma_t, rel=1e-9)
    assert back.albedo == pytest.approx(target.albedo, rel=1e-9)
    assert medium.g == pytest.approx(g)


def test_forward_scattering_raises_extinction_for_a_fixed_reduction():
    """Matching a reduced medium at larger g needs a denser, whiter medium."""
    target = ReducedMedium(sigma_t=1.0, albedo=0.8)
    low, high = from_reduced(target, 0.2), from_reduced(target, 0.8)
    assert high.sigma_t > low.sigma_t
    assert high.albedo > low.albedo


def test_absorption_is_invariant_under_reduction():
    """sigma_a = sigma_t (1 - albedo) is what the reduction is built to preserve."""
    target = ReducedMedium(sigma_t=1.3, albedo=0.75)
    reference = target.sigma_t * (1.0 - target.albedo)
    for g in (0.0, 0.3, 0.6, 0.9):
        medium = from_reduced(target, g)
        assert medium.sigma_t * (1.0 - medium.albedo) == pytest.approx(reference, rel=1e-9)


def test_optical_depth():
    assert optical_depth(2.5, 0.4) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma_t": -1.0, "albedo": 0.5},
        {"sigma_t": 1.0, "albedo": 1.5},
        {"sigma_t": 1.0, "albedo": 0.5, "g": 1.0},
    ],
)
def test_invalid_media_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Medium(**kwargs)
