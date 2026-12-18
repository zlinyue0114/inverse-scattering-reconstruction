"""Dictionary inversion with a multiplicative calibration gain as a nuisance.

Real measurements are rarely on the same absolute scale as the forward model:
exposure, source radiance and detector gain all enter as one unknown factor.
Elek et al. (2021) absorb exactly such a systematic offset into a calibration
constant solved jointly with the material parameters.  The same idea is used
here, with the simplification that the gain enters linearly, so it can be
profiled out in closed form instead of being optimised::

    SSD(theta) = min_gamma || gamma * d(theta) - m ||^2
               = ||m||^2 - <m, d>^2 / ||d||^2        (for <m, d> > 0)

Profiling the gain out is what makes the fit scale-free, and it is also what
costs the fit most of its grip on the albedo - see ``docs/findings.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dictionary import Dictionary

__all__ = ["Fit", "fit_profile", "residual_grid"]


@dataclass
class Fit:
    """Result of one inversion.

    ``sigma_t`` / ``albedo`` are the refined estimates; ``sigma_t_grid`` /
    ``albedo_grid`` are the best grid node before refinement.  ``plausible``
    holds every grid node whose residual is statistically indistinguishable from
    the minimum, which is the honest summary of what the data constrains.
    """

    sigma_t: float
    albedo: float
    sigma_t_grid: float
    albedo_grid: float
    gain: float
    residual: float
    plausible: np.ndarray
    n_plausible: int
    sigma_t_range: tuple[float, float]
    albedo_range: tuple[float, float]
    fit_gain: bool


def residual_grid(
    measurement: np.ndarray, dictionary: Dictionary, fit_gain: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Sum of squared residuals at every grid node, and the best gain there."""
    d = dictionary.profiles
    m = measurement[None, None, :]

    if not fit_gain:
        gains = np.ones(d.shape[:2])
        return ((d - m) ** 2).sum(axis=-1), gains

    dd = (d * d).sum(axis=-1)
    md = (d * m).sum(axis=-1)
    mm = float((measurement * measurement).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        gains = np.where(dd > 0, md / dd, 0.0)
    ssd = mm - np.where(dd > 0, md**2 / dd, 0.0)
    # Negative gains would mean an inverted image; treat them as impossible.
    ssd = np.where(gains > 0, ssd, np.inf)
    return ssd, gains


def _parabolic_vertex(x: np.ndarray, y: np.ndarray, i: int) -> float:
    """Vertex of the parabola through three consecutive samples around ``i``."""
    if i <= 0 or i >= len(x) - 1:
        return float(x[i])
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    denom = y0 - 2.0 * y1 + y2
    if not np.isfinite(denom) or abs(denom) < 1e-18:
        return float(x[i])
    delta = 0.5 * (y0 - y2) / denom
    delta = float(np.clip(delta, -1.0, 1.0))
    # Grid is log-spaced in sigma_t and linear in albedo; interpolate in the
    # coordinate the grid is uniform in.
    return float(x[i] + delta * (x[i + 1] - x[i] if delta > 0 else x[i] - x[i - 1]))


def fit_profile(
    measurement: np.ndarray,
    dictionary: Dictionary,
    noise_sigma: float,
    fit_gain: bool = True,
    k_sigma: float = 1.0,
) -> Fit:
    """Match ``measurement`` against ``dictionary``.

    ``noise_sigma`` is the per-pixel standard deviation of the measurement.  The
    plausible set collects every node with

        SSD(theta) <= SSD_min + k_sigma * noise_sigma^2 * sqrt(2 * n_px)

    which is the one-standard-deviation spread of a chi-square residual with
    ``n_px`` degrees of freedom.  It is a deliberately coarse interval: it
    ignores correlations between neighbouring pixels and the two fitted
    parameters, so read it as "the measurement cannot separate these", not as a
    calibrated confidence region.
    """
    ssd, gains = residual_grid(measurement, dictionary, fit_gain=fit_gain)
    i, j = np.unravel_index(int(np.argmin(ssd)), ssd.shape)

    n_px = measurement.size
    threshold = float(ssd[i, j] + k_sigma * noise_sigma**2 * np.sqrt(2.0 * n_px))
    plausible = ssd <= threshold

    log_sigma = np.log(dictionary.sigma_t)
    sigma_hat = float(np.exp(_parabolic_vertex(log_sigma, ssd[:, j], i)))
    albedo_hat = _parabolic_vertex(dictionary.albedo, ssd[i, :], j)
    albedo_hat = float(np.clip(albedo_hat, dictionary.albedo[0], dictionary.albedo[-1]))

    si, ai = np.where(plausible)
    return Fit(
        sigma_t=sigma_hat,
        albedo=albedo_hat,
        sigma_t_grid=float(dictionary.sigma_t[i]),
        albedo_grid=float(dictionary.albedo[j]),
        gain=float(gains[i, j]),
        residual=float(ssd[i, j]),
        plausible=plausible,
        n_plausible=int(plausible.sum()),
        sigma_t_range=(float(dictionary.sigma_t[si].min()), float(dictionary.sigma_t[si].max())),
        albedo_range=(float(dictionary.albedo[ai].min()), float(dictionary.albedo[ai].max())),
        fit_gain=fit_gain,
    )
