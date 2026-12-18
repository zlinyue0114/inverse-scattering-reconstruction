"""First-order similarity relations for radiative transfer.

A medium with extinction ``sigma_t``, single-scattering albedo ``albedo`` and
Henyey-Greenstein anisotropy ``g`` is, to first order, indistinguishable from an
*isotropic* medium with the reduced parameters returned by :func:`to_reduced`.

The relations follow from replacing the scattering coefficient by its
transport-corrected counterpart::

    sigma_s' = sigma_s * (1 - g)
    sigma_a' = sigma_a
    sigma_t' = sigma_a + sigma_s' = sigma_t * (1 - albedo * g)
    albedo'  = sigma_s' / sigma_t' = albedo * (1 - g) / (1 - albedo * g)

This module contains no rendering code so that the algebra can be tested on its
own, and so that the forward model and the inversion agree by construction on
what "the same medium" means.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Medium", "ReducedMedium", "to_reduced", "from_reduced", "optical_depth"]


@dataclass(frozen=True)
class Medium:
    """Full (non-reduced) medium parameters."""

    sigma_t: float
    albedo: float
    g: float = 0.0

    def __post_init__(self) -> None:
        if self.sigma_t < 0.0:
            raise ValueError("sigma_t must be non-negative")
        if not 0.0 <= self.albedo <= 1.0:
            raise ValueError("albedo must lie in [0, 1]")
        if not -1.0 < self.g < 1.0:
            raise ValueError("g must lie in (-1, 1)")


@dataclass(frozen=True)
class ReducedMedium:
    """Transport-corrected medium parameters (isotropic by construction)."""

    sigma_t: float
    albedo: float


def to_reduced(medium: Medium) -> ReducedMedium:
    """Map a medium onto its first-order similarity equivalent."""
    denom = 1.0 - medium.albedo * medium.g
    if denom <= 0.0:
        raise ValueError("degenerate medium: albedo * g >= 1")
    sigma_t = medium.sigma_t * denom
    albedo = medium.albedo * (1.0 - medium.g) / denom
    return ReducedMedium(sigma_t=sigma_t, albedo=albedo)


def from_reduced(reduced: ReducedMedium, g: float) -> Medium:
    """Invert :func:`to_reduced` for a prescribed anisotropy ``g``.

    Returns the medium with anisotropy ``g`` that shares ``reduced``'s
    transport-corrected parameters.  Used to generate similarity families whose
    members a transport-corrected forward model cannot tell apart.
    """
    if not -1.0 < g < 1.0:
        raise ValueError("g must lie in (-1, 1)")
    albedo = reduced.albedo / (1.0 - g + reduced.albedo * g)
    sigma_t = reduced.sigma_t / (1.0 - albedo * g)
    return Medium(sigma_t=sigma_t, albedo=albedo, g=g)


def optical_depth(sigma_t: float, thickness_mm: float) -> float:
    """Optical depth of a slab of the given physical thickness."""
    return sigma_t * thickness_mm
