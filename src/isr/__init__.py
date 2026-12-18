"""Inverse scattering from a step-edge transmission measurement.

A compact, reproducible study of what a single blurred-edge measurement can and
cannot tell you about a scattering slab: a Monte-Carlo forward model, a
dictionary inversion with a calibration gain profiled out, and an
identifiability analysis of the resulting estimates.
"""

from .dictionary import Dictionary, Grid, build_dictionary
from .forward import Setup, estimate_noise, profile_axis_mm, render_profile, set_variant
from .inverse import Fit, fit_profile, residual_grid
from .similarity import Medium, ReducedMedium, from_reduced, optical_depth, to_reduced

__version__ = "0.1.0"

__all__ = [
    "Dictionary",
    "Fit",
    "Grid",
    "Medium",
    "ReducedMedium",
    "Setup",
    "build_dictionary",
    "estimate_noise",
    "fit_profile",
    "from_reduced",
    "optical_depth",
    "profile_axis_mm",
    "render_profile",
    "residual_grid",
    "set_variant",
    "to_reduced",
]
