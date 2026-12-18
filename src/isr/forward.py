"""Monte-Carlo forward model of the step-edge scattering measurement.

Geometry (all lengths in millimetres, z pointing towards the sensor)::

    orthographic sensor, uniform hemispherical illumination
                 |
                 v
        +-------------------+   z = thickness + GAP
        |  scattering slab  |      homogeneous medium, HG phase function
        +-------------------+   z = GAP
    ####################         z = 0   step-edge target
      r_dark  |  r_bright               (Lambertian, reflectance step at x = 0)

A perfectly sharp reflectance step, seen through the slab, is blurred into a
smooth profile.  The *shape* of that profile carries the scattering strength and
its *level* carries the absorption, which is what makes the measurement
invertible at all.

``GAP`` is a 1 um offset between the target and the bottom face of the slab.  It
exists purely to avoid coplanar surfaces, which make the ray/medium boundary
ordering ambiguous and produce visible artefacts; it is four orders of magnitude
below the slab thickness and does not model an air gap.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from .similarity import Medium

__all__ = ["Setup", "render_profile", "profile_axis_mm", "setup_digest", "set_variant"]

GAP_MM = 1e-3

_VARIANT: str | None = None


def set_variant(variant: str | None = None) -> str:
    """Select and cache the Mitsuba variant.

    ``llvm_ad_rgb`` is used when available because it is roughly an order of
    magnitude faster than ``scalar_rgb``; ``scalar_rgb`` is the fallback for
    machines without a usable LLVM runtime (continuous integration, mostly).
    Results agree between the two up to Monte-Carlo noise.
    """
    global _VARIANT
    import mitsuba as mi

    if variant is not None:
        mi.set_variant(variant)
        _VARIANT = variant
        return variant
    if _VARIANT is not None:
        mi.set_variant(_VARIANT)
        return _VARIANT
    for candidate in ("llvm_ad_rgb", "scalar_rgb"):
        try:
            mi.set_variant(candidate)
        except Exception:  # pragma: no cover - depends on the local build
            continue
        _VARIANT = candidate
        return candidate
    raise RuntimeError("no usable Mitsuba variant found")


@dataclass(frozen=True)
class Setup:
    """Everything about the measurement that is known a priori.

    These are properties of the instrument and the calibration target, not of
    the sample: the inversion treats all of them as fixed and known.
    """

    thickness_mm: float = 1.0
    half_width_mm: float = 3.0
    width_px: int = 128
    height_px: int = 8
    spp: int = 1024
    max_depth: int = 512
    r_dark: float = 0.05
    r_bright: float = 0.90

    def axis_mm(self) -> np.ndarray:
        return profile_axis_mm(self)


def profile_axis_mm(setup: Setup) -> np.ndarray:
    """Pixel-centre coordinates of the profile, in millimetres."""
    edges = np.linspace(-setup.half_width_mm, setup.half_width_mm, setup.width_px + 1)
    return 0.5 * (edges[:-1] + edges[1:])


def setup_digest(setup: Setup) -> str:
    """Stable digest of a setup, used to tie a dictionary to its geometry."""
    payload = json.dumps(asdict(setup), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _scene_dict(medium: Medium, setup: Setup, seed: int) -> dict:
    import mitsuba as mi

    t = mi.ScalarTransform4f
    aspect = setup.height_px / setup.width_px
    half_h = setup.half_width_mm * aspect
    extent = 40.0 * max(1.0, setup.half_width_mm)

    return {
        "type": "scene",
        "integrator": {"type": "volpath", "max_depth": setup.max_depth},
        "sensor": {
            "type": "orthographic",
            "to_world": t().look_at(origin=[0, 0, 10.0 * extent], target=[0, 0, 0], up=[0, 1, 0])
            @ t().scale([setup.half_width_mm, half_h, 1.0]),
            "film": {
                "type": "hdrfilm",
                "width": setup.width_px,
                "height": setup.height_px,
                "rfilter": {"type": "box"},
                "pixel_format": "luminance",
            },
            "sampler": {"type": "independent", "sample_count": setup.spp, "seed": seed},
        },
        "illumination": {"type": "constant", "radiance": {"type": "rgb", "value": 1.0}},
        "target_dark": {
            "type": "rectangle",
            "to_world": t().translate([-extent, 0, 0]) @ t().scale([extent, 2 * extent, 1]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": setup.r_dark}},
        },
        "target_bright": {
            "type": "rectangle",
            "to_world": t().translate([extent, 0, 0]) @ t().scale([extent, 2 * extent, 1]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": setup.r_bright}},
        },
        "slab": {
            "type": "cube",
            "to_world": t().translate([0, 0, GAP_MM + setup.thickness_mm / 2])
            @ t().scale([extent, extent, setup.thickness_mm / 2]),
            "bsdf": {"type": "null"},
            "interior": {
                "type": "homogeneous",
                "sigma_t": {"type": "uniform", "value": float(medium.sigma_t)},
                "albedo": {"type": "rgb", "value": float(medium.albedo)},
                "phase": {"type": "hg", "g": float(medium.g)},
            },
        },
    }


def render_profile(medium: Medium, setup: Setup | None = None, seed: int = 0) -> np.ndarray:
    """Render one edge profile.

    Returns the column-averaged radiance along the profile axis, shape
    ``(setup.width_px,)``.  Averaging over ``height_px`` identical rows is a
    cheap variance reduction: the geometry is invariant along y.
    """
    import mitsuba as mi

    setup = setup or Setup()
    set_variant()
    scene = mi.load_dict(_scene_dict(medium, setup, seed))
    image = np.array(mi.render(scene, seed=seed))
    return image[..., 0].mean(axis=0).astype(np.float64)


def estimate_noise(
    medium: Medium, setup: Setup | None = None, seeds: tuple[int, ...] = (101, 102, 103, 104)
) -> float:
    """Per-pixel Monte-Carlo noise standard deviation at the given operating point."""
    setup = setup or Setup()
    stack = np.stack([render_profile(medium, setup, seed=s) for s in seeds])
    return float(stack.std(axis=0, ddof=1).mean())
