"""Shared paths, configuration and the cached dictionary for all experiments."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from isr import (  # noqa: E402
    Dictionary,
    Grid,
    Medium,
    Setup,
    build_dictionary,
    estimate_noise,
    render_profile,  # noqa: E402
)

DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DICT_PATH = DATA / "dictionary.npz"

# The dictionary is rendered at a high sample count once; measurements are
# rendered at a lower one, so that the inversion is tested against data that is
# noisier than the model it is matched to, as it would be in practice.
DICT_SETUP = Setup(width_px=128, height_px=8, spp=1024)
MEAS_SETUP = Setup(width_px=128, height_px=8, spp=256)
GRID = Grid(
    sigma_t_min=0.2, sigma_t_max=8.0, n_sigma_t=24, albedo_min=0.50, albedo_max=0.98, n_albedo=9
)

# Reference operating point used for noise estimation and illustrative plots.
REFERENCE = Medium(sigma_t=1.5, albedo=0.85, g=0.0)


def get_dictionary(rebuild: bool = False) -> Dictionary:
    """Load the cached dictionary, rendering it on first use."""
    if DICT_PATH.exists() and not rebuild:
        return Dictionary.load(DICT_PATH)
    print(f"building dictionary ({GRID.n_sigma_t} x {GRID.n_albedo} renders) ...", flush=True)
    dictionary = build_dictionary(GRID, DICT_SETUP, seed=0)
    dictionary.save(DICT_PATH)
    print(f"saved {DICT_PATH.relative_to(ROOT)}", flush=True)
    return dictionary


def effective_noise(dictionary: Dictionary) -> float:
    """Per-pixel noise of a measurement, combined with the dictionary's own.

    The residual compares two Monte-Carlo estimates, so both contribute.  They
    are independent, so the variances add.
    """
    sigma_m = estimate_noise(REFERENCE, MEAS_SETUP, seeds=(201, 202, 203, 204))
    sigma_d = estimate_noise(REFERENCE, DICT_SETUP, seeds=(301, 302, 303, 304))
    return float(np.hypot(sigma_m, sigma_d))


def measure(medium: Medium, seed: int) -> np.ndarray:
    """Render one noisy measurement."""
    return render_profile(medium, MEAS_SETUP, seed=seed)


def write_json(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def provenance(dictionary: Dictionary) -> dict:
    import mitsuba as mi

    return {
        "mitsuba_version": mi.__version__,
        "variant": dictionary.variant,
        "dictionary_setup": asdict(dictionary.setup),
        "measurement_setup": asdict(MEAS_SETUP),
        "grid": asdict(dictionary.grid),
    }
