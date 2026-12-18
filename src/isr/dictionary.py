"""Pre-rendered dictionary of edge profiles over the reduced parameter space.

The dictionary is built in *reduced* (transport-corrected) coordinates only, on
an isotropic phase function.  That is a deliberate restriction rather than a
simplification for speed: first-order similarity theory says a single
transmission measurement cannot separate ``(sigma_t, albedo, g)`` beyond their
reduced pair, so a dictionary spanning the full three-dimensional space would
advertise a resolving power the measurement does not have.  How far that claim
actually holds is measured in ``experiments/e2_degeneracy.py``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .forward import Setup, render_profile, setup_digest
from .similarity import Medium

__all__ = ["Grid", "Dictionary", "build_dictionary"]


@dataclass(frozen=True)
class Grid:
    """Log-spaced in extinction, linear in albedo."""

    sigma_t_min: float = 0.2
    sigma_t_max: float = 8.0
    n_sigma_t: int = 24
    albedo_min: float = 0.50
    albedo_max: float = 0.98
    n_albedo: int = 9

    def sigma_t_values(self) -> np.ndarray:
        return np.geomspace(self.sigma_t_min, self.sigma_t_max, self.n_sigma_t)

    def albedo_values(self) -> np.ndarray:
        return np.linspace(self.albedo_min, self.albedo_max, self.n_albedo)


@dataclass
class Dictionary:
    """Profiles on a ``(n_sigma_t, n_albedo, width_px)`` grid."""

    sigma_t: np.ndarray
    albedo: np.ndarray
    profiles: np.ndarray
    setup: Setup
    grid: Grid
    seed: int
    variant: str
    mitsuba_version: str

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.sigma_t), len(self.albedo)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "setup": asdict(self.setup),
            "grid": asdict(self.grid),
            "seed": self.seed,
            "variant": self.variant,
            "mitsuba_version": self.mitsuba_version,
            "setup_digest": setup_digest(self.setup),
        }
        np.savez_compressed(
            path,
            sigma_t=self.sigma_t,
            albedo=self.albedo,
            profiles=self.profiles,
            meta=json.dumps(meta),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> Dictionary:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(
                sigma_t=data["sigma_t"],
                albedo=data["albedo"],
                profiles=data["profiles"],
                setup=Setup(**meta["setup"]),
                grid=Grid(**meta["grid"]),
                seed=int(meta["seed"]),
                variant=str(meta["variant"]),
                mitsuba_version=str(meta["mitsuba_version"]),
            )


def build_dictionary(
    grid: Grid | None = None,
    setup: Setup | None = None,
    seed: int = 0,
    progress: bool = True,
) -> Dictionary:
    """Render every grid point once.  Cost is ``n_sigma_t * n_albedo`` renders."""
    import mitsuba as mi

    from .forward import set_variant

    grid = grid or Grid()
    setup = setup or Setup()
    variant = set_variant()

    sigma_t = grid.sigma_t_values()
    albedo = grid.albedo_values()
    profiles = np.empty((len(sigma_t), len(albedo), setup.width_px), dtype=np.float64)

    total = profiles.shape[0] * profiles.shape[1]
    done = 0
    for i, st in enumerate(sigma_t):
        for j, al in enumerate(albedo):
            # A per-entry seed keeps the noise independent across the dictionary,
            # so a measurement cannot be matched by a shared noise pattern.
            profiles[i, j] = render_profile(
                Medium(sigma_t=float(st), albedo=float(al), g=0.0),
                setup,
                seed=seed + i * len(albedo) + j,
            )
            done += 1
            if progress and done % 20 == 0:
                print(f"  dictionary {done}/{total}", flush=True)

    return Dictionary(
        sigma_t=sigma_t,
        albedo=albedo,
        profiles=profiles,
        setup=setup,
        grid=grid,
        seed=seed,
        variant=variant,
        mitsuba_version=mi.__version__,
    )
