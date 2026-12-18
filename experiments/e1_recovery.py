"""E1 - self-consistency: can the inversion recover parameters it generated?

Draws operating points at random inside the dictionary's range, renders each one
with an independent seed and a lower sample count than the dictionary, and
inverts.  This is the weakest possible test - the forward model used to create
the data is the one being fitted - so anything other than a pass would mean a
bug.  It exists to bound the floor of the error, which every later experiment is
read against.
"""

from __future__ import annotations

import numpy as np

from _common import (
    GRID,
    Medium,
    effective_noise,
    get_dictionary,
    measure,
    provenance,
    write_json,
)
from isr import fit_profile

N_POINTS = 12
RNG_SEED = 20240501


def main() -> None:
    dictionary = get_dictionary()
    noise = effective_noise(dictionary)
    rng = np.random.default_rng(RNG_SEED)

    # Stay one grid cell away from the boundary: a parabolic refinement needs a
    # neighbour on both sides, and an estimate pinned to the edge of the
    # dictionary says more about the grid than about the data.
    #
    # Drawing both coordinates independently and uniformly leaves the coverage
    # to luck: with twelve points, one seed in this study put every single one
    # below sigma_t = 1.7, which would have reported the easy end of the range as
    # if it were the whole range.  A Latin hypercube keeps one sample per
    # stratum in each coordinate, so coverage no longer depends on the seed.
    st_values = GRID.sigma_t_values()
    al_values = GRID.albedo_values()
    strata = (np.arange(N_POINTS) + rng.random(N_POINTS)) / N_POINTS
    log_lo, log_hi = np.log(st_values[1]), np.log(st_values[-2])
    sigma_t = np.exp(log_lo + rng.permutation(strata) * (log_hi - log_lo))
    albedo = al_values[1] + rng.permutation(strata) * (al_values[-2] - al_values[1])

    rows = []
    for k in range(N_POINTS):
        truth = Medium(sigma_t=float(sigma_t[k]), albedo=float(albedo[k]), g=0.0)
        m = measure(truth, seed=1000 + k)
        row = {
            "sigma_t_true": truth.sigma_t,
            "albedo_true": truth.albedo,
            "optical_depth": truth.sigma_t * 1.0,
        }
        for label, fit_gain in (("gain", True), ("nogain", False)):
            f = fit_profile(m, dictionary, noise, fit_gain=fit_gain)
            row[f"sigma_t_{label}"] = f.sigma_t
            row[f"albedo_{label}"] = f.albedo
            row[f"gamma_{label}"] = f.gain
            row[f"n_plausible_{label}"] = f.n_plausible
            row[f"sigma_t_relerr_{label}"] = f.sigma_t / truth.sigma_t - 1.0
            row[f"albedo_abserr_{label}"] = f.albedo - truth.albedo
        rows.append(row)
        print(
            f"  st={row['sigma_t_true']:5.2f} al={row['albedo_true']:4.2f} "
            f"-> gain-fit st {row['sigma_t_relerr_gain']:+6.1%} "
            f"al {row['albedo_abserr_gain']:+.3f}",
            flush=True,
        )

    # E3 measures an upper edge to the usable optical depth; past it the residual
    # surface is flat and an estimate says little.  Reporting one overall number
    # would average a working regime together with a broken one, so both are
    # given.
    ENVELOPE_TAU_MAX = 1.4

    def summarise(label: str, subset: list[dict] | None = None) -> dict:
        subset = rows if subset is None else subset
        st = np.array([r[f"sigma_t_relerr_{label}"] for r in subset])
        al = np.array([r[f"albedo_abserr_{label}"] for r in subset])
        return {
            "n": len(subset),
            "sigma_t_median_abs_relerr": float(np.median(np.abs(st))),
            "sigma_t_max_abs_relerr": float(np.abs(st).max()),
            "albedo_median_abs_err": float(np.median(np.abs(al))),
            "albedo_max_abs_err": float(np.abs(al).max()),
            "median_plausible_nodes": float(np.median([r[f"n_plausible_{label}"] for r in subset])),
        }

    inside = [r for r in rows if r["optical_depth"] <= ENVELOPE_TAU_MAX]

    write_json(
        "e1_recovery.json",
        {
            "experiment": "E1 self-consistency recovery",
            "n_points": N_POINTS,
            "rng_seed": RNG_SEED,
            "effective_noise_per_pixel": noise,
            "envelope_tau_max": ENVELOPE_TAU_MAX,
            "summary_all": {"gain_fitted": summarise("gain"), "gain_fixed": summarise("nogain")},
            "summary_inside_envelope": {
                "gain_fitted": summarise("gain", inside),
                "gain_fixed": summarise("nogain", inside),
            },
            "rows": rows,
            "provenance": provenance(dictionary),
        },
    )


if __name__ == "__main__":
    main()
