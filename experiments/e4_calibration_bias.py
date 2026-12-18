"""E4 - what an unmodelled calibration gain costs, and what fitting it costs.

A measurement is multiplied by a known factor ``gamma`` - standing in for an
exposure, source-radiance or detector-gain error - and inverted twice: once with
the gain profiled out, once with it held at one.  The comparison quantifies both
sides of the trade:

* holding the gain fixed when it is wrong biases the estimate, because the fit
  can only explain a level offset by moving the absorption;
* profiling the gain out removes that bias, but the fit then ignores the
  absolute level, so whatever the albedo was telling us through the level is
  lost and the plausible set widens.

Neither option is free.  Which one is right depends on whether the instrument's
absolute scale is trustworthy, which is an instrument question, not a fitting
question.
"""

from __future__ import annotations

import numpy as np

from _common import (
    Medium,
    effective_noise,
    get_dictionary,
    measure,
    provenance,
    write_json,
)
from isr import fit_profile

GAMMAS = (0.85, 0.95, 1.00, 1.05, 1.15)
TRUTHS = (Medium(1.2, 0.85, 0.0), Medium(3.0, 0.75, 0.0))


def main() -> None:
    dictionary = get_dictionary()
    noise = effective_noise(dictionary)

    rows = []
    for t_index, truth in enumerate(TRUTHS):
        clean = measure(truth, seed=6000 + t_index)
        for gamma in GAMMAS:
            m = gamma * clean
            # The gain scales the noise with the signal, so the matching
            # threshold has to scale with it too.
            scaled_noise = noise * gamma
            entry = {
                "sigma_t_true": truth.sigma_t,
                "albedo_true": truth.albedo,
                "gamma_applied": gamma,
            }
            for label, fit_gain in (("gain", True), ("nogain", False)):
                f = fit_profile(m, dictionary, scaled_noise, fit_gain=fit_gain)
                entry[f"sigma_t_{label}"] = f.sigma_t
                entry[f"albedo_{label}"] = f.albedo
                entry[f"sigma_t_relerr_{label}"] = f.sigma_t / truth.sigma_t - 1.0
                entry[f"albedo_abserr_{label}"] = f.albedo - truth.albedo
                entry[f"n_plausible_{label}"] = f.n_plausible
                if fit_gain:
                    entry["gamma_recovered"] = f.gain
                    entry["gamma_relerr"] = f.gain / gamma - 1.0
            rows.append(entry)
            print(
                f"  truth sigma={truth.sigma_t:.1f} gamma={gamma:.2f}: "
                f"fitted-gain albedo err {entry['albedo_abserr_gain']:+.3f} | "
                f"fixed-gain albedo err {entry['albedo_abserr_nogain']:+.3f}",
                flush=True,
            )

    off_unity = [r for r in rows if r["gamma_applied"] != 1.0]
    summary = {
        "gain_fitted": {
            "albedo_mean_abs_err": float(
                np.mean([abs(r["albedo_abserr_gain"]) for r in off_unity])
            ),
            "sigma_t_mean_abs_relerr": float(
                np.mean([abs(r["sigma_t_relerr_gain"]) for r in off_unity])
            ),
            "mean_plausible_nodes": float(np.mean([r["n_plausible_gain"] for r in off_unity])),
            "gamma_max_abs_relerr": float(np.max([abs(r["gamma_relerr"]) for r in off_unity])),
        },
        "gain_fixed": {
            "albedo_mean_abs_err": float(
                np.mean([abs(r["albedo_abserr_nogain"]) for r in off_unity])
            ),
            "sigma_t_mean_abs_relerr": float(
                np.mean([abs(r["sigma_t_relerr_nogain"]) for r in off_unity])
            ),
            "mean_plausible_nodes": float(np.mean([r["n_plausible_nogain"] for r in off_unity])),
        },
    }

    write_json(
        "e4_calibration_bias.json",
        {
            "experiment": "E4 multiplicative calibration gain",
            "gammas": list(GAMMAS),
            "effective_noise_per_pixel": noise,
            "summary_excluding_gamma_1": summary,
            "rows": rows,
            "provenance": provenance(dictionary),
        },
    )


if __name__ == "__main__":
    main()
