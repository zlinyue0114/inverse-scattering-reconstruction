"""E3 - where is the measurement actually informative?

Sweeps the reduced extinction across two and a half orders of magnitude and
inverts three independent measurements at each point.  Two failure modes bracket
the usable range:

* too thin - the edge is barely blurred, so the profile is almost the bare
  calibration target and carries little information about the medium;
* too thick - multiple scattering washes the edge out entirely, the profile
  contrast drops below the noise floor, and the residual becomes flat in
  ``sigma_t``.

The output is an operating envelope: the band of optical depths in which the
estimate is worth quoting.  Reporting a number outside it would be reporting the
prior, not the data.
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

ALBEDO = 0.85
SIGMA_T_VALUES = tuple(np.geomspace(0.25, 7.5, 11))
REPEATS = 5
THICKNESS_MM = 1.0


def main() -> None:
    dictionary = get_dictionary()
    noise = effective_noise(dictionary)

    rows = []
    for i, sigma_t in enumerate(SIGMA_T_VALUES):
        truth = Medium(sigma_t=float(sigma_t), albedo=ALBEDO, g=0.0)
        errors, contrasts, plausible = [], [], []
        for r in range(REPEATS):
            m = measure(truth, seed=5000 + 10 * i + r)
            contrasts.append(float((m.max() - m.min()) / (m.max() + m.min())))
            f = fit_profile(m, dictionary, noise, fit_gain=True)
            errors.append(f.sigma_t / truth.sigma_t - 1.0)
            plausible.append(f.n_plausible)
        rows.append(
            {
                "sigma_t_true": float(sigma_t),
                "optical_depth": float(sigma_t * THICKNESS_MM),
                "michelson_contrast": float(np.mean(contrasts)),
                "contrast_over_noise": float(np.mean(contrasts) / noise),
                "sigma_t_relerr_mean": float(np.mean(errors)),
                "sigma_t_relerr_rms": float(np.sqrt(np.mean(np.square(errors)))),
                "n_plausible_mean": float(np.mean(plausible)),
            }
        )
        print(
            f"  tau={rows[-1]['optical_depth']:5.2f}  contrast={rows[-1]['michelson_contrast']:.3f}"
            f"  rms rel err={rows[-1]['sigma_t_relerr_rms']:6.1%}"
            f"  plausible nodes={rows[-1]['n_plausible_mean']:.1f}",
            flush=True,
        )

    # The envelope is the longest *contiguous* run that meets the criterion, not
    # the span between the first and last row that happens to pass.  Past the
    # upper edge the residual surface is nearly flat, so an estimate there lands
    # anywhere - including, now and then, close to the truth.  Taking min and max
    # over all passing rows would promote one such accident into an envelope that
    # covers the whole sweep.
    passing = [r["sigma_t_relerr_rms"] <= 0.10 for r in rows]
    best_start, best_len, start = 0, 0, None
    for idx, ok in enumerate(passing + [False]):
        if ok and start is None:
            start = idx
        elif not ok and start is not None:
            if idx - start > best_len:
                best_start, best_len = start, idx - start
            start = None
    envelope = (
        {
            "tau_min": rows[best_start]["optical_depth"],
            "tau_max": rows[best_start + best_len - 1]["optical_depth"],
            "n_points": best_len,
        }
        if best_len
        else {}
    )

    write_json(
        "e3_envelope.json",
        {
            "experiment": "E3 operating envelope in optical depth",
            "albedo": ALBEDO,
            "repeats": REPEATS,
            "criterion": "rms relative error of reduced sigma_t <= 10 %",
            "effective_noise_per_pixel": noise,
            "envelope": envelope,
            "rows": rows,
            "provenance": provenance(dictionary),
        },
    )


if __name__ == "__main__":
    main()
