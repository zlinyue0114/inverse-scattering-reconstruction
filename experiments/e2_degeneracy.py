"""E2 - how far does the similarity reduction actually hold?

The dictionary is isotropic.  Similarity theory claims that is enough: any
anisotropic medium should be matched by the isotropic entry carrying its reduced
parameters.  This experiment renders genuine anisotropic media along similarity
families - all members share one reduced pair by construction - and checks two
things:

1. how far the rendered profiles drift apart within a family, measured against
   the Monte-Carlo noise floor and against the drift caused by a deliberate
   change in the reduced extinction;
2. whether the isotropic dictionary recovers the family's reduced parameters, and
   how that estimate degrades as ``g`` grows.

A pass means the inversion may report reduced parameters and stay honest.  A
failure at large ``g`` is the expected and well-known breakdown of the
first-order approximation, and the point is to locate it rather than assume it.
"""

from __future__ import annotations

import numpy as np

from _common import (
    MEAS_SETUP,
    effective_noise,
    get_dictionary,
    measure,
    provenance,
    write_json,
)
from isr import Medium, ReducedMedium, fit_profile, from_reduced, render_profile, to_reduced

G_VALUES = (0.0, 0.2, 0.4, 0.6, 0.8)
# Both families sit inside the operating envelope measured in E3.  An earlier
# pass used sigma_t' = 3.5, which is past the envelope's upper edge: the
# inversion was already failing there for want of contrast, so the family drift
# could not be separated from that failure and the experiment measured the wrong
# thing.
FAMILIES = (ReducedMedium(sigma_t=0.8, albedo=0.85), ReducedMedium(sigma_t=1.5, albedo=0.70))
# A reference perturbation: how much does a 30 % change in reduced extinction
# move the profile?  Family drift is only meaningful next to this.
PERTURBATION = 1.30


def main() -> None:
    dictionary = get_dictionary()
    noise = effective_noise(dictionary)

    families = []
    for family in FAMILIES:
        reference = render_profile(
            Medium(family.sigma_t, family.albedo, 0.0), MEAS_SETUP, seed=4000
        )
        perturbed = render_profile(
            Medium(family.sigma_t * PERTURBATION, family.albedo, 0.0), MEAS_SETUP, seed=4001
        )
        perturbation_rms = float(np.sqrt(((perturbed - reference) ** 2).mean()))

        members = []
        for k, g in enumerate(G_VALUES):
            medium = from_reduced(family, g)
            profile = measure(medium, seed=4100 + 10 * len(families) + k)
            drift = float(np.sqrt(((profile - reference) ** 2).mean()))
            fit = fit_profile(profile, dictionary, noise, fit_gain=True)
            members.append(
                {
                    "g": g,
                    "sigma_t": medium.sigma_t,
                    "albedo": medium.albedo,
                    "reduced_sigma_t_true": to_reduced(medium).sigma_t,
                    "reduced_albedo_true": to_reduced(medium).albedo,
                    "sigma_t_fit": fit.sigma_t,
                    "albedo_fit": fit.albedo,
                    "sigma_t_relerr": fit.sigma_t / family.sigma_t - 1.0,
                    "albedo_abserr": fit.albedo - family.albedo,
                    "profile_drift_rms": drift,
                    "drift_over_noise": drift / noise,
                    "drift_over_perturbation": drift / perturbation_rms,
                }
            )
            print(
                f"  family sigma'={family.sigma_t:.1f} g={g:.1f}: "
                f"sigma' err {members[-1]['sigma_t_relerr']:+6.1%}, "
                f"drift/noise {members[-1]['drift_over_noise']:.1f}",
                flush=True,
            )

        families.append(
            {
                "reduced_sigma_t": family.sigma_t,
                "reduced_albedo": family.albedo,
                "perturbation_factor": PERTURBATION,
                "perturbation_rms": perturbation_rms,
                "members": members,
            }
        )

    write_json(
        "e2_degeneracy.json",
        {
            "experiment": "E2 similarity degeneracy and its breakdown",
            "g_values": list(G_VALUES),
            "effective_noise_per_pixel": noise,
            "families": families,
            "provenance": provenance(dictionary),
        },
    )


if __name__ == "__main__":
    main()
