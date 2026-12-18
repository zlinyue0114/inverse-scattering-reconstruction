# Method

## 1. The measurement

A Lambertian target carrying a sharp reflectance step (0.05 / 0.90) is covered by
a slab of homogeneous scattering medium 1 mm thick, lit by uniform hemispherical
illumination, and imaged by an orthographic sensor. The observable is the
column-averaged radiance along a 6 mm line across the step, sampled at 128
points.

The step is the only structure in the scene, so every departure of the measured
profile from a step is attributable to the slab. Two features carry the
information:

* **the width of the transition** - a photon entering the slab is displaced
  laterally before it leaves, by a distance set by the transport mean free path;
* **the level on either side** - absorption removes photons, lowering both
  plateaus, and multiple scattering mixes the two reflectances together.

The forward model is an unbiased Monte-Carlo estimate of this scene, rendered
with Mitsuba 3's `volpath` integrator (`src/isr/forward.py`). Nothing in it is
analytic: there is no diffusion approximation, no small-angle expansion, no
separable blur kernel.

### A note on the 1 um gap

The slab's lower face sits 1 um above the target rather than on it. Coplanar
surfaces make the ordering of the medium boundary and the diffuse surface
ambiguous, which produced visible artefacts - a spurious dark band near the
edge - in an earlier version of the scene. The offset is four orders of
magnitude below the slab thickness and is not intended to model an air gap.

## 2. What the measurement can identify

First-order similarity theory (`src/isr/similarity.py`) states that a medium
`(sigma_t, albedo, g)` behaves, to first order, like an isotropic medium with

```
sigma_t' = sigma_t * (1 - albedo * g)
albedo'  = albedo * (1 - g) / (1 - albedo * g)
```

The map is many-to-one: a one-parameter family of media shares each reduced
pair. The dictionary is therefore built **only** over `(sigma_t', albedo')` with
`g = 0`. A dictionary spanning all three parameters would return a `g` whose
value came from the grid and the noise, not from the data.

Whether the reduction is good enough to stand in for the real anisotropic medium
is not assumed - it is measured in `experiments/e2_degeneracy.py`.

## 3. The estimator

The dictionary holds one rendered profile per node of a 24 x 9 grid,
log-spaced in `sigma_t'` over [0.2, 8] mm^-1 and linear in `albedo'` over
[0.50, 0.98]. Dictionary entries are rendered at 1024 samples per pixel;
measurements at 256, so the data being fitted is noisier than the model it is
fitted to.

A measurement `m` is matched to the node minimising the sum of squared
residuals. A multiplicative calibration gain can be carried as a nuisance
parameter and profiled out in closed form:

```
SSD(theta) = min_gamma || gamma * d(theta) - m ||^2
           = ||m||^2 - <m, d>^2 / ||d||^2          for <m, d> > 0
gamma*     = <m, d> / <d, d>
```

The grid minimum is refined by a parabola through its two neighbours, in
log `sigma_t'` and in `albedo'` - the coordinates the grid is uniform in.

### The plausible set

A point estimate from a noisy measurement is worth little without a statement of
what else would have fitted. Every node whose residual satisfies

```
SSD(theta) <= SSD_min + k * sigma_noise^2 * sqrt(2 * n_px)
```

is reported as plausible, `k = 1`. The scale is the one-standard-deviation
spread of a chi-square residual with `n_px` degrees of freedom. `sigma_noise`
combines the measurement's Monte-Carlo noise with the dictionary's own, since
the residual compares two noisy estimates; it is measured from repeated renders
at a reference operating point (`effective_noise` in `experiments/_common.py`)
and comes out at 0.0075 per pixel for the settings used here.

This interval is deliberately coarse. It ignores correlations between
neighbouring pixels and between the two fitted parameters, so it should be read
as *"the measurement cannot separate these"*, not as a calibrated confidence
region. The size of the plausible set, rather than its exact extent, is what the
experiments report.

## 4. Reproducibility

`data/dictionary.npz` carries its grid, its render settings, the Mitsuba version
and variant, and a digest of the setup it was rendered for. Every result file in
`results/` repeats that provenance block alongside its numbers. Rebuilding from
nothing is `make all`; the dictionary is the only expensive step, at 216 renders.

Monte-Carlo seeds are fixed per experiment, so a rerun on the same Mitsuba
version reproduces the numbers. Across versions or variants the figures move by
of order the noise level, which is 0.75 % of the signal here.
