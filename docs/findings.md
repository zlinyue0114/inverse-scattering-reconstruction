# Findings

Numbers below are produced by `make experiments` and read from `results/*.json`.
The per-pixel noise level for all of them is 0.0075, or about 0.75 % of the
signal.

---

## F1 - The measurement has an operating envelope, and it is narrow

`experiments/e3_envelope.py` - figure `fig3_envelope.png`

| optical depth tau | edge contrast | rms error in sigma_t' | plausible nodes |
|---|---|---|---|
| 0.25 | 0.75 | 6.9 % | 2.6 |
| 0.49 | 0.62 | 5.0 % | 1.2 |
| 0.97 | 0.42 | 1.6 % | 1.8 |
| 1.37 | 0.29 | 1.3 % | 1.4 |
| 1.92 | 0.18 | 12.4 % | 2.2 |
| 3.80 | 0.07 | 12.2 % | 5.0 |
| 5.34 | 0.06 | 31.9 % | 9.0 |

Taking a 10 % rms error as the criterion, the usable band is **tau = 0.25 to
1.4**. Its lower edge was not reached: the thinnest slab tested still passes, so
the limit lies at or below 0.25.

The upper edge is not a failure of the estimator but of the measurement. By
tau = 4 the edge contrast is 0.07 and still falling; the residual surface
flattens, and the number of parameter pairs the data cannot separate rises from
one or two to nine. An estimate quoted from that regime reports the grid, not
the sample.

This matters for the self-consistency check too. Across the whole grid the worst
error in `sigma_t'` is 105 %; restricted to the envelope it is 9.3 %. A single
headline number over the full range would have averaged a working regime
together with a broken one.

## F2 - The similarity reduction is rejectable as a model, yet adequate as an estimator

`experiments/e2_degeneracy.py` - figure `fig2_degeneracy.png`

Media along a similarity family share one reduced pair by construction. Rendering
them and comparing:

| g | profile drift / noise | drift / (a 30 % change in sigma_t') | error in recovered sigma_t' |
|---|---|---|---|
| 0.0 | 1.0 | 0.26 | +5.0 % |
| 0.2 | 2.0 | 0.53 | +8.6 % |
| 0.4 | 3.4 | 0.90 | +7.6 % |
| 0.6 | 4.7 | 1.26 | +6.8 % |
| 0.8 | 5.9 | 1.57 | +6.1 % |

(family `sigma_t' = 1.5`, `albedo' = 0.70`; the second family behaves the same
way within ±6 %)

Two things are true at once, and they pull in opposite directions:

* **The reduction does not hold exactly.** By `g = 0.8` the profiles within one
  family differ by six times the noise - comfortably detectable - and by more
  than a deliberate 30 % change in the reduced extinction would produce. Anyone
  claiming these media are *indistinguishable* would be wrong.
* **The estimate survives anyway.** The isotropic dictionary still recovers the
  family's reduced extinction to within 9 % across the whole range of `g`.

The resolution is that the drift is largely *not* along the direction the
estimate is sensitive to: the dictionary absorbs it into the albedo and the gain
rather than into `sigma_t'`. A detectable model error is therefore not
automatically a damaging one, and the usual shortcut - testing whether two
models differ, and concluding the estimate is affected - does not follow.

What does not survive is `g` itself. Nothing in this measurement recovers it,
which is why it is not in the dictionary.

## F3 - Profiling out the calibration gain costs the albedo, and only the albedo

`experiments/e1_recovery.py`, `experiments/e4_calibration_bias.py` - figures
`fig4_calibration.png`, `fig5_residual_landscape.png`

Inside the envelope, with the gain correct and known:

| | median error in sigma_t' | median error in albedo' | plausible nodes |
|---|---|---|---|
| gain held at 1 | 4.8 % | 0.018 | 1 |
| gain profiled out | 5.8 % | 0.076 | 3 |

The extinction is nearly unaffected; the albedo is four times worse and the
plausible set triples. `fig5_residual_landscape.png` shows why: profiling the
gain turns a compact minimum into a vertical valley running the full height of
the albedo axis. The absolute level of the profile is what carried the albedo,
and profiling the gain is exactly the instruction to ignore it.

Applying a known gain `gamma` to the measurement and inverting both ways:

| gamma applied | error in albedo', gain profiled | error in albedo', gain fixed |
|---|---|---|
| 0.85 | -0.045 | -0.067 |
| 0.95 | -0.045 | -0.046 |
| 1.00 | -0.045 | -0.009 |
| 1.05 | -0.045 | +0.005 |
| 1.15 | -0.045 | +0.046 |

The profiled fit is exactly scale-invariant, as the algebra requires - the applied
gain changes nothing, including the error, which sits at a constant -0.045. The
fixed-gain fit tracks the gain linearly: a 15 % radiometric error costs about
0.05 in albedo, and 13.7 % in `sigma_t'` against 3.0 % for the profiled fit.

So neither option is free:

* **trust the instrument's absolute scale** and the albedo is recovered to about
  0.02, but a radiometric error propagates straight into it;
* **profile the gain out** and the result is immune to that error, but the
  albedo is no longer identified - the residual valley is as tall as the grid,
  and the recovered gain itself is wrong by up to 24 % because it trades against
  the albedo it is supposed to be separate from.

The choice is a question about the instrument, not about the fit. The one thing
the data does not support is making it silently.

---

## What would change these conclusions

* **A second measurement.** Two slab thicknesses, or an oblique view, break the
  gain/albedo degeneracy that F3 is about, because the level and the blur scale
  differently with path length. This is the single most useful extension.
* **A sharper noise model.** The plausible set uses an uncorrelated-pixel
  chi-square scale. Neighbouring pixels in a rendered profile are not
  independent, so the sets reported here are, if anything, too small.
* **Real data.** Everything here is simulated, and both the data and the model
  come from the same renderer. That makes every result an upper bound on how
  well this would work on a real instrument, and says nothing about model
  mismatch - the error that usually dominates in practice.
