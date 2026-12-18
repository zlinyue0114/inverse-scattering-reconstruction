# inverse-scattering-reconstruction

Recovering the optical parameters of a scattering slab from a single blurred
edge - and working out which of those parameters the measurement actually
constrains.

A sharp black/white step, covered by a thin scattering medium, comes out blurred.
The blur encodes how strongly the medium scatters and the remaining contrast
encodes how strongly it absorbs, so the parameters can in principle be read back
out of the profile. This repository builds that forward model in Mitsuba 3,
inverts it against a pre-rendered dictionary, and then spends most of its effort
on the question that decides whether the estimate means anything: **which
parameters are identifiable, in which regime, and at what cost.**

![Edge profiles through slabs of increasing optical depth](figures/fig1_forward_model.png)

## Scope

Everything here is simulated. There is no hardware, no measured data, and the
data being inverted comes from the same renderer as the model it is fitted to -
so every number is an upper bound on how well this would work on a real
instrument.

The measurement principle - a structured reflector bonded under the sample
instead of structured illumination, with a calibration offset absorbed into the
fit - follows Elek et al. [1]. This repository is an independent reimplementation
of that idea as a virtual setup, with an identifiability study of its own. It is
not a reproduction of that paper's results, not its authors' code, and not
affiliated with them; the experiments and conclusions below are about this
simulated setup only.

## Results

Full numbers and tables: **[`docs/findings.md`](docs/findings.md)**. Method,
geometry and estimator: **[`docs/method.md`](docs/method.md)**.

### The measurement is informative only over a narrow band of optical depth

![Edge contrast and inversion error against optical depth](figures/fig3_envelope.png)

Below the band the slab barely blurs anything; above it the edge washes out, the
residual surface flattens, and the number of parameter pairs the data cannot
separate grows from one to nine. Taking a 10 % rms error on the reduced
extinction as the criterion, the usable band is **tau = 0.25 to 1.4**, and its
lower edge was not reached. Across the whole grid the worst recovery error is
105 %; inside the band it is 9.3 %.

### Anisotropy is not recoverable, and pretending otherwise would be the error

First-order similarity theory says a medium `(sigma_t, albedo, g)` acts like an
isotropic one with reduced parameters `sigma_t'` and `albedo'`. The dictionary is
therefore built over the reduced pair only - a three-parameter dictionary would
return a `g` that came from the grid and the noise, not from the data.

![Similarity families and the error of their inversion](figures/fig2_degeneracy.png)

Testing that choice gives a result in two parts. The reduction is *detectably*
wrong: by `g = 0.8` the profiles within one similarity family differ by six times
the Monte-Carlo noise, more than a deliberate 30 % change in the reduced
extinction would produce. The estimate survives it anyway, staying within 9 %
across the whole range of `g`, because the drift is absorbed into the albedo and
the gain rather than into the extinction. A model error being detectable does
not make it damaging - and the usual shortcut from one to the other does not
hold here.

### Profiling out the calibration gain costs the albedo, and only the albedo

An unknown exposure or detector gain can be carried as a nuisance parameter and
eliminated in closed form. It is not free.

![Residual surface with the gain profiled out and held fixed](figures/fig5_residual_landscape.png)

With the gain fixed the minimum is compact and the albedo is recovered to about
0.02. Profiling the gain turns it into a valley spanning the full albedo axis:
the extinction is nearly unaffected (4.8 % to 5.8 % median error) while the
albedo gets four times worse and the recovered gain is itself wrong by up to
24 %, because it trades against the quantity it was supposed to be separate from.
The absolute level of the profile is what carried the albedo, and profiling the
gain is the instruction to ignore it.

The trade is real in both directions: a 15 % radiometric error, left unmodelled,
costs about 0.05 in albedo and 13.7 % in extinction. Which option is right is a
question about the instrument. The one thing the data does not support is making
that choice silently.

## Reproducing

```bash
python -m pip install -e ".[dev,figures]"
make all          # dictionary (216 renders, a few minutes), experiments, figures
make test         # fast; no dictionary needed
```

`make all` rebuilds everything from nothing. The dictionary is the only expensive
step and is committed (`data/dictionary.npz`, 100 kB), so `make experiments` and
`make figures` run on their own in well under a minute.

Seeds are fixed per experiment, and every result file carries the Mitsuba
version, the variant, the grid and the render settings it was produced with.
`llvm_ad_rgb` is used when available and `scalar_rgb` otherwise; the two agree up
to Monte-Carlo noise.

## Layout

```
src/isr/
  similarity.py   first-order reduction, no rendering - testable on its own
  forward.py      the Mitsuba scene and the profile renderer
  dictionary.py   grid definition, rendering, provenance, serialisation
  inverse.py      dictionary matching, profiled gain, plausible set
experiments/      E1 recovery, E2 degeneracy, E3 envelope, E4 calibration gain
results/          committed JSON output, each with its provenance block
figures/          committed PNGs, rebuilt from results/
docs/             method and findings
tests/            similarity algebra, forward-model invariants, matching arithmetic
```

## Limitations

* Simulated throughout; no model mismatch, which is the error that usually
  dominates on real instruments.
* One slab thickness and one viewing geometry. A second measurement would break
  the gain/albedo degeneracy that most of F3 is about - the most useful
  extension by some distance.
* The plausible set treats pixels as independent. Neighbouring pixels in a
  rendered profile are correlated, so the reported sets are, if anything, too
  small.
* Homogeneous media only: no spatial variation, no surface roughness, no
  refractive-index mismatch at the slab boundary.

## References

[1] O. Elek, R. Zhang, D. Sumin, K. Myszkowski, B. Bickel, A. Wilkie, J.
Křivánek and T. Weyrich. *Robust and practical measurement of volume transport
parameters in solid photo-polymer materials for 3D printing.* Optics Express
**29**(5), 7568-7588, 2021. [doi:10.1364/OE.406095](https://doi.org/10.1364/OE.406095)

[2] W. Jakob, S. Speierer, N. Roussel, M. Nimier-David, D. Vicini, T. Zeltner,
B. Nicolet, M. Crespo, V. Leroy and Z. Zhang. *Mitsuba 3 renderer*, 2022.
[mitsuba-renderer.org](https://mitsuba-renderer.org)

## License

Apache-2.0. See [LICENSE](LICENSE).
