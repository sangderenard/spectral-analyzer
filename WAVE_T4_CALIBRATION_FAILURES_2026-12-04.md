# Why the T4 calibrations fail (2026-12-04)

The T4 wave calibrations (`tests/wave_t4_calibration_check.py`) on branch
`claude/specular-caustics`, after the boundary contract (1a019de8), coherent reception
(d8dc8fae) and the ray-bundle contract. Each finding names its evidence and the
measurement that would confirm or refute it. Nothing here is fixed by tolerance.

## Where the suite stands

| calibration | verdict | what limits it |
|---|---|---|
| boundary (30/45/60 deg beams leave the window) | fixed in 1a019de8 | was the unitless sponge: -1.6 dB left; a 20-wavelength graded absorber leaves -77 dB at 60 deg |
| painted_iris (rays -> waves -> rays at an iris edge) | FAIL | see below |
| point_phase | INCONCLUSIVE | error bar 0.0046 rad against a 0.001 tolerance: needs about 188x the samples; the run that would supply them does not fit in memory (the chunked reducer is deferred) |
| airy, poisson_spot, rs_on_axis | INCONCLUSIVE | measured within tolerance, but the error bar is the same size as the tolerance: 1.5x to 2.4x the samples would decide them |
| everything else | PASS / PASS-TOL | |

The INCONCLUSIVE rows are not physics failures. The verdict needs the error bar below the
tolerance, and the "samples factor" says how many more samples that takes. Three of them
are cheap. point_phase is a memory problem, not a physics one.

## painted_iris: four problems, two of them fixed today

How the rows moved (6 blades unless marked):

| row | per-ray exit | reception | + Keller G | + declared tube | + diffracted budget | expected |
|---|---|---|---|---|---|---|
| spike count | 16 | 10 | 6 | 9 | **6 (PASS-TOL)** | 6 |
| spike azimuth | - | PASS | 2.2 deg off | INCONCL. | **PASS (+-0.15 deg)** | 0 |
| 5 blades: spike count | - | 13 | 7 | 5 | **5** | 10 |
| between-spike contrast | 1.18 | 0.45 | 0.14 | 0.099 | **0.085 +- 0.007** | 0.010 |
| envelope exponent | - | +1.14 | +0.57 | +0.21 | **+0.62 +- 0.06** | -1.97 |
| diffracted share | - | 2.0% | 0.33% | 0.21% | 0.22% | - |

### 1. Fixed: the field was built from random samples' density

With the tube estimated from neighbouring samples, a uniformly lit strip reconstructed as
a field whose intensity followed the local sample density: speckle-like ripple, which the
exit counted as diffracted light (0.33% of the power). The source now declares its tube
(`ComplexSourceMode.tube_area_m2`, from the ray-bundle contract). The field is uniform where
the class covers the window, and the "diffracted" share fell to the edge's own 0.21%.

### 2. Fixed: the diffracted field was starved of rays

The diffracted rays were budgeted by their share of the exit power. An edge carries a
fraction of a percent of the power, so each patch got about 3 rays, and the spike count was
counting noise (9 spikes, then 5). The diffracted field now has its own budget
(`exit_rays_per_contribution` per held ray); each ray carries its share of the power. With
it, the 6-blade spike count and both azimuth rows pass, and every remaining row has an
error bar 5-10x smaller than its miss. What is left is systematic.

### 3. Open, main suspect: S = E - G mixes two propagators

The diffracted field is S = E - G. E is the marched field: the T4 stepper, its sampling, its
absorbing coating. G is the incident field carried by the exact free angular-spectrum
propagator and cut by the opening's shadow. Any difference between the stepper and the exact
propagator lands in S everywhere in the window, not only at the edge. That difference has no
preferred direction, so it adds a floor under the spikes.

Evidence: the envelope exponent is positive (+0.62 +- 0.06), and power per unit angle *rising*
with angle is what a white floor does in 2-D (about +1). The between-spike floor is 8x the
Fourier value (0.085 +- 0.007). Both survived the two fixes above, which removed sampling
noise, not method error.

To confirm: run the same patch with no blade (aperture fully open). Exactly, S = 0; the S
power measured there is the floor. To fix, if confirmed: carry G with the same stepper as E
(a second march of the incident field with the opening fully transmitting, then cut by the
shadow), so that their difference is the edge alone. This uses the existing march and costs
one more march per class.

### 4. Open: each edge diffracts to one side only

A straight edge diffracts along its normal in both senses, so an odd blade count shows 2N
spikes. Five blades show 5, not 10. Six blades hide this, because opposite edges are
parallel and each supplies one of the two senses.

To confirm: per patch, histogram the exit directions' component along the edge normal and
compare the power in + and -. Exact: equal (|F(k)| = |F(-k)| for the edge's real step). If
one sense is missing, candidates in order: the exit-plane mask (which side of the shadow
line S is sampled on), and directions drawn on one side of the bin grid.

### 5. Known, not the cause here

- Positions and directions of diffracted rays are drawn independently (documented in the
  reception code), so their correlation is lost. This changes near-field structure, not the
  far-field histograms the iris rows measure.
- The declared tube follows the free-space law (a0 + L^2 w) / |cos|. A lens between the
  emitter and the window changes the tube and is not followed (no tangent map is carried).
  The iris has no lens.
- The partition-of-unity reconstruction spills about two tube widths past a bundle's edge.
  The ledger shows it as reconstructed power above carried power. The Keller subtraction
  removes it at an iris patch, because G is built from the same incident field.

## Studio photo calibration (separate)

The Studio photo colour failures are a different system: the camera reads a frozen,
unnormalized voxel grid that re-adds direct light. The approved plan (retire the grid read,
re-baked caustic photons, one set of glass/mirror laws) addresses that; this report does
not cover it.

## Next measurements, cheapest first

1. airy, poisson_spot and rs_on_axis at 2.5x samples: decides three INCONCLUSIVE rows.
2. painted_iris with an open patch (no blade): measures the S floor (finding 3).
3. painted_iris per-patch +/- histogram along the edge normal (finding 4).
4. If 2 confirms: G marched with the T4 stepper, then rerun painted_iris.
5. point_phase after the chunked reducer.
