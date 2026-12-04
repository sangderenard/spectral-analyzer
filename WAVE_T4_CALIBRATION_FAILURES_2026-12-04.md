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

### 3. Refuted: S = E - G does not carry a propagator floor

The suspicion was that E (the T4 stepper) and G (the exact angular-spectrum propagator, cut
by the shadow) disagree everywhere in the window, so S = E - G would carry a white floor.

Measured (open-patch probe, same patches, strips and rays as painted_iris, windows painted
from an iris opened 100 um wider so no blade lies in any patch; exactly S = 0):

| case | diffracted / marched | diffracted power, 20-100 mrad |
|---|---|---|
| 5 blades, bladed | 3.1e-2 | 9.09 |
| 5 blades, open | **1.2e-8** | 0 |
| 6 blades, bladed | 3.1e-2 | 7.89 |
| 6 blades, open | **5.8e-9** | 1.0e-9 |

The stepper and the exact propagator agree to 1e-8 of the marched power. There is no method
floor; the between-spike floor and the positive envelope come from the edge field itself.
Carrying G with the stepper is not needed.

### 4. Confirmed: each edge diffracts mostly to one side

A straight edge diffracts along its normal in both senses, so an odd blade count shows 2N
spikes. Five blades show 5, not 10. Six blades hide this, because opposite edges are
parallel and each supplies one of the two senses.

Measured (same probe, bladed patches, diffracted exits 2-150 mrad, split by the sign of the
direction's component along the edge normal; + = toward the blade):

| case | toward blade | toward opening | balance (+ - -)/(+ + -) | per-patch median [IQR] |
|---|---|---|---|---|
| 5 blades | 4.48 | 11.32 | -0.43 | -0.44 [-0.49, -0.38] |
| 6 blades | 3.82 | 10.05 | -0.45 | -0.43 [-0.51, -0.40] |

Exact: 0 (|F(k)| = |F(-k)| for the edge's real step). Every patch leans the same way, about
2.5x more power toward the opening. This is systematic, not noise, and it is in S itself.
S = E - G, and E is now known to be right where there is no edge, so the asymmetry is in how
G's shadow relates to the blade that E saw. Candidates as first listed (the measurement
below settles them: 1 in the form of two mask planes; not 2 as declared thickness; not 3):

1. The shadow line of G at the exit plane is not where the blade's edge is in E (a shift
   between the blade plane and the exit plane, or the projection of the edge along the
   march): a shifted step leaves a one-signed sliver in S, which radiates to one side.
2. The 2 um blade thickness: E sees a thick edge, G cuts at a single line.
3. The binary pixel mask of the shadow (dx = 0.5 um): its staircase adds high-k content
   whose sign follows the side the cut rounds to.

The probe's own envelope fit (power per unit polar angle, 20-100 mrad) gives +0.09 (5) and
+0.07 (6); the calibration's estimator gives +0.62. The estimators differ; both are positive
where -1.97 is expected.

#### Cause found: E's edge is 0.15 um inside G's shadow line (two mask planes)

E at the exit plane (`wave_arena_field_snapshot`), |E|^2 binned by distance d from the
blade line (+ into the blade); for a straight edge the exact intensity on the shadow
boundary is 1/4 of the incident, so that is E's edge. G's line is the native mask
(`open_mask`, pixel centres open where d < 0), half open exactly at d = 0.

| case | E's 1/4 line | spread over patches |
|---|---|---|
| 5 blades, as calibrated | -0.142 um | 0.002 um |
| 6 blades, as calibrated | -0.162 um | 0.001 um |
| 6 blades, thickness 0.2 um | -0.171 um | |
| 6 blades, dx 0.25 um | -0.134 um | |
| 6 blades, thickness 0.2 um, dx 0.25 um | -0.139 um | |
| **6 blades, 0.2 um blade inside one slice (z = +0.5 um)** | **+0.008 um** | |

The declared thickness does not move it: the march applies the blade at slice centres, and
a blade straddling the slice boundary at z = 0 is cut at z = -0.5 and +0.5 um whatever its
thickness. Two cuts 1 um apart narrow the opening: the second clips what the first
diffracted into the shadow. A 1-D model of the same steps (exact angular spectrum,
point-sampled mask) gives -0.13 um for two planes and 0.00 um for one at dx = 0.125 um.

Rebuilding S = E - alpha G in Python from the snapshots (G = the open-iris E, which is the
free incident field, times the mask; alpha by projection as in the kernel), the balance of
|FFT S|^2 along the normal, 2-150 mrad, per patch median:

| G's mask | 5 blades | 6 blades |
|---|---|---|
| native (binary, d < 0) | -0.50 | -0.49 |
| area-weighted, d < 0 | -0.53 | -0.53 |
| binary, d < -0.15 um (E's line) | -0.09 | -0.10 |
| area-weighted, d < -0.15 um | +0.04 | +0.03 |
| E alone (no split) | -0.03 | -0.02 |
| G alone | -0.01 | -0.00 |
| native mask, blade in one slice | | **+0.004** |

So: the transmitted field E and the geometric field G are each two-sided; S is one-sided
only because G's line is not E's edge. The pixel staircase (candidate 3) does not matter:
the area-weighted mask at the same line changes nothing. G leaves as straight rays and
does not interfere with S, so the sliver between the two lines, which in the field would
cancel against G, is emitted as diffracted light toward the opening.

#### Refining does not close the gap; fitting G's line does

Same 4 um depth and 2 um blade, slices refined (6 blades, 3 patches; G's line fitted by
projection: the sub-pixel line minimising ||E - alpha G||^2, area-weighted mask, alpha by
projection as the kernel already does):

| dz | planes in the blade | E's edge | fitted line | balance, native line | balance, fitted line | S power, fitted / native |
|---|---|---|---|---|---|---|
| 1 um | 2 | -0.16 um | -0.15 um | -0.49 | +0.03 | 0.56 |
| 0.5 um | 4 | -0.29 um | -0.25 um | -0.43 | -0.01 | 0.53 |
| 0.25 um | 8 | -0.36 um | -0.35 um | -0.39 | +0.01 | 0.49 |

As the blade is resolved, E's edge moves further from the geometric line, not back to it:
it is converging on a thick edge's own effective edge (the wave grazing the blade's wall is
absorbed). Refinement makes E more right and the mismatch larger. Fitting the line puts it
on E's edge at every refinement, leaves S two-sided, and halves S's power (that half
was the sliver).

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
2. Done 2026-12-04: open patch (finding 3 refuted) and per-patch +/- balance (finding 4
   confirmed, -0.43/-0.45).
3. Done 2026-12-04: E's edge vs G's line (finding 4): -0.15 um, from the two mask planes;
   one plane gives +0.008 um and a balance of +0.004.
4. Owner's decision: whether the calibration's blade is a thin screen in one slice, or the
   Keller split is made to hold for a blade cut at several planes. Then rerun painted_iris.
5. point_phase after the chunked reducer.
