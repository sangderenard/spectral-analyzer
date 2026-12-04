# Why the T4 calibrations fail (2026-12-04)

The T4 wave calibrations (`tests/wave_t4_calibration_check.py`) on branch
`claude/specular-caustics`, after the boundary contract (1a019de8), coherent reception
(d8dc8fae) and the ray-bundle contract. Each finding names its evidence and the
measurement that would confirm or refute it. Nothing here is fixed by tolerance.

## Where the suite stands

| calibration | verdict | what limits it |
|---|---|---|
| boundary (30/45/60 deg beams leave the window) | fixed in 1a019de8 | was the unitless sponge: -1.6 dB left; a 20-wavelength graded absorber leaves -77 dB at 60 deg |
| painted_iris (rays -> waves -> rays at an iris edge) | PASS, every form (2026-12-04, late) | the patches leave as one field (the join); see below |
| point_phase | INCONCLUSIVE | error bar 0.0046 rad against a 0.001 tolerance: needs about 188x the samples; the run that would supply them does not fit in memory (the chunked reducer is deferred) |
| airy, poisson_spot, rs_on_axis | INCONCLUSIVE | measured within tolerance, but the error bar is the same size as the tolerance: 1.5x to 2.4x the samples would decide them |
| everything else | PASS / PASS-TOL | |

The INCONCLUSIVE rows are not physics failures. The verdict needs the error bar below the
tolerance, and the "samples factor" says how many more samples that takes. Three of them
are cheap. point_phase is a memory problem, not a physics one.

## painted_iris: the patches leave as one field (2026-12-04, late)

The envelope fault named below ("a field cut off at a patch border diffracts like an
edge") is confirmed and fixed. The rest of this report, from the next section on, is the
history that led here; its numbers were measured before the join.

What was wrong, in plain terms. Each patch left on its own. Its window's border cut the
light off, and a cut diffracts like a blade edge, with tails along the window's axes as
strong as the real edge's. The Keller split cancelled those tails, but only by cancelling
the real edge's tail (the 1/theta^2 envelope) as well. So the far field kept the window's
artefacts and lost the edge's physics: exponent about +0.3 instead of -1.97.

What changed (OPTICAL_TRANSPORT_GRAPH.md, "Joins"):
- The patches of one iris are one join (`WaveJoinContract`, the `JOIN` trailer). The join is
  per iris, not per edge: two edges joined apart would each cut the light at the other's
  corner, and the corner's light would be counted twice.
- Each patch sees its neighbours' rays near its window (a halo), so its march has no cut
  inside the band the join reads.
- The join lays every patch's exit field on one plane, blended across the window borders,
  with the plain rays' field around them. The plain field is every ray of the iris deposited
  on that plane and carried across the slab, as each patch does with its own. The plane then
  has no border but the blades' own edges.
- The diffracted rays come from that plane's far field: all of it outside the forward cone
  (the first Airy zero, 1.22 lambda / D), and inside it the Keller remainder.
- The join's opening (`iris_opening_wave_region`) holds the rays through the open iris away
  from the patches. Every straight ray, the patches' and the opening's, gives up the one
  share of the light the diffracted rays carry. Before the opening existed, that share was
  carried twice: 14.0k of 104k on 6 blades (13%).
- The straight light that leaves is exactly the plane's forward cone. A patch's window field
  holds its neighbours' light where windows overlap, and the plane counts it once; the
  ledger shows that as `join_geometric_excess_power`, taken back with the tail.

Two harness faults found on the way, both in the measurement, not the physics:
- The contrast row read INCONCLUSIVE with its mean already on the Fourier value (6 blades
  0.0102 against 0.0101). Its error bar needs a third of the 5% tolerance, which takes about
  ten million drawn rays per iris. The defaults are now `exit_rays_per_contribution=512`,
  `max_exit_rays=262144` (the cap per patch had held every run at 4096 per patch).
- The density-peak locator evaluated one Gaussian per ray at 751 scan points, 201 times:
  that, not the wave solve, was the 2.5 to 10 minutes per run. It is now a histogram and one
  convolution (identical peaks on 50 synthetic trials). A 6-blade run at 4x rays took 20 s.
  The exit states are drained in pieces and reduced to the three columns read, and the
  picture keeps a histogram, not the rays.

Memory (2026-12-04, late). A run at the default ray counts peaked at 15.8 GB and pushed the
machine into paging. The join emits an iris's diffracted rays (9.5 million at the defaults) in
one close, and each left three things behind at once in unbounded queues: its continuation
queued for T1 (a RayIntent with a heap amplitude vector), a 380-byte output record, and a
160-byte exit state; the calibration read the exit states only after the run and never read the
output records.  Every arena also allocated its whole march state at build, 32 cohort lanes (up
to 512 MB an arena): about 64 MB for each of the 36 patches and 400 MB for the opening, which is
never marched.  Fixed with the pipeline's own queues as bounded channels:
- `PipelineQueue::push_bounded` blocks on a condition variable that every removal signals (it
  polled every 500 us); `push_many_bounded` is its batch form.
- A wave arena's exit writes its continuations into `Q_intent` bounded at 65 536
  (`pipeline_spawn_wave_child`): the diffracted rays leave in pieces as T1 takes them.  Only
  when CPU intersectors exist (they never wait on the wave thread); all-GPU T1 keeps the
  unbounded push.
- `caller_queue_bound` (ensure_pipeline, default 0 = unbounded) bounds the output-record and
  wave-exit-state queues for a caller that drains while rays are in flight; painted_iris drains
  both in pieces of 65 536 during the run, bound 262 144.  Nothing in the pipeline reads the
  output records; the diffracted rays themselves still continue through the scene.
- A join's opening holds no march state; `wave_cohort_lanes` is exposed through
  ensure_pipeline, and painted_iris declares one lane (one laser mode, one coherence class: a
  close never seeds more than one class into an arena).
Measured with every run in a job object with a hard commit cap (an allocation past the cap
fails in that process, not in the machine): one form at the defaults now peaks at about 5.7 GB,
of which 2.1 GB is importing the module (torch).  Sampled during a run: `Q_intent` held at its
bound, 65 536, through the emission; the output queue near 0.  What remains above the floor:
the pipeline build (0.7 GB), the BDPT side queues (about 150 B per diffracted ray, 1.6 GB at
9.5 million rays, held for T5 under their declared caps of 10 million vertices), and the
analysis (the exit-state columns, 24 B per ray, and the Fourier reference).

The Fourier reference was biased.  `_iris_envelope` transformed the float32 opening mask; since
numpy 2 that is a complex64 FFT, and `np.histogram` summed each angle bin's float32 weights in
float32, so the outer bins (where the envelope slope is read) carried summation errors of
percents (the contrast row's `.sum()` is pairwise and was unaffected, 6e-8).  It now takes the
float64 half-plane transform (rfft2; |F(-k)|^2 = |F(k)|^2, each point's mirror added
explicitly), the same points as the full plane, and reads only the block inside 0.15 rad.  The
6-blade Fourier exponent is -1.968, not -1.9746.

Measured 2026-12-04, seed 1, default ray counts, every form (each in its own capped process):

Every row of every form PASSes (spike counts 6 and 10 are PASS-TOL, exact).  Expected
(float64 Fourier, n = 4096): exponent -1.968 (6 blades), -1.973 (5 blades); contrast 0.01008
(6), 0.02491 (5); azimuth offset 0 +- 2 deg.  Bound 5% on exponent and contrast; a PASS also
needs the error bar under a third of the bound (0.000168 for the 6-blade contrast).

| form (planes, obstacle, frame) | 6 bl. exponent | 6 bl. contrast | 5 bl. exponent | 5 bl. contrast | s | peak GB |
|---|---|---|---|---|---|---|
| several, analytic, default | -1.9707 +- 0.0014 | 0.01003 +- 0.00011 | -1.9694 +- 0.0012 | 0.02491 +- 0.00015 | 385 | 7.99 |
| several, analytic, edge | -1.9561 +- 0.0012 | 0.01002 +- 0.00010 | -1.9567 +- 0.0013 | 0.02455 +- 0.00016 | 379 | 8.02 |
| several, mesh, default | -1.9707 +- 0.0014 | 0.01002 +- 0.00011 | -1.9694 +- 0.0012 | 0.02492 +- 0.00015 | 307 | 8.09 |
| several, mesh, edge | -1.9561 +- 0.0013 | 0.01002 +- 0.00011 | -1.9567 +- 0.0012 | 0.02454 +- 0.00017 | 306 | 8.10 |
| one, analytic, default | -1.9783 +- 0.0012 | 0.01000 +- 0.00010 | -1.9782 +- 0.0012 | 0.02513 +- 0.00017 | 361 | 7.98 |
| one, analytic, edge | -1.9626 +- 0.0015 | 0.01016 +- 0.00011 | -1.9638 +- 0.0011 | 0.02500 +- 0.00015 | 329 | 8.01 |
| one, mesh, default | -1.9783 +- 0.0014 | 0.01000 +- 0.00009 | -1.9782 +- 0.0014 | 0.02512 +- 0.00015 | 309 | 8.07 |
| one, mesh, edge | -1.9626 +- 0.0013 | 0.01017 +- 0.00011 | -1.9638 +- 0.0016 | 0.02496 +- 0.00016 | 312 | 8.10 |

Spike azimuths: every spike within 0.11 deg of its edge normal (error bars 0.004 deg).  Each
form ran in its own process under a 9.5 GB commit cap; "peak" includes the 2.1 GB import floor.
About 19 million diffracted rays per iris (`max_exit_rays=524288`).  At 262144 per patch every
row passed but one: the one-plane mesh edge-frame 6-blade contrast, 0.01039 with an error bar of
0.00018, just over the third (that row's error bar was 0.00013 to 0.00018 across the forms, so
its verdict turned on the bootstrap's draws); doubling the rays put every error bar under it.

The power ledger, every form: nothing overcarried, no opening ray refused, no failed march,
and what leaves (straight plus diffracted) within 0.05% of the joined plane's power.

Still open:
- The azimuth rows pass (2 deg tolerance), but at nineteen million rays their error bars are
  0.004 deg, and the offsets are up to 0.1 deg (5 blades), about 25 error bars. Whether the
  Fourier reference itself shows that offset under the same locator has not been measured.
- `install_optical_graph` does not install joins; painted_iris places the trailers directly.
- Arenas still allocate their march state whole at build (`wave_cohort_lanes`, default 32
  lanes, up to 512 MB an arena); painted_iris declares its one lane.  A camera scene with a
  painted iris at the default holds 36 x 64 MB before a ray arrives.
- The BDPT side queues hold about 150 B per diffracted ray for T5 (1.6 GB at 9.5 million), up
  to their declared caps.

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

#### Laying every edge on the grid separates the two faults

Payload version 3 lets a patch declare its transverse x axis; `edge_aligned` puts it along
the blade edge. Controls: x equal to the default frame reproduces version 2 exactly, and a
frame turned 60 deg (the hexagon maps to itself) gives the same fitted line (0.151 um).

Six patches on one edge, 2 um blade (two planes) and 0.2 um blade (one plane), shifting
every patch along the edge normal so the edge falls at a different place inside a cell:

| edge | shift | 0.2 um: line, balance | 2 um: line, balance |
|---|---|---|---|
| on the grid | 0 | -0.122 um, -0.31 | +0.181 um, +0.11 |
| on the grid | dx/8 | +0.093 um, +0.39 | +0.155 um, +0.25 |
| on the grid | dx/4 | +0.031 um, +0.46 | +0.093 um, -0.07 |
| on the grid | dx/2 | -0.010 um, -0.03 | +0.031 um, -0.59 |
| oblique (default) | 0 to dx/2 | 0.000 to -0.015 um, -0.09 to +0.21 | 0.143 to 0.155 um, +0.04 to +0.12 |

An edge on the grid has one sub-cell phase along its whole length, and its result depends
on that phase. An oblique edge crosses every phase and gives one answer. The march's
partial-cell mask is area-correct but not phase-exact.

painted_iris with every edge on the grid (dx 0.5 um, dz 1 um, fitted line):

| row | default frame | edges on the grid | expected |
|---|---|---|---|
| 6 blades: spike count | 2 | 6 (PASS-TOL) | 6 |
| 5 blades: spike count | 5 | 10 (PASS-TOL) | 10 |
| 6 blades: exponent | +0.99 | +1.23 | -1.97 |
| 5 blades: exponent | +0.65 | +0.97 | -1.98 |
| 6 blades: contrast | 0.055 | 0.055 | 0.010 |
| 5 blades: contrast | 0.249 | 0.219 | 0.025 |

The spike count was grid anisotropy: with every edge in the same relation to the grid,
every spike has the same power and the count passes. The envelope is a separate fault. It
does not change when the edges are aligned. A positive exponent is power rising with angle,
which is white noise at pixel scale in the exits. Its source is not yet found.

The transverse-momentum ledger summed over the iris (the iris is symmetric, so both sums
should be near 0):

| | default frame, marched / exits | on the grid, marched / exits |
|---|---|---|
| 6 blades | (0.05, 0.05) / (-0.04, 0.05) | (-0.02, 0.00) / (0.25, 0.26) |
| 5 blades | (-2.64, -0.14) / (0.82, 0.74) | (0.00, -0.25) / (-0.55, -0.01) |

The units of the marched and exit sums have not yet been calibrated against a closed form
(a tilted plane wave through an open patch). Read them as a direction and a sign, not yet
as a balance.

#### The obstacle is now the scene's solid; the failures do not move

An arena can declare the iris's own triangles as its obstacle (SOLD trailer; see
OPTICAL_TRANSPORT_GRAPH.md, T4 wave arena). Its screens are then the chords of the
solid along every sub-column, and its Keller shadow is the solid's silhouette. For this
extruded iris that is the same obstacle as the analytic pattern. painted_iris with
`obstacle="mesh"` (2026-12-04, default frame, seed 1):

| | count | exponent | contrast | mean fitted line |
|---|---|---|---|---|
| 6 blades, mesh | 2 | +0.987 | 0.0546 | 0.155 um |
| 6 blades, analytic | 2 | +0.99 | 0.055 | |
| 5 blades, mesh | 5 | +0.660 | 0.249 | 0.154 um |
| 5 blades, analytic | 5 | +0.65 | 0.249 | |

So the envelope fault is not in how the obstacle is represented. Two hazards found while
wiring it are fixed, and both now measure correctly. Neither was measured before its fix.
- The analytic screen was given the medium's wavelengths; its k0 is the vacuum's. A
  blade (kappa 0.01, 1 um) in n = 1.5 absorbs 0.2043, the vacuum law; the old wavenumber
  gives 0.2902 analytically.
- The analytic screen centred its cells on (fft_n - 1) / 2; the deposit and the Keller
  lattice on pad + (n - 1) / 2. They differ by half a cell when fft_n - n is odd. With a
  24.9 um patch (101 cells) the thin blade's fitted line is 0.012 um from its geometric
  line. painted_iris's arenas were not affected.

Not done: the camera scene does not declare its iris context's solid. That context's
axis is world +z, while the optical axis after `build_tracer`'s rotation is -X. Its
blade rows still carry no n, k.

#### The calibration lit thin strips; it now lights the whole iris

Until 2026-12-04, painted_iris lit only a +-4 um strip across each edge, along 60% of each
patch. It was written that way by an agent on 2026-12-03 (4c5baac), and it graded the result
against the Fourier pattern of a fully lit iris. So the rows compared a different experiment:
the strip's own boundaries, and the ends of each lit piece, diffracted into the rows being
graded. Every painted_iris number above this section, and the "every supported form" table
below, was measured with those strips. Owner, 2026-12-04: a calibration is the real equipment
in the real simulation doing a real thing.

painted_iris now runs as the real experiment:
- the iris solid is always in the scene, whichever obstacle the patches use;
- one collimated beam covers the whole iris: radius = the opening's corners + 2 patch radii,
  one ray per 1.5 um square cell (jittered), each ray declaring its cell as its tube;
- the whole beam is submitted at once, so each patch receives all of its rays in one epoch
  (36 epochs, 36 classes and no capacity closures for 6 blades, 171k rays, 35 s).

Measured 2026-12-04, seed 1, every form, 588 s. The azimuth row passes in every form.

| form | count 6 / 5 | exponent 6 / 5 | contrast 6 / 5 | mean line 6 / 5 (um) |
|---|---|---|---|---|
| several, analytic, default | 6 / 6 | +0.36 / +0.32 | 0.049 / 0.155 | 0.158 / 0.164 |
| several, analytic, edge | 6 / 10 | +0.33 / +0.29 | 0.040 / 0.162 | 0.178 / 0.193 |
| several, mesh, default | 6 / 6 | +0.36 / +0.33 | 0.049 / 0.156 | 0.158 / 0.164 |
| several, mesh, edge | 6 / 10 | +0.33 / +0.30 | 0.042 / 0.162 | 0.163 / 0.167 |
| one, analytic, default | 2 / 1 | +0.37 / +0.38 | 0.047 / 0.168 | -0.022 / -0.014 |
| one, analytic, edge | 6 / 5 | +0.38 / +0.31 | 0.040 / 0.154 | -0.129 / -0.109 |
| one, mesh, default | 2 / 2 | +0.37 / +0.42 | 0.047 / 0.157 | -0.022 / -0.011 |
| one, mesh, edge | 6 / 6 | +0.36 / +0.31 | 0.040 / 0.155 | -0.122 / -0.089 |
| expected | 6 / 10 | -1.97 / -1.98 | 0.010 / 0.025 | |

What the real experiment shows:
- The envelope exponent is +0.29 to +0.42 in every form. With the strips it ranged from
  +0.12 to +1.23 by form. It no longer depends on the form, so what remains is one systematic
  fault in the kernel, not in the harness. The light now crosses every patch border, and a
  field cut off at a patch border diffracts like an edge (the Keller split removes only the
  blade's straight-through part). That is the leading candidate, and the next measurement.
- The contrast is 4x (6 blades) and 6x (5 blades) the reference, in every form.
- The count passes with the blade cut at several planes in the edge frame. In the default
  frame it passes 6 blades and finds 6 of 10 for 5. The thin screen (one plane) fails in the
  default frame (2 of 6, 1 or 2 of 10).

#### Every supported form, held to the same bounds (measured with the strips; superseded)

Owner, 2026-12-04: a calibration with several supported forms passes in each, or declares
each form's own error bound and passes within it. painted_iris now runs in every form
(`painted_iris_every_form`, the suite's `painted_iris`):
- blade planes: "several" is a 2 um blade on the plane at 0, cut at three planes; "one" is a
  0.2 um blade inside the slice (0, 1) um;
- obstacle: analytic or mesh;
- frame: default or edge.

No form has a bound of its own yet. Measured 2026-12-04, seed 1, 358 s. The azimuth row
passes in every form.

| form | count 6 / 5 | exponent 6 / 5 | contrast 6 / 5 | mean line 6 / 5 (um) |
|---|---|---|---|---|
| several, analytic, default | 2 / 5 | +0.99 / +0.65 | 0.055 / 0.249 | 0.155 / 0.153 |
| several, analytic, edge | 6 / 10 | +1.23 / +0.97 | 0.055 / 0.219 | 0.180 / 0.191 |
| several, mesh, default | 2 / 5 | +0.99 / +0.66 | 0.055 / 0.249 | 0.155 / 0.154 |
| several, mesh, edge | 6 / 10 | +1.20 / +0.98 | 0.051 / 0.219 | 0.163 / 0.165 |
| one, analytic, default | 2 / 2 | +0.35 / +0.12 | 0.089 / 0.344 | -0.040 / -0.031 |
| one, analytic, edge | 6 / 9 | +0.70 / +0.55 | 0.066 / 0.252 | -0.129 / -0.122 |
| one, mesh, default | 2 / 2 | +0.35 / +0.13 | 0.089 / 0.342 | -0.040 / -0.030 |
| one, mesh, edge | 6 / 9 | +0.68 / +0.53 | 0.064 / 0.253 | -0.123 / -0.110 |
| expected | 6 / 10 | -1.97 / -1.98 | 0.010 / 0.025 | |

What this shows:
- No form passes. The envelope and contrast rows fail everywhere. The count passes only in
  the edge frame (except one plane, 5 blades: 9 of 10), and the edge frame is the form whose
  result depends on the edge's sub-cell position.
- A thin screen in one slice is not easier than a blade cut at several planes. It loses
  more spikes in the default frame (2 of 10 for 5 blades), although the Keller test's
  one-plane patches are two-sided (+0.02 to +0.08). The iris's patches and the test's
  patches therefore differ in something the test does not cover.
- Mesh equals analytic in the default frame (the one-plane rows match exactly). In the edge
  frame they differ, with fitted lines 0.180 against 0.163 um. With the edge on the grid,
  the closed column test and the analytic pattern resolve sub-columns that lie exactly on
  the edge differently. That is the sub-cell sensitivity again.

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

## The dt system and the march: a mapping, nothing wired

The turing dt system (`turing/src/common/dt_system`, `examples/llvm_dt_system.py`) is a
time-step controller. Its steered mode, `run_superstep(..., substep="steered")`, is the
metric-driven one. Each attempt's `advance(state, dt) -> (ok, Metrics)` is compared against
`Targets`: `mass_max`, `div_max`, named `error_channels` against `error_limits`, and a
`dt_limit` cap. Over the limit times `rollback_threshold_multiplier`, the attempt is
rejected. With `rollback=True` the state is restored (`copy_shallow` / `restore`; in the
compiled lane, the registered columns) and retried at the PI controller's smaller dt.
`event_boundaries` lands steps exactly on given times. Nothing in turing uses it for a
spatial march yet.

How it would attach to the T4 z-march, if the owner wants it:

| dt system | T4 march |
|---|---|
| dt | slice depth dz |
| `event_boundaries` | the blade's faces and any material interface, so masks land on the true faces, not at slice centres (the two-plane cause above) |
| `error_channels` + rollback | a step-doubling residual (one dz step against two dz/2 steps) on graded or absorbing slices |
| `dt_limit` | the sampling bound on dz for the arena's pitch and widest propagating angle |
| registered columns | the arena's field planes (re, im per band and component) |

What it cannot do here: the free ASM step is unitary and conserves power and transverse
momentum exactly, so a conservation metric has nothing to steer on free slices. At a mask
slice the blade's absorption and impulse are the physics, so there is no conserved target
there either. The measured faults are transverse (where the blade's faces fall, and where
an edge falls inside a cell), and a dz controller does not move them. Only
`event_boundaries` addresses a measured fault.

The wiring needs the march step to be a dt piece. The dt system is Python, lowered to C or
LLVM, and the march is native C++ in this repository. `lowered_system(...,
backend=C_BACKEND, piece_mode="link")`, which is the default, already compiles the
controller, retry and rollback as a C program that calls each law as its own prebuilt LLVM
artifact (`link="dynamic"` calls the pieces' DLLs by symbol), so the dt program does not
have to inline its laws. Whether that lowering succeeds today has not been measured here.
Compiles are reserved to the compiler efficiency session.

## Next measurements, cheapest first

1. airy, poisson_spot and rs_on_axis at 2.5x samples: decides three INCONCLUSIVE rows.
2. Done 2026-12-04: open patch (finding 3 refuted) and per-patch +/- balance (finding 4
   confirmed, -0.43/-0.45).
3. Done 2026-12-04: E's edge vs G's line (finding 4): -0.15 um, from the two mask planes;
   one plane gives +0.008 um and a balance of +0.004.
4. Decided by the owner 2026-12-04: both blade forms are supported, so painted_iris must pass
   in each (and in each obstacle and frame), or declare each form's own bound. Done: it runs
   every form; none passes (table above).
5. point_phase after the chunked reducer.
6. The envelope fault (exponent about +1): the spectrum of S against E at pixel-scale
   angles on one patch, to find where the white power enters (S, the exit sampler, or the
   reconstruction).
7. The momentum ledger against a tilted plane wave through an open patch, to calibrate its
   units.
