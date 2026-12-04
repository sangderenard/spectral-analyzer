# Studio calibration image standard

When a calibration image is good enough to decide a closed-form calibration row, how to show
that, and what it costs. Applies to every calibration in
`camera_designer/studio_transport_calibrations.py`, run by
`tests/studio_transport_calibration_check.py`, on any engine (studio-glsl, native-gpu, native-cpu).

## 1. Verdicts: the "good enough" rule

A row compares a measurement with a law that does not come from the renderer. It has a tolerance
(relative or absolute) and a standard error `se`. **An image is good enough for a row when
`se <= tolerance / 3`**, so three standard errors fit inside the tolerance and noise cannot pass
or fail the row by itself (`CONCLUSIVE_SE_FRACTION`).

| verdict | meaning |
|---|---|
| PASS | every band within the tolerance and `se <= tolerance / 3` |
| PASS-TOL | within the tolerance; the row has no error bar (section 2), so the tolerance alone decides |
| INCONCLUSIVE | not outside both the tolerance and 3 se, but `se > tolerance / 3`: the image was too noisy |
| FAIL | outside both the tolerance and 3 se |
| INFO | a comparison reported beside the gate (for example the discrete rung beside the continuous one) |

Two row forms come from the light-table battery (2026-12-03, `wave_t4_calibrations.py`):

- **One-sided** rows (`one_sided: measured <= expected`) gate a bound, not a value: reflection
  below -60 dB, a symmetry residual below the float32 floor. They carry no error bar (PASS-TOL / FAIL).
- **CONTROL** rows break one input on purpose (inverted mask, absorber off, wavelength hardcoded,
  phase discarded) and PASS only when the comparison they guard then FAILS. They are the measured
  detection floor: a calibration with no failing control has not shown it can fail.

A one-sided limit sits at about 10x the measured floor, never decades above it, so that a regression
moves a row before it becomes catastrophic. Example: native T4 float32 lanes measured power 6.8e-8 and
round trip 4.3e-7 on 2026-12-03, so the limits are 1e-6 and 5e-6. A property that should hold to
the bit, such as lane composition or plan reuse, gets limit 0 and passes only at exactly zero.
Every bound calibration carries a control, so a reported zero is shown to be live.

Every PASS-TOL, INCONCLUSIVE and FAIL row is named with its worst residual, limit and error bar
(`wave_t4_calibrations.undecided`, the runner's `[summary]` and `undecided.txt`, and the
overview footer). "Within tolerance" and "could not decide" are listed, not just counted. A bound
calibration is drawn with its failing side shaded and the margin printed in decades.

Every wave row carries its grid (`grid`: pitch, window, wavelength), and every run its build stamp
(native module sha256 and build time, source hashes, and whether a source is newer than the
binary). A result without its grid and stamp is not quoted.

A noisy image does not PASS a row. Before this standard, a row passed when it was within the
tolerance *or* within 3 se, so a noisy image could pass a row it would fail at full quality.

Every row records `samples_factor = max over bands of (se / (tolerance / 3))^2`. This is how many
times the current sample count the 1/sqrt(N) law needs to make the row conclusive. A value of 1
or less means the image was good enough.

## 2. Error bars: which estimator a row uses

- **Ratios and energies over a region** (mirror zones, furnace, glass rings, superposition) use a
  delete-one-tile jackknife over contiguous 32-pixel tiles (`ratio_se`). Pixels inside one photon
  gather radius are correlated; tiles are not. The jackknife needs at least 4 tiles and returns
  NaN below that. Author measured regions to cover **at least 16 tiles**: the jackknife's own
  relative uncertainty is about 1/sqrt(2(k-1)), which is 18 % at k = 16 and 35 % at k = 5.
- **Positions and widths** (prism spot centroids, Newton band centroids and widths) are fixed
  positions, not samples, so tiles cannot give them an error bar. Their error bar is the spread of
  R >= 4 independent replicate renders, `se = std / sqrt(R)`. Studio photon roots are seeded by
  the pass index only (`marble_preview_worker.rebake_photons`), so replicate renders reuse one
  photon population and are not independent. Until each render has its own photon seed (roadmap
  A.2), these rows are PASS-TOL.
- **Deterministic solvers** (native T4, `camera_designer/wave_t4_calibrations.py`) have no
  sampling noise; their error is discretization. A row is measured four times: base grid; half the
  pitch; twice the (periodic) window; both. The value is the doubly refined one, and the error bar
  is the larger change made by the last refinement along either axis (`refined`). The base pitch
  must carry every propagating angle (dx <= lambda / 2), and the window must hold the field's
  diffraction spread: a periodic window repeats the aperture, and the arena absorbing border does
  not make it open (2026-12-03 scan). Identities that hold to floating-point precision (power,
  reversibility, lane parity) have no refinement and are PASS-TOL.
- **A gate's excluded range is still in the product.** A wave row may leave out distances where
  the feature it measures spans under 4 pixels of the finer grid (the rim zone of `z_sweep`). A test
  can leave those distances out; a render cannot. A render at those distances carries the
  residual the row did not gate: native T4's area-weighted rim converges at order 2, and 0.0126 I/I0
  remains after correction at 15 um (2026-12-03).

## 3. Detail levels: scene authoring

The image must resolve what the row measures before noise matters:

- **Pixels:** the pixel footprint on the measured surface is at most 1/4 of the row's absolute
  tolerance (positions), or 1/4 of the smallest feature rms it measures (widths).
- **Photon gather disc:** the initial disc rms `r0 / 2` (`radius_fraction` x scene diagonal) is at
  most 1/2 the tolerance, or the expectation includes the disc's variance `r0^2 / 4`. The Newton
  widths do this (`newton_kernel_variance`). Rows inside the kernel are INFO; the glass rings
  inside `GATHER_INFORMATIONAL_MM` do this.
- **Regions:** at least 16 tiles (section 2).
- **Photons vs camera samples:** a caustic row's noise comes from the photon population as well as
  the camera samples. If more samples do not shrink its `se` (section 5), raise
  `caustic_photons.rays` (the native root cap is 262144), not the samples.

## 4. Tiers

`--tier` on the runner sets samples per pixel as a multiple of the scene's authored count (256):

| tier | samples | use |
|---|---|---|
| preview | 1/16 (16) | wiring and framing only; verdicts are printed as `preview ...` and never recorded as results |
| check | 1 (256) | the gate: results quoted as PASS / FAIL come from this tier or above |
| reference | 4 (1024) | baselines, published figures, the second point of the convergence protocol |

Products are cached by order hash, so each tier renders once per scene revision.

## 5. Convergence protocol

1. **Error bars follow 1/sqrt(N).** The `convergence` calibration renders the mirror scene at
   16 / 64 / 256 / 1024 samples. Every point must be within the tolerance or 3 se, and the log-log
   slope of `se` against samples must be -0.5 +- 0.15 per band (a row of its own). A flatter slope
   is a bias floor, from the gather kernel or a reused photon population, that more samples will
   not remove. 2026-12-03, Studio GLSL: se went from 0.008 at 16 samples to 0.001 at 1024, a slope
   of about -0.5.
2. **A check-tier PASS becomes a baseline only after the reference tier agrees.** Each measured
   value must move by at most `2 sqrt(se_check^2 + se_reference^2)`, and `se` must fall by a factor
   of 0.5 +- 0.15 per band (4x samples). If the value moves more than that, the estimate is biased,
   and the row's PASS does not stand.
3. An INCONCLUSIVE row is resolved by rendering at `samples_factor` times the samples (rounded up
   to a tier), never by widening its tolerance.

## 6. Timing

- A calibration image is defined by its sample count, not by wall time. Studio tiled renders run
  until they reach `samples_per_output_pixel`; the order's `seconds` bounds only untiled exposures.
  Native engines raise an error when work is still in flight past the budget. Either way, no
  calibration image is a truncated render.
- Every work order has a wall-time budget (`studio_transport_parity.DEFAULT_BUDGET`: studio-glsl
  900 s, native-gpu 600 s, native-cpu 1800 s). It is the planning ceiling for one image.
- The runner prints each scene's render seconds and writes them to `<calibration>.json`
  (`render_seconds`; cached products keep their original render time).
- **Cost to resolve** an INCONCLUSIVE row is render seconds x `samples_factor`. If that exceeds the
  order budget, the scene's detail is wrong (region too small, kernel too wide, photons too few;
  section 3). Fix the detail; do not raise the budget.

## 7. Records

Each `<calibration>.json` (`<calibration>.<tier>.json` for preview and reference) holds the tier,
every row with `measured`, `expected`, `se`, `tolerance`, `verdict` and `samples_factor`, and the
render seconds. Beside it, `<calibration>.png` is the picture for eyes: the tone-mapped images
(transport), or what T4 computed above T4 against the exact law, drawn from the calibration's own
refined grid (wave; `tests/wave_t4_calibration_check.py` also writes `overview.png`). A picture
is never the verdict; the rows are. When you quote a result, give its date, commit, engine, tier and samples, as the
roadmap and the acceptance documents do (`THICK_LENS_RENDER_ACCEPTANCE.md`).

## 8. Native T4: precision floors, error budget and cost

This section states what a native T4 result can claim, how its error is stated, and what each
step of precision costs in memory and time. The figures come from the light-table battery
(2026-12-03, native build `989def1f35b4`, branch `claude/specular-caustics`, 550 nm unless
stated) and the step timing measured beside it. Quote a T4 number with its error terms (8.2),
the grid that produced it, and the build stamp (section 1).

### 8.1 Error terms

A T4 result carries five separable error terms. The quoted error is their sum. Terms 3 and 4 come
from refinement, and term 1 sets a floor that no refinement removes.

| term | source | measured floor | how it scales | how it is stated |
|---|---|---|---|---|
| 1. arithmetic | float32 planes (re, im); transfer law in double | power 6.8e-8 per step; round trip 4.3e-7; phase <= 4.0e-7 rad and amplitude <= 2.9e-7 for one step of 100 um (about 180 waves); about 9e-8 rad of re-quantization per step | grows with the step count (100 steps of 1 um: 9e-6 rad, about 100x one step); does not fall with pitch | 1e-6 relative per step (about 10x the floor); never quote below it |
| 2. sampling | the pitch must carry every propagating angle | exact when dx <= lambda / 2 (carries angles to asin(lambda / 2dx)); the evanescent gate's control (a d = 1.2 lambda grating) leaks 0.056 | a step function: aliasing is wrong, not imprecise | a precondition, never an error bar |
| 3. geometry (rim) | the sampled aperture edge | area-weighted rim (`area_mask`, kSub = 8 native) converges at **order 2** (observed 1.84-2.19, median 2.02, 15-40 um); hole a = 8 um: 0.059 I/I0 at pitch 0.125 um, 0.010 after Richardson | falls as h^2; a binary staircase would fall as h | the change made by halving the pitch, divided by (2^p - 1) with p measured (section 2, `refined`, `z_sweep`) |
| 4. window | the periodic FFT window repeats the field | `convergence_order` window floor 0.0064 (INFO); the absorbing border does not make the window open | falls with window size until the diffraction spread fits | the change made by doubling the window (`refined`) |
| 5. reference | the closed form itself | none for exact laws: angular spectrum and first Rayleigh-Sommerfeld are one operator for one aperture field; Fraunhofer and paraxial forms differ by their own approximation (Airy dark ring: exact 16.836 um, Fraunhofer 16.775 um) | n/a | compare only against the exact law; approximate laws are INFO rows |

**Excluded ranges stay in the product.** A row may exclude a regime where term 3 cannot be
resolved, for example a rim zone lambda z / (2a) under 4 pixels. A render at those distances still
carries the ungated residual: 0.106 I/I0 uncorrected below 15 um for the 8 um hole at 0.125 um.

**Not calibrated: the W2 ray exit.** Through a painted edge, the diffracted ray's direction is the
phase gradient of S at one pixel, read 4 um behind the edge, with the beamlet sigma tied to the
grid (3 dx). Its results depend on the pitch:
- the diffracted share falls from 14 % to 3 % between 0.5 and 0.25 um;
- the envelope exponent is -0.21, against -1.97 for the Fourier reference;
- the spikes lean up to about 7 deg toward a direction fixed in the grid frame.

No error bar can be stated for these results. Any result that uses W2-diffracted directions is
labelled uncalibrated until the `painted_iris` rows pass.

### 8.2 Lower limits reached (best measured, with the cost that reached them)

| quantity | best error measured | grid (value grid) | wall time |
|---|---|---|---|
| power, round trip, symmetry | 6.8e-8, 4.3e-7, <= 3e-6 | 128-1024 | < 1 s |
| plane-wave phase, one step of 100 um | 4.0e-7 rad (oblique, up to 60 deg) | 256 @ 0.25 um | < 1 s |
| Gaussian beam w(z), on-axis I, Gouy phase | <= 3.4e-4 relative; 1e-4 rad | 1024 @ 0.5 um | 1.2 s |
| Talbot self-image | 0 (grating on grid frequencies) | 1024 @ 0.5 um | 0.8 s |
| two-slit maxima positions (z = 400 um) | 0.03 um (0.1 % of the fringe spacing) | 131072 @ 0.125 um (1D) | 2 s |
| Airy first dark ring | 0.9 nm of 16.84 um (5e-5), error bar 0.039 um | 8192 @ 0.125 um | 52 s |
| on-axis intensity, Fresnel numbers 0.5-2.9 | 0.0003-0.08 % (0.22 % at the on-axis minimum, z = 60 um), error bar 0.06-0.28 %, all PASS | 16384 @ 0.0625 um (1 mm window) near, 8192 @ 0.125 um far | 89 s (6 distances; 314 s before, 2026-12-03) |
| on-axis intensity, 450 / 550 / 633 nm at z = 100 um | 0.05 / 0.07 / 0.04 %, error bar 0.07 / 0.07 / 0.3 % | 8192 @ 0.0625 um (512 um window) | 31 s (8 wavelengths) |
| Fresnel on-axis minima positions | 0.008-0.014 %, error bar 0.0015 um | 4096 @ 0.125 um | in `z_sweep` |
| near-field on-axis intensity, z >= 15 um | 0.010 I/I0 after Richardson | 4096 @ 0.125 um + 2048 @ 0.25 um | 981 s (100 distances) |

The rows left INCONCLUSIVE (`undecided.txt`) are where the error bar is larger than a third of the
tolerance at these grids. Each needs `samples_factor` times the resolution or window, and that
factor sets its cost (8.3).

Progressive refinement (`wave_t4_calibrations.refined`, 2026-12-04): an undecided row is refined
again along the axis whose change costs more -- half the pitch, or twice the window -- until it is
conclusive or the next value grid passes its memory cap; each row's JSON records the progression
(grids, need, seconds, stop). The first version swapped the two changes (both - pitch holds the pitch
and doubles the window), so window-limited rows were refined in pitch and their error bars stayed
flat; corrected, the 450/550/633 nm rows became conclusive with one window doubling (error bars 23x,
25x, 5x smaller) and `point_phase`'s phase need fell from 2612 to 188. Memory (later 2026-12-04):
one 16384^2 step peaked at 15.4 GiB committed -- a full double transfer table (4.3 GB per
distance and wavelength) and four full-field FFT transpose scratches (8 GiB) the Stockham kernel
never reads. T4 now holds the transfer table on the quarter |fx| <= nx/2, |fy| <= ny/2 (H depends
on kx^2 + ky^2 only; 1.07 GB, the same doubles, the field the same to the bit) and lets fftfree's
arena resizer grow the transpose scratch only if the Cooley-Tukey fallback runs; masks are
float32 (exact multiples of 1/64). 7.4 GiB per 16384^2 step. With the 8192 caps lifted, `airy`
(1.53x -> 0.023x) and `poisson_spot` z = 40 / 116 um (2.4x -> 0.15x) PASS at 16384. Left
INCONCLUSIVE at the 16384 cap: `point_phase` amplitude (1.9x) and phase (188x, ill-defined near the
amplitude null); one more level (32768^2, about 20 GiB of a 31 GB machine) cuts the phase need
about 4x, not the 14x it needs.
Precision is not the limit: these error bars are 1e-3-5e-3 grid changes, float32 round-off 1e-7.

### 8.3 Cost model

**Time.** One step costs **c x bands x n^2 log2 n**. Measured 2026-12-03 on a Ryzen 9 7900X
(24 threads). The SSE2 configurations give the same field to the bit as each other
(`kernel_parity`, 4 cases from 256^2 to 2048^2 x 3 bands, 1-16 threads, 280 calls). The AVX-512
build agrees with them to **3.8e-7 of the field maximum** (gate 1e-6, term 1): FMA rounds the real
and imaginary parts differently.

| T4 FFT configuration | c (ns) | 1024^2, one band | 4096^2, one band |
|---|---|---|---|
| Cooley-Tukey, SSE2, serial (before 2026-12-03) | 23 | 0.24 s | 4.75 s |
| Stockham, SSE2, serial | 6.4 | 66 ms | 1.25 s |
| Stockham, SSE2, 8 threads | 2.0 | 22 ms | 0.40 s |
| Stockham, AVX-512, serial | 2.8 | 31 ms | 0.58 s |
| Stockham, AVX-512, 8 threads | 1.5 | 16 ms | 0.31 s |
| Transpose-free, threaded passes, AVX-512, serial | 1.0 | 11 ms | 0.22 s |
| Transpose-free, threaded passes, AVX-512, 8 threads | 0.31 | 3.2 ms | 65 ms |
| **Split re/im endpoints, AVX-512, 8 threads (default)** | **0.26** | **2.7 ms** | **56 ms** |
| numpy.fft, complex128, 1 thread (same step) | | 54 ms | 1.16 s |
| scipy.fft, complex64, workers=1 (same step) | | 14 ms | 0.29 s |

At 4096^2 the default is 85x this morning's step, 21x numpy and 5.2x scipy.fft (pocketfft; its
`workers` does not split one 2D transform). The last three rows are the same to the bit as the rows
above them (`kernel_parity`, 4 cases, 1, 2, 4, 8 and 16 threads). The instruction set is the CMake cache
variable `SPECTRAL_MSVC_ARCH` (default `AVX512`; `AVX2`, `AVX`, or empty for SSE2). An AVX-512
binary needs a CPU with AVX-512F.

The thread count is `SPECTRAL_T4_FFT_THREADS` (read once per process; default 8, clamped to
fftfree's maximum of 16 and to the hardware). 16 threads gain 6-18 % on 8, so 8 leaves the other
cores to the ray stages.

Where the time went, and what changed:
- **Not Python dispatch.** A call has about 10 us of fixed cost (14 us at n = 8). The rate is flat
  from n = 64 to 4096.
- **Not plan or stream rebuilding.** The executor keeps its four plans, its interleaved spectrum
  buffer and its transfer tables per grid (`FftfreeExecutor`, `wave_t4.cpp`). Batching 8 bands in
  one call cost the same per band as 8 calls, which a per-call overhead would not do.
- **The kernel.** T4 pinned fftfree's Cooley-Tukey kernel. It now selects fftfree's Stockham
  autosort kernel (hand-written, `stockham_execute_axis`), and fails the plan if fftfree refuses
  it. The output is identical to the bit and 3.7x faster.
- **The instruction set.** The module was built for MSVC's SSE2 baseline. Eigen and fftfree
  vectorize from the compiler's `/arch` macros, so AVX-512 halves the serial step again.
- **The serial passes.** Each step transposed every band four times and packed, multiplied and
  unpacked on one thread. T4 now calls fftfree's multi-plane 2D entry (`fft_inplace_2d_planes`),
  whose Stockham axis-1 pass reads rows in place: no transposes. Packing, unpacking and the transfer
  multiply run on the same shared pool (`parallel_elements`, `wave_t4.cpp`). At 8 threads the step
  went from 1.5 to 0.31 ns, the same to the bit.
- **The pack and unpack sweeps.** From 4 threads fftfree's first pass reads T4's separate real and
  imaginary arrays and its last inverse pass writes them (`fft_2d_planes_split`, split endpoints on
  `AxisLayout`), so the two sweeps through memory are gone: 0.31 to 0.26 ns at 8 threads, 10-17 %
  per case, the same to the bit. Below 4 threads the sweeps stay: the split store writes two
  half-lines on two pages per element, and on 1 and 2 threads that cost more than the sweeps saved
  (1024^2 x 8 bands, 1 thread: 108 vs 94.5 ms).
- **The threading race was fftfree's WorkerPool, not a kernel.** A worker that had drained a job
  and decremented `pending` saw `active` still set, re-entered the same job and decremented
  again. The caller then returned while another worker was still inside a chunk. The symptom was
  one chunk of a batched transform intermittently wrong: 1 call in 8 at 4 threads, errors up to
  0.6 of the field maximum. This is very likely the 2025 "Cooley-Tukey race" too: fftfree's own
  `restore_test`, which then corrupted 3 runs of 5, used the same pool.
  - The fix: each job carries a generation, and a worker joins each generation once
    (`WorkerPool::worker_loop`, vendored `third_party/fftfree/eigen_fft.hpp`).
  - After the fix, at 2, 4, 8 and 16 threads, 280 calls were all bitwise equal to the serial result.
  - T4 shares one pool per process (`T4FftPool`), and callers take turns, because the pool has one
    job slot.

The wall times in 8.2 were measured on serial Cooley-Tukey. At the default, the FFT part of the
same work costs about 1/88 of that (23 / 0.26). Python-side masks and references do not shrink.

**Memory per step.**
- Native: two float32 planes, plus fftfree's resident interleaved spectrum, about **16 B x bands
  x n^2**.
- Python harness: about **40 B x n^2** per band at its peak, from the complex128 result and the
  float64 mask (8192 squared, one band: 2.7 GB).
- Run heavy calibrations alone: two concurrent 8192 jobs exhausted memory on 2026-12-03.

**The trade.** At a fixed window, halving the pitch costs 4x the memory and about 4.4x the time,
and divides term 3 by 4 (order 2). So error x memory is about constant.

**Richardson is the cheapest precision available.** It adds one run at twice the pitch (1/4 of
the fine run's cost, +25 %), and cut the near-field residual 5.8x (0.059 -> 0.010). The same gain
by pitch alone needs 2.4x finer sampling: 5.8x the memory and about 6.5x the time. Always measure
the order and apply the correction before buying pitch; do not apply it where the measured order
departs from 2 by more than 0.3.

### 8.4 Choosing a grid for a stated precision

1. **Sampling.** dx <= lambda / 2 at the shortest wavelength.
2. **Feature resolution.** Every feature the result depends on spans at least 4 pixels of the
   finer grid (rim zone lambda z / (2a), fringe spacing, ring spacing).
3. **Window.** The window holds the aperture plus the diffraction spread to the farthest distance
   used; check it by doubling (term 4).
4. **Two pitches.** Run h and h/2, measure p, correct, and state the error as
   |r(h) - r(h/2)| / (2^p - 1) plus the window change.
5. **Floor.** If the stated precision is below 1e-6 relative per step (term 1), T4 cannot deliver
   it: use fewer, longer steps, or report the floor.
6. **Cost check.** From 8.3, n follows from window / dx, then time and memory. If that exceeds
   the budget, the precision target or the feature resolution is wrong: change the scene, not
   the gate.
