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
render seconds. When you quote a result, give its date, commit, engine, tier and samples, as the
roadmap and the acceptance documents do (`THICK_LENS_RENDER_ACCEPTANCE.md`).
