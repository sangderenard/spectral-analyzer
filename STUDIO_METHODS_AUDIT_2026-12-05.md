# Studio methods audit: raster preview, ray transport, and where professional methods belong

Date: 2026-12-05. Branch `claude/specular-caustics`, working tree as of this date: the static-light basis,
pixel interest and forward-field skip are uncommitted. This is a read-only audit apart from that
in-flight work.

Scope: the Studio renderer. That is the `demo_pluck_gl.py` compute shaders (`_GPU_RAY_FIELD_CS`
forward, `_GPU_SENSOR_CS` camera), `camera_designer/studio_*`, `marble_preview_worker.py`, and the
raster preview `csrc/shaders/base_material.frag.glsl` driven by `base_gl_renderer.py`. The native
T3/T4/T5 engines are out of scope except where Studio hands work to them.

The owner's standard: scientific simulation and game performance are equal concerns. Each finding is
graded on both.
- **Science-safe** means the replacement keeps an unbiased (or a declared, bounded) estimator, so the
  exposure loops' standard error still describes the real error.
- **Game value** means frame time or noise at low sample counts.

Evidence: two read-only audits plus direct spot checks. The lines marked ✔ were read directly for
this report. The others come from the audits and are cited by file:line so they can be checked.

---

## 1. How the pieces connect today

```
             engine_toy / scene_builder  ── one mesh, one material database ──┐
                                                                               │
  RASTER PREVIEW (base_material.frag)                 RAY STUDIO (compute)     │
  Blinn-Phong + Schlick, ≤100 point/spot lights       forward CS: emitter roots → BVH hits,
  1/(r²+r_e²) falloff, ambient ≤ 0.12                  Fresnel/GGX/cosine bounces, photon store
  ACES tone map                                        camera CS: thin/compound lens, Lambert+GGX,
  shadows only behind #ifdef PLUCK_SHADOW_MAP          NEE to fixed roots, photon gather (L S+ D)
          ▲                                                       │
          │ PLUCK_SECONDARY_FIELD: copied ray responses           │ sensor sums (RGBA32F per layer)
          │ keyed (recipient, cell, dir bin, context), blended    ▼
          └──────────── studio_response_lineage ◄──── exposure loops / basis terms / pixel interest
```

The raster and the ray tracer share geometry and the material database. They do **not** share a
BRDF:
- raster: Blinn-Phong, `smoothness = 1 - pbr.roughness`;
- ray: the Lambert + GGX mixture `studio_pbr_eval`.

The only bridge from ray to raster is the copied-response table. Structurally it is a surface cache,
the same idea Lumen uses, and it is the right bridge.

---

## 2. Already at professional standard (keep)

| Piece | Where | Equivalent in the literature |
|---|---|---|
| Progressive photon mapping radius schedule α = 2/3 | `studio_caustic_photons.py:208-215` | Knaus–Zwicker probabilistic PPM |
| Unbiased photon subsampling under `visit_limit` | `studio_caustic_photons.py:84-130` | systematic sampling with c/k weights |
| Per-pixel interest (skip with probability q, weigh 1/q) | `studio_sensor_interest.py` | Horvitz–Thompson adaptive sampling |
| Exposure loops with per-band SE stopping | `studio_exposure_loops.py` | batch-means convergence |
| Static light as a linear basis per emitter | `studio_static_light.py` | relighting basis / light linearity (PRT-style) |
| Power-weighted root allocation | `studio_native_emitters.py:57-58` | light power distribution |
| Analytic DDA through the extinction grid | `studio_volume_extinction.py:104-142` | exact for piecewise-constant σ |
| Analog Fresnel at dielectrics | `studio_specular_laws.py:50-62` | standard |
| Emitter angular law as quantile tables | `emitter_ray_bundles.py:46` | tabulated inverse-CDF |
| Ray responses carried into the raster | `studio_response_lineage.py`, frag:276-293, 740 | surface radiance cache |
| GGX microfacet + Smith G + exact dielectric F | `studio_opaque_pbr.py:45-65` | standard microfacet BSDF |

---

## 3. Findings, ordered by payoff

### A. Biased truncation where Russian roulette belongs. Small fix, both concerns
- **Correction (same day).** In the raw source the forward pass has `if (packet.z < 0.002) break;`
  at six sites. However, the corrected Studio lane (`with_opaque_pbr`, the default for RGB fixture
  jobs) already rewrites them to `!(packet.z>0.0)`. Its declared rule is: "A finite bounce budget is
  the work bound". So the forward pass of corrected jobs has no energy floor. Only the legacy
  bit-parity lane keeps it.
- ✔ The camera still had absolute floors in the corrected lane:
  `if (hit_id < 0 || tp_max < 0.003) break;` per bounce, and `tp_after < 0.005` after a legacy lobe.
  The legacy lobe itself does use roulette (`survival`).
- **Done 2026-12-05.** In the corrected lane both camera floors are now Russian roulette
  (`studio_opaque_pbr._roulette`):
  - a path below the floor survives with p = throughput/floor and is weighed 1/p;
  - paths above the floor draw nothing, so they are bit-unchanged;
  - the floors' own break lines and their observer seams are unchanged.
- **Why it matters.** A cutoff drops energy deterministically. The loops' SE cannot see it, so a
  "converged to 1%" exposure can be uniformly dark by an amount nobody measured. Multi-bounce
  interiors and long glass chains lose the most.
- **Professional method.** Russian roulette on throughput: survive with p = min(1, max-channel
  throughput / threshold) and divide by p. It is unbiased and costs the same.
- Science-safe: yes; it removes a bias. Game value: neutral to positive.

### B. Camera direct light uses one fixed point set. Science issue, cheap fix
- ✔ The camera NEE picks a root uniformly (`:5065`, `floor(rand01*uSourceCount)`).
- ✔ The roots are a fixed population: 4096 points by default, seed 42
  (`studio_native_emitters.sampling_settings`). They are reseeded only in the live root-sweep lane
  (`refresh_each_sweep`, which requires `track-length-root-sweep-v1`).
- In exposure loops every loop and every pixel connects to the same points. (Photon roots are
  reseeded per pass, ✔ `marble_preview_worker.py:1131`.)
- **Why it matters.** Area lights become a 4096-point quadrature. Soft shadows and near-field
  irradiance carry a fixed structured error, banding at close range, that **is not in the loop
  SE**. This is the same class of hidden error as A.
- ✔ There is no MIS on the camera side. NEE and BSDF hits are made disjoint by path class
  (`emission_via_bsdf=false` after diffuse). MIS exists only in the forward connection
  (`:3945`, `:4221`).
- **Professional methods:**
  1. Sample a fresh point on the chosen emitter at every vertex. Use area sampling, or
     solid-angle sampling of spherical triangles (Arvo 1995) for near lights.
  2. Choose the emitter by power (an alias table), and later by a light tree (many-light sampling)
     once scenes have many emitters.
  3. Combine NEE with BSDF sampling under the power heuristic (Veach MIS). That fixes glossy
     reflections of small or bright emitters, where NEE alone is noisy.
- **Minimum step, done 2026-12-05.** Each timed slice now installs a new native root population
  (`studio_native_emitters.reseeded_population`):
  - same counts and triangle and band identities, new points;
  - seeds stride 2^16 per slice, so the per-lane seed offsets stay disjoint;
  - used by both the area NEE and the forward roots.

  Timed exposures also refuse the point-source NEE.
- Science-safe: yes. Game value: large; soft shadows converge instead of plateauing.

### C. White-noise sampling. Large variance cut at the same cost
- Camera RNG is a PCG-style hash chain (`hash_u`, `:4920`, seeded `:5301`). Volume step jitter uses
  `fract(sin(..)*43758.5453)` (`:5373`).
- **Professional method.** Owen-scrambled Sobol or a rank-1 lattice for (pixel, lens, bounce
  dimensions), or blue-noise-distributed per-pixel sequences (Heitz–Belcour 2019). At the low
  sample counts per sweep that pixel interest now produces, this is roughly a 2–4× variance cut in
  practice.
- Science-safe: yes (randomized QMC is unbiased).
- Keep the interest decision on its own hash dimension, as it is now.

### D. Acceleration structure. The main game-performance item
- CPU, Python recursive build, object median on the longest centroid axis, `leaf_size=4`
  (`_build_gpu_bvh`, `:5913-5951` ✔).
- Traversal: stack of 96, no near-child ordering. Full rebuild and re-upload on every geometry change
  (`marble_preview_worker.py:1281`).
- **Why it matters.**
  - Object median gives poor trees for scenes with mixed scales; table, stands and room are exactly
    that. SAH trees typically trace 1.5–3× faster.
  - Full rebuild makes every dt-driven pose change (the plan's mesh poses) cost a whole build.
- **Professional methods:**
  1. Binned SAH build, or a GPU LBVH/PLOC build.
  2. Two levels: a BLAS per rigid part plus a TLAS of transforms. Poses then change only the TLAS,
     which suits engine_toy's rigid parts.
  3. Refit for deforming meshes.
  4. Ordered traversal (nearest child first).
  5. Long term: hardware ray queries through Vulkan, in line with the GLSL + Vulkan direction.
- Science-safe: exact (the same hits). Game value: largest single item.

### E. GGX: sampling and energy
- ✔ `studio_sample_ggx` samples the normal distribution D(h)·cos, not the visible normals
  (`studio_conductor_surface.py:57-67`). The weight is correct; the variance is higher at grazing
  angles.
- No multiple-scattering energy compensation: rough GGX loses 10–60% of energy at roughness above
  0.5. That is a physics error (rough metals too dark), not just noise.
- **Professional methods.** VNDF sampling (Heitz 2018, or the 2023 spherical-cap form), plus
  Kulla–Conty energy compensation, which is a small 2D table.
- Science-safe: VNDF yes. Energy compensation corrects the model and should be declared in the
  material law.

### F. Caustics and the laser. Specular chains belong to ray tubes
- The laser term dominates the loop: 4.19 M photons stored per pass, trace+build 9.2 s, arrivals
  19.8 s, out of about 64 s (run of 2026-12-05).
- The box gather kernel and per-pass rebuild are standard SPPM. The cost comes from treating a
  coherent, smooth specular map as Monte Carlo.
- **Professional methods:**
  1. Ray-tube or ray-differential evaluation of coherent specular chains (Igehy 1999). Adaptive
     subdivision of the launch lattice where path signatures disagree gives irradiance as flux over
     the mapped area, and phase from interpolated OPL. That is deterministic, noise-free, and feeds
     the hologram.
  2. Path or photon guiding for the remaining stochastic caustics.
  3. Game tier: light-space caustic maps with temporal accumulation (a display lane only).
- `RayBundleContract.tube()` already declares the tube. Nothing in the GL forward shader reads it
  yet.

### G. Volumes: the voxel field
- The forward deposit splats every air segment at a fixed 3 mm step into a dense 96³ `r32ui` grid by
  `imageAtomicAdd(uint(energy*65535))`.
- The camera reads it nearest-voxel, with a 64-step march, an opacity dial and a fake phase term
  (`march_volume_layers`, `:5160-5207`). Its own comment: "We have no per-voxel flow direction".
- Participating media have **no in-scattering and no phase function**. They only attenuate
  (`studio_boundary_media`, `studio_volume_extinction`).
- **Why it matters.** The grid is too coarse where it counts and spends memory everywhere else. It
  quantises energy to 1/65535, cannot represent directional radiance, and in caustic mode nobody
  reads it. The skip is now built; the run of 2026-12-05 is measuring it.
- **Professional methods:**
  1. Unbiased free-flight sampling: delta or ratio tracking against a majorant (Novák 2014/2018),
     over a sparse grid (NanoVDB-style, or the native `field_grid.h` kd-tree) restricted to
     declared volumetric contexts.
  2. Laser in haze, the beam seen from the side, is the textbook case for **equi-angular sampling**
     (Kulla–Fajardo 2012) and **photon beams** (Jarosz 2011). Both suit a narrow coherent beam far
     better than splat voxels.
  3. Game tier: froxels with temporal reprojection for camera fog. That belongs to the display lane.
- Science-safe: delta/ratio tracking and equi-angular sampling are unbiased; froxels are not and
  stay in the preview.

### H. Wave → ray handoff drops coherence
- `studio_wave_route.py:298-306` ✔: T4 exits come back as rays carrying `beta = |amp|²`, a direction
  and a frequency. Phase and polarization are dropped.
- Downstream interference, and the hologram the plan requires, cannot be reconstructed.
- **Professional method.** Carry complex amplitude and OPL (and a Jones/T4 state where declared)
  across the boundary. Gaussian-beam or ray-tube decomposition of the exit field gives rays that
  still interfere. That is the T4 → T2 → T1 contract the plan names.

### I. Spectral representation
- Fixed lines (650/550/450 nm for `fixed:3`) with a Gaussian RGB uplift
  (`spectral_sensor_basis.py:84-100`, "illustrative" by its own docstring). A hero band is picked
  only after dispersion.
- **Professional method.** Hero-wavelength sampling (Wilkie 2014) over continuous wavelengths, with
  a measured or smooth uplift (Jakob–Hanika 2019) where a material has no spectrum.
- Science-safe: yes, and it removes the line-sampling error for broadband sources. The laser stays a
  line.

### J. Raster preview versus the ray result. Make it the same physics, approximated
- Raster: Blinn-Phong, point lights with `1/(r²+r_e²)`, ambient floor 0.12, ACES. Shadow maps exist
  but are off on the native host.
- Ray display: per-layer Reinhard. So the two previews also tone-map differently.
- **Professional methods:**
  1. Evaluate the **same** GGX + Lambert BSDF in the raster shader.
  2. Area lights by linearly transformed cosines (LTC, Heitz 2016). That is near-exact polygonal
     area-light shading in raster, the raster twin of the ray NEE.
  3. Turn shadow maps on.
  4. Use one tone curve for both.
  5. Keep promoting the copied-response table as the GI channel: the raster provides the
     interactive frame rate, the ray tracer provides the measured radiance cached on surfaces.
- Science-safe: the raster is a preview by definition. The point is that it previews the same
  model, so what the user sees while editing matches what the exposure will measure.

### K. Reuse and denoising: display lane only
- There is no temporal reprojection, ReSTIR or denoiser. That is correct for the measured sum and
  should stay so.
- **Professional method, kept separate.**
  - A display-only lane with temporal accumulation and an edge-aware denoiser (SVGF, or OIDN/OptiX on
    the final frame). It reads the measured sum and never writes it.
  - ReSTIR DI/GI belongs in that lane, or in the measured lane only in its unbiased form with
    pairwise MIS weights.

### L. Smaller items
- The legacy point-source NEE (`:5103-5125`, `1/(1+d²)`, "deliberately no per-sample lobe term")
  is biased by its own comment. It should be refused when a Studio exposure declares calibration.
- `DispatchGuard` restarts at 1 row after every over-budget strip. It needs a per-term strip
  history, because a laser term's slow strips throttle the next fill term (measured 1.8 → 10 s).
- `uForwardFieldSkip` now gates inside `splat_segment_spectral` and `splat_segment_multiscale`,
  which covers the forward pass and `reactive_main`. It no longer sits at the call lines, which the
  directional-field recorder splices.

  Measured on 2026-12-05 with the same settings:
  - loop 64.8 s → 59.5 s;
  - laser trace+build 9.2 s → 8.7 s;
  - laser arrivals 19.8 s → 18.3 s;
  - fill arrivals 3.4 s → 2.4 s.

---

## 4. Frontier order (what to do, in what order)

1. **Unbiasing, no new machinery:**
   - roulette in place of the cutoffs (A);
   - reseed the NEE roots per loop (B, minimum step);
   - refuse the legacy point NEE under calibration (L).

   These change what "converged" means, so they come first.
2. **Variance at equal cost:**
   - per-vertex emitter sampling, power selection and MIS (B);
   - Sobol or blue-noise sequences (C);
   - VNDF (E).
3. **Structure for games and motion:**
   - SAH or GPU build, BLAS/TLAS, refit (D).

   This is the precondition for dt-driven poses at interactive rates.
4. **Coherent light done right:**
   - ray tubes for the laser's specular chain (F);
   - amplitude and OPL across the T4 boundary (H).

   This is the plan's T2 context and the hologram.
5. **Volumes as declared contexts:**
   - delta/ratio tracking on sparse local grids;
   - equi-angular sampling and beams for the laser in haze (G);
   - retire the global voxel field.
6. **One model, two speeds:**
   - shared BSDF, LTC area lights, shadows and tone curve in the raster;
   - response table as the surface cache;
   - a display-only denoise/temporal lane (J, K).
7. **Spectral:** hero wavelengths and uplift (I), once the coherent path carries phase.

Each step keeps kernel inputs explicit (buffers, uniforms, seeds from pass counts), so each can
become a Nodus work row as the owner directed on 2026-12-05.
