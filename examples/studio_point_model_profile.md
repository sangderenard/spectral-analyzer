# Boundary transport stand-in: measured scope

The tested stand-in is the existing `BoundaryPointKernel`. A `cKDTree` indexes
recorded entrance point, direction, and frequency; it is not the transport
law. The archived native entrance-to-exit graph supplies the branches, their
amplitudes, and optical paths. Local differential fits attempt to extend those
branches to unrecorded entrances. The WebGL 3D texture proof is a sampled
display cache of model queries, not a second transport model.

The native Studio sensor already accepts the model as `calibrated_boundary`.
For each supported camera ray crossing the passive hull,
`map_native_sensor_roots` substitutes its predicted exit branches before the
normal T5 sensor render. The focused native test
`tests/test_studio_real_point_model_photo.py` passed on 2026-12-07. At 32x32
with three wavelength lanes, its separate demonstration mapped 913 of 3,072
sensor roots into 1,826 branches, leaving 2,159 roots on the exact scene path.
That verifies an insertion point and contribution to a native photo; it is
not a visual-quality validation or a live Studio Phong integration.

## Native bubbly-glass profile

The profile uses the Studio air-bubble generator (seed 7), an exact native
10 mm glass sphere, a passive 11 mm observation hull, 550 nm rays, and a
separate held-out camera scan. All table values below are from the saved native
archives and `examples/studio_point_model_profile.py`. Times are wall time on
one local machine and exclude the initial native ray scan.

| Bubbles | Training roots | Archived exit edges | Archive | Model array payload | Held-out roots | Forward support | Cold query | Warm query |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,872 | 27,793 | 15.3 MB | 6.2 MB | 804 | 598 (74.4%) | 2.97 s | 0.294 s |
| 32 | 1,872 | 46,652 | 35.2 MB | 10.2 MB | 804 | 380 (47.3%) | 3.08 s | 0.304 s |
| 32 | 7,236 | 181,542 | 139.5 MB | 39.7 MB | 804 | 297 (36.9%) | 16.92 s | 0.292 s |
| 32 | 7,236 | 181,542 | 139.5 MB | 39.7 MB | 12,748 | 4,684 (36.7%) | 26.00 s | 5.13 s |

For the 12,748-root query, the `cKDTree` lookup alone took 0.008 s with one
neighbor or 0.048 s with 32 neighbors. The full cold query fitted 23,964
anchor edges. Thus tree search is cheap relative to branch fitting and
resolution. The raw empirical query used 1.44 s but expanded 11.7 million
branches, so it is not a compact renderer either.

The 128x128 held-out native scan had 12,701 forward-exiting roots. Only 4,684
were forward-supported by the stand-in. On the 4,682 comparable roots, the
median exit intercept error at the 80 mm calibration plane was 0.027 mm and
the 90th percentile was 0.55 mm. Those errors exclude unsupported roots.
The differential probe supported 40 of 119 sampled edges; maximum optical
path fit RMS was 5.275 mm, or about 9,591 cycles at 550 nm. This is not
phase-accurate enough to claim a holographic field reconstruction. Increasing
scan density reduced current forward support because the local fit rejects
branch changes around bubble boundaries. The first solver problem is branch
continuity and adaptive support, not making a larger displacement texture.

## Matched known-prescription baseline (2026-12-07)

The 7,236-root, nine-direction bubbly training scan was repeated with the
identical roots through the native clear sphere. Both scans used the same
glass host, passive shell, wavelength, and bounce limits. The clear run had
90,540 archived exit edges; the bubbly run had 181,542. Selecting the
strongest forward branch solely for this target-plane diagnostic produced
6,576 roots with a forward exit in both scans. Of those, 6,077 had under
0.001 mm difference at the target plane and 499 differed by over 0.1 mm.
The median and 90th-percentile residual were both zero. This measured
sparsity supports treating the exact native clear-sphere transport as the
known-prescription baseline, with adaptive correction where the bubble layout
changes branches. It does not mean the other exits or phase can be discarded.

For a separate compression probe, retaining only the four largest
`|exit_amplitude / entrance_amplitude|^2` edges per exact entrance kept a
median 99.996% and 10th-percentile 99.753% of archived branch power. It
reduced stored edges from 181,542 to 24,672, but forward support on the
804-root query moved from 297 to 290. Keeping only one or two branches was
also worse. Power pruning alone therefore does not repair the current local
fit. It is at most a tested radiance approximation with a measured power
error; it is not a safe coherent-field or hologram compression rule.

A 240-anchor failure audit found 209 branch-association ambiguities, 15
etendue rejections, nine insufficient optical-path-chart spans, and seven
accepted fits. This directly explains why more raw samples did not produce
more supported output with the current single-nearest-anchor method.

## Held-out residual test (2026-12-07)

`examples/studio_sphere_residual_trial.py` verifies that each clear/bubbly
pair has byte-identical native source roots, then compares the 32x32 by
nine-direction training scan with the separate 128x128 central-direction
native scan. The exact clear-sphere result is the prescribed baseline. A
nearest-neighbor residual is applied only when the nearest training ray's
strongest forward exit changed by more than 0.1 mm. This is an intentionally
simple measured control, not the proposed final branch-aware model.

Of 12,701 paired forward test rays, 967 changed by over 0.1 mm. The nearest
residual selected 1,011 test rays: 747 changed rays and 264 unchanged rays.
The target-plane RGB mean absolute error against the exact bubbly scan rose
from **7.01** (clear baseline) to **8.28** (nearest residual) in 8-bit target
ink values. Mean target-plane displacement error clipped at 40 mm rose from
**2.24 mm** to **2.92 mm**. The 90th-percentile error on changed rays rose
from **134.36 mm** to **179.59 mm**. Therefore a nearby changed sample is not
by itself evidence that its exit belongs to the same optical branch.

The native transition log marked 4,007 training roots with at least one
branch touching a bubble. It included all 499 roots whose strongest forward
exit changed, but also 3,472 paired roots whose strongest forward exit did
not change. Contact on any branch is a safe broad candidate signal in this
sample; it is not an accurate decision to modify the dominant branch.

`examples/studio_sphere_branch_lineage.py` follows native path parent IDs to
the chosen exit observation. On that *specific* strongest forward branch,
497 of 499 changed rays touched a bubble, while none of the 6,077 unchanged
rays did. The two remaining image changes (source roots 931 and 1165) are
branch-ranking changes: the clear sphere's strongest exit had powers 0.407
and 0.341, respectively, while its untouched runner-up had powers 0.274 and
0.329. In the bubbly scene that runner-up became strongest with its original
exit coordinate and power. The measured branch graph thus explains the
apparently missed contact without inventing a correction. There were 72
distinct bubble-contact signatures on paired dominant branches, each crossing
at most four cavities in this scan.

The next model test must associate exits by branch lineage or other verified
continuity before fitting a local residual. The untouched native archives
retain every branch; strongest-forward selection is limited to this readable
image diagnostic. A Phong reprojection would additionally need a scene
radiance lookup from each predicted exit point and direction. Sampling only
the current camera color buffer cannot recover rays that point into offscreen
or occluded scene regions.

The side-by-side calibration-target image is an actual native ray result versus
the recorded point model on a separate coarse training scan. It is not a
Studio Phong frame or a photograph of a physical marble. The diagnostic target
uses colored ink for readability although all transport rays are 550 nm.
Violet denotes unsupported model queries. Native scans used `max_bounces=16`
and `min_amplitude=1e-10`; the archive is complete within those simulation
limits, not an uncapped physical transport measurement.

## Insertion boundary

`camera_designer/studio_calibrated_sensor.py` is the established native sensor
insertion. The live Studio Phong shader has no corresponding bound transport
model or 5D lookup. `examples/studio_recorded_hull_volume.html` proves WebGL
projection from a narrow 3D sampled cache at 32x32 entrances, 17 camera
positions, one wavelength, and at most four exit layers. Its measured GPU draw
time does not include baking or Studio. A lens or hologram stand-in requires
the recorded boundary model to be queried over surface position, incident
direction, and wavelength, with branching and complex amplitude handled
according to their verified support. The current experiments establish the
insertion mechanism but do not yet establish that general live solution.
