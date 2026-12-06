# Declared volume extinction in native transport

`_gpu_ray_field_prebuilt(..., volume_extinction=ExtinctionGrid(sigma, bounds))`
accepts actual additional optical coefficients. `sigma` is a finite,
nonnegative float32 array in **z, y, x** order, with each dimension between 1
and 64. Values are achromatic extinction in **inverse metres**, constant
within each cell. `bounds` is `[world_xyz_min_m, world_xyz_max_m]`. Outside
that box the additional coefficient is zero.

Pass `state['volume_extinction']` to `SensorAccumulator(volume_extinction=...)`.
This is a borrowed GPU binding. Destroy camera accumulators before calling
`_destroy_prebuilt(state)`. The prebuilt state owns and releases the field.
The optional binding occupies SSBO 20 and requires at least 21 binding slots.

No declaration means no allocation, no shader specialization and no added
extinction or scattering. Existing legacy medium defaults are unchanged.
An explicit all-zero field is also optically neutral.

## What the field changes

The existing forward, reactive and camera ray paths apply Beer-Lambert
transmittance `exp(-integral(sigma_t ds))`. Existing forward splats and camera
volume samples use attenuation up to their sample position; surface
throughput is attenuated up to the actual hit. Existing source visibility
connections include the field along their connection. This works when the
photo worker's legacy `vol_alpha` is zero too.

The field is integrated by bounded voxel traversal, not by a new density
estimator. For the supplied piecewise-constant coefficients it computes exact
cell path lengths, subject to float32 arithmetic. The optical-depth integral
is independent of the legacy volume-march step count. The optional directional
recorder uses the integral of transmittance along each recorded segment-cell,
not unattenuated entry energy. Its metadata identifies the field and SHA256.

Coefficients are **additional** to existing native material absorption. Do
not double-count a material already represented by the existing medium law.
The caller must publish zeros in excluded regions or supply only the missing
coefficient. This interface does not decide overlapping medium ownership.

## Local photo worker payload

Declare exactly `"volume_extinction": {"schema": "studio.volume-extinction.v1"}`
in the worker JSON. Put both arrays in its existing NPZ payload:

- `volume_extinction_sigma_t_m_inv`: the z/y/x coefficient grid.
- `volume_extinction_bounds_m`: the 2x3 world-space bounds.

Partial or undeclared payloads fail rather than silently inventing or ignoring
an atmosphere. The effective configuration includes the validated grid's
bounds, shape, units, reconstruction and digest. This is the local native
worker contract; it does not yet add a Studio HTTP/browser upload control.
It is one fixed world-space snapshot. Live particle-field publication is a
separate integration step, not implied by moving the scene geometry.

## Relationship to the real fluid and atmosphere systems

Turing's existing `DiscreteFluid.sample_at(points)['rho']` is the continuous
compact-kernel mass density. It can be sampled at these cell centres. To turn
mass density (kg/m3) into extinction requires an explicitly supplied,
material-valid mass extinction coefficient (m2/kg): `sigma_t = rho * kappa_t`.
There is deliberately no default kappa, artificial cloud density, particle
size, relative-humidity threshold or brightness gain here. The symbolic
chamber aerosol law already publishes `beta_ext` in m^-1 and is a direct
coefficient source when its coordinates/units and phase state match.

`ExtinctionGrid.from_density_sampler(fluid.sample_at, bounds_m, dimensions_xyz,
mass_extinction_m2_kg=kappa)` performs that publication through the existing
sampler, in bounded query batches. It requires the optical coefficient
explicitly and verifies density values. It does not step, replace or retune
the simulation. Supply the returned grid to the native ray-field parameter.

Sampling SPH at cell centres and then using constant cells is a spatial
approximation, not the original smooth kernel evaluated continuously along
every ray, and not a conservative mass remap. Resolve small features with an
adequate grid or use a future explicitly validated reconstruction.

Extinction alone removes radiance. It does **not** provide in-scattering,
phase function, emission, a liquid free surface or refractive index. Relative
humidity alone is not fog. A clear glass bowl containing moving liquid still
requires the real mesh/SPH contact coupling, a physically owned free-surface
boundary and the existing material interface law. This seam does not replace
those with visual liquid blobs or a second simulator.

## Light-table T5 scattering boundary (2026-12-06)

Marble Studio's `native-t5` photo uses `studio_t5_scene.render_native_t5_sensor`
and the native T1–T5 CPU path, not the GPU ray-field prebuilt interface above.
Its current world-air term is `RayTracerState::atmo_abs`, applied during T1
segment propagation in `csrc/kernels/ray_tracer.cpp`. It is absorption only.
The existing `OpticalMaterial.scatter_albedo` and `hg_g` describe a candidate
scatter/phase law, and `material_medium.py` preserves explicitly unknown
coefficients in the central material catalog; neither currently produces a
native T5 volume event. The coarse-dust material profiles resolve extinction
only, with no authored scattering/absorption split or angular phase.

T5 presently assumes every connectable `BdptVertexRecord` is a surface hit:
`t5_connection.h` rejects negative triangle IDs and evaluates surface normals,
surface material response and area-measure PDFs. Giving a beam a visible
surface triangle or interpreting an `ExtinctionGrid` cell as emitted light
would change the transport rather than add atmospheric in-scattering. A real
T5 trail needs an authored participating-medium coefficient and phase law,
volume events on actual light or camera paths (including T2/T4-transformed
segments), and corresponding distance/direction PDFs, geometry, visibility,
spectral throughput and film response in the T5 connection estimator. The
scene and worker contracts must carry those medium parameters per shutter
slice so electrical laser gain and atmosphere stay dynamic. Zero scattering
must retain the current T5 image. The Phong ribbon can read the same authored
medium settings as a preview, but it does not substitute for the native bake.
The native T1 `MISS` receipt now retains its outgoing ray origin, direction
and spectral amplitude, so a finite atmosphere boundary can terminate and
integrate a ray that crossed no surface. This changes the photon-history
record only; it does not yet add scattering to T5.
`ParticipatingMedium` now composes the existing `ExtinctionGrid` with an
explicit single-scattering albedo and Henyey-Greenstein asymmetry. It derives
scattering and absorption coefficients from that one extinction authority
and evaluates the existing `OpticalMaterial.hg_phase` law. Its bounds and
coefficients are not inferred from relative humidity or preview brightness.
It is a validated optical input, not yet a photo-worker payload or a rendered
in-scattering contribution.
`ExtinctionGrid.optical_depth` is the CPU counterpart of the existing GPU
piecewise-constant path integral. It clips a finite world-space segment to
the grid cells and integrates their authored inverse-metre coefficients;
native light and camera history can now use the same attenuation law.
T1 `STRIKE` and `MISS` records now expose `segment_medium_mat_idx` in both
record drains. `-1` means exterior air; nonnegative values retain the resolved
material, and `-2` means unresolved. The atmosphere estimator can therefore
exclude lens and prism interiors from its air-scattering segments.
`studio_scattering_segments.exterior_history_segments` clips those actual
light and camera records to the authored atmosphere bounds. A surface strike
ends at its hit; a miss extends from the recorded escape origin to the box
exit. The returned amplitude keeps its native record reference point and is
not silently treated as calibrated radiance.
The first single-scatter estimator now integrates the traced light segments'
overlap with a normalized spherical kernel at points along traced camera
segments. It applies the authored scattering coefficient, HG phase and local
medium transmittance, then splats through T5's sensor tent and fixed-band film
response. `BeamIndex` only prunes candidates; exact segment chords decide the
estimate. The radius is estimator bandwidth in metres, not a physical smoke
particle or laser diameter. This separate estimator is now attached to an
opted-in T5 shutter slice: it drains actual T1 histories and adds scattering
to the linear film image. The same bounded field attenuates exterior T1
segments and visible T5 straight connections. A surface-strike receipt is
recovered to segment-entry beta before the trail estimator applies its local
Beer factors, so it does not attenuate that segment twice. This is a
single-scattering approximation, not a multiple-scattering path solution.
The 2026-12-06 Python reference measured 7.35 s for 1,000 camera segments
against 100 light segments at 2 cm bandwidth on this Windows workstation.
The compiled spatial-hash estimator matched its numeric image, taking 0.024 s
for that case and 0.979 s for 20,000 camera and 1,000 light segments. A real
8x8 native T5 fixture scene emitted 40 light and 192 camera segments; the
first trail-only check added 1.64 linear sensor units to a 71.19-unit base
image. That check predates the native path attenuation described above.
With the bounded field installed in native T1/T5, the same 8x8 scene measures
71.19 without the field, 57.49 with 0.2 m^-1 extinction and zero scattering,
and 59.13 when its scattering fraction is 0.9. A zero-coefficient field is
pixel-identical to the no-field image in the focused scene test.
Studio now submits a `participating_medium` declaration for native T5 photos:
`studio.participating-medium.v1`, uniform `sigma_t_m_inv`, room `bounds_m`,
`single_scattering_albedo`, `asymmetry_g`, and estimator
`kernel_radius_m`. The worker validates and constructs the existing
`ParticipatingMedium` for each shutter slice. Timed electrical changes still
rebuild emissive source rows and roots on each slice. Room atmosphere is held
constant over one exposure; a changing field is not inferred from the cable
or fluid simulation. Phong preview uses the same extinction and albedo with a
separate display gain. Its ribbons remain decorative and do not enter native
photo geometry.

## Checks

- `python -m pytest tests/test_studio_volume_extinction.py -q`
- `python tests/studio_volume_extinction_gpu_check.py` when the shared GPU is
  available: real shader-link, independent analytic ray integrals, native host
  zero-field identity, camera/source Beer-Lambert and directional integrals.
- `python tests/studio_sph_extinction_check.py [path_to_turing]`: actual Turing
  SPH publication versus the independent particle-kernel sum and unchanged
  physical state. The default Turing path is the existing sibling repository.

The GPU check must not run concurrently with a long exposure owned by another
worker. A passing CPU contract test is not evidence of a passing GPU check.

## Canonical material profiles

The optional `medium` extension now lives in the existing material catalog and
`MaterialDatabase`. `ExtinctionGrid.from_material_density_sampler` resolves a
declared profile using explicit transport wavelengths and opt-in acceptance of
its approximation, then calls the same density publication path above. It
preserves material provenance in metadata. The three coarse-dust references
provide an explicitly approximate geometric extinction law; molecular vapor
spectra remain unknown and cannot silently become fog or vacuum. See
[`../docs/20261111-participating-medium-catalog.md`](../docs/20261111-participating-medium-catalog.md).
