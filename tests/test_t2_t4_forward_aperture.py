"""Light through an embedded T2 lens into an embedded T4 aperture, forward.

Collimated rays of one coherent bundle cross a plano-convex lens placed by a
T2 parametric context (rotated: its axis is world +Z), fly through T1 and are
received by a T4 window ahead of the lens's focus.

T4 takes the geometric field at its entry and solves the wave from there.  So:

* the field the rays seed is the geometric field the compound-optics oracle
  gives on that plane -- phase k * OPL, amplitude 1 / sqrt(mapped tube) --
  which holds only if every ray arrived with its amplitude, its OPL phase and
  its tube (ray differentials) intact;
* the window's field at the focus, through an aperture in the converging
  beam, is that geometric field marched through the same aperture by the T4
  operators (t4_apply_aperture_material, t4_angular_spectrum_step), which are
  checked against Airy and Rayleigh-Sommerfeld on their own.
"""
import time

import numpy as np
import pytest

kernels = pytest.importorskip("_spectral_kernels")

from tests.test_t2_parametric_context import (ORIGIN, ROTATION, _context_payload, _lens,
                                              _proxy_quad_lens_frame, _register, _tracer)

WAVELENGTH = 550e-9
PITCH = 70e-6              # launch lattice pitch
BEAM_RADIUS = 2.5e-3       # the launch disc on the lens
# A laser's TEM00 profile, 1/e^2 intensity radius W, cut at BEAM_RADIUS (intensity
# 2e-4 there): the beam has no hard rim, whose geometric field is not defined.
BEAM_WAIST = 1.2e-3
SLAB = 1.5e-3              # window depth, ending at the paraxial focus
STEPS = 6
PUPIL_RADIUS = 20e-6
# The march lumps an aperture's material at the centre of the slab segment that
# holds it (half step, material, half step): the pupil sits at a segment centre.
PUPIL_SEGMENT = 1
PUPIL_TO_FOCUS = SLAB - (PUPIL_SEGMENT + 0.5) * SLAB / STEPS   # 1.125 mm, NA 0.0178
PUPIL_THICKNESS = 1e-6
WINDOW_RADIUS = 60e-6
DX = 0.5e-6


def _paraxial_focus(lens):
    ray = lens.trace(np.array([-0.05, 1e-4, 0.0]), np.array([1.0, 0.0, 0.0]))
    return float(ray.origin[0] - ray.origin[1] * ray.direction[0] / ray.direction[1])


def _pupil():
    from camera_software.physical_aperture import LivePhysicalAperture
    return LivePhysicalAperture.circular_hole(
        "lt.pupil", opening_radius_m=PUPIL_RADIUS, assembly_radius_m=0.9 * WINDOW_RADIUS,
        thickness_m=PUPIL_THICKNESS, material_n_real=1.5, material_n_imag=5.0)


def _window_field(lens, x_entry, depth, steps, pupil=None):
    """The S field at the exit plane of a T4 window [x_entry, x_entry + depth] (lens frame)."""
    from camera_software.complex_optical_operators import (
        ComplexOperatorStateBlock, ComplexOpticalOperator, ComplexSourceMode, TransverseBasis,
        install_source_mode_block)
    from camera_software.optical_transport_graph import WaveReceptionContract, WaveReceptionPolicy

    axis = ROTATION @ np.array([1.0, 0.0, 0.0])
    world = lambda x: ORIGIN + ROTATION @ np.array([x, 0.0, 0.0])

    tracer = _tracer([tuple(ORIGIN + ROTATION @ v for v in tri) for tri in _proxy_quad_lens_frame()])
    group = _register(tracer, 2, lens.build_gpu_payload())
    tracer.add_scale_context(world(0.002), 0.03, int(kernels.RT_SCALE_GEOMETRIC), 0.0, 0, 1.0, 0.0,
                             int(kernels.SCALE_CONTEXT_KIND_PARAMETRIC_GROUP),
                             _context_payload(group, ORIGIN, ROTATION))
    trailer = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES,
                                    capacity=8192, max_exit_rays=4096).trailer()
    head = (pupil.wave_payload(axis=axis, center_m=world(x_entry + depth - PUPIL_TO_FOCUS))
            if pupil is not None else np.asarray([0.0, 0.0, 0.0, *axis]))
    tracer.add_scale_context(pos=world(x_entry + 0.5 * depth), radius=WINDOW_RADIUS, scale_type=1,
                             dt_m=depth / steps, n_substeps=steps, n_real=1.0, n_imag=0.0,
                             context_kind=1,
                             payload=np.concatenate([head, trailer]).astype(np.float64))

    g = np.arange(-BEAM_RADIUS, BEAM_RADIUS + PITCH / 2, PITCH)
    y, z = np.meshgrid(g, g)
    keep = np.hypot(y, z) <= BEAM_RADIUS
    starts = np.column_stack([np.full(keep.sum(), -0.05), y[keep], z[keep]])
    origins = ORIGIN + starts @ ROTATION.T
    directions = np.tile(axis, (len(origins), 1))

    block = ComplexOperatorStateBlock()
    block.add_basis(TransverseBasis.from_direction(tuple(axis)))
    block.add_operator(ComplexOpticalOperator())
    block.add_source_mode(ComplexSourceMode(jones=np.asarray([1.0, 0.0]), power_weight=1.0,
                                            coherence_id=7, basis_id=0,
                                            tube_area_m2=PITCH * PITCH, tube_solid_angle_sr=0.0))
    tags = np.arange(1, len(origins) + 1, dtype=np.uint64)
    install_source_mode_block(tracer, tags, block, mode_indices=np.zeros(len(tags), np.uint32))
    tracer.ensure_pipeline(max_children=1, min_amplitude=1e-14, seed=1, wave_grid_dx_m=DX)
    amplitude = np.exp(-(starts[:, 1] ** 2 + starts[:, 2] ** 2) / BEAM_WAIST ** 2)
    tracer.submit_rays(origins, directions, amplitude[:, None].astype(np.complex128),
                       tags=tags, max_bounces=6, min_amplitude=1e-14)
    deadline = time.monotonic() + 120.0
    while tracer.in_flight_count():
        assert time.monotonic() < deadline
        time.sleep(0.005)
    stats = tracer.wave_arena_stats()[0]
    snap = tracer.wave_arena_field_snapshot(arena_id=0, direction=0, component=0, band=0)
    tracer.stop_pipeline()
    field = np.asarray(snap["re"], np.float64) + 1j * np.asarray(snap["im"], np.float64)
    return field, stats


def _geometric_field(lens, x_plane, n, pitch):
    """The oracle's geometric field on the plane x = x_plane, on an n x n grid.

    Rays from the collimated beam at heights h land at radius r(h) with optical
    path OPL(h); the field is the launch amplitude exp(-h^2 / W^2) times
    exp(i k OPL) / sqrt(tube), the tube per unit launch area being (r / h) dr/dh
    (rotational symmetry)."""
    k = 2.0 * np.pi / WAVELENGTH
    h = np.linspace(1e-6, BEAM_RADIUS, 4001)
    r = np.empty_like(h)
    opl = np.empty_like(h)
    for i, hi in enumerate(h):
        ray = lens.trace(np.array([-0.05, hi, 0.0]), np.array([1.0, 0.0, 0.0]))
        d = ray.direction / np.linalg.norm(ray.direction)
        t = (x_plane - ray.origin[0]) / d[0]
        r[i] = ray.origin[1] + t * d[1]
        opl[i] = ray.opl + t
    assert np.all(np.diff(r) > 0)      # no ray crossing ahead of the plane
    tube = (r / h) * np.gradient(r, h)
    c = (np.arange(n) - (n - 1) / 2) * pitch
    x, y = np.meshgrid(c, c)
    rho = np.hypot(x, y)
    inside = rho <= r[-1]
    field = np.zeros((n, n), np.complex128)
    launch = np.exp(-(h / BEAM_WAIST) ** 2)
    field[inside] = (np.interp(rho[inside], r, launch)
                     * np.exp(1j * k * np.interp(rho[inside], r, opl))
                     / np.sqrt(np.interp(rho[inside], r, tube)))
    return field, r[-1]


def _match(native, oracle, mask):
    """The complex constant c minimising |native - c oracle| on mask, and the residual."""
    c = np.vdot(oracle[mask], native[mask]) / np.vdot(oracle[mask], oracle[mask])
    residual = np.linalg.norm(native[mask] - c * oracle[mask]) / np.linalg.norm(native[mask])
    return c, residual


def test_rays_through_the_t2_lens_seed_the_geometric_field():
    lens = _lens()
    focus = _paraxial_focus(lens)
    thin = 2e-6
    native, stats = _window_field(lens, focus - SLAB, thin, 1)
    reception = stats["reception"]
    assert reception["tube_samples"] > 1000
    assert reception["tube_samples_mapped"] == reception["tube_samples"]

    oracle, beam_radius = _geometric_field(lens, focus - SLAB + thin, native.shape[0],
                                           stats["sample_pitch_m"])
    c = (np.arange(native.shape[0]) - (native.shape[0] - 1) / 2) * stats["sample_pitch_m"]
    x, y = np.meshgrid(c, c)
    mask = np.hypot(x, y) < 0.8 * beam_radius
    _, residual = _match(native, oracle, mask)
    assert residual < 0.01


def test_focal_field_through_the_t4_pupil_is_the_geometric_field_marched():
    lens = _lens()
    focus = _paraxial_focus(lens)
    native, stats = _window_field(lens, focus - SLAB, SLAB, STEPS, pupil=_pupil())
    pitch, nx = stats["sample_pitch_m"], native.shape[0]

    # the same geometric field, marched by the T4 operators on a grid wide enough
    # that the light the pupil throws wide does not wrap (the window absorbs it)
    n = 1024
    field, _ = _geometric_field(lens, focus - SLAB, n, pitch)
    re = field.real.astype(np.float32)[None].copy()
    im = field.imag.astype(np.float32)[None].copy()
    tracer = _tracer([(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))])
    lanes = np.asarray([WAVELENGTH])
    tracer.t4_angular_spectrum_step(1, n, n, pitch, SLAB - PUPIL_TO_FOCUS, 1, lanes, re, im)
    tracer.t4_apply_aperture_material(1, n, n, pitch, PUPIL_THICKNESS, 1, lanes,
                                      _pupil().wave_payload(), re, im)
    tracer.t4_angular_spectrum_step(1, n, n, pitch, PUPIL_TO_FOCUS, 1, lanes, re, im)
    lo = (n - nx) // 2
    expected = (re[0] + 1j * im[0]).astype(np.complex128)[lo:lo + nx, lo:lo + nx]

    c = (np.arange(nx) - (nx - 1) / 2) * pitch
    x, y = np.meshgrid(c, c)
    rho = np.hypot(x, y)
    _, residual = _match(native, expected, rho < 30e-6)
    assert residual < 0.01
    # the focal pattern itself: same rings, normalised to the peak
    i_native = np.abs(native) ** 2 / np.max(np.abs(native) ** 2)
    i_expected = np.abs(expected) ** 2 / np.max(np.abs(expected) ** 2)
    for r_um in (4.0, 8.0, 12.0, 16.0, 19.0, 24.0):
        ring = (rho >= (r_um - 0.5) * 1e-6) & (rho < (r_um + 0.5) * 1e-6)
        assert float(i_native[ring].mean()) == pytest.approx(
            float(i_expected[ring].mean()), rel=0.03, abs=0.002), r_um
