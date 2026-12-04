"""A wave arena's obstacle is the scene's own solid (SOLD trailer; native).

The arena's screens are the exact chords of the declared triangles along every sub-column
of every cell, the complex index is the solid's material row, and the Keller exit's shadow
is the solid's silhouette. Measured 2026-12-04:
- an extruded iris declared as its mesh marches as its analytic pattern (fitted lines equal,
  powers to float32 round-off);
- a blade in n = 1.5 absorbs by the thin-element law with the vacuum wavenumber (the analytic
  screen had been given the medium's wavelengths);
- with fft_nx - nx odd the analytic screen sits on the arena's own cells (the deposit's);
- a bevelled blade, which no analytic pattern describes, absorbs its chord integral.
"""
import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

C_LIGHT = 299_792_458.0
LAM = 550e-9


def _keller(*args, **kwargs):
    from test_keller_shadow_line import keller_exits
    return keller_exits(*args, **kwargs)


# Float32 field sums: mesh and analytic differed by at most 3e-8 relative (2026-12-04).
ROUND_OFF = 1e-6


@pytest.mark.parametrize("thickness, blade_z", [(2e-6, 0.0), (0.2e-6, 0.5e-6)])
def test_an_extruded_iris_declared_as_its_mesh_marches_as_its_pattern(thickness, blade_z):
    analytic, balance_a = _keller(thickness, blade_z, patches=2, obstacle="analytic")
    mesh, balance_m = _keller(thickness, blade_z, patches=2, obstacle="mesh")
    for key in ("shadow_line_fits", "shadow_line_bracket_hits", "geometric_rays", "diffracted_rays"):
        assert mesh[key] == analytic[key], key
    for key in ("shadow_line_offset_sum_m", "shadow_line_offset_abs_max_m"):
        assert abs(mesh[key] - analytic[key]) < 1e-12, key
    for key in ("absorbed_power", "marched_power", "geometric_power", "diffracted_power"):
        assert abs(mesh[key] - analytic[key]) <= ROUND_OFF * abs(analytic[key]), key
    assert abs(balance_m - balance_a) < 1e-4


@pytest.mark.parametrize("obstacle", ["analytic", "mesh"])
def test_a_blade_in_a_medium_absorbs_by_the_vacuum_wavenumber(obstacle):
    kappa, d = 0.01, 1e-6
    stats = []
    _keller(d, 0.0, patches=1, obstacle=obstacle, medium_n=1.5, across_offset=10e-6, strip=3e-6,
            iris_kwargs={"material_n_real": 2.9, "material_n_imag": kappa}, arena_stats=stats)
    fraction = stats[0]["material_absorbed_power"] / stats[0]["input_power"]
    k0 = 2 * math.pi / LAM
    # Vacuum k0: 0.2043; the medium's wavenumber (k0 n_bg) would give 0.2902. Measured 0.2043.
    assert abs(fraction - (1 - math.exp(-2 * k0 * kappa * d))) < 1e-3


@pytest.mark.parametrize("obstacle", ["analytic", "mesh"])
def test_an_odd_padding_keeps_the_pattern_on_the_arena_cells(obstacle):
    # A 24.9 um patch: 101 cells in a 128 or 256 plane, an odd padding. The thin blade's fitted
    # line is its geometric line (measured 1.2e-8 m); a half-cell shift would be 0.25 um.
    stats = []
    ledger, _ = _keller(0.2e-6, 0.5e-6, patches=3, patch=24.9e-6, obstacle=obstacle, arena_stats=stats)
    cells = round(2 * stats[0]["transverse_half_extent_m"] / stats[0]["sample_pitch_m"]) + 1
    assert cells % 2 == 1
    assert ledger["shadow_line_fits"] == 3 and ledger["shadow_line_offset_abs_max_m"] < 0.04e-6


def _wedge(tip_x, bevel, far_x, half_thickness, half_y):
    """A bevelled blade: section (x, z) = (tip, -h), (far, -h), (far, h), (tip + bevel, h),
    extruded over |y| < half_y; closed and outward-wound. Returns (T, 9) vertices, (T, 3) normals."""
    h = half_thickness
    section = [(tip_x, -h), (far_x, -h), (far_x, h), (tip_x + bevel, h)]
    lo = [np.array((x, -half_y, z)) for x, z in section]
    hi = [np.array((x, half_y, z)) for x, z in section]
    quads = [lo[::-1], hi]                                     # the two caps (y = -Y, y = +Y)
    for i in range(4):
        j = (i + 1) % 4
        quads.append([lo[i], lo[j], hi[j], hi[i]])           # the walls
    centre = np.mean(lo + hi, axis=0)
    verts, normals = [], []
    for quad in quads:
        for a, b, c in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
            n = np.cross(b - a, c - a)
            n /= np.linalg.norm(n)
            if n @ ((a + b + c) / 3 - centre) < 0:
                a, b, c, n = a, c, b, -n
            verts.append(np.concatenate((a, b, c))); normals.append(n)
    return np.asarray(verts), np.asarray(normals)


def test_a_bevelled_blade_absorbs_its_chord_integral():
    kernels = pytest.importorskip("_spectral_kernels")
    from camera_software.optical_transport_graph import (
        WaveReceptionContract, WaveReceptionPolicy, wave_solid_trailer)
    from camera_software.complex_optical_operators import (
        ComplexOperatorStateBlock, ComplexOpticalOperator, ComplexSourceMode, TransverseBasis,
        install_source_mode_block)
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf
    kappa, d, bevel = 0.01, 1e-6, 10e-6
    # Index-matched (n = 1): the chord sets only the extinction, so a cell's power
    # transmission is the mean of exp(-2 k0 kappa L) to second order in its spread.
    wedge_v, wedge_n = _wedge(0.0, bevel, 60e-6, 0.5 * d, 60e-6)
    far = np.asarray([[-1, -1, 1.0, 1, -1, 1.0, 0, 1, 1.0]], np.float64)
    verts = np.vstack([far, wedge_v]); normals = np.vstack([[[0, 0, -1.0]], wedge_n])
    freq = np.array([C_LIGHT / LAM]); zero = np.zeros((len(verts), 1))
    ior_re = np.ones((len(verts), 1)); ior_im = np.r_[0.0, np.full(len(wedge_v), kappa)][:, None]
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(zero, zero, zero, freq,
                                                              ior_real_bands=ior_re, ior_imag_bands=ior_im)
    tracer = kernels.RayTracer(len(verts), verts, normals, mat_idx, mat_buf, int(mat_count), freq,
                               C_LIGHT, np.zeros(1))
    reception = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES, exit_rays_per_contribution=8.0)
    payload = np.ascontiguousarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, *reception.trailer(),
                                    *wave_solid_trailer([(1, len(wedge_v))], painted=True)], np.float64)
    tracer.add_scale_context(pos=np.zeros(3), radius=25e-6, scale_type=1, dt_m=1e-6, n_substeps=4,
                             n_real=1.0, n_imag=0.0, context_kind=1, payload=payload)
    tracer.ensure_pipeline(max_children=1, min_amplitude=1e-14, seed=1, capture_wave_exit_states=True,
                           wave_grid_dx_m=0.5e-6)
    x0, x1, half_y, rays = -4e-6, 16e-6, 15e-6, 2000
    rng = np.random.default_rng(1)
    origins = np.column_stack([rng.uniform(x0, x1, rays), rng.uniform(-half_y, half_y, rays), np.full(rays, -3e-5)])
    tags = np.arange(1, rays + 1, dtype=np.uint64)
    modes = ComplexOperatorStateBlock()
    modes.add_basis(TransverseBasis.from_direction((0.0, 0.0, 1.0))); modes.add_operator(ComplexOpticalOperator())
    modes.add_source_mode(ComplexSourceMode(jones=np.asarray([1.0, 0.0]), power_weight=1.0, coherence_id=1,
                                            basis_id=0, tube_area_m2=(x1 - x0) * 2 * half_y / rays))
    install_source_mode_block(tracer, tags, modes, mode_indices=np.zeros(rays, np.uint32))
    tracer.submit_rays(origins, np.tile([0.0, 0.0, 1.0], (rays, 1)), np.ones((rays, 1), np.complex128),
                       tags=tags, max_bounces=3, min_amplitude=1e-14)
    deadline = time.time() + 120
    while tracer.in_flight_count() and time.time() < deadline:
        time.sleep(.005)
    stats = tracer.wave_arena_stats()[0]
    tracer.stop_pipeline()
    fraction = stats["material_absorbed_power"] / stats["input_power"]
    alpha = 2 * 2 * math.pi / LAM * kappa
    x = np.linspace(x0, x1, 200001)
    chord = np.clip(x / bevel, 0.0, 1.0) * d
    expected = float(np.mean(1 - np.exp(-alpha * chord)))
    # The extruded blade at the same place would absorb (1 - exp(-alpha d)) * 16/20.
    extruded = (1 - math.exp(-alpha * d)) * (x1 - 0.0) / (x1 - x0)
    print(f"bevel: absorbed {fraction:.4f}, chord integral {expected:.4f}, extruded {extruded:.4f}")
    assert abs(fraction - expected) < 0.1 * abs(extruded - expected)
