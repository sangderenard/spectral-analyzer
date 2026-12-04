"""Keller exit at an iris edge: the shadow line is fitted to the marched field (native).

A 2 um blade centred on a slice boundary is cut at two planes, 1 um apart; its wave edge
sits about 0.15 um inside the geometric line (measured 2026-12-04, WAVE_T4_CALIBRATION_
FAILURES_2026-12-04.md). With G cut at the geometric line the diffracted exits leaned
-0.45 toward the opening; with the fitted line they are two-sided. A thin blade inside one
slice is cut once and fits the geometric line.
"""
import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

C_LIGHT = 299_792_458.0


def keller_exits(thickness, blade_z, *, blades=6, patches=3, lam=550e-9, radius=0.3e-3, patch=25e-6,
                 dx=0.5e-6, rays_per_patch=200, strip=4e-6, seed=1, aligned=False, obstacle="analytic",
                 medium_n=1.0, across_offset=0.0, iris_kwargs=None, arena_stats=None):
    kernels = pytest.importorskip("_spectral_kernels")
    from camera_software.optical_transport_graph import (
        WaveReceptionContract, WaveReceptionPolicy, iris_edge_wave_regions)
    from camera_software.complex_optical_operators import (
        ComplexOperatorStateBlock, ComplexOpticalOperator, ComplexSourceMode, TransverseBasis,
        install_source_mode_block)
    from camera_software.physical_aperture import LivePhysicalAperture
    from camera_designer.wave_t4_calibrations import iris_scene_tracer
    axis = (0.0, 0.0, 1.0)
    iris = LivePhysicalAperture.iris("keller.iris", blade_count=blades, opening_radius_m=radius,
                                     assembly_radius_m=radius + 0.2e-3, thickness_m=thickness,
                                     **(iris_kwargs or {}))
    # obstacle="mesh": the iris solid is in the scene and every patch declares it (SOLD).
    tracer, solid_tail = iris_scene_tracer(iris, lam, axis, blade_z, obstacle)
    regions = iris_edge_wave_regions(iris.key, iris, (0.0, 0.0, 0.0), axis, patch_radius_m=patch,
                                     longitudinal_step_m=1e-6, longitudinal_steps=4,
                                     edge_aligned=aligned)[:patches]
    reception = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES, exit_rays_per_contribution=8.0)
    # The blade's plane: its centre's z in the arena (the arenas sit at z = 0, slices 1 um).
    for _key, region in regions:
        # aligned: the patch's x axis runs along its edge (payload version 3).
        payload = np.ascontiguousarray([*iris.wave_payload(axis, center_m=(0.0, 0.0, blade_z),
                                                           frame_x=region.get("aperture_frame_x")),
                                        *reception.trailer(), *solid_tail], np.float64)
        tracer.add_scale_context(pos=np.asarray(region["center_m"]), radius=region["radius_m"], scale_type=1,
                                 dt_m=region["longitudinal_step_m"], n_substeps=region["longitudinal_steps"],
                                 n_real=medium_n, n_imag=0.0, context_kind=1, payload=payload)
    tracer.ensure_pipeline(max_children=1, min_amplitude=1e-14, seed=seed, capture_wave_exit_states=True,
                           wave_grid_dx_m=dx)
    ex, ey, _ = LivePhysicalAperture.frame(axis)
    rng = np.random.default_rng(seed)
    origins, outward = [], []
    for _key, region in regions:
        c = np.asarray(region["center_m"]); lc = np.array((c @ ex, c @ ey))
        k = int((math.atan2(lc[1], lc[0]) % (2 * math.pi)) // (2 * math.pi / blades))
        p0, p1 = iris.edge_segments()[k]
        t = (p1 - p0) / np.linalg.norm(p1 - p0); nrm = np.array((t[1], -t[0]))
        if nrm @ lc < 0: nrm = -nrm
        outward.append(nrm)
        # across_offset > 0 moves the strip outward, onto the blade.
        local = lc + (across_offset + rng.uniform(-strip, strip, (rays_per_patch, 1))) * nrm \
            + rng.uniform(-.6 * patch, .6 * patch, (rays_per_patch, 1)) * t
        origins.append(local[:, :1] * ex + local[:, 1:] * ey + np.array((0.0, 0.0, -3e-5)))
    origins = np.vstack(origins); outward = np.asarray(outward)
    tags = np.arange(1, len(origins) + 1, dtype=np.uint64)
    modes = ComplexOperatorStateBlock()
    modes.add_basis(TransverseBasis.from_direction(axis)); modes.add_operator(ComplexOpticalOperator())
    modes.add_source_mode(ComplexSourceMode(jones=np.asarray([1.0, 0.0]), power_weight=1.0, coherence_id=1,
                                            basis_id=0, tube_area_m2=(2 * strip) * (1.2 * patch) / rays_per_patch))
    install_source_mode_block(tracer, tags, modes, mode_indices=np.zeros(len(tags), np.uint32))
    tracer.submit_rays(origins, np.tile([0.0, 0.0, 1.0], (len(origins), 1)),
                       np.ones((len(origins), 1), np.complex128), tags=tags, max_bounces=3, min_amplitude=1e-14)
    deadline = time.time() + 120
    while tracer.in_flight_count() and time.time() < deadline:
        time.sleep(.005)
    ledger = {}
    for stats in tracer.wave_arena_stats():
        for key, value in stats["reception"].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                # Per-arena maxima combine as a maximum; everything else adds.
                ledger[key] = max(ledger.get(key, 0), value) if key.endswith("_max_m")                     else ledger.get(key, 0) + value
            elif isinstance(value, tuple):          # world-frame vectors add
                ledger[key] = np.asarray(ledger.get(key, np.zeros(len(value)))) + np.asarray(value, float)
    if arena_stats is not None:
        arena_stats.extend(tracer.wave_arena_stats())
    floats = np.asarray(tracer.drain_wave_exit_states(10 ** 7)).reshape(-1, 160).view(np.float32).reshape(-1, 40)
    tracer.stop_pipeline()
    d = floats[:, 12:15].astype(np.float64)
    centres = np.asarray([np.asarray(region["center_m"])[:2] for _k, region in regions])
    patch_of = np.argmin(((floats[:, 8:10].astype(np.float64)[:, None] - centres[None]) ** 2).sum(-1), axis=1)
    power = np.sum(floats[:, 30:34].astype(np.float64) ** 2, axis=1)
    slope = np.column_stack([d @ ex, d @ ey]) / np.maximum(d[:, 2:3], 1e-9)
    r = np.hypot(slope[:, 0], slope[:, 1])
    diffracted = (r > 2e-3) & (r < 0.15)
    along = np.einsum('ij,ij->i', slope, outward[patch_of])
    plus, minus = power[diffracted & (along > 0)].sum(), power[diffracted & (along < 0)].sum()
    return ledger, float((plus - minus) / (plus + minus))


# The balance bound: exact is 0; with the geometric line the two-plane blade measured -0.45
# (every seed). Measured with the fitted line over 6 patches, seeds 1-4: +0.10..+0.12 (two
# planes), +0.02..+0.08 (one plane). The exits read about +0.06 above the full-spectrum S
# balance at the same split (native -0.43 vs spectrum -0.49 before the fit; spectrum +0.03
# after), so 0.2 holds the residual and fails the one-sided split by a wide margin.
BALANCE_LIMIT = 0.2


def test_a_blade_cut_at_two_planes_fits_its_wave_edge_and_diffracts_both_ways():
    ledger, balance = keller_exits(2e-6, 0.0, patches=6)
    assert ledger["shadow_line_fits"] == 6 and ledger["shadow_line_bracket_hits"] == 0
    # E's quarter-intensity edge is 0.16 um inside; the projection put it at 0.151 um, every patch.
    assert 0.12e-6 < ledger["shadow_line_offset_sum_m"] / ledger["shadow_line_fits"] < 0.18e-6
    assert ledger["shadow_line_offset_abs_max_m"] < 0.18e-6
    assert abs(balance) < BALANCE_LIMIT


def test_a_blade_cut_once_fits_the_geometric_line():
    ledger, balance = keller_exits(0.2e-6, 0.5e-6, patches=6)
    assert ledger["shadow_line_fits"] == 6 and ledger["shadow_line_bracket_hits"] == 0
    assert ledger["shadow_line_offset_abs_max_m"] < 0.04e-6
    assert abs(balance) < BALANCE_LIMIT


def _with_frame(monkeypatch, frame_x):
    """Every patch declares ``frame_x`` (world) as its transverse x axis (payload version 3)."""
    import camera_software.optical_transport_graph as graph
    original = graph.iris_edge_wave_regions
    def regions(*args, **kwargs):
        out = original(*args, **kwargs)
        for _key, region in out:
            region["aperture_frame_x"] = tuple(float(v) for v in frame_x)
        return out
    monkeypatch.setattr(graph, "iris_edge_wave_regions", regions)


def test_a_declared_frame_equal_to_the_default_changes_nothing(monkeypatch):
    from camera_software.physical_aperture import LivePhysicalAperture
    default, _ = keller_exits(2e-6, 0.0, patches=2)
    ex, _ey, _ez = LivePhysicalAperture.frame((0.0, 0.0, 1.0))
    _with_frame(monkeypatch, ex)
    declared, _ = keller_exits(2e-6, 0.0, patches=2)
    for key in ("shadow_line_fits", "shadow_line_offset_sum_m", "diffracted_rays", "geometric_rays"):
        assert declared[key] == default[key], key


def test_a_frame_turned_by_the_hexagons_symmetry_keeps_the_fitted_line(monkeypatch):
    # The six-blade iris maps to itself under 60 deg, so the material's rotation is re-expressed
    # in the declared frame and every edge keeps its (oblique) angle to the march grid.
    from camera_software.physical_aperture import LivePhysicalAperture
    ex, ey, _ez = LivePhysicalAperture.frame((0.0, 0.0, 1.0))
    _with_frame(monkeypatch, math.cos(math.pi / 3) * ex + math.sin(math.pi / 3) * ey)
    ledger, balance = keller_exits(2e-6, 0.0, patches=6)
    assert ledger["shadow_line_fits"] == 6 and ledger["shadow_line_bracket_hits"] == 0
    assert 0.12e-6 < ledger["shadow_line_offset_sum_m"] / ledger["shadow_line_fits"] < 0.18e-6
    assert abs(balance) < BALANCE_LIMIT


def test_an_edge_aligned_payload_is_version_3_with_the_tangent_off_the_axis():
    from camera_software.physical_aperture import LivePhysicalAperture
    iris = LivePhysicalAperture.iris("frame.iris", blade_count=6, opening_radius_m=0.3e-3,
                                     assembly_radius_m=0.5e-3, thickness_m=2e-6)
    payload = iris.wave_payload((0.0, 0.0, 1.0), center_m=(0.0, 0.0, 0.0), frame_x=(3.0, 4.0, 7.0))
    assert payload.size == 25 and payload[7] == 3.0
    assert np.allclose(payload[22:25], (0.6, 0.8, 0.0))
    with pytest.raises(ValueError):
        iris.wave_payload((0.0, 0.0, 1.0), center_m=(0.0, 0.0, 0.0), frame_x=(0.0, 0.0, 2.0))
    with pytest.raises(ValueError):
        iris.wave_payload((0.0, 0.0, 1.0), frame_x=(1.0, 0.0, 0.0))
