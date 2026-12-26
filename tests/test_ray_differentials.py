"""Ray differentials size a coherent reception's declared tube.

A root carries the tangent map from its launch tube (Igehy ray differentials)
through T1, the T2 exact-conic lens and specular T3.  A reception reads the
footprint |det A| a0 + |det B| w on its window from it.  In free space this
is the free-space law (a0 + L^2 w) / |cos|; behind a lens it is the tube the
compound-optics oracle maps.
"""
import time

import numpy as np
import pytest

kernels = pytest.importorskip("_spectral_kernels")

from tests.test_t2_parametric_context import (ORIGIN, ROTATION, _context_payload, _lens,
                                              _proxy_quad_lens_frame, _register, _tracer)

WAVELENGTH = 550e-9
HALF_DEPTH = 2e-6          # dt_m 1e-6, 4 substeps
A0 = 1e-12                 # emitting area per ray (m^2)


def _arena(tracer, centre, axis, radius=20e-6):
    from camera_software.optical_transport_graph import WaveReceptionContract, WaveReceptionPolicy
    trailer = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES).trailer()
    tracer.add_scale_context(pos=np.asarray(centre, np.float64), radius=radius, scale_type=1,
                             dt_m=1e-6, n_substeps=4, n_real=1.0, n_imag=0.0, context_kind=1,
                             payload=np.asarray([0.0, 0.0, 0.0, *axis, *trailer], np.float64))


def _receive(tracer, origins, directions, tube, path_lengths=None):
    """One coherent class of rays to the reception; its ledger."""
    from camera_software.complex_optical_operators import (
        ComplexOperatorStateBlock, ComplexOpticalOperator, ComplexSourceMode, TransverseBasis,
        install_source_mode_block)
    block = ComplexOperatorStateBlock()
    block.add_basis(TransverseBasis.from_direction(tuple(directions[0])))
    block.add_operator(ComplexOpticalOperator())
    block.add_source_mode(ComplexSourceMode(jones=np.asarray([1.0, 0.0]), power_weight=1.0,
                                            coherence_id=5, basis_id=0, tube_area_m2=tube[0],
                                            tube_solid_angle_sr=tube[1]))
    tags = np.arange(1, len(origins) + 1, dtype=np.uint64)
    install_source_mode_block(tracer, tags, block, mode_indices=np.zeros(len(tags), np.uint32))
    tracer.ensure_pipeline(max_children=1, min_amplitude=1e-14, seed=1, wave_grid_dx_m=0.5e-6)
    kwargs = {} if path_lengths is None else {"initial_path_len_m": np.asarray(path_lengths, np.float64)}
    tracer.submit_rays(np.asarray(origins, np.float64), np.asarray(directions, np.float64),
                       np.ones((len(origins), 1), np.complex128), tags=tags, max_bounces=4,
                       min_amplitude=1e-14, **kwargs)
    deadline = time.monotonic() + 60.0
    while tracer.in_flight_count():
        assert time.monotonic() < deadline
        time.sleep(0.002)
    ledger = tracer.wave_arena_stats()[0]["reception"]
    tracer.stop_pipeline()
    return ledger


def _free_space_tracer():
    # one far absorber; the window is the only thing on the rays' way
    far = [(np.array([-1.0, -1.0, 1.0]), np.array([1.0, -1.0, 1.0]), np.array([0.0, 1.0, 1.0]))]
    return _tracer(far)


def test_free_space_differentials_reproduce_the_free_space_law():
    theta, path = 0.3, 3e-5
    w = 3e-12 / path ** 2
    direction = np.array([np.sin(theta), 0.0, np.cos(theta)])
    g = (np.arange(3) - 1) * 1e-6
    xy = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    on_window = np.column_stack([xy, np.zeros(len(xy))])
    origins = on_window - path * direction
    directions = np.tile(direction, (len(xy), 1))

    tracer = _free_space_tracer()
    _arena(tracer, np.zeros(3), (0.0, 0.0, 1.0))
    mapped = _receive(tracer, origins, directions, (A0, w))
    assert mapped["tube_samples"] == len(xy) and mapped["tube_samples_mapped"] == len(xy)

    # handed over with a (vanishing) travelled path: no tangent map, the free-space law
    tracer = _free_space_tracer()
    _arena(tracer, np.zeros(3), (0.0, 0.0, 1.0))
    law = _receive(tracer, origins, directions, (A0, w), path_lengths=np.full(len(xy), 1e-300))
    assert law["tube_samples"] == len(xy) and law["tube_samples_mapped"] == 0

    L = path - HALF_DEPTH / np.cos(theta)      # launch to the window's entry plane
    expected = len(xy) * (A0 + L * L * w) / np.cos(theta)
    assert law["tube_area_sum_m2"] == pytest.approx(expected, rel=1e-9)
    assert mapped["tube_area_sum_m2"] == pytest.approx(expected, rel=1e-5)


def _oracle_tube(lens, start, direction, x_entry, a0, w, h=1e-7):
    """|det A| a0 + |det B| w on the plane x = x_entry (lens frame), by central differences."""
    d0 = direction / np.linalg.norm(direction)
    e1 = np.cross(d0, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d0, e1)

    def land(p, d):
        r = lens.trace(p, d)
        t = (x_entry - r.origin[0]) / r.direction[0]
        return (r.origin + t * r.direction)[1:]

    cols = []
    for dp, dd in ((e1, 0), (e2, 0), (0, e1), (0, e2)):
        hi = land(start + h * np.asarray(dp), d0 + h * np.asarray(dd))
        lo = land(start - h * np.asarray(dp), d0 - h * np.asarray(dd))
        cols.append((hi - lo) / (2.0 * h))
    a = np.column_stack(cols[:2])
    b = np.column_stack(cols[2:])
    return abs(np.linalg.det(a)) * a0 + abs(np.linalg.det(b)) * w


@pytest.mark.parametrize("height,x_window", [(0.004, 0.05), (-0.006, 0.08), (0.002, 0.03)])
def test_tube_behind_a_t2_lens_is_the_oracles_mapped_tube(height, x_window):
    lens = _lens()
    start, direction = np.array([-0.05, height, 0.0]), np.array([1.0, 0.0, 0.0])
    w = A0 / x_window ** 2

    exit_ray = lens.trace(start, direction)
    t = (x_window - exit_ray.origin[0]) / exit_ray.direction[0]
    centre_lens = exit_ray.origin + t * exit_ray.direction
    x_entry = x_window - HALF_DEPTH
    expected = _oracle_tube(lens, start, direction, x_entry, A0, w)

    world = [tuple(ORIGIN + ROTATION @ v for v in tri) for tri in _proxy_quad_lens_frame()]
    tracer = _tracer(world)
    group = _register(tracer, 2, lens.build_gpu_payload())
    tracer.add_scale_context(ORIGIN + ROTATION @ np.array([0.002, 0.0, 0.0]), 0.03,
                             int(kernels.RT_SCALE_GEOMETRIC), 0.0, 0, 1.0, 0.0,
                             int(kernels.SCALE_CONTEXT_KIND_PARAMETRIC_GROUP),
                             _context_payload(group, ORIGIN, ROTATION))
    _arena(tracer, ORIGIN + ROTATION @ centre_lens, ROTATION @ np.array([1.0, 0.0, 0.0]))
    ledger = _receive(tracer, [ORIGIN + ROTATION @ start], [ROTATION @ direction], (A0, w))

    assert ledger["tube_samples"] == 1 and ledger["tube_samples_mapped"] == 1
    assert ledger["tube_area_sum_m2"] == pytest.approx(expected, rel=1e-4)
    # the free-space law would have been wrong here
    opl = exit_ray.opl + t
    obliquity = abs(exit_ray.direction[0]) / np.linalg.norm(exit_ray.direction)
    free_space = (A0 + opl * opl * w) / obliquity
    assert abs(free_space - expected) > 0.1 * expected
