"""T2 as an embedded parametric context.

A PLENS triangle group keeps its exact-conic payload in the lens frame (axis
+X).  A SCALE_CONTEXT_KIND_PARAMETRIC_GROUP context places it in the world:
the same lens traced along +X with no context and along any rigid frame under
a context must give the same ray, rotated, with the same optical path.
"""
import time

import numpy as np
import pytest

kernels = pytest.importorskip("_spectral_kernels")

from camera_designer.compound_optics import CompoundLens, ConicSurface, FlatSurface

WAVELENGTH = 550e-9


def _lens():
    lens = CompoundLens()
    lens.add(ConicSurface(0.0, 0.05, 1.0, 1.5, 0.01))
    lens.add(FlatSurface(0.004, 1.5, 1.0, 0.01))
    return lens


def _proxy_quad_lens_frame():
    # T1 meets this quad 2 mm before the first vertex; T2 seeks the conic.
    x, s = -0.002, 0.012
    a, b, c, d = (np.array([x, -s, -s]), np.array([x, s, -s]),
                  np.array([x, s, s]), np.array([x, -s, s]))
    return [(a, b, c), (a, c, d)]


def _tracer(triangles):
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf

    frequencies = np.array([299_792_458.0 / WAVELENGTH])
    n = len(triangles)
    zeros = np.zeros((n, 1), np.float64)
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(zeros, zeros, zeros, frequencies)
    tris = np.asarray([np.concatenate(t) for t in triangles], np.float64)
    normals = np.asarray([np.cross(t[1] - t[0], t[2] - t[0]) for t in triangles], np.float64)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return kernels.RayTracer(n, tris, normals, mat_idx, mat_buf, int(mat_count),
                             frequencies, 299_792_458.0, np.zeros(1, np.float64))


def _register(tracer, count, payload):
    return int(tracer.register_tri_group(
        0, int(kernels.TRI_GROUP_SAMPLE_AREA), np.arange(count, dtype=np.int32),
        parametric_surface={"kind": int(kernels.TRI_PARAM_SURFACE_PARAMETRIC_LENS),
                            "payload_f32": payload},
    ))


def _context_payload(group, origin, rotation):
    return np.concatenate([[14949.0, float(group)], origin, rotation[:, 0],
                           rotation[:, 1], rotation[:, 2]]).astype(np.float64)


def _trace(tracer, origin, direction):
    tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12)
    tracer.submit_rays(np.asarray([origin], np.float64), np.asarray([direction], np.float64),
                       np.array([[1.0 + 0.0j]]), max_bounces=4, min_amplitude=1e-12)
    deadline = time.monotonic() + 10.0
    while tracer.in_flight_count() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert tracer.in_flight_count() == 0
    records = tracer.drain_records(16)
    kinds = np.asarray(records["kind"]).tolist()
    miss = kinds.index(2) if 2 in kinds else None   # RayRecordKind::MISS
    assert miss is not None, kinds
    return (np.asarray(records["pos"])[miss].astype(np.float64),
            np.asarray(records["dir"])[miss].astype(np.float64),
            float(np.asarray(records["path_len"])[miss]))


# lens +X -> world +Z, lens +Y -> world +X, lens +Z -> world +Y (right-handed)
ROTATION = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
ORIGIN = np.array([0.01, 0.02, 0.3])


@pytest.mark.parametrize("height", [0.0, 0.004, -0.007])
def test_lens_in_a_rotated_t2_context_matches_the_lens_frame_trace(height):
    lens = _lens()
    payload = lens.build_gpu_payload()
    start, direction = np.array([-0.05, height, 0.0]), np.array([1.0, 0.0, 0.0])

    plain = _tracer(_proxy_quad_lens_frame())
    _register(plain, 2, payload)
    pos_a, dir_a, opl_a = _trace(plain, start, direction)

    world = [tuple(ORIGIN + ROTATION @ v for v in tri) for tri in _proxy_quad_lens_frame()]
    placed = _tracer(world)
    group = _register(placed, 2, payload)
    placed.add_scale_context(ORIGIN + ROTATION @ np.array([0.002, 0.0, 0.0]), 0.03,
                             int(kernels.RT_SCALE_GEOMETRIC), 0.0, 0, 1.0, 0.0,
                             int(kernels.SCALE_CONTEXT_KIND_PARAMETRIC_GROUP),
                             _context_payload(group, ORIGIN, ROTATION))
    pos_b, dir_b, opl_b = _trace(placed, ORIGIN + ROTATION @ start, ROTATION @ direction)

    np.testing.assert_allclose(dir_b, ROTATION @ dir_a, atol=2e-6)
    np.testing.assert_allclose(pos_b, ORIGIN + ROTATION @ pos_a, atol=2e-6)
    assert opl_b == pytest.approx(opl_a, abs=1e-6)

    # and both agree with the Python exact-conic oracle in the lens frame
    oracle = lens.trace(start, direction)
    np.testing.assert_allclose(dir_a, oracle.direction / np.linalg.norm(oracle.direction), atol=2e-6)


def test_parametric_context_refuses_bad_placements():
    payload = _lens().build_gpu_payload()
    tracer = _tracer(_proxy_quad_lens_frame())
    group = _register(tracer, 2, payload)
    kind = int(kernels.SCALE_CONTEXT_KIND_PARAMETRIC_GROUP)
    geometric = int(kernels.RT_SCALE_GEOMETRIC)

    def add(centre, radius, body, scale_type=geometric):
        tracer.add_scale_context(np.asarray(centre, np.float64), radius, scale_type,
                                 0.0, 0, 1.0, 0.0, kind, body)

    with pytest.raises(RuntimeError):     # not a rotation
        add([0, 0, 0], 0.05, _context_payload(group, np.zeros(3), 2.0 * np.eye(3)))
    with pytest.raises(RuntimeError):     # a reflection
        add([0, 0, 0], 0.05, _context_payload(group, np.zeros(3), np.diag([1.0, 1.0, -1.0])))
    with pytest.raises(RuntimeError):     # the sphere does not hold the lens
        add([0, 0, 0], 0.005, _context_payload(group, np.zeros(3), np.eye(3)))
    with pytest.raises(RuntimeError):     # no such group
        add([0, 0, 0], 0.05, _context_payload(group + 1, np.zeros(3), np.eye(3)))
    with pytest.raises(RuntimeError):     # T2 is not a wave context
        add([0, 0, 0], 0.05, _context_payload(group, np.zeros(3), np.eye(3)),
            scale_type=int(kernels.RT_SCALE_WAVE))
    add([0, 0, 0], 0.05, _context_payload(group, np.zeros(3), np.eye(3)))
    with pytest.raises(RuntimeError):     # one owner per group
        add([0, 0, 0], 0.05, _context_payload(group, np.zeros(3), np.eye(3)))
