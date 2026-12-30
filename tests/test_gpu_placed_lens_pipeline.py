"""The whole native pipeline: a tilted lens or prism in the room, CPU stages against GPU stages."""
from pathlib import Path
import time

import numpy as np
import pytest

kernels = pytest.importorskip("_spectral_kernels")

from camera_designer.compound_optics import CompoundLens, ConicSurface
from ray_tracer_bridge import per_tri_spectral_to_mat_buf

# The GPU works in 32-bit: 5e-7 m at 5 m from the origin, over a 45 mm radius, turns a normal by 1e-5.
DIRECTION = 1e-5
SHADERS = str(Path(__file__).parents[1] / "csrc" / "shaders")
AXIS_X = np.array([.36, .48, .8])
AXIS_Y = np.cross((0., 0., 1.), AXIS_X) / np.linalg.norm(np.cross((0., 0., 1.), AXIS_X))
AXES = np.stack((AXIS_X, AXIS_Y, np.cross(AXIS_X, AXIS_Y)))
ORIGIN = np.array([3.1, 1.2, -4.7])
FREQUENCIES = 299792458. / np.array([450e-9, 550e-9, 650e-9])


def quad(x, half):
    a, b, c, d = ((x, -half, -half), (x, half, -half), (x, half, half), (x, -half, half))
    return [(a, b, c), (a, c, d)]


def lens_payload():
    lens = CompoundLens()
    crown, flint = np.array([1.5253, 1.5185, 1.5145]), np.array([1.7058, 1.6771, 1.6666])
    lens.add(ConicSurface(-.004, .0615, 1., 1.5168, .0125, n_after_spectral=crown))
    lens.add(ConicSurface(.002, -.0446, 1.5168, 1.6727, .0125, n_before_spectral=crown, n_after_spectral=flint))
    lens.add(ConicSurface(.0045, -.1295, 1.6727, 1., .0125, n_before_spectral=flint))
    return lens.build_native_payload(origin_m=ORIGIN, axes_world=AXES)


# An SF5-like prism, 20 mm a side and 30 mm tall, its first face square to x = 0 and its apex along +Z.
SIDE, HEIGHT = .02, .03
PRISM = np.array([(0., -.01), (0., .01), (.01 * 3 ** .5, 0.)])


def prism_payload():
    origin = ORIGIN - np.array([0., HEIGHT / 2, 0.]) @ AXES
    vertices = PRISM if np.cross(*(np.insert(PRISM[k] - PRISM[0], 1, 0.) for k in (1, 2)))[1] > 0 else PRISM[::-1]
    return np.concatenate(((14954., 1., 3., HEIGHT), vertices.ravel(), (1.6987, 1.6776, 1.6666),
                           origin, AXES.ravel())).astype(np.float32)


def trace(gpu, count, context, optic="lens", screen_m=.05):
    """Rays through one placed optic toward a screen; per ray its last segment, path and amplitude."""
    prism = optic == "prism"
    payload = prism_payload() if prism else lens_payload()
    surface = kernels.TRI_PARAM_SURFACE_PARAMETRIC_PRISM if prism else kernels.TRI_PARAM_SURFACE_PARAMETRIC_LENS
    sphere = kernels.SCALE_CONTEXT_KIND_PARAMETRIC_PRISM if prism else kernels.SCALE_CONTEXT_KIND_PARAMETRIC_LENS
    triangles = ORIGIN + np.array(quad(0. if prism else -.006, .0099 if prism else .012) + quad(.1, screen_m)) @ AXES
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    zeros = np.zeros((len(triangles), 3))
    mat_idx, mat_buf, mats = per_tri_spectral_to_mat_buf(zeros, zeros, zeros, FREQUENCIES)
    tracer = kernels.RayTracer(len(triangles), triangles.reshape(-1, 9).copy(), normals, mat_idx, mat_buf,
                               int(mats), FREQUENCIES, 299792458., np.zeros(3))
    try:
        tracer.register_tri_group(0, kernels.TRI_GROUP_SAMPLE_AREA, np.arange(2, dtype=np.int32),
                                  parametric_surface={"kind": surface,
                                                      "payload_f32": payload})
        if context:
            tracer.add_scale_context(ORIGIN, .02, 0, 1e-6, 1000, 1., 0.,
                                     sphere, payload)
        tracer.set_force_cpu_t5(True)
        tracer.set_bdpt_record_float_budget(1)            # hit records only; a burst's fixed time grows with it
        stages = dict(use_gpu_compute=gpu, gpu_all_stages=gpu, shader_dir=SHADERS if gpu else "")
        tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12, **stages)
        rng = np.random.default_rng(5)
        start = np.column_stack((np.full(count, -.05), rng.uniform(-.006, .006, (count, 2)) - (0., .08 if prism else 0.)))
        aim = np.column_stack((np.ones(count), rng.uniform(-.03, .03, (count, 2)) + (0., 1.6 if prism else 0.)))
        aim /= np.linalg.norm(aim, axis=1)[:, None]
        amplitude = np.zeros((count, 3), np.complex128)
        amplitude[np.arange(count), np.arange(count) % 3] = 1.
        kinds, seconds = [], 0.
        for _ in range(2):                                   # the second burst has no start-up cost
            begin = time.perf_counter()
            tracer.submit_rays(ORIGIN + start @ AXES, aim @ AXES, amplitude, max_bounces=3,
                               min_amplitude=1e-12, max_children=1, **stages)
            records, deadline = [], time.monotonic() + 40.
            while True:
                batch = tracer.drain_records(65536)
                if len(batch["kind"]):
                    records.append(batch)
                elif not tracer.in_flight_count():
                    break
                assert time.monotonic() < deadline, "transport did not finish"
            seconds = time.perf_counter() - begin
        merged = {k: np.concatenate([np.asarray(r[k]) for r in records])
                  for k in ("kind", "pos", "src_id", "hit_tri", "path_len", "amp_re", "amp_im", "dir", "seg_start", "bounce")}
    finally:
        tracer.stop_pipeline()
    # The segment after the optic: a strike on the screen or, where that has moved aside, a miss.
    last = ((merged["kind"] == 0) & (merged["hit_tri"] >= 2)) | (merged["kind"] == 2)
    order = np.lexsort((merged["bounce"][last], merged["src_id"][last]))
    return {k: v[last][order] for k, v in merged.items()}, seconds


def test_gpu_pipeline_carries_light_through_a_placed_lens_like_the_cpu():
    count = 1024
    # The CPU's crossing of a lens context sphere adds segments, and T1 fades amplitude once per segment, so
    # power is compared with the CPU lens resolved at its mesh, as the GPU resolves it.
    cpu, cpu_s = trace(False, count, context=False)
    gpu, gpu_s = trace(True, count, context=True)
    print(f"{count} rays: CPU {cpu_s * 1e3:.1f} ms, GPU {gpu_s * 1e3:.1f} ms")
    assert np.array_equal(cpu["src_id"], np.arange(count))
    assert np.array_equal(gpu["src_id"], cpu["src_id"])
    np.testing.assert_allclose(gpu["pos"], cpu["pos"], atol=2e-6)
    np.testing.assert_allclose(gpu["path_len"], cpu["path_len"], atol=2e-6)
    power = {n: np.sum(r["amp_re"] ** 2 + r["amp_im"] ** 2, axis=1) for n, r in (("cpu", cpu), ("gpu", gpu))}
    np.testing.assert_allclose(power["gpu"], power["cpu"], rtol=1e-3)


def test_gpu_pipeline_carries_light_through_a_placed_prism_like_the_cpu():
    count = 1024
    cpu, _ = trace(False, count, context=False, optic="prism", screen_m=.3)
    gpu, _ = trace(True, count, context=True, optic="prism", screen_m=.3)
    assert len(cpu["src_id"]) > count // 2
    assert np.array_equal(gpu["src_id"], cpu["src_id"]) and np.array_equal(gpu["kind"], cpu["kind"])
    np.testing.assert_allclose(gpu["dir"], cpu["dir"], atol=DIRECTION)
    np.testing.assert_allclose(gpu["pos"], cpu["pos"], atol=3e-6)
    np.testing.assert_allclose(gpu["path_len"], cpu["path_len"], atol=3e-6)
    lane = cpu["src_id"] % 3
    bend = [np.mean(gpu["dir"][lane == k] @ AXES[2]) for k in range(3)]
    assert abs(bend[0] - bend[2]) > .01, "the prism separates blue from red"


def test_gpu_pipeline_reports_rays_that_miss_everything_like_the_cpu():
    count = 1024
    cpu, _ = trace(False, count, context=False, screen_m=.002)
    gpu, _ = trace(True, count, context=True, screen_m=.002)
    missed = cpu["kind"] == 2
    assert 0 < np.count_nonzero(missed) < count
    for key in ("src_id", "kind", "bounce"):
        assert np.array_equal(gpu[key], cpu[key]), key
    np.testing.assert_allclose(gpu["dir"][missed], cpu["dir"][missed], atol=DIRECTION)
    np.testing.assert_allclose(gpu["seg_start"][missed], cpu["seg_start"][missed], atol=2e-6)
    np.testing.assert_allclose(gpu["path_len"][missed], cpu["path_len"][missed], atol=2e-6)
    power = [np.sum(r["amp_re"][missed] ** 2 + r["amp_im"][missed] ** 2, axis=1) for r in (gpu, cpu)]
    np.testing.assert_allclose(*power, rtol=1e-3)
