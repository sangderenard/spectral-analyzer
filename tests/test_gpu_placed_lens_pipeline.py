"""The whole native pipeline: a tilted lens in the room, CPU stages against GPU stages."""
from pathlib import Path
import time

import numpy as np
import pytest

kernels = pytest.importorskip("_spectral_kernels")

from camera_designer.compound_optics import CompoundLens, ConicSurface
from ray_tracer_bridge import per_tri_spectral_to_mat_buf

SHADERS = str(Path(__file__).parents[1] / "csrc" / "shaders")
AXIS_X = np.array([.36, .48, .8])
AXIS_Y = np.cross((0., 0., 1.), AXIS_X) / np.linalg.norm(np.cross((0., 0., 1.), AXIS_X))
AXES = np.stack((AXIS_X, AXIS_Y, np.cross(AXIS_X, AXIS_Y)))
ORIGIN = np.array([3.1, 1.2, -4.7])
FREQUENCIES = 299792458. / np.array([450e-9, 550e-9, 650e-9])


def quad(x, half):
    a, b, c, d = ((x, -half, -half), (x, half, -half), (x, half, half), (x, -half, half))
    return [(a, b, c), (a, c, d)]


def trace(gpu, count, context):
    """Rays through one placed lens onto a screen; per ray its screen point, path and amplitude."""
    lens = CompoundLens()
    crown, flint = np.array([1.5253, 1.5185, 1.5145]), np.array([1.7058, 1.6771, 1.6666])
    lens.add(ConicSurface(-.004, .0615, 1., 1.5168, .0125, n_after_spectral=crown))
    lens.add(ConicSurface(.002, -.0446, 1.5168, 1.6727, .0125, n_before_spectral=crown, n_after_spectral=flint))
    lens.add(ConicSurface(.0045, -.1295, 1.6727, 1., .0125, n_before_spectral=flint))
    payload = lens.build_native_payload(origin_m=ORIGIN, axes_world=AXES)
    triangles = ORIGIN + np.array(quad(-.006, .012) + quad(.1, .05)) @ AXES
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    zeros = np.zeros((len(triangles), 3))
    mat_idx, mat_buf, mats = per_tri_spectral_to_mat_buf(zeros, zeros, zeros, FREQUENCIES)
    tracer = kernels.RayTracer(len(triangles), triangles.reshape(-1, 9).copy(), normals, mat_idx, mat_buf,
                               int(mats), FREQUENCIES, 299792458., np.zeros(3))
    try:
        tracer.register_tri_group(0, kernels.TRI_GROUP_SAMPLE_AREA, np.arange(2, dtype=np.int32),
                                  parametric_surface={"kind": kernels.TRI_PARAM_SURFACE_PARAMETRIC_LENS,
                                                      "payload_f32": payload})
        if context:
            tracer.add_scale_context(ORIGIN, .02, 0, 1e-6, 1000, 1., 0.,
                                     kernels.SCALE_CONTEXT_KIND_PARAMETRIC_LENS, payload)
        tracer.set_force_cpu_t5(True)
        tracer.set_bdpt_record_float_budget(1)            # hit records only; a burst's fixed time grows with it
        stages = dict(use_gpu_compute=gpu, gpu_all_stages=gpu, shader_dir=SHADERS if gpu else "")
        tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12, **stages)
        rng = np.random.default_rng(5)
        start = np.column_stack((np.full(count, -.05), rng.uniform(-.006, .006, (count, 2))))
        aim = np.column_stack((np.ones(count), rng.uniform(-.03, .03, (count, 2))))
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
                  for k in ("kind", "pos", "src_id", "hit_tri", "path_len", "amp_re", "amp_im")}
    finally:
        tracer.stop_pipeline()
    screen = (merged["kind"] == 0) & (merged["hit_tri"] >= 2)
    order = np.argsort(merged["src_id"][screen])
    return {k: v[screen][order] for k, v in merged.items()}, seconds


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
