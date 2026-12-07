"""A resolved native source frequency must govern glass refraction inside one transport lane."""
import time

import numpy as np
import pytest

from ray_tracer_bridge import per_tri_spectral_to_mat_buf


native = pytest.importorskip("_spectral_kernels")
C = 299792458.


def test_resolved_frequency_changes_clear_sphere_refraction_within_one_lane():
    frequencies = C / (np.array([400., 550., 700.]) * 1e-9)
    zeros = np.zeros((1, 3))
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, frequencies,
        transmittance_bands=np.ones((1, 3)),
        ior_real_bands=np.array([[1.1, 1.5, 1.9]]))
    x = .004
    radius = .01
    first_normal = np.array([x, 0., -np.sqrt(radius * radius - x * x)]) / radius
    tracer = native.RayTracer(
        1, np.zeros((1, 9)), first_normal[None, :], ids, materials,
        count, frequencies, C, np.zeros(3))
    try:
        tracer.set_studio_spheres(np.array([[0., 0., 0., radius, 0.]]))
        amplitude = np.zeros((3, 3), np.complex128)
        amplitude[:, 1] = 1.
        tracer.submit_rays(
            np.tile([x, 0., -.03], (3, 1)),
            np.tile([0., 0., 1.], (3, 1)),
            amplitude, max_bounces=2, max_children=2,
            resolved_frequencies_hz=np.array([C / 500e-9, C / 600e-9, 0.]),
            resolved_pdfs_hz=np.array([.3, .7, 0.]))
        second_hits = {}
        paths = {}
        deadline = time.monotonic() + 5.
        while True:
            records = tracer.drain_records(1024)
            for i in range(len(records["kind"])):
                path_id = int(records["path_id"][i])
                parent = int(records["parent_path_id"][i])
                tag = int(records["tag"][i])
                assert path_id > 0
                if path_id in paths:
                    assert paths[path_id] == (parent, tag)
                else:
                    paths[path_id] = (parent, tag)
                if records["kind"][i] == 0 and records["bounce"][i] == 1:
                    second_hits[int(records["tag"][i])] = np.asarray(
                        records["pos"][i], np.float64)
            if not tracer.in_flight_count() and not len(records["kind"]):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("resolved native sphere trace did not exhaust")
            if not len(records["kind"]):
                time.sleep(.001)
        assert set(second_hits) == {0, 1, 2}
        assert {tag for parent, tag in paths.values() if parent == 0} == {0, 1, 2}
        assert any(parent for parent, _ in paths.values())
        assert all(parent == 0 or paths[parent][1] == tag
                   for parent, tag in paths.values())
        # All roots share the 550 nm lane and launch geometry. The two resolved
        # wavelengths bracket the fixed-line root in refracted exit position.
        assert second_hits[0][0] > second_hits[2][0] > second_hits[1][0]
        assert second_hits[0][0] - second_hits[1][0] > 5e-4
    finally:
        tracer.stop_pipeline()
