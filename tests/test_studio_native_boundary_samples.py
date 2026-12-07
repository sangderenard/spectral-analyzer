"""T1's passive shell samples the unmodified ray at both actual crossings."""
import time

import numpy as np
import pytest

from camera_designer.studio_boundary_observer import PassiveSphereObserver
from ray_tracer_bridge import per_tri_spectral_to_mat_buf


native = pytest.importorskip("_spectral_kernels")
C = 299792458.


def test_native_shell_complex_amplitude_uses_t1_propagation():
    frequency = C / 550e-9
    zeros = np.zeros((1, 1))
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, np.array([frequency]))
    tracer = native.RayTracer(
        1, np.zeros((1, 9)), np.array([[0., 0., 1.]]),
        ids, materials, count, np.array([frequency]), C, np.zeros(1))
    try:
        tracer.set_observation_sphere(np.zeros(3), 1.)
        tracer.set_force_cpu_t5(True)
        layout = tracer.boundary_sample_layout()
        tracer.submit_rays(
            np.array([[-2., 0., 0.]]), np.array([[1., 0., 0.]]),
            np.array([[1. + 0.j]]), max_bounces=1, max_children=1)
        batches = []
        escaped = []
        deadline = time.monotonic() + 5.
        while True:
            samples = tracer.drain_boundary_samples(16)
            if len(samples):
                batches.append(samples)
            records = tracer.drain_records(16)
            for i in np.flatnonzero(records["kind"] == 2):
                escaped.append((records["pos"][i].copy(),
                                records["amp_re"][i, 0], records["amp_im"][i, 0]))
            if not tracer.in_flight_count() and not len(records["kind"]) and not len(samples):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("native shell sampling did not exhaust")
            if not len(samples) and not len(records["kind"]):
                time.sleep(.001)
        observer = PassiveSphereObserver({
            "kind": "passive-sphere-observer-v1",
            "center_m": [0, 0, 0], "radius_m": 1.})
        crossings = observer.native_crossings(np.concatenate(batches), layout)
        assert crossings["orientation"].tolist() == [-1, 1]
        np.testing.assert_allclose(crossings["point_m"], [[-1, 0, 0], [1, 0, 0]],
                                   atol=1e-12)
        assert crossings["path_id"][0] == crossings["path_id"][1] != 0
        assert crossings["parent_path_id"].tolist() == [0, 0]
        np.testing.assert_allclose(crossings["frequency_hz"][:, 0], frequency)
        assert crossings["frequency_pdf_hz"].tolist() == [0., 0.]
        amplitude = crossings["amp_re"][:, 0] + 1j * crossings["amp_im"][:, 0]
        expected = np.exp(1j * 2 * np.pi * frequency / C * np.array([1., 3.])) / (1. + np.array([1., 3.]))
        np.testing.assert_allclose(amplitude, expected, rtol=1e-8, atol=1e-8)
        assert crossings["amp_re"].dtype == np.float64
        assert len(escaped) == 1
        np.testing.assert_allclose(escaped[0][0], [-2., 0., 0.])
        assert escaped[0][1:] == (1., 0.)
    finally:
        tracer.stop_pipeline()
