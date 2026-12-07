"""T1's passive shell samples the unmodified ray at both actual crossings."""
import time
import json

import numpy as np
import pytest

from camera_designer.studio_boundary_observer import PassiveSphereObserver
from camera_designer.studio_transform_rows import TransformRows
from camera_designer.studio_transport_archive import archive_completed_native_run
from ray_tracer_bridge import per_tri_spectral_to_mat_buf


native = pytest.importorskip("_spectral_kernels")
C = 299792458.


def test_native_fixture_blocks_root_before_any_boundary_point(tmp_path):
    frequency = C / 550e-9
    zeros = np.zeros((2, 1))
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, np.array([frequency]))
    triangles = np.array([[0.] * 9,
                          [-.1, -.1, -.02, .1, -.1, -.02, 0., .1, -.02]])
    tracer = native.RayTracer(
        2, triangles, np.array([[0., 0., 1.], [0., 0., -1.]]),
        ids, materials, count, np.array([frequency]), C, np.zeros(1))
    boundary = {"kind": "passive-sphere-observer-v1", "center_m": [0, 0, 0],
                "radius_m": .011, "object_rotation": np.eye(3).tolist(),
                "non_object_triangle_start": 1,
                "measurement": "native-t1-complex-v1"}
    try:
        tracer.set_studio_regions(
            np.array([[0, int(ids[0])]], np.int32), np.array([0, -1], np.int32))
        tracer.set_studio_spheres(np.array([[0., 0., 0., .01, 0.]]))
        tracer.set_observation_sphere(np.zeros(3), .011)
        tracer.set_force_cpu_t5(True)
        tracer.submit_rays(
            np.array([[0., 0., -.03]]), np.array([[0., 0., 1.]]),
            np.ones((1, 1), np.complex128), max_bounces=1, max_children=1)
        folder = archive_completed_native_run(tracer, tmp_path, {
            "object_digest": "a" * 64, "scene_digest": "b" * 64,
            "source": {"kind": "fixture-occlusion"},
            "gimbal_pose": {"yaw_deg": 0, "pitch_deg": 0},
            "spectrum": {"wavelengths_nm": [550.]},
            "transport": {"engine": "native-T5", "max_bounces": 1},
            "boundary": boundary,
        }, np.array([[0., 0., -.03, 0., 0., 1., 1., 0., frequency,
                      0., 1., 0.]], np.float32), timeout_s=10.)
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["counts"]["crossings"] == 0
        assert manifest["transform"]["preentry_occluded_roots"] == 1
        assert manifest["transform"]["entrance_points"] == 0
        assert manifest["transform"]["exit_points"] == 0
    finally:
        tracer.stop_pipeline()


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


def test_clear_glass_sphere_samples_multiple_native_exit_points(tmp_path):
    frequency = C / 550e-9
    zeros = np.zeros((1, 1))
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, np.array([frequency]),
        transmittance_bands=np.ones((1, 1)),
        ior_real_bands=np.full((1, 1), 1.5))
    tracer = native.RayTracer(
        1, np.zeros((1, 9)), np.array([[0., 0., 1.]]),
        ids, materials, count, np.array([frequency]), C, np.zeros(1))
    boundary = {"kind": "passive-sphere-observer-v1", "center_m": [0, 0, 0],
                "radius_m": .011, "object_rotation": np.eye(3).tolist()}
    writer = TransformRows(tmp_path, np.array([[
        0., 0., -.03, 0., 0., 1., 1., 0., frequency, 0., 1., 0.]], np.float32),
        boundary)
    try:
        tracer.set_studio_regions(
            np.array([[0, int(ids[0])]], np.int32), np.array([0], np.int32))
        tracer.set_studio_spheres(np.array([[0., 0., 0., .01, 0.]]))
        tracer.set_observation_sphere(np.zeros(3), .011)
        tracer.set_force_cpu_t5(True)
        layout = tracer.boundary_sample_layout()
        tracer.submit_rays(
            np.array([[0., 0., -.03]]), np.array([[0., 0., 1.]]),
            np.ones((1, 1), np.complex128),
            max_bounces=16, max_children=2, min_amplitude=1e-12)
        observed = []
        offset = 0
        deadline = time.monotonic() + 10.
        while True:
            records = tracer.drain_records(1024)
            samples = tracer.drain_boundary_samples(1024)
            if len(records["kind"]):
                writer.add_paths(records)
            if len(samples):
                crossing = PassiveSphereObserver(boundary).native_crossings(
                    samples, layout, offset)
                writer.add(crossing)
                observed.append(crossing)
                offset += len(samples)
            if not tracer.in_flight_count() and not len(records["kind"]) and not len(samples):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("native glass boundary sampling did not exhaust")
            if not len(records["kind"]) and not len(samples):
                time.sleep(.001)
        transform = writer.publish()
        row, = [json.loads(line) for line in
                (tmp_path / transform["file"]).read_text().splitlines()]
        assert len(row["entrance_points"]) == 1
        assert len(row["exit_points"]) >= 2
        assert len(row["edges"]) >= 2
        assert all(edge[0] == 0 for edge in row["edges"])
        assert any(point[2] < 0 for point in row["exit_points"])
        assert any(point[2] > 0 for point in row["exit_points"])
        amplitude = np.concatenate([item["amp_re"][:, 0] +
                                    1j * item["amp_im"][:, 0] for item in observed])
        assert np.isfinite(amplitude).all() and np.all(np.abs(amplitude) > 0.)
    finally:
        writer.abort()
        tracer.stop_pipeline()
