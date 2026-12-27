"""A calibrated exit ray must retain its original film site in native T5."""
import time

import numpy as np
import pytest

from ray_tracer_bridge import per_tri_spectral_to_mat_buf
from mat_flags import MAT_FLAG_EMISSIVE
from camera_designer.studio_native_emitters import native_emissive_sources, native_replay_origins
from camera_designer.studio_t5_scene import create_native_t5_tracer, render_native_t5_sensor


native = pytest.importorskip("_spectral_kernels")


def test_native_analytical_pupil_rays_cross_the_requested_focus_plane():
    wavelengths = np.array([.65, .55, .45])
    frequency = 299792458. / (wavelengths * 1e-6)
    triangle = np.array([[[0., -.5, -.5], [0., .5, -.5], [0., -.5, .5]]])
    zeros = np.zeros((1, 3))
    ids, materials, _ = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, frequency, emission_bands=np.ones((1, 3)))
    geom = np.zeros((1, 16), np.float32)
    geom[0, :3] = triangle[0, 0]
    geom[0, 4:7] = triangle[0, 1] - triangle[0, 0]
    geom[0, 8:11] = triangle[0, 2] - triangle[0, 0]
    geom[0, 12] = 1.
    geom[0, 15] = np.asarray([MAT_FLAG_EMISSIVE], np.uint32).view(np.float32)[0]
    shade = np.zeros((1, 16), np.float32)
    shade[0, 14] = ids.astype(np.uint32).view(np.float32)[0]
    scene = (geom, shade, materials, triangle, (), {},
             (np.array([-.1, -1., -1.]), np.array([6., 1., 1.])), ())
    eye = np.array([4.9, 0., 0.])
    camera = {
        "eye_m": eye, "target_m": [0., 0., 0.],
        "fov_degrees": np.rad2deg(2. * np.arctan(.05)),
        "focal_length_m": .5, "aperture_radius_m": .0625,
    }

    def sample(optical_mode, focus_distance):
        tracer = create_native_t5_tracer(
            scene, wavelengths, camera={
                **camera, "optical_mode": optical_mode, "focus_distance_m": focus_distance,
            }, sensor_resolution=4, aperture_samples=3)
        try:
            return tracer.sample_sensor_sweep(max_bounces=1, aperture_samples=3, seed=1)
        finally:
            tracer.stop_pipeline()

    far = sample("analytical", 4.9)
    near = sample("analytical", 2.45)
    assert far["directions"].shape == (48, 3)
    assert not np.allclose(far["directions"], near["directions"])
    np.testing.assert_array_equal(far["film_yz"], near["film_yz"])
    np.testing.assert_array_equal(far["pixels"], near["pixels"])
    for focus, rays in ((4.9, far), (2.45, near)):
        origins, directions = rays["origins"], rays["directions"]
        plane_x = eye[0] - focus
        intersection = origins + directions * ((plane_x - origins[:, 0]) / directions[:, 0])[:, None]
        # For this pose the film axes are world -Z and +Y.
        film_right, film_up = rays["film_yz"].T
        expected = np.column_stack((-film_up, film_right)) * (focus / camera["focal_length_m"])
        np.testing.assert_allclose(intersection[:, 1:], expected, atol=1e-7)

    cone_far = sample("aperture-cone", 4.9)
    cone_near = sample("aperture-cone", 2.45)
    np.testing.assert_array_equal(cone_far["directions"], cone_near["directions"])


def test_native_sensor_ray_keeps_film_site_after_origin_is_mapped():
    frequency = np.array([299792458. / 550e-9])
    zeros = np.zeros((1, 1))
    ids, materials, count = per_tri_spectral_to_mat_buf(zeros, zeros, zeros, frequency)
    tracer = native.RayTracer(1, np.zeros((1, 9)), np.array([[0., 0., 1.]]),
                              ids, materials, count, frequency, 299792458., np.zeros(1))
    try:
        with pytest.raises(ValueError, match="requires sensor color flags"):
            tracer.submit_rays(np.array([[2., 3., 4.]]), np.array([[0., 0., 1.]]),
                               sensor_origin_yz=np.array([[.01, -.02]]))
        tracer.submit_rays(np.array([[2., 3., 4.]]), np.array([[0., 0., 1.]]),
                           np.array([[.8 + .1j]]), color_flags=np.array([1], np.uint8),
                           sensor_origin_yz=np.array([[.01, -.02]]), max_bounces=1)
        deadline = time.monotonic() + 5.
        seen = []
        while True:
            records = tracer.drain_records(128)
            for i in range(len(records["kind"])):
                seen.append((float(records["sensor_origin_y"][i]),
                             float(records["sensor_origin_z"][i]),
                             int(records["color_flag"][i])))
            if not tracer.in_flight_count() and not len(records["kind"]):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("mapped native sensor ray did not exhaust")
            time.sleep(.001)
        assert seen
        assert all(y == pytest.approx(.01) and z == pytest.approx(-.02) and flag == 1
                   for y, z, flag in seen)
    finally:
        tracer.stop_pipeline()


def test_native_photo_maps_covered_camera_sites_through_saved_boundary(monkeypatch):
    from types import SimpleNamespace

    wavelengths = np.array([.65, .55, .45])
    frequency = 299792458. / (wavelengths * 1e-6)
    triangle = np.array([[[0., -.5, -.5], [0., .5, -.5], [0., -.5, .5]]])
    zeros = np.zeros((1, 3))
    ids, materials, _ = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, frequency, emission_bands=np.ones((1, 3)))
    geom = np.zeros((1, 16), np.float32)
    geom[0, :3] = triangle[0, 0]
    geom[0, 4:7] = triangle[0, 1] - triangle[0, 0]
    geom[0, 8:11] = triangle[0, 2] - triangle[0, 0]
    geom[0, 12] = 1.
    geom[0, 15] = np.asarray([MAT_FLAG_EMISSIVE], np.uint32).view(np.float32)[0]
    shade = np.zeros((1, 16), np.float32)
    shade[0, 14] = ids.astype(np.uint32).view(np.float32)[0]
    scene = (geom, shade, materials, triangle, (), {},
             (np.array([-.1, -1., -1.]), np.array([3., 1., 1.])), ())
    roots = native_emissive_sources(scene, wavelengths, ray_budget=90)

    class IdentityShell:
        lookup = SimpleNamespace(boundary_radius_m=.1)

        def map_camera_rays(self, origins, directions, frequencies):
            along = np.sum(origins * directions, axis=1)
            discriminant = along**2 - (np.sum(origins**2, axis=1) - .1**2)
            near = -along - np.sqrt(discriminant)
            far = -along + np.sqrt(discriminant)
            n = len(origins)
            return {"offsets": np.arange(n + 1),
                    "entrance_point_local_m": origins + near[:, None] * directions,
                    "exit_point_local_m": origins + far[:, None] * directions,
                    "exit_direction_local": directions.copy(),
                    "complex_transfer": np.ones(n, np.complex128),
                    "sample_weight": np.ones(n),
                    "optical_path_delta_m": far - near}

    monkeypatch.setattr("camera_designer.studio_boundary_point_lookup.load_boundary_point_record",
                        lambda record, folders: IdentityShell())
    image, receipt = render_native_t5_sensor(
        scene, wavelengths, None, roots, camera={"eye_m": [2., 0., 0.],
        "target_m": [0., 0., 0.], "fov_degrees": 30., "aperture_radius_m": .001},
        sensor_resolution=4, film_response=None, max_bounces=1,
        exposure_weight=1., seed=42, timeout_s=10.,
        calibrated_boundary={"record": {}, "run_folders": ["verified-native-run"],
                             "center_m": [1., 0., 0.],
                             "object_rotation": np.eye(3).tolist(),
                             "model_id": "identity-shell"})
    coverage = receipt["calibrated_boundary"]
    assert coverage["model_id"] == "identity-shell"
    assert coverage["sensor_roots"] == 4 * 4 * 3
    assert coverage["mapped_roots"] > 0
    assert coverage["mapped_branches"] == coverage["mapped_roots"]
    assert receipt["t5_fired"] >= 1
    assert image.shape == (4, 4, 3)
    assert np.isfinite(image).all() and image.sum() > 0


@pytest.mark.parametrize("external_stage_steps", [False, True])
def test_mapped_sensor_ray_enters_existing_t5_photo_path(external_stage_steps):
    wavelengths = np.array([.65, .55, .45])
    frequency = 299792458. / (wavelengths * 1e-6)
    triangle = np.array([[[0., -.5, -.5], [0., .5, -.5], [0., -.5, .5]]])
    zeros = np.zeros((1, 3))
    ids, materials, _ = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, frequency, emission_bands=np.ones((1, 3)))
    geom = np.zeros((1, 16), np.float32)
    geom[0, :3] = triangle[0, 0]
    geom[0, 4:7] = triangle[0, 1] - triangle[0, 0]
    geom[0, 8:11] = triangle[0, 2] - triangle[0, 0]
    geom[0, 12] = 1.
    geom[0, 15] = np.asarray([MAT_FLAG_EMISSIVE], np.uint32).view(np.float32)[0]
    shade = np.zeros((1, 16), np.float32)
    shade[0, 14] = ids.astype(np.uint32).view(np.float32)[0]
    scene = (geom, shade, materials, triangle, (), {},
             (np.array([-.1, -1., -1.]), np.array([3., 1., 1.])), ())
    roots = native_emissive_sources(scene, wavelengths, ray_budget=90)
    lanes = np.argmin(abs(roots[:, 8, None] - frequency[None, :]), axis=1)
    amplitudes = np.zeros((len(roots), 3), np.complex128)
    amplitudes[np.arange(len(roots)), lanes] = roots[:, 10]
    tracer = create_native_t5_tracer(scene, wavelengths, camera={
        "eye_m": [2., 0., 0.], "target_m": [0., 0., 0.],
        "fov_degrees": 30., "aperture_radius_m": .001},
        sensor_resolution=4, aperture_samples=3)
    try:
        tracer.set_force_cpu_t5(True)
        tracer.ensure_pipeline(max_children=2, min_amplitude=1e-12,
                               wave_cohort_lanes=3, seed=42,
                               external_stage_steps=external_stage_steps)
        sampled = tracer.sample_sensor_sweep(max_bounces=1, min_amplitude=1e-12,
                                             aperture_samples=3, seed=42)
        assert sampled["origins"].shape == (4 * 4 * 3, 3)
        assert sampled["film_yz"].shape == (4 * 4 * 3, 2)
        assert sampled["amplitudes"].shape == (4 * 4 * 3, 3)
        assert tracer.in_flight_count() == 0
        tracer.submit_rays(native_replay_origins(roots), roots[:, 4:7].astype(np.float64),
                           amplitudes, max_bounces=1, min_amplitude=1e-12,
                           max_children=2, seed=42)
        # Keep the actual native film and aperture sample, then relocate that
        # sensor path beyond a hypothetical calibrated object at x=1.
        selected = int(np.flatnonzero(np.abs(sampled["amplitudes"][:, 0]) > 0)[0])
        tracer.submit_rays(np.array([[.5, 0., 0.]]), np.array([[-1., 0., 0.]]),
                           sampled["amplitudes"][selected:selected + 1],
                           src_ids=sampled["pixels"][selected:selected + 1],
                           color_flags=np.array([1], np.uint8),
                           tags=sampled["tags"][selected:selected + 1],
                           sensor_origin_yz=sampled["film_yz"][selected:selected + 1],
                           max_bounces=1, min_amplitude=1e-12,
                           max_children=2, seed=42)
        deadline = time.monotonic() + 10.
        stage_counts = [0, 0, 0, 0]
        while tracer.in_flight_count():
            if time.monotonic() >= deadline:
                raise TimeoutError("mapped native T5 paths did not exhaust")
            if external_stage_steps:
                for index in range(4):
                    stage_counts[index] += tracer.step_pipeline_stage(index + 1)
            else:
                time.sleep(.001)
        tracer.signal_flash_dispatched()
        tracer.signal_sensor_dispatched()
        if external_stage_steps:
            assert all(stage_counts[:3])
            assert tracer.step_pipeline_stage(5) == 1
            assert tracer.step_pipeline_stage(5) == 0
        else:
            tracer.join_t5()
        image = np.asarray(tracer.get_sensor_image_linear())
        assert tracer.get_bdpt_latch_state()["t5_fired"] >= 1
        assert image.shape == (4, 4, 3)
        assert np.isfinite(image).all()
        assert image.sum() > 0
    finally:
        tracer.stop_pipeline()
