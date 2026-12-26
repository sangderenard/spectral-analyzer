"""A native clear-sphere scan can replace supported sensor paths in a photo."""
import numpy as np
from pytest import MonkeyPatch

from mat_flags import MAT_FLAG_EMISSIVE
from ray_tracer_bridge import per_tri_spectral_to_mat_buf
from camera_designer.studio_boundary_point_lookup import build_boundary_point_record
from camera_designer.studio_native_emitters import native_emissive_sources
from camera_designer.studio_t5_scene import render_native_t5_sensor
from tests.test_studio_boundary_point_kernel import _scan


def render_archived_clear_sphere_point_model_photo(tmp_path, resolution=8,
                                                    ray_budget=300):
    scan = _scan(tmp_path, [-.004, 0., .004], [-.12, 0., .12],
                 "native-photo-training", y=[-.004, 0., .004],
                 tilt_y=[-.12, 0., .12])
    model = build_boundary_point_record(
        [scan], point_width_m=.004, direction_width_rad=.12,
        relative_frequency_width=.02, neighbors=64, support_radius=2.)
    assert model["differential_probe"]["supported_edges"] > 0

    wavelengths = np.array([.65, .55, .45])
    frequency = 299792458. / (wavelengths * 1e-6)
    triangle = np.array([
        [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.]],
        [[-.05, -.05, .04], [-.05, .05, .04], [.05, -.05, .04]],
    ])
    zeros = np.zeros((2, 3))
    ids, materials, _ = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, frequency,
        transmittance_bands=np.array([[1., 1., 1.], [0., 0., 0.]]),
        ior_real_bands=np.array([[1.5, 1.5, 1.5], [1., 1., 1.]]),
        emission_bands=np.array([[0., 0., 0.], [1., 1., 1.]]))
    geom = np.zeros((2, 16), np.float32)
    geom[:, :3] = triangle[:, 0]
    geom[:, 4:7] = triangle[:, 1] - triangle[:, 0]
    geom[:, 8:11] = triangle[:, 2] - triangle[:, 0]
    geom[:, 12:15] = [[0., 0., 1.], [0., 0., -1.]]
    geom[0, 3] = -1.  # Native Studio region zero: the exact sphere's glass host.
    geom[0, 7] = 2.   # Exterior air to material zero.
    geom[1, 15] = np.asarray([MAT_FLAG_EMISSIVE], np.uint32).view(np.float32)[0]
    shade = np.zeros((2, 16), np.float32)
    shade[:, 14] = ids.astype(np.uint32).view(np.float32)
    scene = (geom, shade, materials, triangle, (), {},
             (np.array([-.1, -.1, -.1]), np.array([.1, .1, .1])), ())
    spheres = np.array([[0., 0., 0., .01, 0., 0., 0., 0.]])
    roots = native_emissive_sources(scene, wavelengths, ray_budget=ray_budget)
    image, receipt = render_native_t5_sensor(
        scene, wavelengths, spheres, roots,
        camera={"eye_m": [0., 0., -.05], "target_m": [0., 0., 0.],
                "fov_degrees": 8., "aperture_radius_m": .0002},
        sensor_resolution=resolution, film_response=None, max_bounces=3,
        exposure_weight=1., seed=42, timeout_s=30.,
        calibrated_boundary={"record": model, "run_folders": [scan],
                             "center_m": [0., 0., 0.],
                             "object_rotation": np.eye(3).tolist(),
                             "model_id": "real-clear-sphere"})
    coverage = receipt["calibrated_boundary"]
    assert coverage["sensor_roots"] == resolution * resolution * 3
    assert coverage["mapped_roots"] > 0
    assert coverage["mapped_branches"] >= coverage["mapped_roots"]
    assert receipt["t5_fired"] >= 1
    assert image.shape == (resolution, resolution, 3)
    assert np.isfinite(image).all() and image.sum() > 0
    from camera_designer import studio_calibrated_sensor
    actual_map = studio_calibrated_sensor.map_native_sensor_roots

    def measured_only(*args, **kwargs):
        result = actual_map(*args, **kwargs)
        selected = result["initial_path_len_m"] > 0
        for key in ("origins", "directions", "film_yz", "amplitudes", "pixels",
                    "tags", "initial_path_len_m"):
            result[key] = result[key][selected]
        return result

    with MonkeyPatch.context() as patch:
        patch.setattr(studio_calibrated_sensor, "map_native_sensor_roots", measured_only)
        measured_image, measured_receipt = render_native_t5_sensor(
            scene, wavelengths, spheres, roots,
            camera={"eye_m": [0., 0., -.05], "target_m": [0., 0., 0.],
                    "fov_degrees": 8., "aperture_radius_m": .0002},
            sensor_resolution=resolution, film_response=None, max_bounces=3,
            exposure_weight=1., seed=42, timeout_s=30.,
            calibrated_boundary={"record": model, "run_folders": [scan],
                                 "center_m": [0., 0., 0.],
                                 "object_rotation": np.eye(3).tolist(),
                                 "model_id": "real-clear-sphere"})
    assert measured_receipt["sensor_roots"] == coverage["mapped_branches"]
    assert np.isfinite(measured_image).all() and measured_image.sum() > 0
    return image, receipt


def test_archived_clear_sphere_point_model_contributes_to_native_photo(tmp_path):
    render_archived_clear_sphere_point_model_photo(tmp_path)
