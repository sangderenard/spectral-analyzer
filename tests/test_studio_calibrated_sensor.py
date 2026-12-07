"""Native film roots use measured gimbal transport at a rotated object pose."""
from types import SimpleNamespace

import numpy as np

from camera_designer.studio_calibrated_sensor import map_native_sensor_roots


def test_supported_native_root_maps_through_rotated_shell_and_uncovered_roots_remain_exact():
    rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    center = np.array([2., 3., 4.])
    local_origins = np.array([[0., 0., -2.], [0., 2., -2.], [0., 0., -2.]])
    local_dirs = np.tile([0., 0., 1.], (3, 1))
    sampled = {
        "origins": center + local_origins @ rotation.T,
        "directions": local_dirs @ rotation.T,
        "film_yz": np.array([[.01, -.02], [.03, .04], [-.05, .06]]),
        "amplitudes": np.array([[1.+0j, 0j, 0j], [0j, 1.+0j, 0j],
                                [0j, 0j, 1.+0j]]),
        "pixels": np.array([1, 2, 3], np.int32),
        "tags": np.array([11, 12, 13], np.uint64),
    }

    class Kernel:
        lookup = SimpleNamespace(boundary_radius_m=1.)

        def map_camera_rays(self, origins, directions, frequencies):
            assert origins.shape == (2, 3)
            np.testing.assert_allclose(origins, local_origins[[0, 2]])
            np.testing.assert_allclose(directions, local_dirs[[0, 2]])
            return {"offsets": np.array([0, 1, 1]),
                    "entrance_point_local_m": np.array([[0., 0., -1.], [0., 0., -1.]]),
                    "exit_point_local_m": np.array([[0., 0., 1.]]),
                    "exit_direction_local": np.array([[0., 0., 1.]]),
                    "complex_transfer": np.array([.8+.1j]),
                    "sample_weight": np.array([.5]),
                    "optical_path_delta_m": np.array([2.2])}

    result = map_native_sensor_roots(sampled, Kernel(), center_m=center,
                                     object_rotation=rotation,
                                     wavelengths_um=[.65, .55, .45])
    assert result["coverage"] == {"sensor_roots": 3, "shell_hits": 2,
                                  "mapped_roots": 1, "mapped_branches": 1,
                                  "exact_fallback_roots": 2}
    np.testing.assert_array_equal(result["pixels"], [2, 3, 1])
    np.testing.assert_array_equal(result["tags"], [12, 13, 11])
    np.testing.assert_allclose(result["origins"][:2], sampled["origins"][[1, 2]])
    np.testing.assert_allclose(result["directions"][2], [1., 0., 0.])
    np.testing.assert_allclose(result["origins"][2], center + np.array([1.00001, 0., 0.]))
    np.testing.assert_allclose(result["amplitudes"][2], [.4+.05j, 0j, 0j])
    np.testing.assert_allclose(result["film_yz"][2], sampled["film_yz"][0])
    np.testing.assert_allclose(result["initial_path_len_m"], [0., 0., 3.2])
