import math
import threading
import time

import numpy as np
import pytest

from camera_designer.studio_live_scattering import (
    NativeLiveScattering, crop_native_film, native_camera_window)


def test_rectangular_live_sensor_crops_the_same_native_film_cone():
    camera = {'eye_m': [0, 0, 0], 'target_m': [0, 0, 1],
              'fov_degrees': 40., 'optical_mode': 'analytical'}
    traced, size = native_camera_window(camera, 8, 4)
    assert size == 8
    assert math.tan(math.radians(traced['fov_degrees']) / 2) * 4 / 8 == pytest.approx(
        math.tan(math.radians(camera['fov_degrees']) / 2))
    film = np.arange(8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3)
    np.testing.assert_array_equal(crop_native_film(film, 8, 4), film[2:6])
    np.testing.assert_array_equal(crop_native_film(film, 4, 8), film[:, 2:6])


def test_superseded_native_pose_cannot_reach_live_sensor():
    first = threading.Event()
    release = threading.Event()
    roots = np.zeros((1, 12), np.float32)
    scene = (None, None, None, None, None, None, None, roots)
    def render(scene_arg, wavelengths, spheres, roots_arg, **kwargs):
        if kwargs['camera']['eye_m'][0] == 0:
            first.set()
            assert release.wait(2)
        size = kwargs['sensor_resolution']
        scatter = np.full((size, size, 3), kwargs['camera']['eye_m'][0] + 1, np.float32)
        return scatter.copy(), {'sensor_roots': 1}, scatter
    from camera_designer.studio_volume_extinction import ExtinctionGrid, ParticipatingMedium
    medium = ParticipatingMedium(ExtinctionGrid([[[.4]]], [[0, 0, 0], [1, 1, 1]]), .8, 0.)
    worker = NativeLiveScattering(
        scene_provider=lambda: (scene, None), wavelengths=[.45, .55, .65],
        medium=medium, kernel_radius_m=.04, film_response=None,
        max_bounces=2, width=8, height=4, render=render)
    camera = {'eye_m': [0, 0, 0], 'target_m': [0, 0, 1], 'fov_degrees': 40.}
    try:
        worker.request(camera)
        assert first.wait(2)
        worker.request({**camera, 'eye_m': [1, 0, 0]})
        release.set()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            image, status = worker.poll()
            if image is not None:
                break
            time.sleep(.01)
        else:
            pytest.fail('new native pose did not finish')
        assert status['state'] == 'ready'
        assert image.shape == (4, 8, 3)
        assert np.all(image == 2)
    finally:
        release.set()
        worker.close()
