"""Native T5 single scattering for the existing GPU live sensor.

The GPU sensor owns surface radiance and its finite history. This pass uses the
same prepared Studio scene, authored T5 medium, and native camera path tracer
to provide only the disjoint single-scattering film contribution. A canceled
pose can never publish into the next pose's image.
"""
from __future__ import annotations

import json
import math
import threading

import numpy as np

from .studio_t5_scene import render_native_t5_sensor


def native_camera_window(camera, width, height):
    """Trace the square T5 film cone, then crop to the live sensor's aspect."""
    if not (isinstance(width, int) and isinstance(height, int)
            and 1 <= width <= 512 and 1 <= height <= 512):
        raise ValueError('native live scattering needs bounded sensor dimensions')
    if camera.get('lens_projection', 'rectilinear') != 'rectilinear' or (
            camera.get('optical_mode', 'analytical') != 'analytical'):
        raise ValueError('native live scattering requires the rectilinear analytical camera')
    fov = float(camera['fov_degrees'])
    if not math.isfinite(fov) or not 0 < fov < 170:
        raise ValueError('native live scattering needs a finite camera field of view')
    size = max(width, height)
    traced_camera = dict(camera)
    if width > height:
        traced_camera['fov_degrees'] = math.degrees(
            2 * math.atan(width / height * math.tan(math.radians(fov) / 2)))
    return traced_camera, size


def crop_native_film(image, width, height):
    image = np.asarray(image, np.float32)
    size = max(width, height)
    if image.shape != (size, size, 3) or not np.isfinite(image).all():
        raise ValueError('native T5 scattering did not return its square film')
    top = (size - height) // 2
    left = (size - width) // 2
    return np.ascontiguousarray(image[top:top + height, left:left + width])


class NativeLiveScattering:
    def __init__(self, *, scene_provider, wavelengths, medium, kernel_radius_m,
                 film_response, max_bounces, width, height, placed_lenses=(),
                 placed_prisms=(), aperture_graph=None, seed=42,
                 render=render_native_t5_sensor):
        if medium is None:
            raise ValueError('native live scattering needs an authored medium')
        self.scene_provider = scene_provider
        self.wavelengths = wavelengths
        self.medium = medium
        self.kernel_radius_m = kernel_radius_m
        self.film_response = film_response
        self.max_bounces = max_bounces
        self.width, self.height = width, height
        self.placed_lenses, self.placed_prisms = placed_lenses, placed_prisms
        self.aperture_graph, self.seed, self.render = aperture_graph, seed, render
        self._lock = threading.Lock()
        self._thread = None
        self._cancel = None
        self._pending = None
        self._key = None
        self._image = None
        self._receipt = None
        self._error = None
        self._closed = False

    def request(self, camera):
        traced_camera, size = native_camera_window(camera, self.width, self.height)
        key = json.dumps(camera, sort_keys=True, separators=(',', ':'))
        with self._lock:
            if self._closed or key == self._key:
                return
            self._key = key
            self._image = self._receipt = self._error = None
            if self._cancel is not None:
                self._cancel.set()
            self._pending = (key, traced_camera, size, *self.scene_provider())
        self._launch()

    def _launch(self):
        with self._lock:
            if self._closed or self._pending is None or (
                    self._thread is not None and self._thread.is_alive()):
                return
            pending, self._pending = self._pending, None
            cancel = threading.Event()
            self._cancel = cancel
            self._thread = threading.Thread(target=self._trace,
                                            args=(pending, cancel), daemon=True)
            self._thread.start()

    def _trace(self, pending, cancel):
        key, camera, size, scene, spheres = pending
        try:
            _, receipt, scatter = self.render(
                scene, self.wavelengths, spheres, scene[7],
                placed_lenses=self.placed_lenses,
                placed_prisms=self.placed_prisms,
                aperture_graph=self.aperture_graph,
                camera=camera, sensor_resolution=size,
                film_response=self.film_response, max_bounces=self.max_bounces,
                exposure_weight=1., seed=self.seed,
                participating_medium=self.medium,
                scatter_kernel_radius_m=self.kernel_radius_m,
                return_scatter=True, cancel_requested=cancel.is_set)
            image = crop_native_film(scatter, self.width, self.height)
            image.setflags(write=False)
            with self._lock:
                if not self._closed and key == self._key and not cancel.is_set():
                    self._image, self._receipt = image, receipt
        except InterruptedError:
            pass
        except Exception as error:
            with self._lock:
                if not self._closed and key == self._key and not cancel.is_set():
                    self._error = error

    def poll(self):
        self._launch()
        with self._lock:
            error, image, receipt = self._error, self._image, self._receipt
            state = 'ready' if image is not None else 'tracing'
        if error is not None:
            raise RuntimeError(f'native live air scattering failed: {error}') from error
        return image, {'state': state, **(receipt or {})}

    def close(self):
        with self._lock:
            self._closed = True
            self._pending = None
            if self._cancel is not None:
                self._cancel.set()
