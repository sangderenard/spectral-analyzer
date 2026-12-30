"""Finite exterior pieces of the native T1 light and camera ray history.

The native record is authoritative about direction, amplitude and medium.
This module only clips that history to a declared participating-medium box;
it does not create optical energy or perform an in-scattering estimate.
"""
from __future__ import annotations

import math
import numpy as np

from .studio_volume_extinction import ParticipatingMedium


class BeamIndex:
    """Spatial candidate index; exact segment chords remain the estimator."""

    def __init__(self, segments, kernel_radius_m):
        from scipy.spatial import cKDTree
        radius = float(kernel_radius_m)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError('beam index needs positive estimator bandwidth')
        self.segments = list(segments)
        self.kernel_radius_m = radius
        self.bands = len(self.segments[0]['amplitude']) if self.segments else 0
        centers, owners = [], []
        for index, segment in enumerate(self.segments):
            start = np.asarray(segment['start_m'], np.float64)
            end = np.asarray(segment['end_m'], np.float64)
            if start.shape != (3,) or end.shape != (3,) or not np.isfinite([*start, *end]).all():
                raise ValueError('beam index needs finite world segments')
            length = float(np.linalg.norm(end-start))
            if length == 0:
                continue
            count = max(1, math.ceil(length/(2*radius)))
            if len(centers) + count > 2_000_000:
                raise ValueError('beam index exceeds two million segment samples')
            centers.extend(start + ((i+.5)/count)*(end-start) for i in range(count))
            owners.extend([index]*count)
        self._owners = np.asarray(owners, np.int32)
        self._tree = cKDTree(np.asarray(centers).reshape(-1, 3)) if centers else None
        self._query_radius = 2*radius

    def __len__(self):
        return len(self.segments)

    def candidates(self, point):
        if self._tree is None:
            return []
        indices = self._tree.query_ball_point(point, self._query_radius)
        return [self.segments[int(i)] for i in np.unique(self._owners[indices])]


def _clip(origin, direction, low, high, limit):
    near, far = 0., float(limit)
    for axis in range(3):
        step = float(direction[axis])
        if step == 0.:
            if not low[axis] <= origin[axis] <= high[axis]:
                return None
            continue
        a = (low[axis] - origin[axis]) / step
        b = (high[axis] - origin[axis]) / step
        near = max(near, min(a, b))
        far = min(far, max(a, b))
        if far <= near:
            return None
    return near, far


def clip_rays(origins, directions, low, high, limits):
    """`_clip` for a batch: (near, far, inside), with near and far in units of each direction."""
    origins, directions = np.asarray(origins, np.float64), np.asarray(directions, np.float64)
    still = directions == 0.
    step = np.where(still, 1., directions)
    a, b = (low - origins) / step, (high - origins) / step
    near = np.maximum(0., np.where(still, -np.inf, np.minimum(a, b)).max(axis=1))
    far = np.minimum(limits, np.where(still, np.inf, np.maximum(a, b)).min(axis=1))
    between = (~still | ((low <= origins) & (origins <= high))).all(axis=1)
    return near, far, between & (far > near)


def exterior_history_segments(records, medium: ParticipatingMedium, *,
                              native_field_applied=False):
    """Clip actual STRIKE and MISS records to the medium's world AABB.

    Returns one row per nonzero exterior piece. ``amplitude`` is the complex
    native record value, at the hit for STRIKE and at the exit origin for
    MISS; it is deliberately not relabelled as radiance or power.
    """
    if not isinstance(medium, ParticipatingMedium):
        raise TypeError('ray history needs an authored ParticipatingMedium')
    keys = ('kind', 'seg_start', 'pos', 'dir', 'segment_medium_mat_idx',
            'amp_re', 'amp_im', 'color_flag', 'sensor_origin_y', 'sensor_origin_z')
    if not isinstance(records, dict) or any(key not in records for key in keys):
        raise ValueError('native ray history is missing segment, medium or amplitude columns')
    kind = np.asarray(records['kind'])
    count = len(kind)
    start = np.asarray(records['seg_start'], np.float64)
    end = np.asarray(records['pos'], np.float64)
    direction = np.asarray(records['dir'], np.float64)
    owner = np.asarray(records['segment_medium_mat_idx'])
    real = np.asarray(records['amp_re'], np.float64)
    imag = np.asarray(records['amp_im'], np.float64)
    side = np.asarray(records['color_flag'])
    sy, sz = (np.asarray(records[key], np.float64)
              for key in ('sensor_origin_y', 'sensor_origin_z'))
    if (kind.shape != (count,) or start.shape != (count, 3) or end.shape != (count, 3)
            or direction.shape != (count, 3) or owner.shape != (count,)
            or real.ndim != 2 or real.shape[0] != count or imag.shape != real.shape
            or side.shape != (count,) or sy.shape != (count,) or sz.shape != (count,)
            or not all(np.isfinite(row).all() for row in (start, end, direction, real, imag, sy, sz))):
        raise ValueError('native ray history columns have invalid shapes or nonfinite values')
    low, high = np.asarray(medium.extinction.bounds_m, np.float64)
    pieces = []
    for i in range(count):
        if owner[i] != -1 or kind[i] not in (0, 2):
            continue
        if not np.any(real[i] != 0) and not np.any(imag[i] != 0):
            continue
        origin = start[i]
        if kind[i] == 0:
            ray = end[i] - origin
            if np.linalg.norm(ray) <= 0:
                continue
            clipped = _clip(origin, ray, low, high, 1.)
        else:
            ray = direction[i]
            if not math.isclose(float(np.linalg.norm(ray)), 1., rel_tol=1e-4, abs_tol=1e-5):
                raise ValueError('native MISS direction is not a unit ray')
            clipped = _clip(origin, ray, low, high, math.inf)
        if clipped is None:
            continue
        first, last = clipped
        amplitude = real[i] + 1j * imag[i]
        if kind[i] == 0 and native_field_applied:
            # A STRIKE's native beta is at the hit, after this segment's
            # authored Beer attenuation. Recover its segment-entry beta so
            # the scattering estimator can attenuate to each sample once.
            amplitude = amplitude * math.exp(
                medium.extinction.optical_depth(origin, end[i]))
        pieces.append(dict(record_index=i, kind=int(kind[i]),
                           start_m=(origin + first * ray).tolist(),
                           end_m=(origin + last * ray).tolist(),
                           direction=(ray / np.linalg.norm(ray)).tolist(),
                           amplitude=amplitude.tolist(),
                           amplitude_at='hit' if kind[i] == 0 else 'exit_origin',
                           side=int(side[i] & 1),
                           sensor_origin_y=float(sy[i]), sensor_origin_z=float(sz[i])))
    return pieces


def single_scatter_at(point_m, direction_to_camera, light_segments, medium,
                      *, kernel_radius_m):
    """Native light-beam density estimate of single-scattered spectral light.

    A normalized spherical kernel integrates each *traced* light segment's
    overlap with a ball around the camera path point. The kernel radius is
    estimator bandwidth in metres, not aerosol particle size or beam diameter.
    The caller integrates this value along a traced camera segment.
    """
    if not isinstance(medium, ParticipatingMedium):
        raise TypeError('single scattering needs an authored medium')
    radius = float(kernel_radius_m)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('single-scatter kernel radius must be positive metres')
    point = np.asarray(point_m, np.float64)
    view = np.asarray(direction_to_camera, np.float64)
    if (point.shape != (3,) or view.shape != (3,) or not np.isfinite(point).all()
            or not np.isfinite(view).all() or not math.isclose(float(np.linalg.norm(view)), 1., rel_tol=1e-5)):
        raise ValueError('single-scatter point and view direction are invalid')
    if not light_segments:
        return np.zeros(0, np.float64)
    if (isinstance(light_segments, BeamIndex)
            and light_segments.kernel_radius_m != radius):
        raise ValueError('beam index and scattering kernel radii differ')
    bands = light_segments.bands if isinstance(light_segments, BeamIndex) else len(light_segments[0]['amplitude'])
    result = np.zeros(bands, np.float64)
    sigma_s = medium.extinction.coefficient_at(point) * medium.single_scattering_albedo
    if sigma_s == 0:
        return result
    kernel = 3. / (4. * math.pi * radius**3)
    candidates = (light_segments.candidates(point) if isinstance(light_segments, BeamIndex)
                  else light_segments)
    for segment in candidates:
        if segment['side'] != 0:
            raise ValueError('single-scatter light input contains a camera path')
        p0 = np.asarray(segment['start_m'], np.float64)
        p1 = np.asarray(segment['end_m'], np.float64)
        delta = p1 - p0
        length = float(np.linalg.norm(delta))
        if length <= 0:
            continue
        direction = delta / length
        along = float(np.dot(point - p0, direction))
        perp2 = float(np.dot(point - p0, point - p0) - along**2)
        if perp2 >= radius**2:
            continue
        half = math.sqrt(max(0., radius**2 - max(0., perp2)))
        begin = max(0., along - half)
        end = min(length, along + half)
        if end <= begin:
            continue
        amplitude = np.asarray(segment['amplitude'], np.complex128)
        if amplitude.shape != (bands,) or not np.isfinite(amplitude).all():
            raise ValueError('light segment amplitude is not finite fixed-band transport')
        middle = p0 + .5 * (begin + end) * direction
        attenuation = medium.extinction.transmittance(p0, middle)
        result += (np.abs(amplitude) * (end - begin) * kernel * attenuation
                   * sigma_s * medium.phase(float(np.clip(np.dot(direction, view), -1., 1.))))
    return result


def single_scatter_along_camera_segment(camera_segment, light_segments, medium,
                                        *, kernel_radius_m):
    """Integrate one T1 camera path piece through the authored medium."""
    if not math.isfinite(kernel_radius_m) or kernel_radius_m <= 0:
        raise ValueError('single-scatter kernel radius must be positive metres')
    if camera_segment['side'] != 1:
        raise ValueError('single-scatter camera input is not a camera path')
    start = np.asarray(camera_segment['start_m'], np.float64)
    end = np.asarray(camera_segment['end_m'], np.float64)
    delta = end - start
    length = float(np.linalg.norm(delta))
    bands = len(camera_segment['amplitude'])
    result = np.zeros(bands, np.float64)
    if length == 0 or not light_segments or medium.single_scattering_albedo == 0:
        return result
    direction = delta / length
    steps = max(1, math.ceil(length / (kernel_radius_m * .5)))
    step = length / steps
    beta = np.abs(np.asarray(camera_segment['amplitude'], np.complex128))
    if beta.shape != (bands,) or not np.isfinite(beta).all():
        raise ValueError('camera segment amplitude is not finite fixed-band transport')
    for i in range(steps):
        point = start + (i + .5) * step * direction
        light = single_scatter_at(point, -direction, light_segments, medium,
                                  kernel_radius_m=kernel_radius_m)
        if light.shape != result.shape:
            raise ValueError('light and camera paths have different spectral lanes')
        result += beta * light * medium.extinction.transmittance(start, point) * step
    return result


def single_scatter_sensor_image(camera_segments, light_segments, medium,
                                film_weights, *, resolution, sensor_half_width_m,
                                sensor_half_height_m, kernel_radius_m):
    """Splat one-scatter transport with T5's normalized 2x2 sensor tent.

    ``film_weights`` is the installed observer's fixed-band RGB response.
    The returned orientation is the Studio photo's (down, right, RGB).
    """
    weights = np.asarray(film_weights, np.float64)
    if (type(resolution) is not int or not 1 <= resolution <= 4096
            or not math.isfinite(sensor_half_width_m) or sensor_half_width_m <= 0
            or not math.isfinite(sensor_half_height_m) or sensor_half_height_m <= 0
            or weights.ndim != 2 or weights.shape[1] != 3 or not np.isfinite(weights).all()
            or np.any(weights < 0)):
        raise ValueError('single-scatter sensor needs finite fixed-band film geometry')
    image = np.zeros((resolution, resolution, 3), np.float64)
    indexed = (light_segments if isinstance(light_segments, BeamIndex)
               else BeamIndex(light_segments, kernel_radius_m))
    for camera in camera_segments:
        spectrum = single_scatter_along_camera_segment(camera, indexed, medium,
                                                       kernel_radius_m=kernel_radius_m)
        if spectrum.shape != (len(weights),):
            raise ValueError('single-scatter film and path bands differ')
        rgb = spectrum @ weights
        if not np.any(rgb > 0):
            continue
        fy = ((camera['sensor_origin_y'] + sensor_half_width_m)
              * resolution / (2 * sensor_half_width_m) - .5)
        fz = ((camera['sensor_origin_z'] + sensor_half_height_m)
              * resolution / (2 * sensor_half_height_m) - .5)
        y0, z0 = math.floor(fy), math.floor(fz)
        targets = []
        for dy in (0, 1):
            for dz in (0, 1):
                y, z = y0 + dy, z0 + dz
                if 0 <= y < resolution and 0 <= z < resolution:
                    weight = max(0., 1. - abs(y-fy)) * max(0., 1. - abs(z-fz))
                    if weight > 0:
                        targets.append((y, z, weight))
        total = sum(weight for _, _, weight in targets)
        if total > 0:
            for y, z, weight in targets:
                image[y, z] += rgb * weight / total
    return image.transpose(1, 0, 2).astype(np.float32)


def native_single_scatter_sensor_image(camera_segments, light_segments, medium,
                                       film_weights, *, resolution,
                                       sensor_half_width_m, sensor_half_height_m,
                                       kernel_radius_m):
    """Compiled form of the reference estimator for a native T5 photo slice."""
    weights = np.asarray(film_weights, np.float64)
    if weights.ndim != 2 or weights.shape[1] != 3:
        raise ValueError('fixed-band film response must be (bands,3)')
    bands = len(weights)

    def pack(segments):
        geometry = np.asarray([[*row['start_m'], *row['end_m']]
                               for row in segments], np.float64).reshape(-1, 6)
        beta = np.asarray([np.abs(row['amplitude']) for row in segments],
                          np.float64).reshape(-1, bands)
        return geometry, beta

    lights, light_beta = pack(light_segments)
    cameras, camera_beta = pack(camera_segments)
    sensor = np.asarray([[row['sensor_origin_y'], row['sensor_origin_z']]
                         for row in camera_segments], np.float64).reshape(-1, 2)
    return native_single_scatter_packed((lights, light_beta, cameras,
        camera_beta, sensor), medium, weights, resolution=resolution,
        sensor_half_width_m=sensor_half_width_m,
        sensor_half_height_m=sensor_half_height_m,
        kernel_radius_m=kernel_radius_m)


def pack_exterior_history(records, medium, bands, *, native_field_applied=False):
    """Bound one native drain chunk, then keep only compact numeric columns."""
    pieces = exterior_history_segments(
        records, medium, native_field_applied=native_field_applied)
    def pack(side):
        rows = [row for row in pieces if row['side'] == side]
        geom = np.asarray([[*row['start_m'], *row['end_m']] for row in rows],
                          np.float64).reshape(-1, 6)
        beta = np.asarray([np.abs(row['amplitude']) for row in rows],
                          np.float64).reshape(-1, bands)
        return rows, geom, beta
    light, lg, lb = pack(0)
    camera, cg, cb = pack(1)
    sensor = np.asarray([[row['sensor_origin_y'], row['sensor_origin_z']]
                         for row in camera], np.float64).reshape(-1, 2)
    return lg, lb, cg, cb, sensor


def native_single_scatter_packed(packed, medium, film_weights, *, resolution,
                                 sensor_half_width_m, sensor_half_height_m,
                                 kernel_radius_m):
    import _spectral_kernels as native
    lights, light_beta, cameras, camera_beta, sensor = packed
    return native.studio_beam_scatter_image(
        lights, light_beta, cameras, camera_beta, sensor,
        medium.extinction.sigma_t_m_inv, medium.extinction.bounds_m, film_weights,
        medium.single_scattering_albedo, medium.asymmetry_g, kernel_radius_m,
        resolution, sensor_half_width_m, sensor_half_height_m)
