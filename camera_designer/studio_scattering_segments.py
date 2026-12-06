"""Finite exterior pieces of the native T1 light and camera ray history.

The native record is authoritative about direction, amplitude and medium.
This module only clips that history to a declared participating-medium box;
it does not create optical energy or perform an in-scattering estimate.
"""
from __future__ import annotations

import math
import numpy as np

from .studio_volume_extinction import ParticipatingMedium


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


def exterior_history_segments(records, medium: ParticipatingMedium):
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
        pieces.append(dict(record_index=i, kind=int(kind[i]),
                           start_m=(origin + first * ray).tolist(),
                           end_m=(origin + last * ray).tolist(),
                           direction=(ray / np.linalg.norm(ray)).tolist(),
                           amplitude=(real[i] + 1j * imag[i]).tolist(),
                           amplitude_at='hit' if kind[i] == 0 else 'exit_origin',
                           side=int(side[i] & 1),
                           sensor_origin_y=float(sy[i]), sensor_origin_z=float(sz[i])))
    return pieces
