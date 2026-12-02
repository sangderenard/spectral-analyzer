"""Scanned lens transform: a thick lens's distortion curve, read from its own chief rays.

A traced ``CompoundLens`` is the truth. This module scans it and keeps what an
abstract lens needs: for each film radius r, the field angle theta of the chief
ray that lands there (the ray through the centre of the physical aperture
stop), and where that ray crosses the axis in scene space (the entrance pupil,
which walks with field angle in a real lens). Nothing is fitted: every sample
is one traced ray, and samples are added where linear interpolation between
traced neighbours would miss a traced midpoint by more than the tolerance.

Conventions follow ``CompoundLens``: the optical axis is +X from scene to film,
the film is a plane at ``film_x`` behind the last element, and the scene lies
toward -X. The lens is rotationally symmetric, so one meridian is enough.

The result is independent of any renderer. ``uniform_table`` resamples it at
evenly spaced film radii for a shader lookup; ``field_angle`` and
``film_radius`` map in either direction inside the image circle and refuse
outside it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .compound_optics import ApertureStop, CompoundLens, TerminationReason

__all__ = ["ScannedLensTransform", "chief_ray", "scan_lens_transform"]


def _stop(lens: CompoundLens) -> ApertureStop:
    stops = [element for element in lens.elements if isinstance(element, ApertureStop)]
    if len(stops) != 1:
        raise ValueError("a scanned lens transform needs exactly one physical aperture stop")
    return stops[0]


def _stop_index(lens: CompoundLens, stop: ApertureStop) -> int:
    """Position of the stop among the elements a backward (film to scene) ray meets."""
    # The backward path holds reversed copies; match the stop by its original element index.
    original = next(i for i, element in enumerate(lens.elements) if element is stop)
    for index, (source, _element) in enumerate(lens._trace_sequence_indexed(-1.0)):
        if source == original:
            return index
    raise ValueError("the aperture stop is not on the backward trace path")


def chief_ray(lens: CompoundLens, film_x: float, film_radius_m: float, *,
              stop: ApertureStop | None = None, stop_index: int | None = None,
              iterations: int = 24, tolerance_m: float = 1e-12):
    """The chief ray landing at ``film_radius_m``: (field angle in radians, axis crossing x) or None.

    The ray is traced backward from the film point, aimed so that it crosses
    the stop plane on the axis (secant iteration on its launch slope). None
    means no ray from that film point passes the whole lens through the stop
    centre: the point lies outside the lens's image circle.
    """
    stop = stop or _stop(lens)
    index = _stop_index(lens, stop) if stop_index is None else stop_index
    r = float(film_radius_m)
    span = float(film_x) - float(stop.x_pos)
    if not span > 0:
        raise ValueError("the film must lie behind the aperture stop")
    origin = np.array([float(film_x), r, 0.0])

    def miss(slope):
        result = lens.trace(origin, np.array([-1.0, slope, 0.0]))
        if len(result.intercepts) <= index:
            return None, result
        return float(result.intercepts[index][1]), result

    if r == 0.0:
        result = lens.trace(origin, np.array([-1.0, 0.0, 0.0]))
        if result.reason is not TerminationReason.PASSED:
            return None
        return 0.0, math.nan
    s0 = -r / span
    s1 = s0 * (1 + 1e-3)
    m0, _ = miss(s0)
    m1, result = miss(s1)
    if m0 is None or m1 is None:
        return None
    for _ in range(iterations):
        if abs(m1) <= tolerance_m:
            break
        if m1 == m0:
            return None
        s0, s1, m0 = s1, s1 - m1 * (s1 - s0) / (m1 - m0), m1
        m1, result = miss(s1)
        if m1 is None:
            return None
    else:
        return None
    if abs(m1) > tolerance_m * 1e3 or result.reason is not TerminationReason.PASSED:
        return None
    d = result.direction
    theta = math.atan2(math.hypot(d[1], d[2]), -d[0])
    # Where the scene-side chief ray, extended backward into the lens, meets the axis.
    o = result.origin
    pupil_x = float(o[0] - o[1] * d[0] / d[1]) if abs(d[1]) > 1e-15 else math.nan
    return theta, pupil_x


@dataclass(frozen=True)
class ScannedLensTransform:
    """A lens's chief-ray mapping between film radius and scene field angle."""

    film_radius_m: np.ndarray      # increasing, starting at 0
    field_angle_rad: np.ndarray    # chief-ray angle from the axis, increasing with radius
    pupil_x_m: np.ndarray          # chief ray's axis crossing in scene space (nan on axis)
    film_x_m: float
    image_circle_radius_m: float   # largest film radius with a chief ray
    limited_by: str                # "requested", "vignetted" or "folded"
    tolerance_rad: float

    def _inside(self, r):
        r = np.asarray(r, np.float64)
        if np.any(~np.isfinite(r)) or np.any(r < 0) or np.any(r > self.image_circle_radius_m * (1 + 1e-12)):
            raise ValueError(f"film radius outside the scanned image circle of "
                             f"{self.image_circle_radius_m * 1000:.4f} mm")
        return r

    def field_angle(self, film_radius_m):
        """Chief-ray field angle (radians) for film radii inside the image circle."""
        return np.interp(self._inside(film_radius_m), self.film_radius_m, self.field_angle_rad)

    def film_radius(self, field_angle_rad):
        """Film radius (metres) of a scene field angle inside the scanned field."""
        theta = np.asarray(field_angle_rad, np.float64)
        if np.any(~np.isfinite(theta)) or np.any(theta < 0) or np.any(theta > self.field_angle_rad[-1] * (1 + 1e-12)):
            raise ValueError(f"field angle outside the scanned field of "
                             f"{math.degrees(self.field_angle_rad[-1]):.3f} degrees")
        return np.interp(theta, self.field_angle_rad, self.film_radius_m)

    def uniform_table(self, count: int = 129):
        """Field angles at ``count`` evenly spaced film radii from 0 to the image circle."""
        if type(count) is not int or count < 2:
            raise ValueError("a table needs at least two samples")
        radii = np.linspace(0.0, self.image_circle_radius_m, count)
        return radii, self.field_angle(radii)

    def as_dict(self, count: int = 129) -> dict:
        radii, angles = self.uniform_table(count)
        return {"schema": "scanned-lens-transform-v1", "film_x_m": self.film_x_m,
                "image_circle_radius_m": self.image_circle_radius_m, "limited_by": self.limited_by,
                "tolerance_rad": self.tolerance_rad, "samples": int(self.film_radius_m.size),
                "table_film_radius_m": radii.tolist(), "table_field_angle_rad": angles.tolist()}


def scan_lens_transform(lens: CompoundLens, film_x: float, max_film_radius_m: float, *,
                        tolerance_rad: float = 2e-5, initial_samples: int = 33,
                        max_samples: int = 4097) -> ScannedLensTransform:
    """Scan the chief rays from the axis to ``max_film_radius_m`` (or the image circle).

    Starts from ``initial_samples`` evenly spaced radii, finds the image circle
    by bisection where chief rays stop passing, then halves every interval
    whose traced midpoint differs from the linear interpolation by more than
    ``tolerance_rad``. The curve must increase with radius; where a lens folds
    the field back, the scan ends at the fold.
    """
    r_max = float(max_film_radius_m)
    if not math.isfinite(r_max) or r_max <= 0:
        raise ValueError("the scanned film radius must be positive and finite")
    stop = _stop(lens)
    index = _stop_index(lens, stop)
    trace = lambda r: chief_ray(lens, film_x, r, stop=stop, stop_index=index)
    if trace(0.0) is None:
        raise ValueError("no chief ray passes the lens on its axis")
    samples = {0.0: (0.0, math.nan)}
    limited_by, edge = "requested", r_max
    for r in np.linspace(0.0, r_max, int(initial_samples))[1:]:
        value = trace(float(r))
        if value is None:
            # Bisect between the last passing radius and this one.
            low, high = max(samples), float(r)
            while high - low > 1e-9:
                mid = .5 * (low + high)
                found = trace(mid)
                if found is None:
                    high = mid
                else:
                    samples[mid] = found
                    low = mid
            limited_by, edge = "vignetted", low
            break
        samples[float(r)] = value
    # Refine where a straight line between traced neighbours misses a traced midpoint.
    changed = True
    while changed and len(samples) < max_samples:
        changed = False
        radii = sorted(samples)
        for a, b in zip(radii, radii[1:]):
            if len(samples) >= max_samples:
                break
            mid = .5 * (a + b)
            if mid in samples or b - a < 1e-9:
                continue
            value = trace(mid)
            if value is None:
                continue
            predicted = .5 * (samples[a][0] + samples[b][0])
            if abs(value[0] - predicted) > tolerance_rad:
                samples[mid] = value
                changed = True
    radii = np.array(sorted(samples))
    angles = np.array([samples[r][0] for r in radii])
    pupils = np.array([samples[r][1] for r in radii])
    folds = np.nonzero(np.diff(angles) <= 0)[0]
    if folds.size:
        stop_at = int(folds[0]) + 1
        radii, angles, pupils = radii[:stop_at], angles[:stop_at], pupils[:stop_at]
        limited_by, edge = "folded", float(radii[-1])
    if radii.size < 2:
        raise ValueError("the lens passes no chief ray off its axis")
    return ScannedLensTransform(radii, angles, pupils, float(film_x), float(min(edge, radii[-1])),
                                limited_by, float(tolerance_rad))
