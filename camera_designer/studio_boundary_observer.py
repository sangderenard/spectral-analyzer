"""Passive object-boundary observations from completed native T5 segments.

The sphere is not inserted into the tracer scene. Intersections therefore
cannot redirect, absorb, or terminate photons. These crossings remain
unpaired evidence until native child branch lineage is exposed.
"""
from __future__ import annotations

import numpy as np


def object_boundary(vertices, *, scale_m, center_m, rotation=None):
    """A reproducible enclosing sphere for the saved object in its gimbal pose."""
    mesh = np.asarray(vertices, np.float64)
    center = np.asarray(center_m, np.float64)
    frame = np.eye(3) if rotation is None else np.asarray(rotation, np.float64)
    if (mesh.ndim != 3 or mesh.shape[1:] != (3, 3) or not len(mesh)
            or not np.isfinite(mesh).all() or center.shape != (3,)
            or not np.isfinite(center).all() or frame.shape != (3, 3)
            or not np.isfinite(frame).all() or not np.isfinite(scale_m)
            or not 0 < scale_m <= 1):
        raise ValueError("passive boundary needs finite saved object geometry and pose")
    if not np.allclose(frame.T @ frame, np.eye(3), atol=1e-5):
        raise ValueError("passive boundary rotation must be rigid")
    extent = float(np.max(np.linalg.norm(mesh.reshape(-1, 3) @ frame.T * scale_m, axis=1)))
    if extent <= 0:
        raise ValueError("passive boundary needs a nonzero object extent")
    # T3 advances child origins by 0.2 mm when no Studio regions are authored.
    # Observe beyond that native skip so an outgoing child can cross the shell.
    padding = max(3e-4, extent * .01)
    return {"kind": "passive-sphere-observer-v1",
            "center_m": center.tolist(), "radius_m": extent + padding,
            "padding_m": padding, "object_rotation": frame.tolist(),
            "coverage": "unpaired native crossings; metal occlusion not classified"}


class PassiveSphereObserver:
    def __init__(self, boundary):
        if not isinstance(boundary, dict) or boundary.get("kind") != "passive-sphere-observer-v1":
            raise ValueError("unknown passive object boundary")
        self.center = np.asarray(boundary.get("center_m"), np.float64)
        self.radius = float(boundary.get("radius_m", float("nan")))
        if (self.center.shape != (3,) or not np.isfinite(self.center).all()
                or not np.isfinite(self.radius) or self.radius <= 0):
            raise ValueError("invalid passive object boundary")

    def crossings(self, records, record_offset=0):
        """Return exact line/sphere crossings of native segment endpoints.

        MISS records carry an unbounded outgoing direction. Other records
        terminate at pos. This records geometry only: native amplitude is at
        the segment endpoint, not at the observation sphere.
        """
        start = np.asarray(records["seg_start"], np.float64)
        end = np.asarray(records["pos"], np.float64)
        raw_dir = np.asarray(records["dir"], np.float64)
        kind = np.asarray(records["kind"], np.uint8)
        n = len(kind)
        if start.shape != (n, 3) or end.shape != (n, 3) or raw_dir.shape != (n, 3):
            raise ValueError("native segment columns have inconsistent shape")
        miss = kind == 2
        delta = end - start
        segment_len = np.linalg.norm(delta, axis=1)
        raw_len = np.linalg.norm(raw_dir, axis=1)
        unit = np.zeros_like(start)
        finite = (~miss) & np.isfinite(segment_len) & (segment_len > 1e-12)
        unbounded = miss & np.isfinite(raw_len) & (raw_len > 1e-12)
        unit[finite] = delta[finite] / segment_len[finite, None]
        unit[unbounded] = raw_dir[unbounded] / raw_len[unbounded, None]
        relative = start - self.center
        half_b = np.sum(relative * unit, axis=1)
        c = np.sum(relative * relative, axis=1) - self.radius ** 2
        disc = half_b ** 2 - c
        # TERMINAL duplicates an already reported segment. FIELD joins a
        # wave entry to an exit but is not a geometrical ray through the
        # T4 interior. A field crossing the shell means the enclosing
        # boundary is too small to observe its transport honestly.
        field_line = finite & (kind == 3) & np.isfinite(disc) & (disc > 0)
        field_roots = -half_b - np.sqrt(np.maximum(disc, 0)), -half_b + np.sqrt(np.maximum(disc, 0))
        if any(np.any(field_line & (root > 1e-7) & (root <= segment_len + 1e-7))
               for root in field_roots):
            raise ValueError("T4 field crosses the passive shell; enlarge the object boundary")
        eligible = (finite | unbounded) & (kind != 1) & (kind != 3) & np.isfinite(disc) & (disc > 0)
        threshold = max(1e-7, self.radius * 1e-6)
        indices = []
        distances = []
        orientations = []
        for sign in (-1., 1.):
            distance = -half_b + sign * np.sqrt(np.maximum(disc, 0))
            selected = np.flatnonzero(eligible & (distance > threshold) &
                                     (unbounded | (distance <= segment_len + threshold)))
            indices.extend(selected.tolist())
            distances.extend(distance[selected].tolist())
            orientations.extend(([1] if sign > 0 else [-1]) * len(selected))
        order = np.lexsort((distances, indices))
        index = np.asarray(indices, np.int64)[order]
        t = np.asarray(distances, np.float64)[order]
        outward = np.asarray(orientations, np.int8)[order]
        point = start[index] + unit[index] * t[:, None]
        normal = (point - self.center) / self.radius
        return {
            "record_index": index.astype(np.uint64) + np.uint64(record_offset),
            "tag": np.asarray(records["tag"], np.uint64)[index],
            "path_id": np.asarray(records["path_id"], np.uint64)[index],
            "parent_path_id": np.asarray(records["parent_path_id"], np.uint64)[index],
            "src_id": np.asarray(records["src_id"], np.int32)[index],
            "bounce": np.asarray(records["bounce"], np.int32)[index],
            "kind": kind[index],
            "orientation": outward,
            "distance_from_seg_start_m": t,
            "point_m": point,
            "direction": unit[index],
            "normal": normal,
            "segment_medium_mat_idx": np.asarray(
                records["segment_medium_mat_idx"], np.int32)[index],
        }
