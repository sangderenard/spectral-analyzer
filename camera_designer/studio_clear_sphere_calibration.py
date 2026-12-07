"""Infer a clear sphere's visible index from native boundary point graphs.

The entrance and primary transmitted exit are exterior observations. Their
angular deflection determines the glass index by Snell's law. The model is
limited to a clear, concentric sphere; other gimbal objects require their own
measured branch transport, not this analytic shortcut.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .studio_transport_archive import native_boundary_graph_rows


C = 299792458.


def _index_from_boundary_points(entrance_point, entrance_direction,
                                exit_point, exit_direction, radius):
    """Invert Snell at the glass entry using both observed shell endpoints."""
    def surface(point, direction):
        half_b = float(np.dot(point, direction))
        discriminant = half_b * half_b - (float(np.dot(point, point)) - radius * radius)
        if discriminant <= 0:
            return None
        distance = -half_b - np.sqrt(discriminant)
        return point + distance * direction if distance > 0 else None

    first = surface(entrance_point, entrance_direction)
    last = surface(exit_point, -exit_direction)
    if first is None or last is None:
        return np.nan
    chord = last - first
    length = float(np.linalg.norm(chord))
    if length <= 1e-12:
        return np.nan
    internal = chord / length
    normal = first / radius
    if np.dot(internal, normal) >= 0 or np.dot(internal, last / radius) <= 0:
        return np.nan
    transmitted_sine = float(np.linalg.norm(np.cross(internal, normal)))
    if transmitted_sine <= 0:
        return np.nan
    return float(np.linalg.norm(np.cross(entrance_direction, normal)) /
                 transmitted_sine)


@dataclass(frozen=True)
class ClearSphereIndexFit:
    frequency_hz: np.ndarray
    n_real: np.ndarray
    measurements: int
    holdout_measurements: int
    holdout_index_rms: float
    holdout_exit_point_rms_m: float
    holdout_exit_angle_rms_rad: float
    object_digest: str
    sphere_radius_m: float
    boundary_radius_m: float
    source_runs: tuple[dict, ...] = ()

    @classmethod
    def from_record(cls, record):
        """Restore a saved fit for view queries with its scan identity intact."""
        if not isinstance(record, dict) or record.get("schema") != "studio-clear-sphere-index-v1":
            raise ValueError("unknown clear sphere transport record")
        frequency = np.asarray(record.get("frequency_hz"), np.float64)
        index = np.asarray(record.get("n_real"), np.float64)
        holdout = record.get("holdout")
        source_runs = record.get("source_runs")
        digest = record.get("object_digest")
        radius = float(record.get("sphere_radius_m", np.nan))
        shell = float(record.get("boundary_radius_m", np.nan))
        if (frequency.ndim != 1 or len(frequency) < 2 or index.shape != frequency.shape
                or not np.isfinite(frequency).all() or np.any(frequency <= 0)
                or np.any(np.diff(frequency) <= 0)
                or not np.isfinite(index).all() or np.any((index <= 1.) | (index >= 3.))
                or not np.isfinite([radius, shell]).all() or not 0 < radius < shell
                or not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                or not isinstance(holdout, dict) or not isinstance(source_runs, list)
                or not source_runs):
            raise ValueError("invalid clear sphere transport record")
        count = record.get("measurements")
        held = holdout.get("measurements")
        errors = [holdout.get("index_rms"), holdout.get("exit_point_rms_m"),
                  holdout.get("exit_angle_rms_rad")]
        if (type(count) is not int or type(held) is not int or not 0 < held <= count
                or any(type(value) not in (int, float) or not np.isfinite(value) or value < 0
                       for value in errors)
                or any(not isinstance(source, dict) or not source.get("run")
                       or not source.get("manifest_sha256") or not source.get("gimbal_pose")
                       for source in source_runs)):
            raise ValueError("clear sphere fit lost its measurements or scan provenance")
        return cls(frequency, index, count, held, *errors,
                   digest, radius, shell, tuple(source_runs))

    def to_record(self):
        return {"schema": "studio-clear-sphere-index-v1",
                "object_digest": self.object_digest,
                "sphere_radius_m": self.sphere_radius_m,
                "boundary_radius_m": self.boundary_radius_m,
                "frequency_hz": self.frequency_hz.tolist(),
                "n_real": self.n_real.tolist(),
                "measurements": self.measurements,
                "holdout": {"measurements": self.holdout_measurements,
                            "index_rms": self.holdout_index_rms,
                            "exit_point_rms_m": self.holdout_exit_point_rms_m,
                            "exit_angle_rms_rad": self.holdout_exit_angle_rms_rad},
                "source_runs": list(self.source_runs)}

    def index_at(self, frequency_hz):
        frequency = np.asarray(frequency_hz, np.float64)
        if np.any(~np.isfinite(frequency)) or np.any(frequency < self.frequency_hz[0]) \
                or np.any(frequency > self.frequency_hz[-1]):
            raise ValueError("wavelength is outside the calibrated sphere spectrum")
        return np.interp(frequency, self.frequency_hz, self.n_real)

    def primary_exit(self, point_local_m, direction_local, frequency_hz):
        """Batch primary transmission at the calibrated shell, in object space."""
        point = np.asarray(point_local_m, np.float64)
        direction = np.asarray(direction_local, np.float64)
        frequency = np.asarray(frequency_hz, np.float64)
        if (point.ndim != 2 or point.shape[1] != 3 or direction.shape != point.shape
                or frequency.shape != (len(point),) or not np.isfinite(point).all()
                or not np.isfinite(direction).all()
                or not np.allclose(np.linalg.norm(point, axis=1), self.boundary_radius_m,
                                   atol=1e-8)
                or not np.allclose(np.linalg.norm(direction, axis=1), 1., atol=1e-8)):
            raise ValueError("clear sphere query needs unit rays on its measured shell")
        index = self.index_at(frequency)
        radius = self.sphere_radius_m
        shell = self.boundary_radius_m
        half_b = np.sum(point * direction, axis=1)
        discriminant = half_b ** 2 - (shell ** 2 - radius ** 2)
        if np.any(discriminant <= 0):
            raise ValueError("clear sphere query misses the held glass")
        first = -half_b - np.sqrt(discriminant)
        if np.any(first <= 0):
            raise ValueError("clear sphere query is not an exterior entrance")
        hit = point + first[:, None] * direction
        normal = hit / radius
        cosine = -np.sum(direction * normal, axis=1)
        eta = 1. / index
        k = 1. - eta ** 2 * (1. - cosine ** 2)
        if np.any(k < 0):
            raise ValueError("clear sphere exterior entry cannot transmit")
        interior = eta[:, None] * direction + (eta * cosine - np.sqrt(k))[:, None] * normal
        length = -2. * np.sum(hit * interior, axis=1)
        rear_hit = hit + length[:, None] * interior
        rear_normal = rear_hit / radius
        rear_cosine = np.sum(interior * rear_normal, axis=1)
        rear_k = 1. - index ** 2 * (1. - rear_cosine ** 2)
        if np.any(rear_k < -1e-10):
            raise ValueError("primary clear sphere path has total internal reflection")
        outgoing = index[:, None] * interior + (
            np.sqrt(np.maximum(rear_k, 0.)) - index * rear_cosine)[:, None] * rear_normal
        outgoing /= np.linalg.norm(outgoing, axis=1)[:, None]
        rear_b = np.sum(rear_hit * outgoing, axis=1)
        to_shell = -rear_b + np.sqrt(rear_b ** 2 + shell ** 2 - radius ** 2)
        return rear_hit + to_shell[:, None] * outgoing, outgoing

    def view_rays(self, origin_local_m, direction_local, frequency_hz):
        """Batch camera-side rays to opposite-shell exits in object space.

        The same reciprocal Snell path serves either side of a reseated sphere.
        A ray crossing the passive shell but missing the glass continues
        straight. Unmeasured wavelengths and rays missing the shell return no
        exit; a renderer must not treat them as a calibrated object sample.
        """
        direction = np.asarray(direction_local, np.float64)
        origin = np.asarray(origin_local_m, np.float64)
        frequency = np.asarray(frequency_hz, np.float64)
        if (direction.ndim != 2 or direction.shape[1] != 3
                or origin.shape not in ((3,), direction.shape)
                or frequency.shape != (len(direction),)
                or not np.isfinite(origin).all() or not np.isfinite(direction).all()
                or not np.isfinite(frequency).all()
                or not np.allclose(np.linalg.norm(direction, axis=1), 1., atol=1e-8)):
            raise ValueError("view query needs finite unit camera rays and frequencies")
        origin = np.broadcast_to(origin, direction.shape)
        if np.any(np.linalg.norm(origin, axis=1) <= self.boundary_radius_m):
            raise ValueError("view rays must start outside the passive shell")
        shell = self.boundary_radius_m
        half = np.sum(origin * direction, axis=1)
        discriminant = half ** 2 - (np.sum(origin * origin, axis=1) - shell ** 2)
        shell_hit = (half < 0) & (discriminant > 0)
        near = -half - np.sqrt(np.maximum(discriminant, 0.))
        shell_hit &= near > 0
        spectral = (frequency >= self.frequency_hz[0]) & (frequency <= self.frequency_hz[-1])
        valid = shell_hit & spectral
        exit_point = np.full_like(direction, np.nan)
        exit_direction = np.full_like(direction, np.nan)
        glass_hit = np.zeros(len(direction), dtype=bool)
        if np.any(valid):
            indices = np.flatnonzero(valid)
            entry = origin[indices] + near[indices, None] * direction[indices]
            incoming = direction[indices]
            half_object = np.sum(entry * incoming, axis=1)
            object_discriminant = (half_object ** 2
                                   - (shell ** 2 - self.sphere_radius_m ** 2))
            through_glass = object_discriminant > 0
            glass_hit[indices[through_glass]] = True
            if np.any(through_glass):
                selected = indices[through_glass]
                point, outgoing = self.primary_exit(
                    entry[through_glass], incoming[through_glass], frequency[selected])
                exit_point[selected] = point
                exit_direction[selected] = outgoing
            if np.any(~through_glass):
                selected = indices[~through_glass]
                span = -2. * half_object[~through_glass]
                exit_point[selected] = entry[~through_glass] + span[:, None] * incoming[~through_glass]
                exit_direction[selected] = incoming[~through_glass]
        return {"valid": valid, "glass_hit": glass_hit,
                "exit_point_local_m": exit_point,
                "exit_direction_local": exit_direction}


def _linear_frequency_basis(frequency, knots):
    index = np.searchsorted(knots, frequency, side="right") - 1
    index = np.clip(index, 0, len(knots) - 2)
    fraction = (frequency - knots[index]) / (knots[index + 1] - knots[index])
    basis = np.zeros((len(frequency), len(knots)), np.float64)
    basis[np.arange(len(frequency)), index] = 1. - fraction
    basis[np.arange(len(frequency)), index + 1] = fraction
    return basis


def fit_clear_sphere_index(run_folders, *, sphere_radius_m=None, knot_wavelengths_nm):
    """Fit native-consistent piecewise frequency index, refusing missing knots.

    Runs may have different gimbal poses. The archive reader rotates every
    measured endpoint into the held object's local frame before fitting.
    Only lineage-linked bounce-2 transmission samples enter this clear sphere
    fit; reflections, fixture strikes and unpaired points remain in the graph.
    """
    radius = None if sphere_radius_m is None else float(sphere_radius_m)
    wavelengths = np.asarray(knot_wavelengths_nm, np.float64)
    if ((radius is not None and (not np.isfinite(radius) or radius <= 0))
            or wavelengths.ndim != 1
            or len(wavelengths) < 2 or not np.isfinite(wavelengths).all()
            or np.any(wavelengths <= 0)):
        raise ValueError("clear sphere fit needs its physical radius and spectral knots")
    knots = np.sort(C / (wavelengths * 1e-9))
    if np.any(np.diff(knots) <= 0):
        raise ValueError("clear sphere spectral knots must be distinct")
    measured = []
    source_runs = []
    identity = None
    shell = None
    for folder in run_folders:
        run_folder = Path(folder)
        manifest_bytes = (run_folder / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        source_runs.append({"run": run_folder.name,
                            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                            "scene_digest": manifest["receipt"]["scene_digest"],
                            "gimbal_pose": manifest["receipt"]["gimbal_pose"]})
        for row in native_boundary_graph_rows(folder):
            receipt = row["receipt"]
            boundary = receipt["boundary"]
            current = receipt["object_digest"]
            outer = float(boundary["radius_m"])
            authored_radius = boundary.get("exact_sphere_radius_m")
            if radius is None:
                if authored_radius is None:
                    raise ValueError("clear sphere fit needs a native exact-sphere scan")
                radius = float(authored_radius)
            if (authored_radius is not None and
                    not np.isclose(float(authored_radius), radius, rtol=0., atol=1e-9)):
                raise ValueError("clear sphere scans disagree on the exact sphere radius")
            if identity is None:
                identity, shell = current, outer
            if current != identity or not np.isclose(outer, shell, rtol=0., atol=1e-9):
                raise ValueError("clear sphere runs differ in held object or shell radius")
            if radius >= outer:
                raise ValueError("clear sphere must lie inside its passive shell")
            entrance = row["entrance"]
            exit_ = row["exit"]
            for i, j in row["edges"]:
                if entrance["bounce"][i] != 0 or exit_["bounce"][j] != 2:
                    continue
                incoming_amp = entrance["amplitude"][i]
                lane = int(np.argmax(np.abs(incoming_amp)))
                frequency = float(entrance["frequency_hz"][i, lane])
                if (frequency < knots[0] or frequency > knots[-1]
                        or not np.isclose(frequency, exit_["frequency_hz"][j, lane], rtol=1e-10)
                        or abs(incoming_amp[lane]) <= 0):
                    continue
                point = entrance["point_local_m"][i]
                direction = entrance["direction_local"][i]
                exit_point = exit_["point_local_m"][j]
                other = exit_["direction_local"][j]
                impact = np.linalg.norm(np.cross(point, direction)) / radius
                if not .1 <= impact <= .9:
                    continue
                index = _index_from_boundary_points(point, direction,
                                                    exit_point, other, radius)
                if not np.isfinite(index) or not 1. < index < 3.:
                    continue
                measured.append((frequency, index, point, direction,
                                 exit_point, other))
    if identity is None or len(measured) < max(20, len(knots) * 5):
        raise ValueError("clear sphere scan has too few linked primary transmissions")
    frequency = np.asarray([item[0] for item in measured])
    index = np.asarray([item[1] for item in measured])
    points_in = np.asarray([item[2] for item in measured])
    directions_in = np.asarray([item[3] for item in measured])
    points_out = np.asarray([item[4] for item in measured])
    directions_out = np.asarray([item[5] for item in measured])
    basis = _linear_frequency_basis(frequency, knots)
    train = np.arange(len(measured)) % 5 != 0
    held = ~train
    coefficients, _, rank, _ = np.linalg.lstsq(basis[train], index[train], rcond=None)
    if rank != len(knots):
        raise ValueError("clear sphere scan does not cover every spectral knot")
    fit = ClearSphereIndexFit(knots, coefficients, len(measured), int(held.sum()),
                              0., 0., 0., identity, radius, shell,
                              tuple(source_runs))
    predicted_point, predicted_direction = fit.primary_exit(
        points_in[held], directions_in[held], frequency[held])
    index_error = basis[held] @ coefficients - index[held]
    point_error = np.linalg.norm(predicted_point - points_out[held], axis=1)
    angle_error = np.arccos(np.clip(np.sum(predicted_direction * directions_out[held], axis=1),
                                    -1., 1.))
    return ClearSphereIndexFit(
        knots, coefficients, len(measured), int(held.sum()),
        float(np.sqrt(np.mean(index_error ** 2))),
        float(np.sqrt(np.mean(point_error ** 2))),
        float(np.sqrt(np.mean(angle_error ** 2))), identity, radius, shell,
        tuple(source_runs))


def main() -> int:
    """Bounded subprocess entry for the Studio gimbal's saved scan fitter."""
    try:
        if len(sys.argv) != 2:
            raise ValueError("clear sphere fit needs one request file")
        request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        if not isinstance(request, dict):
            raise ValueError("clear sphere fit request must be an object")
        if request.get("action") == "view":
            direction = np.asarray(request.get("direction_local"), np.float64)
            frequency = np.asarray(request.get("frequency_hz"), np.float64)
            if (direction.ndim != 2 or direction.shape[1] != 3
                    or not 1 <= len(direction) <= 4096
                    or frequency.shape != (len(direction),)):
                raise ValueError("clear sphere view batch needs 1..4096 rays")
            fit = ClearSphereIndexFit.from_record(request.get("record"))
            query = fit.view_rays(request.get("origin_local_m"), direction, frequency)
            valid = query["valid"]
            print(json.dumps({"ok": True, "object_digest": fit.object_digest,
                              "valid": valid.tolist(),
                              "glass_hit": query["glass_hit"].tolist(),
                              "exit_point_local_m": [point.tolist() if valid[i] else None
                                                     for i, point in enumerate(query["exit_point_local_m"])],
                              "exit_direction_local": [ray.tolist() if valid[i] else None
                                                       for i, ray in enumerate(query["exit_direction_local"])]},
                             allow_nan=False))
            return 0
        runs = request.get("run_folders")
        if not isinstance(runs, list) or not 1 <= len(runs) <= 64:
            raise ValueError("clear sphere fit needs 1..64 native runs")
        result = fit_clear_sphere_index(
            runs, knot_wavelengths_nm=request.get("knot_wavelengths_nm"))
        print(json.dumps({"ok": True, "record": result.to_record()}, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
