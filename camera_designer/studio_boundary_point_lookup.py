"""Exact batched lookup of measured native entrance-to-exit point edges.

This is the unsmoothed reference relation for a later interpolator. Equal
    entrance states keep every measured exit branch and its complex T1 amplitude;
an unmeasured query returns no branch rather than an invented optical path.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial import cKDTree

from .studio_transport_archive import native_boundary_point_edges


def _keys(point, direction, frequency):
    point = np.asarray(point, np.float64)
    direction = np.asarray(direction, np.float64)
    frequency = np.asarray(frequency, np.float64)
    if (point.ndim != 2 or point.shape[1] != 3 or direction.shape != point.shape
            or frequency.shape != (len(point),) or not np.isfinite(point).all()
            or not np.isfinite(direction).all() or not np.isfinite(frequency).all()
            or np.any(frequency <= 0)
            or not np.allclose(np.linalg.norm(direction, axis=1), 1., atol=1e-8)):
        raise ValueError("boundary lookup needs finite point, direction and positive frequency")
    state = np.column_stack((point, direction, frequency))
    state[state == 0.] = 0.  # Canonicalize signed zero before exact byte comparison.
    return np.ascontiguousarray(state).view("V56").reshape(-1)


def _tangent_basis(unit_vector):
    axis = np.eye(3)[np.argmin(np.abs(unit_vector))]
    first = np.cross(unit_vector, axis)
    first /= np.linalg.norm(first)
    return np.stack((first, np.cross(unit_vector, first)))


@dataclass(frozen=True)
class BoundaryPointDifferential:
    """One measured branch's local 4D exterior-to-exterior phase-space map."""

    entrance_point_local_m: np.ndarray
    entrance_direction_local: np.ndarray
    exit_point_local_m: np.ndarray
    exit_direction_local: np.ndarray
    entrance_point_basis: np.ndarray
    entrance_direction_basis: np.ndarray
    exit_point_basis: np.ndarray
    exit_direction_basis: np.ndarray
    jacobian: np.ndarray
    phase_space_jacobian: float
    etendue_ratio: float
    fit_rms: float
    optical_path_delta_m: float
    optical_path_gradient: np.ndarray
    optical_path_curvature: np.ndarray
    optical_path_fit_rms_m: float
    measured_neighbors: int
    boundary_radius_m: float
    frequency_hz: float
    point_width_m: float
    direction_chord_width: float
    support_radius: float

    def evaluate_transport(self, point_local_m, direction_local, frequency_hz):
        """Project a supported shell ray and its optical path onto one branch."""
        point = np.asarray(point_local_m, np.float64)
        direction = np.asarray(direction_local, np.float64)
        if (point.shape != (3,) or direction.shape != (3,) or
                not np.isfinite([*point, *direction, frequency_hz]).all() or
                not np.isclose(np.linalg.norm(point), self.boundary_radius_m, atol=1e-8, rtol=0.) or
                not np.isclose(np.linalg.norm(direction), 1., atol=1e-8) or
                not np.isclose(frequency_hz, self.frequency_hz, rtol=1e-12, atol=0.)):
            raise ValueError("local point map needs a measured shell state and wavelength")
        distance = np.linalg.norm(np.r_[(point - self.entrance_point_local_m) / self.point_width_m,
                                         (direction - self.entrance_direction_local) / self.direction_chord_width])
        if distance > self.support_radius:
            raise ValueError("local point map query exceeds measured support")
        chart = np.r_[self.entrance_point_basis @ (point - self.entrance_point_local_m),
                      self.entrance_direction_basis @ (direction - self.entrance_direction_local)]
        mapped = chart @ self.jacobian
        exit_point = self.exit_point_local_m + mapped[:2] @ self.exit_point_basis
        exit_point *= self.boundary_radius_m / np.linalg.norm(exit_point)
        exit_direction = self.exit_direction_local + mapped[2:] @ self.exit_direction_basis
        exit_direction /= np.linalg.norm(exit_direction)
        optical_path = float(self.optical_path_delta_m + chart @ self.optical_path_gradient
                             + .5 * chart @ self.optical_path_curvature @ chart)
        if not np.isfinite(optical_path) or optical_path <= 0:
            raise ValueError("local point map predicts a nonphysical optical path")
        return exit_point, exit_direction, optical_path

    def evaluate(self, point_local_m, direction_local, frequency_hz):
        """Project the local differential onto the measured exterior shell."""
        point, direction, _ = self.evaluate_transport(
            point_local_m, direction_local, frequency_hz)
        return point, direction

    def evaluate_optical_path(self, point_local_m, direction_local, frequency_hz):
        """Evaluate the measured branch's exterior-to-exterior optical distance."""
        return self.evaluate_transport(point_local_m, direction_local, frequency_hz)[2]


@dataclass(frozen=True)
class BoundaryPointLookup:
    """CSR index over complete point edges from one saved object."""

    object_digest: str
    boundary_radius_m: float
    run_names: tuple[str, ...]
    run_receipts: tuple[dict, ...]
    keys: np.ndarray
    group_offsets: np.ndarray
    edge_order: np.ndarray
    entrance_point_local_m: np.ndarray
    entrance_direction_local: np.ndarray
    exit_point_local_m: np.ndarray
    exit_direction_local: np.ndarray
    entrance_amplitude: np.ndarray
    exit_amplitude: np.ndarray
    entrance_path_len_m: np.ndarray
    exit_path_len_m: np.ndarray
    frequency_hz: np.ndarray
    frequency_pdf_hz: np.ndarray
    run_index: np.ndarray
    source_root: np.ndarray
    entrance_observation: np.ndarray
    exit_observation: np.ndarray
    entrance_bounce: np.ndarray
    exit_bounce: np.ndarray

    @classmethod
    def from_runs(cls, folders):
        entries = []
        run_names = []
        run_receipts = []
        identity = None
        radius = None
        for folder in folders:
            run_names.append(str(folder))
            run_receipt = None
            for edge in native_boundary_point_edges(folder):
                receipt = edge["receipt"]
                if run_receipt is None:
                    run_receipt = receipt
                elif receipt != run_receipt:
                    raise ValueError("boundary point run changes its pose receipt")
                current = receipt["object_digest"]
                shell = float(receipt["boundary"]["radius_m"])
                if identity is None:
                    identity, radius = current, shell
                elif current != identity or not np.isclose(shell, radius, rtol=0., atol=1e-9):
                    raise ValueError("boundary point runs differ in object or shell")
                entries.append((len(run_names) - 1, edge))
            run_receipts.append(run_receipt)
        if not entries:
            raise ValueError("boundary point lookup needs linked native point edges")

        def vector(name):
            return np.asarray([edge[name] for _, edge in entries], np.float64)

        point = vector("entrance_point_local_m")
        direction = vector("entrance_direction_local")
        frequency = vector("frequency_hz")
        keys, inverse = np.unique(_keys(point, direction, frequency), return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(keys)))].astype(np.int64)
        return cls(identity, radius, tuple(run_names), tuple(run_receipts),
                   keys, offsets, order,
                   point, direction, vector("exit_point_local_m"),
                   vector("exit_direction_local"),
                   np.asarray([edge["entrance_amplitude"] for _, edge in entries], np.complex128),
                   np.asarray([edge["exit_amplitude"] for _, edge in entries], np.complex128),
                   vector("entrance_path_len_m"), vector("exit_path_len_m"),
                   frequency,
                   vector("frequency_pdf_hz"),
                   np.asarray([run for run, _ in entries], np.int32),
                   np.asarray([edge["source_root"] for _, edge in entries], np.uint64),
                   np.asarray([edge["entrance_observation"] for _, edge in entries], np.uint64),
                   np.asarray([edge["exit_observation"] for _, edge in entries], np.uint64),
                   np.asarray([edge["entrance_bounce"] for _, edge in entries], np.int32),
                   np.asarray([edge["exit_bounce"] for _, edge in entries], np.int32))

    def query(self, point_local_m, direction_local, frequency_hz):
        """Return a ragged batch of every measured exit for exact entrance states."""
        query = _keys(point_local_m, direction_local, frequency_hz)
        if not np.allclose(np.linalg.norm(point_local_m, axis=1),
                           self.boundary_radius_m, rtol=0., atol=1e-8):
            raise ValueError("entrance points must lie on the measured object shell")
        group = np.searchsorted(self.keys, query)
        valid = group < len(self.keys)
        valid[valid] &= self.keys[group[valid]] == query[valid]
        lengths = np.zeros(len(query), np.int64)
        lengths[valid] = self.group_offsets[group[valid] + 1] - self.group_offsets[group[valid]]
        offsets = np.r_[0, np.cumsum(lengths)]
        selected_groups = np.repeat(group[valid], lengths[valid])
        local = np.arange(offsets[-1]) - np.repeat(offsets[:-1][valid], lengths[valid])
        selected = self.edge_order[self.group_offsets[selected_groups] + local]
        return {"offsets": offsets,
                "exit_point_local_m": self.exit_point_local_m[selected],
                "exit_direction_local": self.exit_direction_local[selected],
                "entrance_amplitude": self.entrance_amplitude[selected],
                "exit_amplitude": self.exit_amplitude[selected],
                "entrance_path_len_m": self.entrance_path_len_m[selected],
                "exit_path_len_m": self.exit_path_len_m[selected],
                "frequency_hz": self.frequency_hz[selected],
                "frequency_pdf_hz": self.frequency_pdf_hz[selected],
                "run_index": self.run_index[selected],
                "source_root": self.source_root[selected],
                "entrance_observation": self.entrance_observation[selected],
                "exit_observation": self.exit_observation[selected],
                "entrance_bounce": self.entrance_bounce[selected],
                "exit_bounce": self.exit_bounce[selected]}


class BoundaryPointKernel:
    """Conditional empirical transport over native linked point branches.

    Its kernel smooths *input* states. Every selected output remains an actual
    measured exit point and branch, with a separate weight and complex transfer. The
    support bound makes missing calibration explicit. The caller specifies
    the spatial, angular and relative-frequency widths; no optical index or
    material law is inferred by this nonparametric model.
    """

    def __init__(self, lookup: BoundaryPointLookup, *, point_width_m: float,
                 direction_width_rad: float, relative_frequency_width: float,
                 neighbors: int = 16, support_radius: float = 3.,
                 side: str = "entrance"):
        widths = (point_width_m, direction_width_rad, relative_frequency_width,
                  support_radius)
        if (any(not np.isfinite(value) or value <= 0 for value in widths)
                or direction_width_rad >= np.pi
                or type(neighbors) is not int or neighbors < 1):
            raise ValueError("boundary kernel needs positive finite support and widths")
        if side not in ("entrance", "exit"):
            raise ValueError("boundary kernel side must be entrance or exit")
        self.lookup = lookup
        self.side = side
        self.point_width_m = float(point_width_m)
        self.direction_chord_width = 2. * np.sin(direction_width_rad / 2.)
        self.log_frequency_width = float(np.log1p(relative_frequency_width))
        self.support_radius = float(support_radius)
        if side == "entrance":
            self.keys = lookup.keys
            self.group_offsets = lookup.group_offsets
            self.edge_order = lookup.edge_order
            input_point = lookup.entrance_point_local_m
            input_direction = lookup.entrance_direction_local
            observation = lookup.entrance_observation
        else:
            input_point = lookup.exit_point_local_m
            input_direction = -lookup.exit_direction_local
            observation = lookup.exit_observation
            self.keys, inverse = np.unique(
                _keys(input_point, input_direction, lookup.frequency_hz),
                return_inverse=True)
            self.edge_order = np.argsort(inverse, kind="stable")
            self.group_offsets = np.r_[0, np.cumsum(
                np.bincount(inverse, minlength=len(self.keys)))].astype(np.int64)
        self.neighbors = min(neighbors, len(self.keys))
        group_edges = self.edge_order[self.group_offsets[:-1]]
        self.group_replicates = np.asarray([
            len({(int(lookup.run_index[edge]), int(observation[edge]))
                 for edge in self.edge_order[self.group_offsets[group]:
                                             self.group_offsets[group + 1]]})
            for group in range(len(self.keys))], np.int32)
        self.features = self._features(
            input_point[group_edges], input_direction[group_edges],
            lookup.frequency_hz[group_edges])
        self.tree = cKDTree(self.features)
        self._differentials = {}

    def _features(self, point, direction, frequency):
        _keys(point, direction, frequency)
        return np.column_stack((np.asarray(point) / self.point_width_m,
                                np.asarray(direction) / self.direction_chord_width,
                                np.log(frequency) / self.log_frequency_width))

    def query(self, point_local_m, direction_local, frequency_hz):
        """Batch weighted native exits; empty slices identify uncovered inputs."""
        frequency = np.asarray(frequency_hz, np.float64)
        features = self._features(point_local_m, direction_local, frequency)
        if not np.allclose(np.linalg.norm(point_local_m, axis=1),
                           self.lookup.boundary_radius_m, rtol=0., atol=1e-8):
            raise ValueError("entrance points must lie on the measured object shell")
        distances, groups = self.tree.query(
            features, k=self.neighbors, distance_upper_bound=self.support_radius)
        distances = np.asarray(distances).reshape(len(features), self.neighbors)
        groups = np.asarray(groups).reshape(len(features), self.neighbors)
        valid = (groups < len(self.keys)) & np.isfinite(distances)
        # Exact observations reproduce the saved graph rather than borrowing
        # adjacent branches merely because the kernel has nonzero width.
        exact = np.any(valid & (distances <= 1e-12), axis=1)
        valid[exact] &= distances[exact] <= 1e-12
        qid, slot = np.nonzero(valid)
        selected_groups = groups[qid, slot]
        selected_distances = distances[qid, slot]
        unnormalized = np.exp(-.5 * selected_distances ** 2)
        totals = np.bincount(qid, weights=unnormalized, minlength=len(features))
        group_weight = unnormalized / totals[qid]
        lookup = self.lookup
        branch_counts = self.group_offsets[selected_groups + 1] - self.group_offsets[selected_groups]
        output_counts = np.bincount(qid, weights=branch_counts, minlength=len(features)).astype(np.int64)
        offsets = np.r_[0, np.cumsum(output_counts)]
        repeated_group = np.repeat(selected_groups, branch_counts)
        repeated_query = np.repeat(qid, branch_counts)
        repeated_weight = np.repeat(group_weight / self.group_replicates[selected_groups],
                                    branch_counts)
        repeated_distance = np.repeat(selected_distances, branch_counts)
        local = np.arange(offsets[-1]) - np.repeat(
            np.cumsum(branch_counts) - branch_counts, branch_counts)
        edge = self.edge_order[self.group_offsets[repeated_group] + local]
        if self.side == "exit":
            return {"offsets": offsets,
                    "exit_point_local_m": lookup.entrance_point_local_m[edge],
                    "exit_direction_local": -lookup.entrance_direction_local[edge],
                    "sample_weight": repeated_weight,
                    "support_distance": repeated_distance,
                    "run_index": lookup.run_index[edge],
                    "source_root": lookup.source_root[edge],
                    "forward_entrance_observation": lookup.entrance_observation[edge],
                    "forward_exit_observation": lookup.exit_observation[edge],
                    "forward_entrance_bounce": lookup.entrance_bounce[edge],
                    "forward_exit_bounce": lookup.exit_bounce[edge]}
        incoming = lookup.entrance_amplitude[edge]
        transfer = np.divide(lookup.exit_amplitude[edge], incoming,
                             out=np.zeros(len(edge), np.complex128), where=np.abs(incoming) > 0)
        optical_length = lookup.exit_path_len_m[edge] - lookup.entrance_path_len_m[edge]
        phase = 2. * np.pi * (frequency[repeated_query] - lookup.frequency_hz[edge]) * \
            optical_length / 299792458.
        # Neighbor weights are an empirical mixture over different source
        # observations. They are not coherent field amplitudes and must not
        # silently phase-sum unrelated calibration rays.
        transfer *= np.exp(1j * phase)
        return {"offsets": offsets,
                "exit_point_local_m": lookup.exit_point_local_m[edge],
                "exit_direction_local": lookup.exit_direction_local[edge],
                "complex_transfer": transfer,
                "sample_weight": repeated_weight,
                "support_distance": repeated_distance,
                "run_index": lookup.run_index[edge],
                "source_root": lookup.source_root[edge],
                "entrance_observation": lookup.entrance_observation[edge],
                "exit_observation": lookup.exit_observation[edge],
                "entrance_bounce": lookup.entrance_bounce[edge],
                "exit_bounce": lookup.exit_bounce[edge]}

    def local_differential(self, anchor_edge: int, *, neighbors: int = 64,
                           max_condition: float = 500.,
                           max_etendue_error: float = .25):
        """Fit one measured branch; refuse sparse, ambiguous or nonphysical support.

        The four coordinates are two tangent shell-point coordinates and two
        tangent direction coordinates. Optical path length distinguishes
        geometrically coincident exits without exposing internal path actions.
        Frequency is fixed at the anchor lane for this differential.
        """
        lookup = self.lookup
        if type(anchor_edge) is not int or not 0 <= anchor_edge < len(lookup.frequency_hz):
            raise ValueError("invalid measured boundary edge")
        if type(neighbors) is not int or neighbors < 12 or not np.isfinite(max_condition):
            raise ValueError("local differential needs at least twelve neighbors")
        if self.side == "entrance":
            input_point, input_direction = lookup.entrance_point_local_m, lookup.entrance_direction_local
            output_point, output_direction = lookup.exit_point_local_m, lookup.exit_direction_local
        else:
            input_point, input_direction = lookup.exit_point_local_m, -lookup.exit_direction_local
            output_point, output_direction = lookup.entrance_point_local_m, -lookup.entrance_direction_local
        radius = lookup.boundary_radius_m
        anchor_in_p, anchor_in_d = input_point[anchor_edge], input_direction[anchor_edge]
        anchor_out_p, anchor_out_d = output_point[anchor_edge], output_direction[anchor_edge]
        input_point_basis = _tangent_basis(anchor_in_p / radius)
        input_direction_basis = _tangent_basis(anchor_in_d)
        output_point_basis = _tangent_basis(anchor_out_p / radius)
        output_direction_basis = _tangent_basis(anchor_out_d)
        feature = self._features(anchor_in_p[None, :], anchor_in_d[None, :],
                                 lookup.frequency_hz[anchor_edge:anchor_edge + 1])[0]
        distances, groups = self.tree.query(
            feature, k=min(neighbors, len(self.keys)),
            distance_upper_bound=self.support_radius)
        distances = np.atleast_1d(distances)
        groups = np.atleast_1d(groups)
        path = lookup.exit_path_len_m - lookup.entrance_path_len_m
        chosen = []
        for distance, group in zip(distances, groups):
            if group >= len(self.keys) or not np.isfinite(distance):
                continue
            edges = self.edge_order[self.group_offsets[group]:self.group_offsets[group + 1]]
            edges = edges[np.isclose(lookup.frequency_hz[edges],
                                    lookup.frequency_hz[anchor_edge], rtol=1e-12, atol=0.)]
            if not len(edges):
                continue
            output_distance = np.sqrt(
                np.sum(((output_point[edges] - anchor_out_p) / radius) ** 2, axis=1)
                + np.sum((output_direction[edges] - anchor_out_d) ** 2, axis=1)
                + ((path[edges] - path[anchor_edge]) / radius) ** 2)
            ordered = np.sort(output_distance)
            if (len(ordered) > 1 and ordered[1] > 1e-6
                    and ordered[1] <= 1.25 * max(ordered[0], 1e-6)):
                raise ValueError("neighboring measured exit branches are ambiguous")
            candidate = int(edges[np.argmin(output_distance)])
            if anchor_edge in edges:
                candidate = anchor_edge
            chosen.append((candidate, float(distance)))
        if len(chosen) < 12:
            raise ValueError("measured branch has insufficient local point support")
        edges = np.asarray([edge for edge, _ in chosen], np.int64)
        weights = np.exp(-.5 * np.square([distance for _, distance in chosen]))
        x = np.column_stack(((input_point[edges] - anchor_in_p) @ input_point_basis.T,
                             (input_direction[edges] - anchor_in_d) @ input_direction_basis.T))
        y = np.column_stack(((output_point[edges] - anchor_out_p) @ output_point_basis.T,
                             (output_direction[edges] - anchor_out_d) @ output_direction_basis.T))
        scales = np.array([self.point_width_m, self.point_width_m,
                           self.direction_chord_width, self.direction_chord_width])
        weighted_x = x / scales * np.sqrt(weights)[:, None]
        weighted_y = y * np.sqrt(weights)[:, None]
        singular = np.linalg.svd(weighted_x, compute_uv=False)
        if singular[-1] <= 0 or singular[0] / singular[-1] > max_condition:
            raise ValueError("measured branch does not span four local phase-space axes")
        coefficient = np.linalg.lstsq(weighted_x, weighted_y, rcond=None)[0]
        jacobian = coefficient / scales[:, None]
        determinant = float(np.linalg.det(jacobian))
        cosine_in = abs(float(np.dot(anchor_in_d, anchor_in_p / radius)))
        cosine_out = abs(float(np.dot(anchor_out_d, anchor_out_p / radius)))
        if cosine_in < .05 or cosine_out < .05 or not np.isfinite(determinant):
            raise ValueError("measured branch approaches a grazing shell crossing")
        etendue_ratio = abs(determinant) * cosine_out / cosine_in
        if abs(etendue_ratio - 1.) > max_etendue_error:
            raise ValueError("measured branch fails exterior etendue preservation")
        residual = (x @ jacobian - y) / np.array([radius, radius, 1., 1.])
        fit_rms = float(np.sqrt(np.average(np.sum(residual ** 2, axis=1), weights=weights)))
        path_anchor = float(path[anchor_edge])
        path_delta = path[edges] - path_anchor
        normalized_x = x / scales
        pairs = [(i, j) for i in range(4) for j in range(i, 4)]
        path_design = np.column_stack((normalized_x,
                                       *(normalized_x[:, i] * normalized_x[:, j]
                                         for i, j in pairs)))
        weighted_path_design = path_design * np.sqrt(weights)[:, None]
        if np.linalg.matrix_rank(weighted_path_design) != path_design.shape[1]:
            raise ValueError("measured branch does not span the curved optical-path chart")
        path_coefficient = np.linalg.lstsq(weighted_path_design,
                                           path_delta * np.sqrt(weights), rcond=None)[0]
        path_gradient = path_coefficient[:4] / scales
        path_curvature = np.zeros((4, 4), np.float64)
        for coefficient, (i, j) in zip(path_coefficient[4:], pairs):
            path_curvature[i, j] = coefficient / (scales[i] * scales[j])
            path_curvature[j, i] = path_curvature[i, j]
            if i == j:
                path_curvature[i, i] *= 2.
        path_fit_rms = float(np.sqrt(np.average(
            np.square(path_design @ path_coefficient - path_delta), weights=weights)))
        if not np.isfinite(path_anchor) or path_anchor <= 0 or not np.isfinite(path_fit_rms):
            raise ValueError("measured branch has no finite optical path")
        return BoundaryPointDifferential(
            anchor_in_p.copy(), anchor_in_d.copy(), anchor_out_p.copy(), anchor_out_d.copy(),
            input_point_basis, input_direction_basis, output_point_basis, output_direction_basis,
            jacobian, determinant, etendue_ratio, fit_rms,
            path_anchor, path_gradient, path_curvature, path_fit_rms,
            len(chosen), radius,
            float(lookup.frequency_hz[anchor_edge]), self.point_width_m,
            self.direction_chord_width, self.support_radius)

    def predict(self, point_local_m, direction_local, frequency_hz):
        """Batch locally fitted exit branches, with no invented path outside support."""
        point = np.asarray(point_local_m, np.float64)
        direction = np.asarray(direction_local, np.float64)
        frequency = np.asarray(frequency_hz, np.float64)
        if point.ndim != 2 or point.shape[1:] != (3,) or not 1 <= len(point) <= 256:
            raise ValueError("differential query needs 1..256 shell rays")
        features = self._features(point, direction, frequency)
        if not np.allclose(np.linalg.norm(point, axis=1), self.lookup.boundary_radius_m,
                           rtol=0., atol=1e-8):
            raise ValueError("differential query points must lie on the measured shell")
        distances, groups = self.tree.query(features, k=1,
                                            distance_upper_bound=self.support_radius)
        offsets = [0]
        exits = []
        directions = []
        jacobians = []
        etendue = []
        rms = []
        optical_paths = []
        optical_path_rms = []
        phase_fit_cycles = []
        transfers = []
        sample_weights = []
        provenance = []
        fitted = self._differentials
        for q, group in enumerate(groups):
            if group < len(self.keys) and np.isfinite(distances[q]):
                edges = self.edge_order[self.group_offsets[group]:
                                        self.group_offsets[group + 1]]
                for edge in edges:
                    if not np.isclose(self.lookup.frequency_hz[edge], frequency[q],
                                      rtol=1e-12, atol=0.):
                        continue
                    anchor = int(edge)
                    if anchor not in fitted:
                        try:
                            fitted[anchor] = self.local_differential(
                                anchor, neighbors=max(16, self.neighbors))
                        except ValueError:
                            fitted[anchor] = None
                    local = fitted[anchor]
                    if local is None:
                        continue
                    try:
                        out_point, out_direction, path_delta = local.evaluate_transport(
                            point[q], direction[q], frequency[q])
                    except ValueError:
                        continue
                    exits.append(out_point)
                    directions.append(out_direction)
                    jacobians.append(local.jacobian)
                    etendue.append(local.etendue_ratio)
                    rms.append(local.fit_rms)
                    optical_paths.append(path_delta)
                    optical_path_rms.append(local.optical_path_fit_rms_m)
                    phase_fit_cycles.append(local.optical_path_fit_rms_m * frequency[q] / 299792458.)
                    incoming = self.lookup.entrance_amplitude[anchor]
                    measured_transfer = (self.lookup.exit_amplitude[anchor] / incoming
                                         if abs(incoming) > 0 else 0j)
                    phase_delta = 2. * np.pi * frequency[q] * (
                        path_delta - local.optical_path_delta_m) / 299792458.
                    transfers.append(measured_transfer * np.exp(1j * phase_delta))
                    sample_weights.append(1. / self.group_replicates[group])
                    provenance.append(int(edge))
            offsets.append(len(exits))
        return {"offsets": np.asarray(offsets, np.int64),
                "exit_point_local_m": np.asarray(exits, np.float64).reshape(-1, 3),
                "exit_direction_local": np.asarray(directions, np.float64).reshape(-1, 3),
                "phase_space_jacobian": np.asarray(jacobians, np.float64).reshape(-1, 4, 4),
                "etendue_ratio": np.asarray(etendue, np.float64),
                "fit_rms": np.asarray(rms, np.float64),
                "optical_path_delta_m": np.asarray(optical_paths, np.float64),
                "optical_path_fit_rms_m": np.asarray(optical_path_rms, np.float64),
                "phase_fit_rms_cycles": np.asarray(phase_fit_cycles, np.float64),
                "complex_transfer": np.asarray(transfers, np.complex128),
                "sample_weight": np.asarray(sample_weights, np.float64),
                "source_edge_index": np.asarray(provenance, np.int64)}

    def map_camera_rays(self, origin_local_m, direction_local, frequency_hz):
        """Map camera rays across the passive shell to supported native exits.

        The input origins and directions are in the held object's local metre
        frame. Missing shell hits and unsupported trained regions retain empty
        branch slices; neither is replaced with an invented glass ray.
        """
        if self.side != "entrance":
            raise ValueError("camera rays need the forward entrance model")
        directions = np.asarray(direction_local, np.float64)
        frequencies = np.asarray(frequency_hz, np.float64)
        origins = np.asarray(origin_local_m, np.float64)
        if (directions.ndim != 2 or directions.shape[1:] != (3,)
                or not 1 <= len(directions) <= 4096
                or frequencies.shape != (len(directions),)
                or origins.shape not in ((3,), directions.shape)
                or not np.isfinite(directions).all()
                or not np.isfinite(origins).all()
                or not np.isfinite(frequencies).all()
                or np.any(frequencies <= 0)
                or not np.allclose(np.linalg.norm(directions, axis=1), 1., atol=1e-6)):
            raise ValueError("camera map needs 1..4096 finite unit rays and frequencies")
        if origins.shape == (3,):
            origins = np.broadcast_to(origins, directions.shape)
        radius = self.lookup.boundary_radius_m
        if np.any(np.linalg.norm(origins, axis=1) <= radius):
            raise ValueError("camera origins must be outside the measured shell")
        along = np.sum(origins * directions, axis=1)
        discriminant = along * along - (np.sum(origins * origins, axis=1) - radius * radius)
        first = -along - np.sqrt(np.maximum(discriminant, 0.))
        hit = (discriminant >= 0.) & (first > 1e-9)
        points = np.zeros_like(directions)
        points[hit] = origins[hit] + first[hit, None] * directions[hit]
        if np.any(hit):
            points[hit] *= (radius / np.linalg.norm(points[hit], axis=1))[:, None]
        offsets = np.zeros(len(directions) + 1, np.int64)
        chunks = []
        indices = np.flatnonzero(hit)
        for start in range(0, len(indices), 256):
            selected = indices[start:start + 256]
            chunk = self.predict(points[selected], directions[selected], frequencies[selected])
            offsets[selected + 1] = np.diff(chunk["offsets"])
            chunks.append(chunk)
        np.cumsum(offsets, out=offsets)
        keys = ("exit_point_local_m", "exit_direction_local", "phase_space_jacobian",
                "etendue_ratio", "fit_rms", "optical_path_delta_m",
                "optical_path_fit_rms_m", "phase_fit_rms_cycles", "complex_transfer",
                "sample_weight",
                "source_edge_index")
        return {"shell_hit": hit, "entrance_point_local_m": points,
                "offsets": offsets,
                **{key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
                   if chunks else np.empty((0,) + ((3,) if key in ("exit_point_local_m", "exit_direction_local")
                                                 else (4, 4) if key == "phase_space_jacobian" else ()),
                                          dtype=np.int64 if key == "source_edge_index" else
                                          np.complex128 if key == "complex_transfer" else np.float64)
                   for key in keys}}


def _record_for_lookup(lookup, folders, kernel, direction_width_rad,
                       relative_frequency_width, neighbors, probe=None):
    runs = []
    for folder, receipt in zip(folders, lookup.run_receipts):
        if receipt is None:
            raise ValueError("point transport scan has no linked entrance and exit points")
        manifest = (folder / "manifest.json").read_bytes()
        runs.append({"run": folder.name,
                     "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                     "scene_digest": receipt["scene_digest"],
                     "gimbal_pose": receipt["gimbal_pose"]})
    if probe is None:
        group_sample = np.unique(np.linspace(
            0, len(kernel.keys) - 1, min(32, len(kernel.keys)), dtype=np.int64))
        attempted = supported = 0
        path_rms = []
        phase_cycles = []
        for group in group_sample:
            edges = kernel.edge_order[kernel.group_offsets[group]:
                                      kernel.group_offsets[group + 1]][:4]
            for edge in edges:
                attempted += 1
                try:
                    fitted = kernel.local_differential(int(edge), neighbors=64)
                    supported += 1
                    path_rms.append(fitted.optical_path_fit_rms_m)
                    phase_cycles.append(fitted.optical_path_fit_rms_m *
                                        fitted.frequency_hz / 299792458.)
                except ValueError:
                    pass
        probe = {"sampled_edges": attempted, "supported_edges": supported,
                 "path_fit_rms_m_max": max(path_rms, default=None),
                 "phase_fit_rms_cycles_max": max(phase_cycles, default=None)}
    return {"schema": "studio-boundary-point-kernel-v1",
            "object_digest": lookup.object_digest,
            "boundary_radius_m": lookup.boundary_radius_m,
            "source_runs": runs,
            "point_width_m": kernel.point_width_m,
            "direction_width_rad": float(direction_width_rad),
            "relative_frequency_width": float(relative_frequency_width),
            "neighbors": neighbors,
            "support_radius": kernel.support_radius,
            "measured_edges": len(lookup.exit_observation),
            "entrance_states": len(lookup.keys),
            "differential_probe": probe,
            "frequency_interval_hz": [float(np.min(lookup.frequency_hz)),
                                      float(np.max(lookup.frequency_hz))]}


def build_boundary_point_record(run_folders, *, point_width_m,
                                direction_width_rad, relative_frequency_width,
                                neighbors=16, support_radius=3.):
    """Save only verified scan identities and the conditional kernel settings."""
    folders = [Path(folder) for folder in run_folders]
    if not 1 <= len(folders) <= 64 or len({str(folder.resolve()) for folder in folders}) != len(folders):
        raise ValueError("point transport needs 1..64 distinct native scan runs")
    lookup = BoundaryPointLookup.from_runs(folders)
    kernel = BoundaryPointKernel(
        lookup, point_width_m=point_width_m,
        direction_width_rad=direction_width_rad,
        relative_frequency_width=relative_frequency_width,
        neighbors=neighbors, support_radius=support_radius)
    return _record_for_lookup(lookup, folders, kernel,
                              direction_width_rad, relative_frequency_width,
                              neighbors)


def load_boundary_point_record(record, run_folders, *, side="entrance"):
    """Rebuild a saved kernel only if its native scans still match exactly."""
    if not isinstance(record, dict) or record.get("schema") != "studio-boundary-point-kernel-v1":
        raise ValueError("unknown boundary point kernel record")
    folders = [Path(folder) for folder in run_folders]
    if not 1 <= len(folders) <= 64 or len({str(folder.resolve()) for folder in folders}) != len(folders):
        raise ValueError("point transport needs 1..64 distinct native scan runs")
    lookup = BoundaryPointLookup.from_runs(folders)
    kernel = BoundaryPointKernel(
        lookup, point_width_m=record.get("point_width_m"),
        direction_width_rad=record.get("direction_width_rad"),
        relative_frequency_width=record.get("relative_frequency_width"),
        neighbors=record.get("neighbors"), support_radius=record.get("support_radius"),
        side=side)
    probe = record.get("differential_probe")
    if (not isinstance(probe, dict) or
            type(probe.get("sampled_edges")) is not int or
            type(probe.get("supported_edges")) is not int or
            not 0 <= probe["supported_edges"] <= probe["sampled_edges"] <= 128):
        raise ValueError("invalid saved differential coverage probe")
    rebuilt = _record_for_lookup(lookup, folders, kernel,
                                 record.get("direction_width_rad"),
                                 record.get("relative_frequency_width"),
                                 record.get("neighbors"), probe=probe)
    if rebuilt != record:
        raise ValueError("boundary point kernel no longer matches its native scans")
    return kernel


def query_boundary_point_record(record, run_folders, *, point_local_m,
                                direction_local, frequency_hz, side="entrance",
                                differential=False):
    """One bounded batch of measured point branches from a verified record."""
    points = np.asarray(point_local_m, np.float64)
    directions = np.asarray(direction_local, np.float64)
    frequencies = np.asarray(frequency_hz, np.float64)
    if (points.ndim != 2 or points.shape[1:] != (3,) or
            not 1 <= len(points) <= 256 or directions.shape != points.shape or
            frequencies.shape != (len(points),) or side not in ("entrance", "exit")):
        raise ValueError("point model query needs 1..256 paired shell points, directions and frequencies")
    kernel = load_boundary_point_record(record, run_folders, side=side)
    result = (kernel.predict if differential else kernel.query)(
        points, directions, frequencies)
    if int(result["offsets"][-1]) > 100000:
        raise ValueError("point model query has too many measured branches")
    output = {}
    for key, values in result.items():
        if key == "complex_transfer":
            output["transfer_re_im"] = np.column_stack((values.real, values.imag)).tolist()
        else:
            output[key] = values.tolist()
    return output


def map_boundary_camera_record(record, run_folders, *, origin_local_m,
                               direction_local, frequency_hz):
    """Batch camera view mapping from a verified point model and its native scans."""
    kernel = load_boundary_point_record(record, run_folders)
    result = kernel.map_camera_rays(origin_local_m, direction_local, frequency_hz)
    if int(result["offsets"][-1]) > 100000:
        raise ValueError("camera map has too many measured branches")
    return {("transfer_re_im" if key == "complex_transfer" else key):
            (np.column_stack((values.real, values.imag)).tolist()
             if key == "complex_transfer" else values.tolist())
            for key, values in result.items()}


def validate_boundary_point_record(record, run_folders, holdout_folder, *, sample_limit=256):
    """Compare predicted exits with a separate native run, never training rows."""
    holdout = Path(holdout_folder)
    if any(holdout.resolve() == Path(folder).resolve() for folder in run_folders):
        raise ValueError("held-out scan must not be a training run")
    if type(sample_limit) is not int or not 1 <= sample_limit <= 1024:
        raise ValueError("held-out sample limit must be 1..1024")
    kernel = load_boundary_point_record(record, run_folders)
    manifest = json.loads((holdout / "manifest.json").read_text(encoding="utf-8"))
    receipt = manifest.get("receipt", {})
    boundary = receipt.get("boundary", {})
    if (receipt.get("object_digest") != kernel.lookup.object_digest
            or not np.isclose(boundary.get("radius_m", -1),
                              kernel.lookup.boundary_radius_m, atol=1e-9, rtol=0)):
        raise ValueError("held-out scan must measure the same object and passive shell")
    samples = []
    rng = random.Random(0)
    total = 0
    for edge in native_boundary_point_edges(holdout):
        if total < sample_limit:
            samples.append(edge)
        else:
            slot = rng.randrange(total + 1)
            if slot < sample_limit:
                samples[slot] = edge
        total += 1
    if not samples:
        raise ValueError("held-out scan has no linked entrance and exit points")
    point_errors, direction_errors, path_errors, phase_errors = [], [], [], []
    supported = 0
    for start in range(0, len(samples), 256):
        batch = samples[start:start + 256]
        frequency = np.asarray([edge["frequency_hz"] for edge in batch])
        predicted = kernel.predict(
            np.stack([edge["entrance_point_local_m"] for edge in batch]),
            np.stack([edge["entrance_direction_local"] for edge in batch]), frequency)
        for index, edge in enumerate(batch):
            first, last = predicted["offsets"][index:index + 2]
            if first == last:
                continue
            candidates = np.arange(first, last)
            candidates = candidates[
                kernel.lookup.exit_bounce[predicted["source_edge_index"][candidates]]
                == edge["exit_bounce"]]
            if not len(candidates):
                continue
            supported += 1
            delta = predicted["exit_point_local_m"][candidates] - edge["exit_point_local_m"]
            nearest = int(candidates[np.argmin(np.linalg.norm(delta, axis=1))])
            point_errors.append(float(np.linalg.norm(
                predicted["exit_point_local_m"][nearest] - edge["exit_point_local_m"])))
            cosine = float(np.clip(np.dot(predicted["exit_direction_local"][nearest],
                                          edge["exit_direction_local"]), -1., 1.))
            direction_errors.append(float(np.arccos(cosine)))
            path_error = float(predicted["optical_path_delta_m"][nearest] -
                               (edge["exit_path_len_m"] - edge["entrance_path_len_m"]))
            path_errors.append(path_error)
            phase_errors.append(path_error * edge["frequency_hz"] / 299792458.)
    rms = lambda values: float(np.sqrt(np.mean(np.square(values)))) if values else None
    return {"schema": "studio-point-model-heldout-v1", "holdout_run": holdout.name,
            "model_object_digest": kernel.lookup.object_digest,
            "available_edges": total, "sampled_edges": len(samples),
            "supported_edges": supported, "support_fraction": supported / len(samples),
            "matching": "same exit bounce, then nearest predicted exit point; optimistic within-branch match",
            "exit_point_rms_m": rms(point_errors),
            "exit_direction_rms_rad": rms(direction_errors),
            "optical_path_rms_m": rms(path_errors),
            "phase_rms_cycles": rms(phase_errors)}


def main() -> int:
    """Bounded subprocess entry for the gimbal's saved point transport model."""
    try:
        if len(sys.argv) != 2:
            raise ValueError("point transport needs one request file")
        request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        if not isinstance(request, dict):
            raise ValueError("point transport request must be an object")
        if request.get("action", "build") == "camera_map":
            result = map_boundary_camera_record(
                request.get("record"), request.get("run_folders", []),
                origin_local_m=request.get("origin_local_m"),
                direction_local=request.get("direction_local"),
                frequency_hz=request.get("frequency_hz"))
            print(json.dumps({"ok": True, "result": result}, allow_nan=False))
        elif request.get("action", "build") == "validate":
            result = validate_boundary_point_record(
                request.get("record"), request.get("run_folders", []),
                request.get("holdout_folder"),
                sample_limit=request.get("sample_limit", 256))
            print(json.dumps({"ok": True, "result": result}, allow_nan=False))
        elif request.get("action", "build") in ("query", "predict"):
            result = query_boundary_point_record(
                request.get("record"), request.get("run_folders", []),
                point_local_m=request.get("point_local_m"),
                direction_local=request.get("direction_local"),
                frequency_hz=request.get("frequency_hz"),
                side=request.get("side", "entrance"),
                differential=request["action"] == "predict")
            print(json.dumps({"ok": True, "result": result}, allow_nan=False))
        elif request.get("action", "build") == "build":
            record = build_boundary_point_record(
                request.get("run_folders", []),
                point_width_m=request.get("point_width_m"),
                direction_width_rad=request.get("direction_width_rad"),
                relative_frequency_width=request.get("relative_frequency_width"),
                neighbors=request.get("neighbors", 16),
                support_radius=request.get("support_radius", 3.))
            print(json.dumps({"ok": True, "record": record}, allow_nan=False))
        else:
            raise ValueError("unknown point transport action")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
