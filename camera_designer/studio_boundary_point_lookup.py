"""Exact batched lookup of measured native entrance-to-exit point edges.

This is the unsmoothed reference relation for a later interpolator. Equal
entrance states keep every measured exit branch and its complex T1 amplitude;
an unmeasured query returns no branch rather than an invented optical path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .studio_transport_archive import native_boundary_point_edges


def _keys(point, direction, frequency):
    point = np.asarray(point, np.float64)
    direction = np.asarray(direction, np.float64)
    frequency = np.asarray(frequency, np.float64)
    if (point.ndim != 2 or point.shape[1] != 3 or direction.shape != point.shape
            or frequency.shape != (len(point),) or not np.isfinite(point).all()
            or not np.isfinite(direction).all() or not np.isfinite(frequency).all()
            or np.any(frequency <= 0)):
        raise ValueError("boundary lookup needs finite point, direction and positive frequency")
    state = np.column_stack((point, direction, frequency))
    state[state == 0.] = 0.  # Canonicalize signed zero before exact byte comparison.
    return np.ascontiguousarray(state).view("V56").reshape(-1)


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
                   np.asarray([edge["exit_observation"] for _, edge in entries], np.uint64))

    def query(self, point_local_m, direction_local, frequency_hz):
        """Return a ragged batch of every measured exit for exact entrance states."""
        query = _keys(point_local_m, direction_local, frequency_hz)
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
                "exit_observation": self.exit_observation[selected]}
