"""Immutable per-object archives of completed native Studio ray histories.

This recorder does not trace, resample, select top rays, or infer branch links.
The caller installs and submits a native RayTracer and supplies the scene/object
identity and source/pose receipt. A completed run stores every drained T5 record,
native passive shell sample and versioned Studio transition as pickle-free chunks.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

import numpy as np


_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_RECORD_KEYS = (
    "kind", "tag", "path_id", "parent_path_id", "src_id", "bounce", "seg_start", "pos", "dir", "normal",
    "path_len", "path_at_seg", "interaction_flags", "launch_time", "hit_tri",
    "mat_idx", "segment_medium_mat_idx", "arena_id", "is_sensor", "sensor_gid",
    "bary_u", "bary_v", "sensor_origin_y", "sensor_origin_z", "color_flag",
    "amp_re", "amp_im",
)


def _receipt(value):
    if not isinstance(value, dict) or not _DIGEST.fullmatch(str(value.get("object_digest", ""))):
        raise ValueError("archive needs the saved marble object digest")
    if not _DIGEST.fullmatch(str(value.get("scene_digest", ""))):
        raise ValueError("archive needs the exact Studio scene digest")
    for key in ("source", "gimbal_pose", "spectrum", "transport"):
        if key not in value:
            raise ValueError(f"archive needs {key} provenance")
    try:
        clean = json.loads(json.dumps(value, allow_nan=False, sort_keys=True))
    except (TypeError, ValueError) as error:
        raise ValueError("archive provenance must be finite JSON") from error
    if clean != value:
        raise ValueError("archive provenance must round-trip as JSON")
    return clean


def _save_chunk(folder: Path, prefix: str, index: int, arrays: dict) -> dict:
    path = folder / f"{prefix}-{index:06d}.npz"
    np.savez_compressed(path, **arrays)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {"file": path.name, "sha256": digest.hexdigest(),
            "bytes": path.stat().st_size, "rows": len(next(iter(arrays.values())))}


class NativeRunArchive:
    """Collect complete native drain chunks and publish only on exhaustion."""
    def __init__(self, output_root, receipt, root_rows, transition_layout, drain_rows=16384,
                 root_pdf_hz=None, boundary_layout=None):
        if type(drain_rows) is not int or not 1 <= drain_rows <= 65536:
            raise ValueError("archive drain size must be 1..65536")
        self.receipt = _receipt(receipt)
        roots = np.asarray(root_rows, np.float32)
        if roots.ndim != 2 or roots.shape[1] != 12 or not len(roots) or not np.isfinite(roots).all():
            raise ValueError("archive needs the actual submitted SourceRec12 roots")
        pdf = None if root_pdf_hz is None else np.asarray(root_pdf_hz, np.float64)
        if pdf is not None and (pdf.shape != (len(roots),) or not np.isfinite(pdf).all()
                                or np.any(pdf < 0.)):
            raise ValueError("archive needs one finite source frequency PDF per root")
        from .studio_boundary_observer import PassiveSphereObserver
        self.observer = (PassiveSphereObserver(self.receipt["boundary"])
                         if "boundary" in self.receipt else None)
        self.native_boundary = (self.observer is not None and
                                self.receipt["boundary"].get("measurement") == "native-t1-complex-v1")
        self.boundary_layout = dict(boundary_layout) if boundary_layout is not None else None
        if self.native_boundary and (self.boundary_layout is None or
                self.boundary_layout.get("version") != 1 or
                self.boundary_layout.get("max_bands") != 32 or
                self.boundary_layout.get("stride", 0) <= 0):
            raise ValueError("native passive shell needs its versioned sample layout")
        self.layout = dict(transition_layout)
        if self.layout.get("version") != 1 or self.layout.get("stride", 0) <= 0:
            raise ValueError("unknown native Studio transition record layout")
        self.root = Path(output_root).resolve() / self.receipt["object_digest"] / "runs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix=".recording-", dir=self.root)
        self.folder = Path(self.temporary.name)
        if self.observer is not None:
            from .studio_transform_rows import TransformRows
            self.rows = TransformRows(self.folder, roots, self.receipt["boundary"])
        else:
            self.rows = None
        self.chunks = [_save_chunk(self.folder, "roots", index // drain_rows,
                                   {"source_rec12": roots[index:index + drain_rows],
                                    **({"frequency_pdf_hz": pdf[index:index + drain_rows]}
                                       if pdf is not None else {})})
                       for index in range(0, len(roots), drain_rows)]
        self.counts = {"roots": len(roots), "records": 0, "transitions": 0}
        self.index = {"records": 0, "transitions": 0}
        if self.observer is not None:
            self.counts["crossings"] = 0
            self.index["crossings"] = 0

    def write(self, records, transitions, boundary_samples=None):
        n_records = len(records["kind"])
        transitions = np.asarray(transitions)
        n_transitions = len(transitions)
        samples = np.asarray(boundary_samples) if boundary_samples is not None else None
        n_samples = 0 if samples is None else len(samples)
        if n_records:
            if set(records) != set(_RECORD_KEYS):
                raise ValueError("native ray record columns changed")
            arrays = {key: np.asarray(records[key]) for key in _RECORD_KEYS}
            if any(array.shape[0] != n_records for array in arrays.values()):
                raise ValueError("native ray record columns have inconsistent lengths")
            self.chunks.append(_save_chunk(self.folder, "records", self.index["records"], arrays))
            if self.observer is not None:
                self.rows.add_paths(arrays)
                self.rows.exclude_native_fixture_hits(arrays)
                if self.native_boundary and np.any(arrays["kind"] == 3):
                    # The geometric observer rejects a T4 field that reaches
                    # the shell; its FIELD span must never become a ray edge.
                    self.observer.crossings(arrays, self.counts["records"])
                if not self.native_boundary:
                    crossings = self.observer.crossings(arrays, self.counts["records"])
                    self.rows.add(crossings)
                    if len(crossings["record_index"]):
                        self.chunks.append(_save_chunk(self.folder, "crossings",
                                                       self.index["crossings"], crossings))
                        self.index["crossings"] += 1
                        self.counts["crossings"] += len(crossings["record_index"])
            self.index["records"] += 1
            self.counts["records"] += n_records
        if n_transitions:
            if transitions.dtype != np.uint8 or transitions.shape != (n_transitions, self.layout["stride"]):
                raise ValueError("native Studio transition byte layout changed")
            self.chunks.append(_save_chunk(self.folder, "transitions", self.index["transitions"], {"raw": transitions}))
            self.index["transitions"] += 1
            self.counts["transitions"] += n_transitions
        if n_samples:
            if not self.native_boundary or samples.dtype != np.uint8 or samples.shape != (
                    n_samples, self.boundary_layout["stride"]):
                raise ValueError("native passive shell sample byte layout changed")
            crossings = self.observer.native_crossings(
                samples, self.boundary_layout, self.counts["crossings"])
            self.rows.add(crossings)
            self.chunks.append(_save_chunk(self.folder, "crossings",
                                           self.index["crossings"], crossings))
            self.index["crossings"] += 1
            self.counts["crossings"] += n_samples
        return n_records, n_transitions, n_samples

    def publish(self):
        transform = self.rows.publish() if self.rows is not None else None
        manifest = {"schema": "studio-object-native-history-v1", "receipt": self.receipt,
                    "transition_layout": self.layout, "counts": self.counts,
                    **({"boundary_sample_layout": self.boundary_layout}
                       if self.native_boundary else {}),
                    "chunks": self.chunks,
                    **({"transform": transform} if transform is not None else {}),
                    "association": ("native branch lineage yields complete entrance and exit point edges"
                                    if transform is not None else "raw native records; no passive boundary graph")}
        encoded = (json.dumps(manifest, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
        (self.folder / "manifest.json").write_bytes(encoded)
        published = self.root / f"{int(time.time() * 1000)}-{uuid.uuid4().hex}"
        os.replace(self.folder, published)
        self.temporary.cleanup()
        return published

    def abort(self):
        if self.rows is not None:
            self.rows.abort()
        self.temporary.cleanup()


def archive_completed_native_run(tracer, output_root, receipt: dict, root_rows, *, timeout_s=60.,
                                 drain_rows=16384) -> Path:
    """Drain a submitted native pipeline until exhaustion and publish one run."""
    if not isinstance(timeout_s, (int, float)) or not np.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("archive timeout must be positive and finite")
    if type(drain_rows) is not int or not 1 <= drain_rows <= 65536:
        raise ValueError("archive drain size must be 1..65536")
    native_boundary = receipt.get("boundary", {}).get("measurement") == "native-t1-complex-v1"
    writer = NativeRunArchive(output_root, receipt, root_rows, tracer.studio_transition_layout(),
                              drain_rows=drain_rows,
                              boundary_layout=(tracer.boundary_sample_layout()
                                               if native_boundary else None))
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            records = tracer.drain_records(drain_rows)
            transitions = tracer.drain_studio_transitions(drain_rows)
            samples = tracer.drain_boundary_samples(drain_rows) if native_boundary else None
            n_records, n_transitions, n_samples = writer.write(records, transitions, samples)
            if not tracer.in_flight_count() and not n_records and not n_transitions and not n_samples:
                return writer.publish()
            if time.monotonic() >= deadline:
                raise TimeoutError("native transport did not exhaust before archive deadline")
            if not n_records and not n_transitions:
                time.sleep(.001)
    finally:
        writer.abort()


def native_boundary_graph_rows(run_folder):
    """Read measured endpoint states through the saved point graph.

    Native sample indices join points to complex amplitude, direction and
    resolved frequency. New per-edge files are grouped by source root for
    callers of this reader; old grouped archives remain readable. Unpaired
    observations remain in the raw archive.
    """
    folder = Path(run_folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    boundary = manifest["receipt"]["boundary"]
    transform = manifest["transform"]
    if (manifest.get("schema") != "studio-object-native-history-v1"
            or boundary.get("measurement") != "native-t1-complex-v1"
            or transform.get("schema") not in ("studio-boundary-points-graph-v2",
                                                "studio-boundary-point-edges-v3")):
        raise ValueError("run has no native boundary point graph")
    from .studio_boundary_observer import PassiveSphereObserver
    observer = PassiveSphereObserver(boundary)
    rotation = np.asarray(boundary["object_rotation"], np.float64)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("native boundary has no finite object rotation")

    def verified_file(entry):
        path = folder / entry["file"]
        size = 0
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(block)
                digest.update(block)
        if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError("native boundary archive checksum mismatch")
        return path

    row_path = verified_file(transform)
    columns = ("record_index", "tag", "path_id", "parent_path_id", "bounce",
               "orientation", "point_m", "direction", "path_len_m",
               "segment_medium_mat_idx", "n_bands", "frequency_hz", "frequency_pdf_hz",
               "amp_re", "amp_im")
    batches = {key: [] for key in columns}
    chunks = sorted((item for item in manifest["chunks"]
                     if item["file"].startswith("crossings-")),
                    key=lambda item: item["file"])
    for entry in chunks:
        with np.load(verified_file(entry), allow_pickle=False) as saved:
            for key in columns:
                if key == "n_bands" and key not in saved:
                    # Earlier native crossing chunks kept the zero-padded
                    # frequency lanes but omitted T1's explicit band count.
                    bands = np.count_nonzero(saved["frequency_hz"] > 0, axis=1)
                    batches[key].append(bands.astype(np.uint32))
                else:
                    batches[key].append(saved[key].copy())
    samples = {key: np.concatenate(values) if values else np.empty((0,))
               for key, values in batches.items()}
    del batches
    n = len(samples["record_index"])
    if (n != manifest["counts"]["crossings"] or
            not np.array_equal(samples["record_index"], np.arange(n, dtype=np.uint64))
            or np.any((samples["n_bands"] < 1) | (samples["n_bands"] > 32))
            or np.any((samples["frequency_hz"] <= 0) &
                      (np.arange(32)[None, :] < samples["n_bands"][:, None]))):
        raise ValueError("native boundary observation indices are incomplete")

    def graph_rows(stream):
        if transform["schema"] == "studio-boundary-points-graph-v2":
            for line in stream:
                yield json.loads(line)
            return
        for tag, group in itertools.groupby((json.loads(line) for line in stream),
                                             key=lambda edge: edge["source_root"]):
            ingress, egress, links = {}, {}, []
            for edge in group:
                a, b = int(edge["entrance_observation"]), int(edge["exit_observation"])
                p, q = edge["entrance_point_local_m"], edge["exit_point_local_m"]
                if ((a in ingress and ingress[a] != p) or
                        (b in egress and egress[b] != q)):
                    raise ValueError("native boundary point edge changes a measured point")
                ingress[a], egress[b] = p, q
                links.append((a, b))
            a_index = {observation: i for i, observation in enumerate(ingress)}
            b_index = {observation: i for i, observation in enumerate(egress)}
            yield {"source_root": tag,
                   "entrance_points": list(ingress.values()),
                   "entrance_observations": list(ingress),
                   "exit_points": list(egress.values()),
                   "exit_observations": list(egress),
                   "edges": [[a_index[a], b_index[b]] for a, b in links]}

    with row_path.open("r", encoding="utf-8") as stream:
        for row in graph_rows(stream):
            point_states = []
            for prefix, orientation in (("entrance", -1), ("exit", 1)):
                point = np.asarray(row[f"{prefix}_points"], np.float64).reshape(-1, 3)
                index = np.asarray(row[f"{prefix}_observations"], np.int64)
                if index.shape != (len(point),) or np.any(index < 0) or np.any(index >= n):
                    raise ValueError("native boundary graph has invalid point references")
                world = samples["point_m"][index]
                local = (world - observer.center) @ rotation
                if (not np.allclose(local, point, rtol=0., atol=1e-9)
                        or np.any(samples["orientation"][index] != orientation)
                        or np.any(samples["tag"][index] != row["source_root"])):
                    raise ValueError("native boundary graph point disagrees with its sample")
                point_states.append({
                    "point_local_m": point,
                    "direction_local": samples["direction"][index] @ rotation,
                    "path_len_m": samples["path_len_m"][index],
                    "path_id": samples["path_id"][index],
                    "parent_path_id": samples["parent_path_id"][index],
                    "bounce": samples["bounce"][index],
                    "segment_medium_mat_idx": samples["segment_medium_mat_idx"][index],
                    "n_bands": samples["n_bands"][index],
                    "frequency_hz": samples["frequency_hz"][index],
                    "frequency_pdf_hz": samples["frequency_pdf_hz"][index],
                    "amplitude": samples["amp_re"][index] + 1j * samples["amp_im"][index],
                    "observation_index": index,
                })
            edges = np.asarray(row["edges"], np.int64).reshape(-1, 2)
            if (np.any(edges < 0) or np.any(edges[:, 0] >= len(point_states[0]["point_local_m"]))
                    or np.any(edges[:, 1] >= len(point_states[1]["point_local_m"]))):
                raise ValueError("native boundary graph edge references an absent point")
            yield {"entrance": point_states[0], "exit": point_states[1],
                   "edges": edges, "source_root": row["source_root"],
                   "receipt": manifest["receipt"]}


def native_boundary_point_edges(run_folder):
    """Yield complete measured entrance-point to exit-point edges.

    A branched entrance produces several rows sharing its native observation
    index. Each active spectral lane is its own row with both complex states;
    empty endpoints never become transport records. Unpaired observations stay
    in the raw archive and coverage counts for provenance inspection.
    """
    for graph in native_boundary_graph_rows(run_folder):
        entrance, exit_ = graph["entrance"], graph["exit"]
        for ingress, egress in graph["edges"]:
            ingress, egress = int(ingress), int(egress)
            bands = int(entrance["n_bands"][ingress])
            if bands != int(exit_["n_bands"][egress]):
                raise ValueError("linked boundary points disagree on active spectral bands")
            for lane in range(bands):
                frequency = float(entrance["frequency_hz"][ingress, lane])
                other = float(exit_["frequency_hz"][egress, lane])
                if not np.isclose(frequency, other, rtol=1e-10, atol=0.):
                    raise ValueError("linked boundary points disagree on wavelength")
                yield {
                    "entrance_point_local_m": entrance["point_local_m"][ingress].copy(),
                    "exit_point_local_m": exit_["point_local_m"][egress].copy(),
                    "entrance_direction_local": entrance["direction_local"][ingress].copy(),
                    "exit_direction_local": exit_["direction_local"][egress].copy(),
                    "entrance_amplitude": complex(entrance["amplitude"][ingress, lane]),
                    "exit_amplitude": complex(exit_["amplitude"][egress, lane]),
                    "entrance_path_len_m": float(entrance["path_len_m"][ingress]),
                    "exit_path_len_m": float(exit_["path_len_m"][egress]),
                    "frequency_hz": frequency,
                    "frequency_pdf_hz": float(entrance["frequency_pdf_hz"][ingress]),
                    "entrance_observation": int(entrance["observation_index"][ingress]),
                    "exit_observation": int(exit_["observation_index"][egress]),
                    "entrance_bounce": int(entrance["bounce"][ingress]),
                    "exit_bounce": int(exit_["bounce"][egress]),
                    "source_root": graph["source_root"],
                    "receipt": graph["receipt"],
                }
