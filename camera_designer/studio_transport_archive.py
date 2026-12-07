"""Immutable per-object archives of completed native Studio ray histories.

This recorder does not trace, resample, select top rays, or infer branch links.
The caller installs and submits a native RayTracer and supplies the scene/object
identity and source/pose receipt. A completed run stores every drained T5 record
and every versioned Studio boundary transition as bounded pickle-free chunks.
"""
from __future__ import annotations

import hashlib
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
    "kind", "tag", "src_id", "bounce", "seg_start", "pos", "dir", "normal",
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
    data = path.read_bytes()
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data), "rows": len(next(iter(arrays.values())))}


def archive_completed_native_run(tracer, output_root, receipt: dict, root_rows, *, timeout_s=60.,
                                 drain_rows=16384) -> Path:
    """Drain a submitted native pipeline until exhaustion and publish one run.

    All T5 record kinds and native transition bytes are retained. The recorder
    deliberately does not claim per-child ancestry: native tag/src_id identify
    the submitted root, while reflected and refracted children share that tag.
    Incomplete, timed-out or failed runs never receive a published manifest.
    """
    receipt = _receipt(receipt)
    roots = np.asarray(root_rows, np.float32)
    if roots.ndim != 2 or roots.shape[1] != 12 or not len(roots) or not np.isfinite(roots).all():
        raise ValueError("archive needs the actual submitted SourceRec12 roots")
    if not isinstance(timeout_s, (int, float)) or not np.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("archive timeout must be positive and finite")
    if type(drain_rows) is not int or not 1 <= drain_rows <= 65536:
        raise ValueError("archive drain size must be 1..65536")
    root = Path(output_root).resolve() / receipt["object_digest"] / "runs"
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    with tempfile.TemporaryDirectory(prefix=".recording-", dir=root) as staging:
        folder = Path(staging)
        layout = dict(tracer.studio_transition_layout())
        if layout.get("version") != 1 or layout.get("stride", 0) <= 0:
            raise ValueError("unknown native Studio transition record layout")
        chunks = [_save_chunk(folder, "roots", 0, {"source_rec12": roots})]
        counts = {"roots": len(roots), "records": 0, "transitions": 0}
        index = {"records": 0, "transitions": 0}
        while True:
            records = tracer.drain_records(drain_rows)
            transitions = np.asarray(tracer.drain_studio_transitions(drain_rows))
            n_records = len(records["kind"])
            n_transitions = len(transitions)
            if n_records:
                if set(records) != set(_RECORD_KEYS):
                    raise ValueError("native ray record columns changed")
                arrays = {key: np.asarray(records[key]) for key in _RECORD_KEYS}
                if any(array.shape[0] != n_records for array in arrays.values()):
                    raise ValueError("native ray record columns have inconsistent lengths")
                chunks.append(_save_chunk(folder, "records", index["records"], arrays))
                index["records"] += 1
                counts["records"] += n_records
            if n_transitions:
                if transitions.dtype != np.uint8 or transitions.shape != (n_transitions, layout["stride"]):
                    raise ValueError("native Studio transition byte layout changed")
                chunks.append(_save_chunk(folder, "transitions", index["transitions"],
                                          {"raw": transitions}))
                index["transitions"] += 1
                counts["transitions"] += n_transitions
            in_flight = tracer.in_flight_count()
            if not in_flight and not n_records and not n_transitions:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("native transport did not exhaust before archive deadline")
            if not n_records and not n_transitions:
                time.sleep(.001)
        manifest = {
            "schema": "studio-object-native-history-v1",
            "receipt": receipt,
            "transition_layout": layout,
            "counts": counts,
            "chunks": chunks,
            "branch_lineage": "root identity only; native child lineage is not exposed",
        }
        encoded = (json.dumps(manifest, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
        (folder / "manifest.json").write_bytes(encoded)
        name = f"{int(time.time() * 1000)}-{uuid.uuid4().hex}"
        published = root / name
        os.replace(folder, published)
        return published
