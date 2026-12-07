"""Compact entrance -> exit_points[] rows for passive native shell scans.

Only completed native root tags with one incoming shell crossing are admitted.
The output contains no interior interactions. Ambiguous reentry roots stay in
the raw evidence and are counted, never silently fitted into a transform.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np


class TransformRows:
    def __init__(self, folder, roots, boundary):
        self.folder = Path(folder)
        self.roots = np.asarray(roots, np.float32)
        self.center = np.asarray(boundary["center_m"], np.float64)
        self.rotation = np.asarray(boundary["object_rotation"], np.float64)
        self.radius = float(boundary["radius_m"])
        self.non_object_triangle_start = boundary.get("non_object_triangle_start")
        self.db = sqlite3.connect(self.folder / ".crossings.sqlite")
        self.db.execute("CREATE TABLE crossing (tag TEXT, orientation INTEGER, px REAL, py REAL, pz REAL, dx REAL, dy REAL, dz REAL)")
        self.db.execute("CREATE TABLE occluded (tag TEXT PRIMARY KEY)")
        self.count = 0

    def add(self, crossings):
        rows = [
            (str(int(tag)), int(orientation), *map(float, point), *map(float, direction))
            for tag, orientation, point, direction in zip(
                crossings["tag"], crossings["orientation"],
                crossings["point_m"], crossings["direction"])
        ]
        self.db.executemany("INSERT INTO crossing VALUES (?,?,?,?,?,?,?,?)", rows)
        self.db.commit()
        self.count += len(rows)

    def exclude_native_fixture_hits(self, records):
        """A clamp or frame hit inside the shell invalidates that root's object row."""
        start = self.non_object_triangle_start
        if start is None:
            return
        kind = np.asarray(records["kind"])
        hit = np.asarray(records["hit_tri"])
        point = np.asarray(records["pos"], np.float64)
        inside = np.linalg.norm(point - self.center, axis=1) <= self.radius + 1e-6
        blocked = np.flatnonzero((kind == 0) & (hit >= start) & inside)
        self.db.executemany("INSERT OR IGNORE INTO occluded(tag) VALUES (?)",
                            [(str(int(tag)),) for tag in np.asarray(records["tag"])[blocked]])
        self.db.commit()

    def publish(self):
        self.db.execute("CREATE INDEX crossing_tag ON crossing(tag)")
        self.db.commit()
        path = self.folder / "transform-rows.jsonl"
        counts = {"rows": 0, "exit_points": 0, "ambiguous_roots": 0,
                  "no_exit_roots": 0, "unknown_root_tags": 0,
                  "occluded_roots": 0}
        digest = hashlib.sha256()
        with path.open("wb") as stream:
            for (tag_text,) in self.db.execute("SELECT DISTINCT tag FROM crossing"):
                tag = int(tag_text)
                if not 0 <= tag < len(self.roots):
                    counts["unknown_root_tags"] += 1
                    continue
                if self.db.execute("SELECT 1 FROM occluded WHERE tag=?", (tag_text,)).fetchone():
                    counts["occluded_roots"] += 1
                    continue
                if np.linalg.norm(self.roots[tag, :3].astype(np.float64) - self.center) <= self.radius:
                    counts["ambiguous_roots"] += 1
                    continue
                events = list(self.db.execute(
                    "SELECT orientation,px,py,pz,dx,dy,dz FROM crossing WHERE tag=?",
                    (tag_text,)))
                incoming = [event for event in events if event[0] == -1]
                if len(incoming) != 1:
                    counts["ambiguous_roots"] += 1
                    continue
                outgoing = [event for event in events if event[0] == 1]
                if not outgoing:
                    counts["no_exit_roots"] += 1
                    continue
                entry = incoming[0]
                entry_point = np.asarray(entry[1:4], np.float64)
                entry_dir = np.asarray(entry[4:7], np.float64)
                local = self.rotation.T @ (entry_point - self.center)
                normal = local / self.radius
                polar = float(np.arccos(np.clip(normal[2], -1, 1)))
                azimuth = float(np.arctan2(normal[1], normal[0]))
                local_dir = self.rotation.T @ entry_dir
                inclination = float(np.arccos(np.clip(-np.dot(local_dir, normal), -1, 1)))
                tangent = local_dir - np.dot(local_dir, normal) * normal
                east = np.array([-np.sin(azimuth), np.cos(azimuth), 0.])
                north = np.cross(normal, east)
                incidence_azimuth = float(np.arctan2(np.dot(tangent, north),
                                                    np.dot(tangent, east)))
                exits = [(self.rotation.T @ (np.asarray(event[1:4], np.float64)
                                             - self.center)).tolist()
                         for event in outgoing]
                frequency = float(self.roots[tag, 8])
                if not np.isfinite(frequency) or frequency <= 0:
                    counts["unknown_root_tags"] += 1
                    continue
                row = {
                    "entrance_angles_rad": [polar, azimuth],
                    "incidence_angles_rad": [inclination, incidence_azimuth],
                    "wavelength_nm": 299792458. / frequency * 1e9,
                    "entrance_point": local.tolist(),
                    "exit_points": exits,
                    "source_root": tag,
                }
                encoded = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
                stream.write(encoded)
                digest.update(encoded)
                counts["rows"] += 1
                counts["exit_points"] += len(exits)
        self.db.close()
        self.db = None
        (self.folder / ".crossings.sqlite").unlink()
        return {"schema": "studio-boundary-input-to-exit-points-v1",
                "file": path.name, "sha256": digest.hexdigest(),
                "bytes": path.stat().st_size, **counts}

    def abort(self):
        if self.db is not None:
            self.db.close()
            self.db = None
