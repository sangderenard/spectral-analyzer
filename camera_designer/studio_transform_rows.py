"""Compact native boundary graph: one complete entrance-to-exit edge per row.

Native child path ancestry, rather than spatial guesswork, associates measured
exit points with entrance points. Unpaired observations and interior actions
remain in the native archive; a graph row never has a missing endpoint.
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
        self.db.execute("CREATE TABLE path (tag TEXT, path_id INTEGER PRIMARY KEY, parent_path_id INTEGER)")
        self.db.execute("CREATE TABLE crossing (tag TEXT, path_id INTEGER, record_index INTEGER, distance_m REAL, orientation INTEGER, px REAL, py REAL, pz REAL, dx REAL, dy REAL, dz REAL)")
        self.db.execute("CREATE TABLE occluded (tag TEXT, path_id INTEGER, PRIMARY KEY(tag,path_id))")
        self.db.execute("CREATE TABLE preentry_occluded (tag TEXT PRIMARY KEY)")
        self.count = 0

    def add_paths(self, records):
        rows = [(str(int(tag)), int(path), int(parent))
                for tag, path, parent in zip(records["tag"], records["path_id"],
                                             records["parent_path_id"]) if path]
        self.db.executemany("INSERT OR IGNORE INTO path VALUES (?,?,?)", rows)
        self.db.commit()

    def add(self, crossings):
        rows = [
            (str(int(tag)), int(path), int(index), float(distance), int(orientation),
             *map(float, point), *map(float, direction))
            for tag, path, index, distance, orientation, point, direction in zip(
                crossings["tag"], crossings["path_id"], crossings["record_index"],
                crossings["distance_from_seg_start_m"], crossings["orientation"],
                crossings["point_m"], crossings["direction"])
        ]
        self.db.executemany("INSERT INTO crossing VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        self.db.commit()
        self.count += len(rows)

    def exclude_native_fixture_hits(self, records):
        """Classify fixture strikes against the measured object shell."""
        start = self.non_object_triangle_start
        if start is None:
            return
        kind = np.asarray(records["kind"])
        hit = np.asarray(records["hit_tri"])
        point = np.asarray(records["pos"], np.float64)
        inside = np.linalg.norm(point - self.center, axis=1) <= self.radius + 1e-6
        blocked = np.flatnonzero((kind == 0) & (hit >= start) & inside)
        self.db.executemany(
            "INSERT OR IGNORE INTO occluded VALUES (?,?)",
            [(str(int(records["tag"][i])), int(records["path_id"][i]))
             for i in blocked if records["path_id"][i]])
        # A fixture can stop a source before T1 observes an entrance point.
        # Count it only when continuing the native incident segment would
        # intersect the shell beyond the strike. This is a coverage gap, not
        # an invented boundary observation or a transport graph edge.
        start_point = np.asarray(records["seg_start"], np.float64)
        travel = point - start_point
        length = np.linalg.norm(travel, axis=1)
        direction = np.divide(travel, length[:, None],
                              out=np.zeros_like(travel), where=length[:, None] > 0)
        relative = start_point - self.center
        half_b = np.sum(relative * direction, axis=1)
        discriminant = half_b ** 2 - (np.sum(relative * relative, axis=1) - self.radius ** 2)
        entry_distance = -half_b - np.sqrt(np.maximum(discriminant, 0))
        before_entry = (kind == 0) & (hit >= start) & ~inside & (length > 0) & \
            (discriminant > 0) & (entry_distance > length + 1e-7)
        self.db.executemany(
            "INSERT OR IGNORE INTO preentry_occluded VALUES (?)",
            [(str(int(records["tag"][i])),) for i in np.flatnonzero(before_entry)])
        self.db.commit()

    def _local_point(self, xyz):
        return (self.rotation.T @ (np.asarray(xyz, np.float64) - self.center)).tolist()

    def publish(self):
        self.db.execute("CREATE INDEX crossing_tag_path ON crossing(tag,path_id)")
        self.db.execute("CREATE INDEX path_tag ON path(tag)")
        self.db.commit()
        path = self.folder / "transform-rows.jsonl"
        counts = {"rows": 0, "entrance_points": 0, "exit_points": 0, "edges": 0,
                  "ambiguous_roots": 0, "no_exit_roots": 0, "unknown_root_tags": 0,
                  "occluded_roots": 0, "preentry_occluded_roots": 0,
                  "unpaired_entrance_points": 0, "unpaired_exit_points": 0}
        counts["preentry_occluded_roots"] = self.db.execute(
            "SELECT COUNT(*) FROM preentry_occluded WHERE NOT EXISTS "
            "(SELECT 1 FROM crossing WHERE crossing.tag=preentry_occluded.tag)"
        ).fetchone()[0]
        digest = hashlib.sha256()
        with path.open("wb") as stream:
            for (tag_text,) in self.db.execute("SELECT DISTINCT tag FROM crossing"):
                tag = int(tag_text)
                if not 0 <= tag < len(self.roots):
                    counts["unknown_root_tags"] += 1
                    continue
                frequency = float(self.roots[tag, 8])
                if not np.isfinite(frequency) or frequency <= 0:
                    counts["unknown_root_tags"] += 1
                    continue
                parents = {int(pid): int(parent) for pid, parent in
                           self.db.execute("SELECT path_id,parent_path_id FROM path WHERE tag=?",
                                           (tag_text,))}
                events = {}
                for event in self.db.execute(
                    "SELECT path_id,record_index,distance_m,orientation,px,py,pz,dx,dy,dz "
                    "FROM crossing WHERE tag=? ORDER BY record_index,distance_m", (tag_text,)):
                    events.setdefault(int(event[0]), []).append(event[1:])
                blocked_paths = {int(row[0]) for row in self.db.execute(
                    "SELECT path_id FROM occluded WHERE tag=?", (tag_text,))}
                if not parents or any(pid == 0 or pid not in parents for pid in events):
                    counts["ambiguous_roots"] += 1
                    continue
                entrances = []
                entrance_observations = []
                exits = []
                exit_observations = []
                edges = []
                states = {}
                visiting = set()

                def end_state(pid):
                    if pid in states:
                        return states[pid]
                    if pid in visiting:
                        raise ValueError("native ray ancestry contains a cycle")
                    visiting.add(pid)
                    parent = parents[pid]
                    if parent:
                        if parent not in parents:
                            raise ValueError("native ray ancestry is incomplete")
                        active, blocked = end_state(parent)
                    else:
                        active, blocked = None, False
                    for event in sorted(events.get(pid, []), key=lambda e: (e[0], e[1])):
                        observation, _, orientation, px, py, pz, dx, dy, dz = event
                        point = (px, py, pz)
                        if orientation == -1:
                            active = len(entrances)
                            entrances.append(self._local_point(point))
                            entrance_observations.append(int(observation))
                            blocked = False
                        elif active is not None:
                            if not blocked:
                                exits.append(self._local_point(point))
                                exit_observations.append(int(observation))
                                edges.append([active, len(exits) - 1])
                            active = None
                        else:
                            exits.append(self._local_point(point))
                            exit_observations.append(int(observation))
                            counts["unpaired_exit_points"] += 1
                    if pid in blocked_paths and active is not None:
                        blocked = True
                    visiting.remove(pid)
                    states[pid] = (active, blocked)
                    return states[pid]

                try:
                    for pid in sorted(parents):
                        end_state(pid)
                except ValueError:
                    counts["ambiguous_roots"] += 1
                    continue
                if not exits:
                    counts["no_exit_roots"] += 1
                counts["entrance_points"] += len(entrances)
                counts["exit_points"] += len(exits)
                counts["edges"] += len(edges)
                counts["unpaired_entrance_points"] += len(entrances) - len({i for i, _ in edges})
                for ingress, egress in edges:
                    row = {"entrance_point_local_m": entrances[ingress],
                           "exit_point_local_m": exits[egress],
                           "entrance_observation": entrance_observations[ingress],
                           "exit_observation": exit_observations[egress],
                           "source_root": tag}
                    encoded = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
                    stream.write(encoded)
                    digest.update(encoded)
                    counts["rows"] += 1
                if blocked_paths:
                    counts["occluded_roots"] += 1
        self.db.close()
        self.db = None
        (self.folder / ".crossings.sqlite").unlink()
        return {"schema": "studio-boundary-point-edges-v3",
                "file": path.name, "sha256": digest.hexdigest(),
                "bytes": path.stat().st_size, **counts}

    def abort(self):
        if self.db is not None:
            self.db.close()
            self.db = None
