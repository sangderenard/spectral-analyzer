"""Compact native boundary graph: entrance points, exit points, and edges.

Each completed source root contributes the observed points on a passive shell.
Native child path ancestry, rather than spatial guesswork, associates exits
with their entrance. Interior actions remain only in the raw T5 archive.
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

    def _angles(self, point, direction):
        local = self.rotation.T @ (np.asarray(point, np.float64) - self.center)
        normal = local / self.radius
        polar = float(np.arccos(np.clip(normal[2], -1, 1)))
        azimuth = float(np.arctan2(normal[1], normal[0]))
        local_dir = self.rotation.T @ np.asarray(direction, np.float64)
        inclination = float(np.arccos(np.clip(-np.dot(local_dir, normal), -1, 1)))
        tangent = local_dir - np.dot(local_dir, normal) * normal
        east = np.array([-np.sin(azimuth), np.cos(azimuth), 0.])
        north = np.cross(normal, east)
        incidence_azimuth = float(np.arctan2(np.dot(tangent, north),
                                            np.dot(tangent, east)))
        return [polar, azimuth], [inclination, incidence_azimuth]

    def publish(self):
        self.db.execute("CREATE INDEX crossing_tag_path ON crossing(tag,path_id)")
        self.db.execute("CREATE INDEX path_tag ON path(tag)")
        self.db.commit()
        path = self.folder / "transform-rows.jsonl"
        counts = {"rows": 0, "entrance_points": 0, "exit_points": 0, "edges": 0,
                  "ambiguous_roots": 0, "no_exit_roots": 0, "unknown_root_tags": 0,
                  "occluded_roots": 0, "preentry_occluded_roots": 0,
                  "unpaired_exit_points": 0}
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
                entrance_angles = []
                incidence_angles = []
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
                            angles, incidence = self._angles(point, (dx, dy, dz))
                            entrance_angles.append(angles)
                            incidence_angles.append(incidence)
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
                if not entrances and not exits:
                    continue
                row = {
                    "entrance_points": entrances,
                    "entrance_observations": entrance_observations,
                    "exit_points": exits,
                    "exit_observations": exit_observations,
                    "edges": edges,
                    "entrance_angles_rad": entrance_angles,
                    "incidence_angles_rad": incidence_angles,
                    "wavelength_nm": 299792458. / frequency * 1e9,
                    "source_root": tag,
                }
                encoded = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
                stream.write(encoded)
                digest.update(encoded)
                counts["rows"] += 1
                counts["entrance_points"] += len(row["entrance_points"])
                counts["exit_points"] += len(exits)
                counts["edges"] += len(edges)
                if blocked_paths:
                    counts["occluded_roots"] += 1
        self.db.close()
        self.db = None
        (self.folder / ".crossings.sqlite").unlink()
        return {"schema": "studio-boundary-points-graph-v2",
                "file": path.name, "sha256": digest.hexdigest(),
                "bytes": path.stat().st_size, **counts}

    def abort(self):
        if self.db is not None:
            self.db.close()
            self.db = None
