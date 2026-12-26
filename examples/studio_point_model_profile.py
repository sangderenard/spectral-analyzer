"""Measure the existing archived point-tree model on native marble scans.

No generated exit rows or synthetic lookup data enter this profile. The input
runs are complete native T1 entrance/exit archives. Each model query uses the
incumbent BoundaryPointKernel, and cold queries reset its lazy differential
fit cache so subsequent image sizes do not borrow training work from earlier
measurements. Warm queries retain that cache.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from camera_designer.studio_boundary_point_lookup import (
    build_boundary_point_record, load_boundary_point_record)
from examples.studio_bubble_distortion import (
    C, WAVELENGTH_NM, entrance_grid)


def mapped(kernel, origins: np.ndarray) -> tuple[int, int, int]:
    frequency = C / (WAVELENGTH_NM * 1e-9)
    supported = forward_supported = branches = 0
    for start in range(0, len(origins), 1024):
        points = origins[start:start+1024]
        result = kernel.map_camera_rays(
            points, np.repeat([[0., 0., 1.]], len(points), axis=0),
            np.full(len(points), frequency))
        supported += int(np.count_nonzero(np.diff(result["offsets"])))
        branches += int(result["offsets"][-1])
        forward = (result["exit_point_local_m"][:, 2] > 0) & (
            result["exit_direction_local"][:, 2] > .01)
        parent = np.repeat(np.arange(len(points)), np.diff(result["offsets"]))
        forward_supported += len(np.unique(parent[forward]))
    return supported, forward_supported, branches


def archive_bytes(run: Path) -> int:
    return sum(file.stat().st_size for file in run.iterdir() if file.is_file())


def tree_and_empirical(kernel, origins: np.ndarray) -> dict:
    frequency = C / (WAVELENGTH_NM * 1e-9)
    radius = kernel.lookup.boundary_radius_m
    z = -np.sqrt(radius*radius-origins[:, 0]**2-origins[:, 1]**2)
    points = np.column_stack((origins[:, :2], z))
    direction = np.repeat([[0., 0., 1.]], len(points), axis=0)
    features = kernel._features(points, direction, np.full(len(points), frequency))
    times = {}
    for neighbors in (1, 32):
        started = time.perf_counter()
        kernel.tree.query(features, k=neighbors,
                          distance_upper_bound=kernel.support_radius)
        times[f"tree_k{neighbors}_s"] = time.perf_counter()-started
    started = time.perf_counter()
    branches = supported = 0
    for offset in range(0, len(points), 128):
        p = points[offset:offset+128]
        d = direction[offset:offset+128]
        result = kernel.query(p, d, np.full(len(p), frequency))
        branches += int(result["offsets"][-1])
        supported += int(np.count_nonzero(np.diff(result["offsets"])))
    times.update({"empirical_query_s": time.perf_counter()-started,
                  "empirical_branches": branches,
                  "empirical_supported_roots": supported})
    return times


def measure(name: str, run: Path, sizes: list[int]) -> list[dict]:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    started = time.perf_counter()
    record = build_boundary_point_record(
        [run], point_width_m=.0008, direction_width_rad=.08,
        relative_frequency_width=.01, neighbors=32, support_radius=2.5)
    build_s = time.perf_counter()-started
    started = time.perf_counter()
    kernel = load_boundary_point_record(record, [run])
    load_s = time.perf_counter()-started
    lookup = kernel.lookup
    array_bytes = sum(value.nbytes for value in vars(lookup).values()
                      if isinstance(value, np.ndarray)) + sum(
                          value.nbytes for value in vars(kernel).values()
                          if isinstance(value, np.ndarray))
    output = []
    for side in sizes:
        origins, _ = entrance_grid(side)
        kernel._differentials.clear()
        started = time.perf_counter()
        supported, forward_supported, branches = mapped(kernel, origins)
        cold_s = time.perf_counter()-started
        fitted_edges = len(kernel._differentials)
        started = time.perf_counter()
        warm_supported, warm_forward, warm_branches = mapped(kernel, origins)
        warm_s = time.perf_counter()-started
        if (warm_supported, warm_forward, warm_branches) != (
                supported, forward_supported, branches):
            raise RuntimeError("warm point-model query changed its support")
        row = {"case": name, "side": side, "query_roots": len(origins),
               "native_training_roots": manifest["counts"]["roots"],
               "native_archive_edges": len(lookup.frequency_hz),
               "tree_entrance_keys": len(kernel.keys),
               "archive_mb": archive_bytes(run)/1e6,
               "model_array_payload_mb": array_bytes/1e6,
               "model_build_s": build_s, "model_load_s": load_s,
               "cold_query_s": cold_s, "warm_query_s": warm_s,
               "fitted_anchor_edges": fitted_edges,
               "supported_roots": supported,
               "forward_supported_roots": forward_supported,
               "predicted_branches": branches,
               "support_fraction": supported/len(origins),
               "forward_support_fraction": forward_supported/len(origins),
               "probe_supported_edges": record["differential_probe"]["supported_edges"],
               "probe_sampled_edges": record["differential_probe"]["sampled_edges"]}
        row.update(tree_and_empirical(kernel, origins))
        output.append(row)
        print(json.dumps(row), flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", action="append", required=True,
                        help="name=path-to-native-run (repeatable)")
    parser.add_argument("--sizes", default="32,64,128")
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",")]
    if not sizes or any(not 16 <= size <= 256 for size in sizes):
        parser.error("query sizes must be 16..256")
    rows = []
    for item in args.case:
        if "=" not in item:
            parser.error("each --case needs name=path")
        name, path = item.split("=", 1)
        rows.extend(measure(name, Path(path), sizes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
