"""Audit bubble contacts on the actual dominant native exit branch.

This reads native path ancestry, hit triangles, and passive-shell crossing
indices. It does not infer contacts from a rendered image or from proximity
to a bubble. The strongest forward exit is selected only for a diagnostic;
all native entrance-to-exit edges remain in the source archives.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from camera_designer.studio_boundary_point_lookup import BoundaryPointLookup
from examples.studio_bubble_distortion import RECEIVER_Z_M, strongest_forward
from examples.studio_sphere_residual_trial import root_rows


def dominant_bubble_signatures(run: Path) -> np.ndarray:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    lookup = BoundaryPointLookup.from_runs([run])
    root_count = manifest["counts"]["roots"]
    record_chunks = [item for item in manifest["chunks"]
                     if item["file"].startswith("records-")]
    max_path = 0
    for item in record_chunks:
        with np.load(run / item["file"], allow_pickle=False) as saved:
            max_path = max(max_path, int(saved["path_id"].max()))
    parent = np.zeros(max_path + 1, np.int64)
    bubble_bits = np.zeros(max_path + 1, np.uint64)
    for item in record_chunks:
        with np.load(run / item["file"], allow_pickle=False) as saved:
            path = saved["path_id"].astype(np.int64)
            parent[path] = saved["parent_path_id"].astype(np.int64)
            hit = saved["hit_tri"]
            marked = (hit > 0) & (hit <= 64)
            np.bitwise_or.at(bubble_bits, path[marked],
                             np.left_shift(np.uint64(1),
                                           (hit[marked] - 1).astype(np.uint64)))
    if not np.all(parent[1:] < np.arange(1, len(parent))):
        raise ValueError("native path IDs do not follow parent-before-child order")
    for path in range(1, len(parent)):
        if parent[path]:
            bubble_bits[path] |= bubble_bits[parent[path]]
    crossing_paths = []
    crossing_ids = []
    for item in manifest["chunks"]:
        if item["file"].startswith("crossings-"):
            with np.load(run / item["file"], allow_pickle=False) as saved:
                crossing_paths.append(saved["path_id"].copy())
                crossing_ids.append(saved["record_index"].copy())
    crossing_paths = np.concatenate(crossing_paths)
    crossing_ids = np.concatenate(crossing_ids)
    if (len(crossing_paths) != manifest["counts"]["crossings"] or
            not np.array_equal(crossing_ids, np.arange(len(crossing_ids)))):
        raise ValueError("native crossing index is incomplete")
    entrance = lookup.entrance_amplitude
    transfer = np.divide(lookup.exit_amplitude, entrance,
                         out=np.zeros_like(lookup.exit_amplitude),
                         where=np.abs(entrance) > 0)
    power = np.abs(transfer) ** 2
    point = lookup.exit_point_local_m
    direction = lookup.exit_direction_local
    travel = (RECEIVER_Z_M - point[:, 2]) / np.where(direction[:, 2] == 0, 1,
                                                    direction[:, 2])
    forward = (point[:, 2] > 0) & (direction[:, 2] > .01) & (travel > 0)
    best = np.full(root_count, -1, np.int64)
    best_power = np.zeros(root_count)
    for edge in np.flatnonzero(forward):
        root = int(lookup.source_root[edge])
        if power[edge] > best_power[root]:
            best[root], best_power[root] = edge, power[edge]
    signatures = np.zeros(root_count, np.uint64)
    selected = best >= 0
    observation = lookup.exit_observation[best[selected]].astype(np.int64)
    signatures[selected] = bubble_bits[crossing_paths[observation]]
    return signatures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clear_run", type=Path)
    parser.add_argument("bubble_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    clear_roots = root_rows(args.clear_run)
    bubble_roots = root_rows(args.bubble_run)
    if not np.array_equal(clear_roots, bubble_roots):
        raise ValueError("branch-lineage audit needs identical submitted native roots")
    count = len(clear_roots)
    clear, _, clear_edges = strongest_forward(args.clear_run, count)
    bubble, _, bubble_edges = strongest_forward(args.bubble_run, count)
    paired = np.isfinite(clear).all(axis=1) & np.isfinite(bubble).all(axis=1)
    delta = np.linalg.norm(bubble - clear, axis=1) * 1000
    changed = paired & (delta > .1)
    signatures = dominant_bubble_signatures(args.bubble_run)
    contact = signatures != 0
    misses = np.flatnonzero(changed & ~contact)
    result = {"schema": "native-dominant-branch-bubble-lineage-v1",
              "roots": count, "paired_forward": int(paired.sum()),
              "changed_over_0_1mm": int(changed.sum()),
              "dominant_branch_contact": int((paired & contact).sum()),
              "changed_contact": int((changed & contact).sum()),
              "changed_no_contact": int(len(misses)),
              "unchanged_contact": int((paired & ~changed & contact).sum()),
              "unmatched_source_roots": misses.tolist(),
              "unmatched_change_mm": delta[misses].tolist(),
              "distinct_signatures": int(len(np.unique(signatures[paired]))),
              "max_bubbles_on_dominant_branch": max(int(v).bit_count()
                                                        for v in signatures),
              "native_edges": {"clear": clear_edges, "bubble": bubble_edges}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
