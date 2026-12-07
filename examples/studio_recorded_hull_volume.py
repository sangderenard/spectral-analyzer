"""Bake a restricted camera-path volume from a real native clear-sphere scan.

This is a visibility/performance proof, not a replacement for the full
entrance-point/direction/frequency point model. The volume parameterizes two
shell coordinates and one camera position at one measured wavelength. Every
stored branch comes from the archived native scan via BoundaryPointKernel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from camera_designer.studio_boundary_point_lookup import (
    build_boundary_point_record, load_boundary_point_record)
from tests.test_studio_boundary_point_kernel import _scan


RADIUS_M = .011
CAMERA_Z_M = -.05
CAMERA_X_M = .004
WAVELENGTH_NM = 550.
MAX_BRANCHES = 4


def bake(out: Path, *, side: int = 32, views: int = 17) -> dict:
    if not 8 <= side <= 128 or not 3 <= views <= 65:
        raise ValueError("side must be 8..128 and views 3..65")
    out.mkdir(parents=True, exist_ok=True)
    scan = _scan(out, [-.004, 0., .004], [-.12, 0., .12],
                 "recorded-hull-volume", y=[-.004, 0., .004],
                 tilt_y=[-.12, 0., .12])
    record = build_boundary_point_record(
        [scan], point_width_m=.004, direction_width_rad=.12,
        relative_frequency_width=.02, neighbors=64, support_radius=2.)
    kernel = load_boundary_point_record(record, [scan])
    frequency = 299792458. / (WAVELENGTH_NM * 1e-9)
    # Depth is camera slice * MAX_BRANCHES + the native exit branch ordinal.
    shape = (views * MAX_BRANCHES, side, side, 4)
    exit_point = np.zeros(shape, np.float32)
    exit_direction = np.zeros(shape, np.float32)
    supported = sampled = branches = 0
    largest_branch_count = 0
    for view in range(views):
        eye = np.array([CAMERA_X_M * (2 * view / (views - 1) - 1),
                        0., CAMERA_Z_M], np.float64)
        points = []
        directions = []
        cells = []
        for j in range(side):
            y = RADIUS_M * (2 * (j + .5) / side - 1)
            for i in range(side):
                x = RADIUS_M * (2 * (i + .5) / side - 1)
                rr = x * x + y * y
                if rr >= RADIUS_M * RADIUS_M:
                    continue
                point = np.array([x, y, -np.sqrt(RADIUS_M**2 - rr)])
                direction = point - eye
                direction /= np.linalg.norm(direction)
                if np.dot(point, direction) >= 0:
                    continue
                points.append(point)
                directions.append(direction)
                cells.append((j, i))
        sampled += len(cells)
        for start in range(0, len(cells), 256):
            p = np.asarray(points[start:start + 256])
            d = np.asarray(directions[start:start + 256])
            result = kernel.predict(p, d, np.full(len(p), frequency))
            for q, (j, i) in enumerate(cells[start:start + 256]):
                first, last = result["offsets"][q:q + 2]
                count = int(last - first)
                largest_branch_count = max(largest_branch_count, count)
                if count > MAX_BRANCHES:
                    raise RuntimeError(f"{count} native branches exceed {MAX_BRANCHES} texture layers")
                if count:
                    supported += 1
                for branch, edge in enumerate(range(first, last)):
                    z = view * MAX_BRANCHES + branch
                    exit_point[z, j, i, :3] = result["exit_point_local_m"][edge]
                    exit_point[z, j, i, 3] = 1.
                    exit_direction[z, j, i, :3] = result["exit_direction_local"][edge]
                    exit_direction[z, j, i, 3] = float(
                        abs(result["complex_transfer"][edge] *
                            result["sample_weight"][edge]) ** 2)
                    branches += 1
    point_path = out / "exit-point.rgba32f"
    direction_path = out / "exit-direction.rgba32f"
    exit_point.tofile(point_path)
    exit_direction.tofile(direction_path)
    receipt = {
        "schema": "studio-recorded-hull-volume-proof-v1",
        "source": "native T1 archived clear-sphere scan and BoundaryPointKernel.predict",
        "scan": str(scan), "wavelength_nm": WAVELENGTH_NM,
        "radius_m": RADIUS_M, "camera_z_m": CAMERA_Z_M,
        "camera_x_span_m": [-CAMERA_X_M, CAMERA_X_M],
        "side": side, "views": views, "branch_layers": MAX_BRANCHES,
        "sampled_inputs": sampled, "supported_inputs": supported,
        "stored_exit_branches": branches, "largest_branch_count": largest_branch_count,
        "point_texture": point_path.name, "direction_texture": direction_path.name,
        "limitations": ["one measured wavelength", "one horizontal camera path",
                        "nearest-neighbor volume sampling", "fixture backdrop"]}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--side", type=int, default=32)
    parser.add_argument("--views", type=int, default=17)
    args = parser.parse_args()
    print(json.dumps(bake(args.out, side=args.side, views=args.views), indent=2))
