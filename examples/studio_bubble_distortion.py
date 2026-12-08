"""Bake and plot native 550 nm transport through a Studio air-bubble marble.

The cavity locations come from Studio's generateAirBubbles, and both the clear
control and cavity marble use the native exact-sphere/air-region tracer. Every
entrance-to-exit branch remains in the archived native runs. The chart selects
the strongest forward exit per root solely to make one readable displacement
field; no synthetic optical path or fitted interpolation enters this image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np

from camera_designer.studio_transport_archive import (
    archive_completed_native_run, native_boundary_point_edges)
from ray_tracer_bridge import per_tri_spectral_to_mat_buf
import _spectral_kernels as native


C = 299792458.
WAVELENGTH_NM = 550.
GLASS_RADIUS_M = .01
HULL_RADIUS_M = .011
EYE_Z_M = -.03
RECEIVER_Z_M = .04


def studio_bubbles(module: Path, count: int, seed: int) -> list[dict]:
    code = ("import {pathToFileURL} from 'node:url';"
            "const {generateAirBubbles}=await import(pathToFileURL(process.argv[1]).href);"
            "console.log(JSON.stringify(generateAirBubbles({count:Number(process.argv[2]),"
            "seed:Number(process.argv[3])}))); ")
    completed = subprocess.run(
        ["node", "--input-type=module", "-e", code, str(module.resolve()),
         str(count), str(seed)], check=True, capture_output=True, text=True)
    bubbles = json.loads(completed.stdout)
    if (len(bubbles) != count or any(
            bubble.get("positiveMedium") != "shell" or
            bubble.get("negativeMedium") != "air" for bubble in bubbles)):
        raise ValueError("Studio bubble generator did not return glass/air cavities")
    return bubbles


def entrance_grid(side: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[:side, :side]
    x = GLASS_RADIUS_M * (2 * (x + .5) / side - 1)
    y = GLASS_RADIUS_M * (2 * (y + .5) / side - 1)
    accepted = x*x + y*y < (GLASS_RADIUS_M * .995)**2
    return np.column_stack((x[accepted], y[accepted],
                            np.full(int(accepted.sum()), EYE_Z_M))), np.flatnonzero(accepted)


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def scan(out: Path, origins: np.ndarray, bubbles: list[dict], *,
         max_bounces: int, directions: np.ndarray | None = None,
         timeout_s: float = 240., drain_rows: int = 16384) -> Path:
    frequency = C / (WAVELENGTH_NM * 1e-9)
    count = 1 + len(bubbles)
    centers = np.array([[0., 0., 0.]] +
                       [bubble["center"] for bubble in bubbles], np.float64)
    centers[1:] *= GLASS_RADIUS_M
    radii = np.array([GLASS_RADIUS_M] +
                     [bubble["radius"] * GLASS_RADIUS_M for bubble in bubbles])
    triangles = np.zeros((count, 9), np.float64)
    triangles[:, :3] = centers
    triangles[:, 3:6] = centers
    triangles[:, 6:9] = centers
    normals = np.repeat([[0., 0., 1.]], count, axis=0)
    zeros = np.zeros((count, 1), np.float64)
    ids, materials, material_count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, np.array([frequency]),
        transmittance_bands=np.ones((count, 1)),
        ior_real_bands=np.full((count, 1), 1.5))
    tracer = native.RayTracer(
        count, triangles, normals, ids, materials, material_count,
        np.array([frequency]), C, np.zeros(1))
    roots = np.zeros((len(origins), 12), np.float32)
    if directions is None:
        directions = np.repeat([[0., 0., 1.]], len(origins), axis=0)
    directions = np.asarray(directions, np.float64)
    if directions.shape != origins.shape or not np.allclose(
            np.linalg.norm(directions, axis=1), 1., atol=1e-8):
        raise ValueError("one native unit direction is required per origin")
    roots[:, :3] = origins
    roots[:, 4:7] = directions
    roots[:, 8] = frequency
    roots[:, 10] = 1.
    description = {"glass_radius_m": GLASS_RADIUS_M, "glass_n_550nm": 1.5,
                   "bubble_regions": bubbles}
    boundary = {"kind": "passive-sphere-observer-v1",
                "center_m": [0., 0., 0.], "radius_m": HULL_RADIUS_M,
                "exact_sphere_radius_m": GLASS_RADIUS_M,
                "object_rotation": np.eye(3).tolist(),
                "measurement": "native-t1-complex-v1"}
    try:
        tracer.set_studio_regions(
            np.array([[0, int(ids[0])], [3, -1]], np.int32),
            np.array([0] + [1] * len(bubbles), np.int32)) if bubbles else (
            tracer.set_studio_regions(
                np.array([[0, int(ids[0])]], np.int32),
                np.array([0], np.int32)))
        spheres = np.column_stack((centers, radii, np.arange(count)))
        tracer.set_studio_spheres(spheres)
        tracer.set_observation_sphere(np.zeros(3), HULL_RADIUS_M)
        tracer.set_force_cpu_t5(True)
        if bubbles:
            inside = tracer.resolve_studio_medium(
                centers[1], np.array([0., 0., 1.]), np.array([frequency]))
            if not np.isclose(inside["n_real"][0], 1.):
                raise RuntimeError("native bubble interior is not air")
        tracer.submit_rays(
            origins, directions,
            np.ones((len(origins), 1), np.complex128),
            max_bounces=max_bounces, max_children=2, min_amplitude=1e-10)
        return archive_completed_native_run(tracer, out, {
            "object_digest": digest(description),
            "scene_digest": digest({**description, "wavelength_nm": WAVELENGTH_NM,
                                    "hull_radius_m": HULL_RADIUS_M}),
            "source": {"kind": "native-parallel-550nm-entrance-grid",
                       "root_count": len(origins)},
            "gimbal_pose": {"yaw_deg": 0., "pitch_deg": 0.},
            "spectrum": {"wavelengths_nm": [WAVELENGTH_NM]},
            "transport": {"kernel": "native-t5", "max_bounces": max_bounces,
                          "min_amplitude": 1e-10},
            "boundary": boundary,
        }, roots, timeout_s=timeout_s, drain_rows=drain_rows)
    finally:
        tracer.stop_pipeline()


def strongest_forward(run: Path, count: int) -> tuple[np.ndarray, np.ndarray, int]:
    destination = np.full((count, 2), np.nan)
    power = np.zeros(count)
    branches = 0
    for edge in native_boundary_point_edges(run):
        branches += 1
        root = int(edge["source_root"])
        if root < 0 or root >= count:
            raise ValueError("native edge references an unknown input root")
        point, direction = edge["exit_point_local_m"], edge["exit_direction_local"]
        if direction[2] <= .01 or point[2] <= 0:
            continue
        t = (RECEIVER_Z_M - point[2]) / direction[2]
        if t <= 0 or abs(edge["entrance_amplitude"]) == 0:
            continue
        weight = abs(edge["exit_amplitude"] / edge["entrance_amplitude"]) ** 2
        if weight > power[root]:
            destination[root] = point[:2] + t * direction[:2]
            power[root] = weight
    return destination, power, branches


def plot(image: Path, origins: np.ndarray, grid_indices: np.ndarray,
         side: int, clear: np.ndarray, bubbly: np.ndarray,
         bubbles: list[dict]) -> dict:
    clear_delta = (clear - origins[:, :2]) * 1000
    bubbly_delta = (bubbly - origins[:, :2]) * 1000
    bubble_delta = (bubbly - clear) * 1000
    def grid(values: np.ndarray) -> np.ndarray:
        canvas = np.full((side * side,) + values.shape[1:], np.nan)
        canvas[grid_indices] = values
        return canvas.reshape((side, side) + values.shape[1:])
    fields = [grid(bubbly_delta[:, 0]), grid(bubbly_delta[:, 1]),
              grid(np.linalg.norm(bubbly_delta, axis=1)),
              grid(np.linalg.norm(bubble_delta, axis=1))]
    titles = ["Bubbly marble: horizontal shift", "Bubbly marble: vertical shift",
              "Bubbly marble: total shift", "Added shift from air bubbles"]
    cmaps = ["coolwarm", "coolwarm", "magma", "magma"]
    supported = np.isfinite(clear).all(axis=1) & np.isfinite(bubbly).all(axis=1)
    if not np.any(supported):
        raise RuntimeError("native scan produced no paired transmitted rays")
    extent = (-10., 10., -10., 10.)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
    # Grazing exits can intercept this distant plane metres away. Keep those
    # native values in the archive, but clip the diagnostic colour range so
    # the millimetre-scale cavity structure is visible.
    display_limit_mm = 100.
    for i, (ax, data, title, cmap) in enumerate(zip(axes.flat, fields, titles, cmaps)):
        ax.set_facecolor("#202936")
        limits = (-display_limit_mm, display_limit_mm) if i < 2 else (
            0, display_limit_mm)
        artist = ax.imshow(np.ma.masked_invalid(data), origin="lower", extent=extent,
                           vmin=limits[0], vmax=limits[1], cmap=cmap,
                           interpolation="nearest")
        ax.add_patch(plt.Circle((0, 0), 10, fill=False, edgecolor="white", linewidth=.7))
        if i == 3:
            for bubble in bubbles:
                cx, cy = np.asarray(bubble["center"][:2]) * 10
                ax.add_patch(plt.Circle((cx, cy), bubble["radius"]*10,
                                        fill=False, edgecolor="cyan", linewidth=.6,
                                        alpha=.8))
        ax.set(title=title, xlabel="Ray entrance x (mm)", ylabel="Ray entrance y (mm)")
        ax.set_aspect("equal")
        fig.colorbar(artist, ax=ax, label="Displacement at receiver (mm)",
                     shrink=.75, extend="both" if i < 2 else "max")
    fig.suptitle(f"Native 550 nm rays through 10 mm glass marble with {len(bubbles)} Studio air bubbles\n"
                 f"Receiver plane 40 mm behind centre · {int(supported.sum())}/{len(origins)} "
                 "roots have forward exits in both scans · cyan circles show cavity projections\n"
                 "Colour saturates beyond ±100 mm; full ray values are retained.",
                 fontsize=12)
    image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image, dpi=175)
    plt.close(fig)
    finite_difference = np.linalg.norm(bubble_delta[supported], axis=1)
    return {"image": str(image), "paired_forward_roots": int(supported.sum()),
            "roots_changed_over_0_1mm": int(np.sum(finite_difference > .1)),
            "median_bubble_change_mm": float(np.median(finite_difference)),
            "max_bubble_change_mm": float(np.max(finite_difference))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio_bubble_module", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--side", type=int, default=96)
    parser.add_argument("--bubble-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-bounces", type=int, default=16)
    parser.add_argument("--timeout-s", type=float, default=240.)
    parser.add_argument("--chunk-roots", type=int, default=0,
                        help="maximum native roots in each completed bubbly scan")
    parser.add_argument("--drain-rows", type=int, default=16384)
    parser.add_argument("--clear-run", type=Path,
                        help="reuse a completed native clear scan with identical roots")
    args = parser.parse_args()
    if not 16 <= args.side <= 512 or not 1 <= args.bubble_count <= 64:
        parser.error("side must be 16..512 and bubble count 1..64")
    bubbles = studio_bubbles(args.studio_bubble_module, args.bubble_count, args.seed)
    origins, grid_indices = entrance_grid(args.side)
    if (not np.isfinite(args.timeout_s) or args.timeout_s <= 0 or
            args.chunk_roots < 0 or not 1 <= args.drain_rows <= 65536):
        parser.error("timeout, chunk-roots, or drain-rows is invalid")
    clear_run = (args.clear_run if args.clear_run is not None else
                 scan(args.output / "clear", origins, [],
                      max_bounces=args.max_bounces, timeout_s=args.timeout_s))
    if args.clear_run is not None:
        manifest = json.loads((clear_run / "manifest.json").read_text(encoding="utf-8"))
        chunks = [item for item in manifest["chunks"]
                  if item["file"].startswith("roots-")]
        batches = []
        for item in chunks:
            with np.load(clear_run / item["file"], allow_pickle=False) as saved:
                batches.append(saved["source_rec12"].copy())
        roots = np.concatenate(batches)
        if (len(roots) != len(origins) or
                not np.array_equal(roots[:, :3], origins.astype(np.float32)) or
                not np.array_equal(roots[:, 4:7],
                                   np.repeat([[0., 0., 1.]], len(origins), axis=0)) or
                manifest["receipt"]["transport"]["max_bounces"] != args.max_bounces):
            parser.error("reused clear run does not have the exact entrance grid")
    chunk = args.chunk_roots or len(origins)
    bubble_runs = []
    for start in range(0, len(origins), chunk):
        end = min(start + chunk, len(origins))
        bubble_runs.append(scan(args.output / "bubbly" / f"roots-{start:06d}-{end:06d}",
                                origins[start:end], bubbles, max_bounces=args.max_bounces,
                                timeout_s=args.timeout_s, drain_rows=args.drain_rows))
    clear, _, clear_branches = strongest_forward(clear_run, len(origins))
    pieces = [strongest_forward(run, min(chunk, len(origins)-start))
              for start, run in zip(range(0, len(origins), chunk), bubble_runs)]
    bubbly = np.concatenate([piece[0] for piece in pieces])
    bubble_branches = sum(piece[2] for piece in pieces)
    result = plot(args.image, origins, grid_indices, args.side, clear, bubbly, bubbles)
    result.update({"clear_run": str(clear_run),
                   "bubble_runs": [str(run) for run in bubble_runs],
                   **({"bubble_run": str(bubble_runs[0])} if len(bubble_runs) == 1 else {}),
                   "clear_edges": clear_branches, "bubble_edges": bubble_branches,
                   "bubble_source": str(args.studio_bubble_module.resolve()),
                   "bubble_seed": args.seed, "bubble_count": len(bubbles),
                   "side": args.side, "wavelength_nm": WAVELENGTH_NM})
    (args.output / "bubble-distortion-receipt.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
