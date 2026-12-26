"""Apply archived exterior-to-exterior transport to native Studio sensor roots.

The inputs are the native camera's own film and pupil samples. The measured
point model changes only roots with a supported shell crossing. The ordinary
native object remains in the scene for every unmeasured ray.
"""
from __future__ import annotations

import numpy as np


_C = 299792458.
_FIELDS = ("origins", "directions", "film_yz", "amplitudes", "pixels", "tags")


def map_native_sensor_roots(sampled: dict, kernel, *, center_m,
                            object_rotation, wavelengths_um) -> dict:
    """Return a T5 sensor batch with measured shell transfers where supported."""
    roots = {key: np.asarray(sampled[key]) for key in _FIELDS}
    n = len(roots["origins"])
    center = np.asarray(center_m, np.float64)
    rotation = np.asarray(object_rotation, np.float64)
    wavelengths = np.asarray(wavelengths_um, np.float64)
    radius = float(kernel.lookup.boundary_radius_m)
    if (not 1 <= n <= 4096 * 4096 * 8
            or roots["origins"].shape != (n, 3)
            or roots["directions"].shape != (n, 3)
            or roots["film_yz"].shape != (n, 2)
            or roots["amplitudes"].shape != (n, len(wavelengths))
            or roots["pixels"].shape != (n,) or roots["tags"].shape != (n,)
            or center.shape != (3,) or rotation.shape != (3, 3)
            or not np.isfinite(center).all() or not np.isfinite(rotation).all()
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)
            or not np.isfinite(radius) or radius <= 0
            or wavelengths.ndim != 1 or not 1 <= len(wavelengths) <= 8
            or not np.isfinite(wavelengths).all() or np.any(wavelengths <= 0)
            or any(not np.isfinite(roots[key]).all() for key in
                   ("origins", "directions", "film_yz", "amplitudes"))
            or not np.allclose(np.linalg.norm(roots["directions"], axis=1), 1., atol=1e-6)):
        raise ValueError("native calibrated sensor needs finite camera roots and a rigid object pose")
    active = np.abs(roots["amplitudes"]) > 0
    if np.any(active.sum(axis=1) != 1):
        raise ValueError("native calibrated sensor needs one spectral lane per root")
    lane = np.argmax(active, axis=1)
    frequency = _C / (wavelengths[lane] * 1e-6)
    origin_local = (roots["origins"] - center) @ rotation
    direction_local = roots["directions"] @ rotation
    along = np.sum(origin_local * direction_local, axis=1)
    disc = along * along - (np.sum(origin_local * origin_local, axis=1) - radius * radius)
    first = -along - np.sqrt(np.maximum(disc, 0.))
    shell_hit = (np.linalg.norm(origin_local, axis=1) > radius) & (disc >= 0.) & (first > 1e-9)
    candidates = np.flatnonzero(shell_hit)
    keep = np.ones(n, bool)
    mapped = {key: [] for key in _FIELDS}
    mapped["initial_path_len_m"] = []
    supported_roots = 0
    for start in range(0, len(candidates), 4096):
        indices = candidates[start:start + 4096]
        result = kernel.map_camera_rays(origin_local[indices], direction_local[indices],
                                        frequency[indices])
        counts = np.diff(result["offsets"])
        if not len(counts) or not np.any(counts):
            continue
        branch_parent = np.repeat(indices, counts)
        exit_local = np.asarray(result["exit_point_local_m"], np.float64)
        out_local = np.asarray(result["exit_direction_local"], np.float64)
        transfer = np.asarray(result["complex_transfer"], np.complex128)
        weight = np.asarray(result["sample_weight"], np.float64)
        path = np.asarray(result["optical_path_delta_m"], np.float64)
        entrance = np.repeat(result["entrance_point_local_m"], counts, axis=0)
        outward = np.sum(exit_local * out_local, axis=1) / radius
        valid = (np.isfinite(exit_local).all(axis=1) & np.isfinite(out_local).all(axis=1)
                 & np.isfinite(transfer) & np.isfinite(weight) & np.isfinite(path)
                 & (weight > 0) & (path > 0) & (outward > 1e-6)
                 & np.isclose(np.linalg.norm(exit_local, axis=1), radius, atol=1e-7, rtol=0.)
                 & np.isclose(np.linalg.norm(out_local, axis=1), 1., atol=1e-6))
        if not np.all(valid):
            valid &= ~np.isin(branch_parent, np.unique(branch_parent[~valid]))
        if not np.any(valid):
            continue
        branch_parent = branch_parent[valid]
        exit_local = exit_local[valid]
        out_local = out_local[valid]
        transfer = transfer[valid]
        weight = weight[valid]
        path = path[valid]
        entrance = entrance[valid]
        keep[branch_parent] = False
        supported_roots += len(np.unique(branch_parent))
        world_dir = out_local @ rotation.T
        world_origin = center + exit_local @ rotation.T + world_dir * max(1e-7, radius * 1e-5)
        mapped["origins"].append(world_origin)
        mapped["directions"].append(world_dir)
        mapped["amplitudes"].append(roots["amplitudes"][branch_parent] *
                                    (transfer * weight)[:, None])
        mapped["film_yz"].append(roots["film_yz"][branch_parent])
        mapped["pixels"].append(roots["pixels"][branch_parent])
        mapped["tags"].append(roots["tags"][branch_parent])
        mapped["initial_path_len_m"].append(
            np.linalg.norm(origin_local[branch_parent] - entrance, axis=1) + path)
    output = {key: np.concatenate([roots[key][keep], *mapped[key]])
              if mapped[key] else roots[key][keep].copy() for key in _FIELDS}
    output["initial_path_len_m"] = np.concatenate([
        np.zeros(int(keep.sum()), np.float64), *mapped["initial_path_len_m"]])
    output["coverage"] = {"sensor_roots": n, "shell_hits": len(candidates),
                          "mapped_roots": supported_roots,
                          "mapped_branches": len(output["origins"]) - int(keep.sum()),
                          "exact_fallback_roots": int(keep.sum())}
    return output
