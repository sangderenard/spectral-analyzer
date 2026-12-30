"""Training and test records of a body's light transport: how light went in, and one way it came out.

One record is one photon that entered. In: the point on the surface, the direction it arrived in, its wavelength, all
drawn continuously (points evenly over the surface, directions by the cosine law, wavelengths evenly). Out: where it
left the body for good, in which direction, over what optical path. Reflection at the entry is not here: it is Fresnel's
law, known exactly, and stays with the ray tracer.
"""
from __future__ import annotations

import numpy as np

from camera_designer import volume_march as vm
from camera_designer.volume_stage import VISIBLE_M, _lambert


def entries(body, medium, count, seed):
    """(point, outward normal, arriving direction, wavelength, direction inside) of `count` photons that enter."""
    draw = np.random.default_rng([seed, 11])
    face = np.searchsorted(np.cumsum(body.areas_m2), draw.random(count) * body.areas_m2.sum()).clip(0, len(body.normals) - 1)
    a, b = np.sqrt(draw.random(count)), draw.random(count)
    weights = np.stack([1 - a, a * (1 - b), a * b], 1)
    point, n = (body.triangles_m[face] * weights[:, :, None]).sum(1), body.normals[face]
    arriving, wavelength = -_lambert(n, draw), draw.uniform(*VISIBLE_M, count)
    index, ci = medium.index(wavelength), -(arriving * n).sum(1)
    cosine = vm.law("face", n1=1., n2=index, ci=ci)["cosine"]
    turned = vm.law("turn", n1=1., n2=index, ci=ci, ct=cosine, dx=arriving[:, 0], dy=arriving[:, 1],
                    dz=arriving[:, 2], mx=n[:, 0], my=n[:, 1], mz=n[:, 2])
    return point, n, arriving, wavelength, vm._unit(turned, "t")


def record(body, medium, count, seed):
    """{name: array}, one row per photon, in metres and unit vectors."""
    point, n, arriving, wavelength, within = entries(body, medium, count, seed)
    # the search leaves the entry face behind by starting just inside; the few nanometres are not part of the path
    got = vm.march(body, medium, point - 2e-7 * body.radius_m * n, within, wavelength, seed=seed, inside=True)
    if (lost := (got["ending"] != vm.LEFT).sum()):
        raise RuntimeError(f"{lost} of {count} photons did not leave the body")
    return {"point_m": point.astype(np.float32), "normal": n.astype(np.float32), "arriving": arriving.astype(np.float32),
            "wavelength_m": wavelength.astype(np.float64), "exit_m": got["position_m"].astype(np.float32),
            "leaving": got["direction"].astype(np.float32), "path_m": got["path_m"].astype(np.float32),
            "scatterings": got["scatterings"].astype(np.int32)}
