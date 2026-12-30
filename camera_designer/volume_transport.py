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


# ------------------------------------------------------------------------------------------------ the network's view
#: tokens: three for the entry point, one per axis; its normal and arriving direction; the direction inside;
#: the wavelength; the flow's time; and three states the network moves: exit point, exit direction, optical path
TOKENS, FEATURES, STATES = 10, 16, 3


class Encoding:
    """Between records in metres and the network's numbers. A body's box and its records' typical path set the scale."""

    def __init__(self, center_m, half_m, medium, log_path):
        self.center, self.half, self.medium = np.asarray(center_m, float), np.asarray(half_m, float), medium
        self.log_path = tuple(log_path)         # mean and standard deviation of log(path in metres)

    @classmethod
    def of(cls, body, medium, path_m):
        corners, log = body.triangles_m.reshape(-1, 3), np.log(path_m)
        low, high = corners.min(0), corners.max(0)
        return cls((low + high) / 2, (high - low) / 2, medium, (log.mean(), log.std()))

    def entry(self, point_m, normal, arriving, wavelength_m):
        """(rows, TOKENS, FEATURES) with the entry's tokens filled in; time and states are still zero."""
        x = np.zeros((len(point_m), TOKENS, FEATURES))
        x[:, :3, :13] = _waves((point_m - self.center) / self.half, 6)
        index, ci = self.medium.index(wavelength_m), -(arriving * normal).sum(1)
        inside = (arriving + ((ci - np.sqrt(index ** 2 - 1 + ci ** 2))[:, None]) * normal) / index[:, None]
        x[:, 3, :7] = np.concatenate([normal, arriving, ci[:, None]], 1)
        x[:, 4, :3] = inside
        scale = (wavelength_m - np.mean(VISIBLE_M)) / (.5 * np.ptp(VISIBLE_M))
        x[:, 5, :7] = _waves(scale, 3)
        if self.medium.scattering is not None:
            depth = self.medium.scattering(wavelength_m) * self.half.max()
            x[:, 5, 7:9] = np.stack([np.log(depth), depth / 10], 1)
        return x

    def state(self, exit_m, leaving, path_m):
        """(rows, STATES, 3), each number of order one."""
        path = (np.log(np.asarray(path_m, np.float64)) - self.log_path[0]) / self.log_path[1]
        return np.stack([(exit_m - self.center) / self.half * 1.5, leaving * 1.7,
                         np.stack([path, 0 * path, 0 * path], 1)], 1)

    def exit(self, state):
        """(exit point, unit direction, path) of a state."""
        d = state[:, 1] / np.linalg.norm(state[:, 1], axis=1, keepdims=True)
        return (state[:, 0] / 1.5 * self.half + self.center, d,
                np.exp(state[:, 2, 0] * self.log_path[1] + self.log_path[0]))


def _waves(x, octaves):
    turns = x[..., None] * np.pi * 2. ** np.arange(-1, octaves - 1)
    return np.concatenate([x[..., None], np.sin(turns), np.cos(turns)], -1)


def flow_input(x, time, state):
    """Put the flow's time and state into the entry's token rows, in place."""
    waves = _waves(time, 4)
    x[:, 6, :9] = waves
    for k in range(STATES):
        x[:, TOKENS - STATES + k, :3] = state[:, k]
        x[:, TOKENS - STATES + k, 3:12] = waves
    return x


def flow_pair(x, state, draw):
    """One step's (input, target) of conditional flow matching: a straight line from noise at time 0 to the exit at 1.
    The path's two unused numbers stay zero."""
    noise = draw.normal(size=state.shape)
    noise[:, 2, 1:] = 0.
    time = draw.random(len(state))
    at = time[:, None, None]
    return flow_input(x, time, (1 - at) * noise + at * state), state - noise


def flow_sample(velocity, x, draw, steps=24):
    """Exits drawn for the entries in x: `velocity(x)` is the network. Midpoint steps from noise to exit."""
    state = draw.normal(size=(len(x), STATES, 3))
    state[:, 2, 1:] = 0.
    for k in range(steps):
        t = np.full(len(x), k / steps)
        half = state + velocity(flow_input(x, t, state)) / (2 * steps)
        state = state + velocity(flow_input(x, t + .5 / steps, half)) / steps
        state[:, 2, 1:] = 0.
    return state


def sliced_distance(a, b, directions=64, seed=0):
    """The mean distance between two samples of equal size, over random one-dimensional views of them."""
    if len(a) != len(b):
        raise ValueError("The samples differ in size")
    way = np.random.default_rng(seed).normal(size=(directions, a.shape[1]))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    return float(np.abs(np.sort(a @ way.T, 0) - np.sort(b @ way.T, 0)).mean())
