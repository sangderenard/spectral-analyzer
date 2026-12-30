"""Complex wave fields of a light bake, and what a screen or film makes of them.

    fields/<window>.npz    the wave leaving one T4 window, as a complex tensor: (wave, component, y, x)

A wave is one spectral lane in one polarization mode of one source; two waves never interfere. The two components are
the field's across and up parts. A detector takes the Rayleigh-Sommerfeld integral of each wave over the window, adds
the windows' fields only where they are one wave, and keeps (lane) exposures. Response comes last: Gaussian channels in
octaves (film_response), so film, eye or instrument is a choice made after the light is known.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class WaveFieldRecord:
    window: str
    source: str
    field: np.ndarray       # (waves, 2, ny, nx) complex, normalised so sum |field|^2 pitch^2 = the wave's power
    lane: np.ndarray        # (waves,) spectral lane
    wavelength_m: np.ndarray
    pitch_m: float
    center_m: np.ndarray    # middle of the plane the field stands on
    side: np.ndarray
    up: np.ndarray
    axis: np.ndarray

    def save(self, path):
        from camera_designer.light_bake import _write_arrays
        _write_arrays(path, **self.__dict__)

    @classmethod
    def load(cls, path):
        with np.load(path) as saved:
            row = {key: saved[key] for key in saved.files}
        return cls(**{**row, "window": str(row["window"]), "source": str(row["source"]),
                      "pitch_m": float(row["pitch_m"])})

    def points(self):
        """(ny, nx, 3) places of the field's samples."""
        ny, nx = self.field.shape[-2:]
        x, y = ((np.arange(n) - .5 * (n - 1)) * self.pitch_m for n in (nx, ny))
        return self.center_m + x[None, :, None] * self.side + y[:, None, None] * self.up


def wave_film_equations():
    """The exact Rayleigh-Sommerfeld kernel of the first kind, authored once in SymPy: the field at (x, y, z) from a
    point of the window at the origin, per unit field and area there."""
    import sympy as sp
    x, y, z, k = sp.symbols("x y z k", real=True)
    r = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
    scale = z / (2 * sp.pi * r ** 3)
    # z / (2 pi r^3) (1 - i k r) exp(i k r)
    return {"window_to_point": (
        sp.Eq(sp.Symbol("kernel_re"), scale * (sp.cos(k * r) + k * r * sp.sin(k * r)), evaluate=False),
        sp.Eq(sp.Symbol("kernel_im"), scale * (sp.sin(k * r) - k * r * sp.cos(k * r)), evaluate=False))}


@lru_cache(maxsize=1)
def _laws():
    from camera_designer.beam_diagram import _Laws
    return _Laws(wave_film_equations, "wave_film")


def screen_exposure(record, points_m, *, batch=1 << 16):
    """(waves, *points) irradiance the window's waves put on the points of a screen square to the window's axis."""
    from camera_designer.beam_diagram import _chunked
    points = np.asarray(points_m, np.float64)
    seen = points.reshape(-1, 3) - record.center_m
    X, Y, Z = seen @ record.side, seen @ record.up, seen @ record.axis
    lit = np.flatnonzero((np.abs(record.field) ** 2).sum((0, 1)).reshape(-1) > 0)
    at = record.points().reshape(-1, 3)[lit] - record.center_m
    sx, sy = at @ record.side, at @ record.up
    out = np.zeros((len(record.lane), len(X)))
    step = max(batch // len(lit), 1)
    for lane in np.unique(record.lane):
        waves = np.flatnonzero(record.lane == lane)
        k = 2. * np.pi / float(record.wavelength_m[waves[0]])
        field = record.field[waves].reshape(len(waves), 2, -1)[..., lit] * record.pitch_m ** 2
        for first in range(0, len(X), step):
            part = slice(first, first + step)
            n = len(X[part])
            h = _chunked("window_to_point", batch, _laws(),
                         x=(X[part, None] - sx).ravel(), y=(Y[part, None] - sy).ravel(),
                        z=np.repeat(Z[part], len(lit)), k=np.full(n * len(lit), k))
            h = (h["kernel_re"] + 1j * h["kernel_im"]).reshape(n, len(lit))
            out[waves, part] = (np.abs(np.einsum("wcs,ps->wcp", field, h)) ** 2).sum(1)
    return out.reshape(len(record.lane), *points.shape[:-1])


def respond(exposure, wavelength_m, response=None):
    """(..., 3) film exposure of per-lane light (lanes, ...): each channel is a Gaussian in octaves of frequency."""
    from camera_designer.film_response import normalize_film_response
    response = normalize_film_response() if response is None else normalize_film_response(response)
    octaves = np.log2(np.asarray(response["centers_nm"]) * 1e-9 / np.asarray(wavelength_m, np.float64)[:, None])
    weight = np.exp(-.5 * (octaves / np.asarray(response["sigmas_oct"])) ** 2)
    return np.einsum("l...,lc->...c", np.asarray(exposure), weight)
