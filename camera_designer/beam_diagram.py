"""The light table's overhead beam diagram: every native beam segment, drawn additively, in a moving window.

A segment adds its band powers, divided by its root's emitted power and by the window's total root count, along
its pixels in the overhead plane: a full-strength ray contributes 1/N. Each band takes its colour from the CIE
1931 observer at the lane's wavelength, normalised to its own peak channel, so a narrow line keeps its hue and a
broadband lamp's lanes add to its colour.

A leaky integrator remembers about `history` bursts, each a small trace with its own seed: every burst relaxes
the picture toward its own estimate, so the expected brightness holds while the noise moves and the diagram stays
alive. The arithmetic is SymPy laws (beam_diagram_equations) compiled by Turing into native batch kernels; the
deposit into pixels is AbstractTensor's summing scatter. The integrator never traces; whoever owns the tick
hands it a burst from studio_beam_preview_worker.BeamBursts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def lane_colours(lanes_um):
    """(lanes, 3) linear sRGB of each lane at unit power, each normalised to its peak channel."""
    from material_db import cie_1931_2deg
    from camera_designer.marble_color_profile import XYZ_TO_SRGB

    wavelengths, xyz = cie_1931_2deg()
    nm = np.asarray(lanes_um, np.float64) * 1000.
    cmf = np.stack([np.interp(nm, wavelengths, xyz[:, k]) for k in range(3)], 1)
    rgb = np.clip(cmf @ XYZ_TO_SRGB.T, 0., None)
    return rgb / rgb.max(1, keepdims=True)


@dataclass(frozen=True)
class OverheadPlane:
    """The table's top view: house x across, house z down the picture, `width` pixels across."""
    x_m: tuple
    z_m: tuple
    width: int

    @property
    def height(self):
        return int(round(self.width * (self.z_m[1] - self.z_m[0]) / (self.x_m[1] - self.x_m[0])))


def beam_diagram_equations():
    """The overhead diagram's laws, authored once in SymPy.

    track_point: the k-th of n samples along a segment from (ax, az) to (bx, bz) in pixels, at the middle of its
        share, and the share's length ds.
    deposit: one sample's contribution to its pixel, per band: the band's power over its root's emitted power
        times the length the sample stands for, so a full-strength ray adds its length in pixels.
    leak: the leaky integrator dI/dt = (E - I)/tau, stepped exactly over one burst dt: E is the burst's deposit
        over its roots (each full-strength ray 1/N), tau the history in bursts.
    """
    import sympy as sp

    ax, az, bx, bz, k, n = sp.symbols("ax az bx bz k n", real=True)
    t = (k + sp.Rational(1, 2)) / n
    track = (sp.Eq(sp.Symbol("u"), ax + (bx - ax) * t, evaluate=False),
             sp.Eq(sp.Symbol("v"), az + (bz - az) * t, evaluate=False),
             sp.Eq(sp.Symbol("ds"), sp.sqrt((bx - ax) ** 2 + (bz - az) ** 2) / n, evaluate=False))
    power, beta, ds = sp.symbols("power beta ds", real=True)
    deposit = (sp.Eq(sp.Symbol("weight"), power / beta * ds, evaluate=False),)
    level, burst, roots, dt, tau = sp.symbols("level burst roots dt tau", real=True)
    keep = sp.exp(-dt / tau)
    leak = (sp.Eq(sp.Symbol("level_next"), level * keep + burst / roots * (1 - keep), evaluate=False),)
    return {"track_point": track, "deposit": deposit, "leak": leak}


class _Laws:
    """Each law compiled once per batch through Turing's native law kernels (SymPy -> AbstractTensor -> LLVM)."""

    def __init__(self):
        self._compiled, self._kernels = {}, {}

    def __call__(self, law, batch, **columns):
        from src.compiler.native_law_kernels import law_kernel
        from src.compiler.symbolic_equation_compiler import compile_sympy_equations

        if law not in self._compiled:
            self._compiled[law] = compile_sympy_equations(beam_diagram_equations()[law],
                                                          name=f"beam_diagram_{law}", dtype="float64")
        key = (law, batch)
        if key not in self._kernels:
            self._kernels[key] = law_kernel(self._compiled[law], f"beam_diagram_{law}", batch, "llvm")
        kernel = self._kernels[key]
        return kernel({name: np.ascontiguousarray(columns[name], np.float64) for name in kernel.argument_names})


LAWS = _Laws()


def _chunked(law, batch, **columns):
    """Run a law over columns of any length in fixed batches; the last batch is padded with its first row."""
    length = len(next(iter(columns.values())))
    outputs = {}
    for first in range(0, length, batch):
        part = {name: column[first:first + batch] for name, column in columns.items()}
        used = len(next(iter(part.values())))
        if used < batch:
            part = {name: np.concatenate([c, np.repeat(c[:1], batch - used)]) for name, c in part.items()}
        for name, value in LAWS(law, batch, **part).items():
            outputs.setdefault(name, []).append(np.asarray(value)[:used])
    return {name: np.concatenate(values) for name, values in outputs.items()}


#: samples per pixel of segment length
SAMPLES_PER_PIXEL = 2
#: the native law kernels' batch
LAW_BATCH = 65536


def burst_deposit(plane, start_m, end_m, band_power, root_power):
    """(height * width * lanes,) deposit of one burst's segments, in band space: the track_point and deposit
    laws on every sample, scattered into its pixel's lanes by AbstractTensor's summing scatter."""
    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.abstraction_methods.indexing import scatter
    from src.common.tensors.numpy_backend import NumPyTensorOperations

    W, H = plane.width, plane.height
    start, end = np.asarray(start_m, np.float64).reshape(-1, 3), np.asarray(end_m, np.float64).reshape(-1, 3)
    power = np.asarray(band_power, np.float64).reshape(len(start), -1)
    lanes = power.shape[1]
    sx, sz = W / (plane.x_m[1] - plane.x_m[0]), H / (plane.z_m[1] - plane.z_m[0])
    ax, az = (start[:, 0] - plane.x_m[0]) * sx, (start[:, 2] - plane.z_m[0]) * sz
    bx, bz = (end[:, 0] - plane.x_m[0]) * sx, (end[:, 2] - plane.z_m[0]) * sz
    n = np.maximum(1, np.ceil(np.hypot(bx - ax, bz - az) * SAMPLES_PER_PIXEL)).astype(np.int64)
    owner = np.repeat(np.arange(len(n)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    track = _chunked("track_point", LAW_BATCH, ax=ax[owner], az=az[owner], bx=bx[owner], bz=bz[owner],
                     k=k.astype(np.float64), n=n[owner].astype(np.float64))
    u, v = track["u"], track["v"]
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    owner, ds = owner[inside], track["ds"][inside]
    pixel = np.floor(v[inside]).astype(np.int64) * W + np.floor(u[inside]).astype(np.int64)
    beta = np.asarray(root_power, np.float64).reshape(-1)
    weight = _chunked("deposit", LAW_BATCH, power=power[owner].reshape(-1),
                      beta=np.repeat(beta[owner], lanes), ds=np.repeat(ds, lanes))["weight"]
    index = (pixel[:, None] * lanes + np.arange(lanes)[None, :]).reshape(-1)
    T = lambda value: AbstractTensor.get_tensor(value, cls=NumPyTensorOperations)
    total = scatter(T(np.zeros(H * W * lanes)), T(index), T(weight), 0, reduce="sum")
    return np.asarray(total.data, np.float64)


@dataclass
class BeamIntegrator:
    """The overhead diagram's state: a leaky integrator over bursts, held in band space (height, width, lanes).

    Each burst steps the leak law once: the level relaxes toward the burst's deposit over its roots with a
    history of `history` bursts. Colour is applied after, per band (`image`)."""
    plane: OverheadPlane
    lanes_um: tuple
    history: float

    def __post_init__(self):
        if not self.history >= 1:
            raise ValueError("A beam integrator remembers at least one burst")
        self._colours = lane_colours(self.lanes_um)
        self.level = np.zeros(self.plane.height * self.plane.width * len(self.lanes_um))
        self.bursts = 0

    def add(self, start_m, end_m, band_power, root_power, roots):
        """One burst: its segments, each segment's root's emitted power (the native root's beta), its roots."""
        if roots < 1:
            raise ValueError("A burst has at least one root")
        if not (np.asarray(root_power) > 0).all():
            raise ValueError("Every segment's root carries emitted power")
        deposit = (burst_deposit(self.plane, start_m, end_m, band_power, root_power) if len(start_m)
                   else np.zeros_like(self.level))
        size = len(self.level)
        self.level = _chunked("leak", LAW_BATCH, level=self.level, burst=deposit, roots=np.full(size, float(roots)),
                              dt=np.ones(size), tau=np.full(size, float(self.history)))["level_next"]
        self.bursts += 1

    def image(self):
        """(height, width, 3) linear sRGB: each band's level in its lane colour. Early on, the leak has not yet
        filled; the level is divided by its filled share 1 - exp(-bursts / history)."""
        filled = 1. - np.exp(-self.bursts / self.history)
        bands = self.level.reshape(self.plane.height, self.plane.width, -1) / filled
        return bands @ self._colours
