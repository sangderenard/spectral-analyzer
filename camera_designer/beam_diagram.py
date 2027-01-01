"""The light table's overhead beam diagram: every native beam segment, drawn additively, in a moving window.

A segment adds its band powers, divided by its root's emitted power and by the window's total root count, along
its pixels in the overhead plane: a full-strength ray contributes 1/N. Each band takes its colour from the CIE
1931 observer at the lane's wavelength, normalised to its own peak channel, so a narrow line keeps its hue and a
broadband lamp's lanes add to its colour.

A leaky integrator remembers about `history` bursts, each a small trace with its own seed: every burst relaxes
the picture toward its own estimate, so the expected brightness holds while the noise moves and the diagram stays
alive. The fade is one number for the whole picture, so the state is a store times a gain: a burst steps the gain
and touches only the pixels and lanes its segments reach. The arithmetic is SymPy laws (beam_diagram_equations) compiled by Turing into native batch kernels; the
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


# Right, toward the observer, down. The original top diagram is the identity.
# Signed permutations keep even very small bench coordinates in the source units.
DIAGRAM_SIDES = {
    "top":    (1, 2, 3),
    "front":  (1, 3,-2),
    "right":  (-3,1,-2),
    "bottom": (1,-2,-3),
    "back":   (-1,-3,-2),
    "left":   (3,-1,-2),
}


@dataclass(frozen=True)
class OverheadPlane:
    """Orthographic diagram. x_m and z_m are the across and down limits in the view frame."""
    x_m: tuple
    z_m: tuple
    width: int
    side: str = "top"

    def __post_init__(self):
        if self.side not in DIAGRAM_SIDES:
            raise ValueError("Unknown diagram side")
        if self.width <= 0 or any(not np.isfinite(pair).all() or pair[0]>=pair[1]
                                  for pair in (self.x_m,self.z_m)):
            raise ValueError("Diagram requires a finite field and positive width")

    @property
    def basis(self):
        """Rows are the view coordinates of a world displacement, in metres."""
        axes = np.asarray(DIAGRAM_SIDES[self.side])
        return np.eye(3)[abs(axes)-1]*np.sign(axes)[:,None]

    def local(self, points):
        p = np.asarray(points,np.float64)
        return p if self.side=="top" else p @ self.basis.T

    @classmethod
    def square(cls, side, centre_m, span_m, width):
        centre = np.asarray(centre_m,np.float64)
        if centre.shape!=(3,) or not np.isfinite(centre).all() or not np.isfinite(span_m) or span_m<=0:
            raise ValueError("Expected a finite centre and positive span in metres")
        view = cls((0.,1.),(0.,1.),width,side)
        x,_,z = view.local(centre)
        s = span_m/2
        return cls((float(x-s),float(x+s)),(float(z-s),float(z+s)),width,side)

    def pixel(self, points):
        """Continuous image coordinates. Pixel centres are at half-integers."""
        coords = self.local(points)[...,[0,2]]
        bounds = np.array([self.x_m,self.z_m])
        return (coords-bounds[:,0])*[self.width,self.height]/(bounds[:,1]-bounds[:,0])

    def shift(self, right_m, up_m, toward_m=0.):
        """Resolve signed movements in the local square into the bench frame."""
        return np.array([right_m,toward_m,-up_m],np.float64) @ self.basis

    @property
    def height(self):
        return int(round(self.width * (self.z_m[1] - self.z_m[0]) / (self.x_m[1] - self.x_m[0])))


def beam_diagram_equations():
    """The overhead diagram's laws, authored once in SymPy.

    track_point: the k-th of n samples along a segment from (ax, az) to (bx, bz) in pixels, at the middle of its
        share, and the share's length ds.
    deposit: one sample's contribution to its pixel, per band: the band's power over its root's emitted power
        times the length the sample stands for, so a full-strength ray adds its length in pixels; times `share`,
        what the leak makes of one unit deposited now.
    leak: the leaky integrator dI/dt = (E - I)/tau, stepped exactly over one burst dt: E is the burst's deposit
        over its roots (each full-strength ray 1/N), tau the history in bursts. With I = gain * store the step
        I_next = I keep + E (1 - keep) is gain_next = gain keep and store_next = store + deposit * share.
    """
    import sympy as sp

    ax, az, bx, bz, k, n = sp.symbols("ax az bx bz k n", real=True)
    t = (k + sp.Rational(1, 2)) / n
    track = (sp.Eq(sp.Symbol("u"), ax + (bx - ax) * t, evaluate=False),
             sp.Eq(sp.Symbol("v"), az + (bz - az) * t, evaluate=False),
             sp.Eq(sp.Symbol("ds"), sp.sqrt((bx - ax) ** 2 + (bz - az) ** 2) / n, evaluate=False))
    power, beta, ds, share = sp.symbols("power beta ds share", real=True)
    deposit = (sp.Eq(sp.Symbol("weight"), power / beta * ds * share, evaluate=False),)
    gain, roots, dt, tau = sp.symbols("gain roots dt tau", real=True)
    keep = sp.exp(-dt / tau)
    leak = (sp.Eq(sp.Symbol("gain_next"), gain * keep, evaluate=False),
            sp.Eq(sp.Symbol("share"), (1 - keep) / (roots * gain * keep), evaluate=False))
    # view_point: the same k-th sample seen by a pinhole at the origin looking along +c with `f` pixels of focal
    # length, spaced evenly on the picture. Hazy air sends power * dl / r^2 of the sample's stretch dl to the lens.
    ac, bc, ay, by, f, cx, cy = sp.symbols("ac bc ay by f cx cy", real=True)
    s = (k + sp.Rational(1, 2)) / n
    q = bc + s * (ac - bc)
    along = s * ac / q
    x, y, c = ax + (bx - ax) * along, ay + (by - ay) * along, ac * bc / q
    length = sp.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bc - ac) ** 2)
    view = (sp.Eq(sp.Symbol("u"), cx + f * x / c, evaluate=False),
            sp.Eq(sp.Symbol("v"), cy - f * y / c, evaluate=False),
            sp.Eq(sp.Symbol("depth"), c, evaluate=False),
            sp.Eq(sp.Symbol("weight"), power * length * ac * bc / (q ** 2 * n) / (x ** 2 + y ** 2 + c ** 2),
                  evaluate=False))
    return {"track_point": track, "deposit": deposit, "leak": leak, "view_point": view}


class _Laws:
    """Each law compiled once per batch through Turing's native law kernels (SymPy -> AbstractTensor -> LLVM)."""

    def __init__(self, equations, name):
        self._equations, self._name = equations, name
        self._compiled, self._kernels = {}, {}

    def __call__(self, law, batch, **columns):
        from src.compiler.native_law_kernels import law_kernel
        from src.compiler.symbolic_equation_compiler import compile_sympy_equations

        if law not in self._compiled:
            self._compiled[law] = compile_sympy_equations(self._equations()[law],
                                                          name=f"{self._name}_{law}", dtype="float64")
        key = (law, batch)
        if key not in self._kernels:
            self._kernels[key] = law_kernel(self._compiled[law], f"{self._name}_{law}", batch, "llvm")
        kernel = self._kernels[key]
        return kernel({name: np.ascontiguousarray(columns[name], np.float64) for name in kernel.argument_names})


LAWS = _Laws(beam_diagram_equations, "beam_diagram")


def _chunked(law, batch, laws=LAWS, **columns):
    """Run a law over columns of any length in fixed batches; the last batch is padded with its first row."""
    length = len(next(iter(columns.values())))
    outputs = {}
    for first in range(0, length, batch):
        part = {name: column[first:first + batch] for name, column in columns.items()}
        used = len(next(iter(part.values())))
        if used < batch:
            part = {name: np.concatenate([c, np.repeat(c[:1], batch - used)]) for name, c in part.items()}
        for name, value in laws(law, batch, **part).items():
            outputs.setdefault(name, []).append(np.asarray(value)[:used])
    return {name: np.concatenate(values) for name, values in outputs.items()}


#: samples per pixel of segment length
SAMPLES_PER_PIXEL = 2
#: the native law kernels' batch
LAW_BATCH = 65536


def burst_deposit(plane, start_m, end_m, band_power, root_power, share):
    """(index, weight) of one burst's segments in the (height, width, lanes) store: the track_point and deposit laws
    on every sample of every lane its segment carries. `share` is the leak's, for the burst."""
    W, H = plane.width, plane.height
    start, end = plane.local(start_m).reshape(-1, 3), plane.local(end_m).reshape(-1, 3)
    power = np.asarray(band_power, np.float64).reshape(len(start), -1)
    beta = np.asarray(root_power, np.float64).reshape(-1)
    sx, sz = W / (plane.x_m[1] - plane.x_m[0]), H / (plane.z_m[1] - plane.z_m[0])
    # one row per segment and lane that carries power: a root is one lane, so a segment is rarely more
    segment, lane = np.nonzero(power)
    ax, az = (start[segment, 0] - plane.x_m[0]) * sx, (start[segment, 2] - plane.z_m[0]) * sz
    bx, bz = (end[segment, 0] - plane.x_m[0]) * sx, (end[segment, 2] - plane.z_m[0]) * sz
    n = np.maximum(1, np.ceil(np.hypot(bx - ax, bz - az) * SAMPLES_PER_PIXEL)).astype(np.int64)
    # A microscopic field can be thousands of times shorter than a flight.
    # Bound sample indices before allocating. Keep the original k, n and ds,
    # including a sample on either side for the native law's edge decision.
    enter, leave = np.zeros(len(n)), np.ones(len(n))
    for a, b, limit in ((ax,bx,W),(az,bz,H)):
        moving = a != b
        delta = np.where(moving,b-a,1.)
        t0, t1 = -a/delta, (limit-a)/delta
        enter = np.maximum(enter,np.where(moving,np.minimum(t0,t1),0.))
        leave = np.minimum(leave,np.where(moving,np.maximum(t0,t1),1.))
        leave[~moving & ((a<0.) | (a>=limit))] = -1.
    first = np.maximum(0,np.floor(np.minimum(enter,1.)*n-.5).astype(np.int64))
    last = np.minimum(n,np.ceil(np.maximum(leave,0.)*n+.5).astype(np.int64))
    count = np.where(enter<=leave,last-first,0)
    owner = np.repeat(np.arange(len(n)),count)
    if not len(owner):
        return np.zeros(0,np.int64),np.zeros(0)
    k = np.arange(len(owner)) - np.repeat(np.cumsum(count)-count-first,count)
    track = _chunked("track_point", LAW_BATCH, ax=ax[owner], az=az[owner], bx=bx[owner], bz=bz[owner],
                     k=k.astype(np.float64), n=n[owner].astype(np.float64))
    u, v = track["u"], track["v"]
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    owner = owner[inside]
    if not len(owner):
        return np.zeros(0, np.int64), np.zeros(0)
    weight = _chunked("deposit", LAW_BATCH, power=power[segment, lane][owner], beta=beta[segment][owner],
                      ds=track["ds"][inside], share=np.full(len(owner), share))["weight"]
    pixel = np.floor(v[inside]).astype(np.int64) * W + np.floor(u[inside]).astype(np.int64)
    return pixel * power.shape[1] + lane[owner], weight


@dataclass
class BeamIntegrator:
    """The overhead diagram's state: a leaky integrator over bursts, held in band space (height, width, lanes).

    Each burst steps the leak law once: the level relaxes toward the burst's deposit over its roots with a
    history of `history` bursts. The level is `gain` times `store`; every `history` bursts the gain is folded into
    the store, so neither leaves float64's range. Colour is applied after, per band (`image`)."""
    plane: OverheadPlane
    lanes_um: tuple
    history: float

    def __post_init__(self):
        if not self.history >= 1:
            raise ValueError("A beam integrator remembers at least one burst")
        self._colours = lane_colours(self.lanes_um)
        self.store = np.zeros(self.plane.height * self.plane.width * len(self.lanes_um))
        self.gain = 1.
        self.bursts = 0

    @property
    def level(self):
        return self.store * self.gain

    def add(self, start_m, end_m, band_power, root_power, roots):
        """One burst: its segments, each segment's root's emitted power (the native root's beta), its roots."""
        if roots < 1:
            raise ValueError("A burst has at least one root")
        if not (np.asarray(root_power) > 0).all():
            raise ValueError("Every segment's root carries emitted power")
        from src.common.tensors.abstraction import AbstractTensor
        from src.common.tensors.abstraction_methods.indexing import scatter
        from src.common.tensors.numpy_backend import NumPyTensorOperations

        if self.bursts and self.bursts % int(np.ceil(self.history)) == 0:
            self.store, self.gain = self.level, 1.
        step = LAWS("leak", 1, gain=np.array([self.gain]), roots=np.array([float(roots)]), dt=np.ones(1),
                    tau=np.array([float(self.history)]))
        self.gain = float(np.asarray(step["gain_next"]).reshape(-1)[0])
        if len(start_m):
            index, weight = burst_deposit(self.plane, start_m, end_m, band_power, root_power,
                                          float(np.asarray(step["share"]).reshape(-1)[0]))
            T = lambda value: AbstractTensor.get_tensor(value, cls=NumPyTensorOperations)
            self.store = np.asarray(scatter(T(self.store), T(index), T(weight), 0, reduce="sum").data)
        self.bursts += 1

    def image(self):
        """(height, width, 3) linear sRGB: each band's level in its lane colour. Early on, the leak has not yet
        filled; the level is divided by its filled share 1 - exp(-bursts / history)."""
        filled = 1. - np.exp(-self.bursts / self.history)
        bands = self.store.reshape(self.plane.height, self.plane.width, -1)
        return bands @ (self._colours * (self.gain / filled))


@dataclass(frozen=True)
class PerspectiveView:
    """A pinhole camera: eye and target in house metres, a horizontal field of view, a picture in pixels."""
    eye_m: tuple
    target_m: tuple
    fov_degrees: float
    width: int
    height: int
    up: tuple = (0., 1., 0.)

    @property
    def focal_px(self):
        return .5 * self.width / np.tan(np.radians(self.fov_degrees) * .5)

    def axes(self):
        """(3, 3): the picture's right, up and forward in house coordinates."""
        forward = np.asarray(self.target_m, np.float64) - np.asarray(self.eye_m, np.float64)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.asarray(self.up, np.float64))
        if np.linalg.norm(right) < 1e-9:
            raise ValueError("The view looks along its own up direction")
        right /= np.linalg.norm(right)
        return np.stack([right, np.cross(right, forward), forward])

    def camera_space(self, points_m):
        return (np.asarray(points_m, np.float64) - np.asarray(self.eye_m, np.float64)) @ self.axes().T


#: nearest distance drawn in front of a perspective eye
NEAR_M = .01


def view_deposit(view, depth_m, start_m, end_m, power):
    """(row, pixel, weight) of segments in hazy air seen by `view`: the view_point law on every sample not behind
    `depth_m`, the (height, width) distance along the view to the nearest surface."""
    a, b = view.camera_space(start_m), view.camera_space(end_m)
    power = np.asarray(power, np.float64)
    # clip to the picture's own pyramid, so no sample is spent outside it
    halfx, halfy = .5 * view.width / view.focal_px, .5 * view.height / view.focal_px
    first, last = np.zeros(len(a)), np.ones(len(a))
    for normal, offset in (((0, 0, 1), -NEAR_M), ((1, 0, halfx), 0), ((-1, 0, halfx), 0),
                           ((0, 1, halfy), 0), ((0, -1, halfy), 0)):
        da, db = a @ np.asarray(normal, float) + offset, b @ np.asarray(normal, float) + offset
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = da / (da - db)
        first = np.where((da < 0) & (db >= 0), np.maximum(first, cross), first)
        last = np.where((da >= 0) & (db < 0), np.minimum(last, cross), last)
        last = np.where((da < 0) & (db < 0), -1., last)
    row = np.flatnonzero(last > first)
    a, b = a[row] + first[row, None] * (b - a)[row], a[row] + last[row, None] * (b - a)[row]
    f = view.focal_px
    span = np.hypot(b[:, 0] / b[:, 2] - a[:, 0] / a[:, 2], b[:, 1] / b[:, 2] - a[:, 1] / a[:, 2]) * f
    n = np.maximum(1, np.ceil(span * SAMPLES_PER_PIXEL)).astype(np.int64)
    owner = np.repeat(np.arange(len(n)), n)
    if not len(owner):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    full = lambda value: np.full(len(owner), float(value))
    seen = _chunked("view_point", LAW_BATCH, ax=a[owner, 0], ay=a[owner, 1], ac=a[owner, 2], bx=b[owner, 0],
                    by=b[owner, 1], bc=b[owner, 2], k=k.astype(np.float64), n=n[owner].astype(np.float64),
                    f=full(f), cx=full(.5 * view.width), cy=full(.5 * view.height), power=power[row][owner])
    u, v = np.floor(seen["u"]).astype(np.int64), np.floor(seen["v"]).astype(np.int64)
    inside = np.flatnonzero((u >= 0) & (u < view.width) & (v >= 0) & (v < view.height))
    pixel = v[inside] * view.width + u[inside]
    clear = seen["depth"][inside] < np.asarray(depth_m).reshape(-1)[pixel]
    inside, pixel = inside[clear], pixel[clear]
    return row[owner[inside]], pixel, seen["weight"][inside]
