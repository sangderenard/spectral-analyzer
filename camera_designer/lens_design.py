"""Lens design the way lens designers do it: a starting form, real rays, a merit function, damped least squares.

Every number comes from tracing the prescription through the existing thick-lens
tracer (``CompoundLens``) at the Fraunhofer F, d and C lines, with indices from
the glass catalog. Nothing is paraxial except the starting point.

The merit function collects, for each field and wavelength, the transverse ray
errors of a pupil fan against the d-line chief ray on the film (so it holds
spherical aberration, coma, astigmatism, field curvature, longitudinal and
lateral colour), the chief ray's departure from the design's projection
(distortion), and penalties for thickness, edge, air-gap and back-focus limits.
The focal length is not a residual: each trial form is scaled to it exactly,
which keeps the form's aberrations unchanged and the focal length exact.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Callable, Optional, Sequence

import numpy as np

from .compound_optics import TerminationReason
from .glass_catalog import C_LINE_UM, D_LINE_UM, F_LINE_UM
from .lens_prescription import Prescription, Surface

__all__ = ["DesignTargets", "Variables", "optimise", "evaluate", "paraxial", "set_aperture",
           "PROJECTION_HEIGHT", "fit_semi_diameters", "damped_fit", "fit_systems"]

WAVELENGTHS_UM = (F_LINE_UM, D_LINE_UM, C_LINE_UM)

# Image height for focal length f at field angle theta, by projection family.
PROJECTION_HEIGHT = {
    "rectilinear": lambda f, t: f * math.tan(t),
    "equidistant": lambda f, t: f * t,
    "equisolid": lambda f, t: 2 * f * math.sin(t / 2),
    "stereographic": lambda f, t: 2 * f * math.tan(t / 2),
    "orthographic": lambda f, t: f * math.sin(t),
}


@dataclass(frozen=True)
class DesignTargets:
    focal_length_m: float
    f_number: float
    field_half_angle_rad: float
    projection: str = "rectilinear"
    object_distance_m: float = math.inf     # finite for macro and microscope designs
    fields: tuple = (0.0, 0.7, 1.0)         # fractions of the field half angle
    distortion_weight: float = 1.0          # 0 lets distortion float
    min_glass_thickness_m: float = 0.0      # 0 = 4 % of the focal length, at least 1 mm
    min_edge_m: float = 0.0
    min_air_gap_m: float = 0.0
    min_back_focus_m: float = 0.0
    spot_weight: float = 1.0
    colour_weight: float = 1.0


@dataclass(frozen=True)
class Variables:
    curvatures: tuple = ()       # surface indices whose 1/R varies
    thicknesses: tuple = ()      # surface indices whose following thickness varies (glass or air)
    focus: bool = True           # the back focal distance varies (best focus)
    conics: tuple = ()           # surface indices whose conic constant varies


def paraxial(p: Prescription, wavelength_um: float = D_LINE_UM, object_distance_m: float = math.inf):
    """(focal length, x of the image plane) from near-axis real rays."""
    lens = p.compound_lens(wavelength_um, obscured=False)
    f = float(lens.f_eff)
    h = 1e-5 * max(abs(f), 1e-3)
    if math.isinf(object_distance_m):
        origin, direction = np.array([-1.0, h, 0.0]), np.array([1.0, 0.0, 0.0])
    else:
        origin = np.array([-object_distance_m, 0.0, 0.0])
        direction = np.array([object_distance_m, h, 0.0])
    r = lens.trace(origin, direction)
    if r.reason is not TerminationReason.PASSED or abs(r.direction[1]) < 1e-18:
        return f, math.nan
    x = r.origin[0] - r.origin[1] * r.direction[0] / r.direction[1]
    return f, float(x)


def set_aperture(p: Prescription, f_number: float, object_distance_m: float = math.inf) -> Prescription:
    """Size the stop so the entrance pupil gives this f-number (working N for a finite object)."""
    i = next(k for k, s in enumerate(p.surfaces) if s.stop)
    trial = p.with_surfaces([replace(s, semi_diameter=1.0 if k == i else 0.0) for k, s in enumerate(p.surfaces)])
    lens = trial.compound_lens()
    _, r_ep = lens.entrance_pupil
    f = abs(float(lens.f_eff))
    if not (r_ep > 0 and math.isfinite(r_ep)):
        raise ValueError(f"{p.key}: the stop has no entrance pupil")
    target = f / (2.0 * f_number)
    return p.with_surfaces([replace(s, semi_diameter=target / r_ep if k == i else s.semi_diameter)
                            for k, s in enumerate(p.surfaces)])


class _Aim:
    """Real-ray aiming at the physical stop (d line), as lens design programs do.

    For each field the chief ray is solved (Newton on the launch offset) to cross
    the stop centre; pupil rays are then launched through the traced local map from
    launch offset to stop position and refined once, so a pupil fraction means a
    point on the real stop, not on a paraxial pupil.
    """

    def __init__(self, p: Prescription, t: DesignTargets):
        self.t = t
        self.stop_index = next(k for k, s in enumerate(p.surfaces) if s.stop)
        self.stop_r = p.surfaces[self.stop_index].semi_diameter
        open_stop = p.with_surfaces([replace(s, semi_diameter=1e3) if s.stop else replace(s, semi_diameter=0.0)
                                     for s in p.surfaces])
        self.lens = open_stop.compound_lens(D_LINE_UM, obscured=False)
        self.scale = max(abs(p.film_x), 1e-3)
        self.x0 = -0.2 * self.scale
        self.cache = {}

    def _ray(self, theta, u):
        t = self.t
        if math.isinf(t.object_distance_m):
            d = np.array([math.cos(theta), math.sin(theta), 0.0])
            return np.array([self.x0, u[0], u[1]]), d
        origin = np.array([-t.object_distance_m, math.tan(theta) * t.object_distance_m, 0.0])
        return origin, np.array([t.object_distance_m, u[0] - origin[1], u[1]])

    def _at_stop(self, theta, u):
        r = self.lens.trace(*self._ray(theta, u))
        if len(r.intercepts) <= self.stop_index:
            return None
        return np.asarray(r.intercepts[self.stop_index][1:3])

    def _jacobian(self, theta, u):
        base = self._at_stop(theta, u)
        h = 1e-6 * self.scale
        a = self._at_stop(theta, u + np.array([h, 0.0]))
        b = self._at_stop(theta, u + np.array([0.0, h]))
        if base is None or a is None or b is None:
            return None, None
        return base, np.column_stack([(a - base) / h, (b - base) / h])

    def launch(self, theta, pupil):
        """(origin, direction) of the ray at this field through the stop point ``pupil`` (fractions)."""
        if theta not in self.cache:
            if math.isinf(self.t.object_distance_m):
                u = np.array([-math.tan(theta) * (0.0 - self.x0), 0.0])
            else:
                u = np.array([0.0, 0.0])
            for _ in range(8):
                base, J = self._jacobian(theta, u)
                if base is None:
                    break
                step = np.linalg.solve(J, -base)
                u = u + step
                if np.linalg.norm(step) < 1e-12 * self.scale:
                    break
            self.cache[theta] = (u, self._jacobian(theta, u)[1])
        u, J = self.cache[theta]
        target = np.array([pupil[1], pupil[0]]) * self.stop_r
        if J is None:
            return self._ray(theta, u)
        v = u + np.linalg.solve(J, target)
        here = self._at_stop(theta, v)
        if here is not None:
            v = v + np.linalg.solve(J, target - here)
        return self._ray(theta, v)


def _object_ray(p, lens_x0, theta, pupil, t: DesignTargets, ep):
    """A ray from the object at field angle theta through the entrance pupil point ``pupil`` (fractions)."""
    x_ep, r_ep = ep
    px, py = pupil
    if math.isinf(t.object_distance_m):
        d = np.array([math.cos(theta), math.sin(theta), 0.0])
        target = np.array([x_ep, py * r_ep, px * r_ep])
        origin = target - d * (x_ep - lens_x0 + 0.05 * max(1.0, abs(x_ep)))
        return origin, d
    y_obj = math.tan(theta) * (t.object_distance_m + x_ep)
    origin = np.array([-t.object_distance_m, y_obj, 0.0])
    target = np.array([x_ep, py * r_ep, px * r_ep])
    return origin, target - origin


# Pupil samples as fractions of the entrance-pupil radius: a meridional fan and half a sagittal
# fan. The rim samples sit just inside the rim so the stop's own edge does not clip them.
RIM = .995
PUPIL_FAN = ((0, 0), (0, RIM), (0, .7), (0, .35), (0, -.35), (0, -.7), (0, -RIM), (RIM, 0), (.7, 0), (.35, 0))


def evaluate(p: Prescription, t: DesignTargets, *, collect: bool = False):
    """Residual vector (and, with ``collect``, the traced performance) of a prescription."""
    film_x = p.film_x
    residuals, report = [], {"fields": []}
    lenses = {w: p.compound_lens(w, obscured=False) for w in WAVELENGTHS_UM}
    aim = _Aim(p, t)
    f = t.focal_length_m
    wl_scale = 1e-3 * f   # transverse errors in units of 0.1 % of f
    failed = 0
    for frac in t.fields:
        theta = frac * t.field_half_angle_rad
        chief = lenses[D_LINE_UM].trace(*aim.launch(theta, (0, 0)))
        if chief.reason is not TerminationReason.PASSED or abs(chief.direction[0]) < 1e-12:
            residuals += [50.0] * (len(PUPIL_FAN) * 2 * 3 + 1)
            failed += 1
            continue
        s = (film_x - chief.origin[0]) / chief.direction[0]
        chief_hit = chief.origin + s * chief.direction
        spots = []
        for w in WAVELENGTHS_UM:
            for pupil in PUPIL_FAN:
                r = lenses[w].trace(*aim.launch(theta, pupil))
                if r.reason is not TerminationReason.PASSED or r.direction[0] <= 1e-9:
                    residuals += [20.0, 20.0]
                    failed += 1
                    continue
                q = r.origin + (film_x - r.origin[0]) / r.direction[0] * r.direction
                weight = t.colour_weight if w != D_LINE_UM else 1.0
                e = (q[1:] - chief_hit[1:]) / wl_scale * t.spot_weight * weight
                residuals += [float(e[0]), float(e[1])]
                spots.append(q[1:] - chief_hit[1:])
        target_h = PROJECTION_HEIGHT[t.projection](f, theta) if math.isinf(t.object_distance_m) else None
        if target_h is not None and frac > 0:
            residuals.append((abs(chief_hit[1]) - target_h) / f * 100.0 * t.distortion_weight)
        if collect:
            spots = np.asarray(spots) if spots else np.zeros((0, 2))
            report["fields"].append({"field_angle_rad": theta, "image_height_m": abs(float(chief_hit[1])),
                                     "rms_spot_m": float(np.sqrt(np.mean(np.sum(spots ** 2, axis=1)))) if len(spots) else math.nan,
                                     "distortion_percent": (100.0 * (abs(chief_hit[1]) - target_h) / target_h) if target_h else None})
    # Mechanical limits as one-sided penalties.
    t_glass = t.min_glass_thickness_m or max(1e-3, .04 * f)
    t_edge = t.min_edge_m or max(.5e-3, .01 * f)
    t_air = t.min_air_gap_m or .2e-3
    for k, s in enumerate(p.surfaces[:-1]):
        if s.stop:
            continue
        nxt = p.surfaces[k + 1]
        limit = t_glass if s.glass else t_air
        # After a mirror light runs backward: the gap is a distance whatever its sign.
        gap = abs(s.thickness) if s.mirror or any(q.mirror for q in p.surfaces[:k]) else s.thickness
        if gap < limit:
            residuals.append((limit - gap) / f * 1e3)
        if s.glass and not nxt.stop and s.semi_diameter > 0:
            edge = s.thickness - _sag(s, s.semi_diameter) + _sag(nxt, s.semi_diameter)
            if edge < t_edge:
                residuals.append((t_edge - edge) / f * 1e3)
    if p.surfaces[-1].thickness < max(t.min_back_focus_m, 1e-3):
        residuals.append((max(t.min_back_focus_m, 1e-3) - p.surfaces[-1].thickness) / f * 1e3)
    if collect:
        report.update(failed_rays=failed, focal_length_m=float(lenses[D_LINE_UM].f_eff), film_x_m=film_x)
        return np.asarray(residuals), report
    return np.asarray(residuals)


def _sag(s: Surface, h: float) -> float:
    if s.radius == 0 or s.stop:
        return 0.0
    c = 1.0 / s.radius
    arg = 1 - (1 + s.conic) * c * c * h * h
    if arg <= 0:
        return math.copysign(abs(s.radius), s.radius)
    return c * h * h / (1 + math.sqrt(arg))


def fit_semi_diameters(p: Prescription, t: DesignTargets, margin: float = 1.03) -> Prescription:
    """Clear apertures from the traced rays: each surface just passes the full field at full aperture."""
    heights = np.zeros(len(p.surfaces))
    lens = p.compound_lens(obscured=False)
    aim = _Aim(p, t)
    stop_index = next(k for k, s in enumerate(p.surfaces) if s.stop)
    # The lens's element order matches the prescription's surfaces (stop included).
    for frac in (0.0, .5, .8, 1.0):
        theta = frac * t.field_half_angle_rad
        for pupil in ((0, 1), (0, -1), (1, 0), (0, 0)):
            r = lens.trace(*aim.launch(theta, (pupil[0] * RIM, pupil[1] * RIM)))
            for k, hit in enumerate(r.intercepts):
                heights[k] = max(heights[k], math.hypot(hit[1], hit[2]))
    return p.with_surfaces([s if k == stop_index else replace(s, semi_diameter=float(heights[k] * margin) if heights[k] > 0 else s.semi_diameter)
                            for k, s in enumerate(p.surfaces)])


def _apply(p: Prescription, v: Variables, x: np.ndarray) -> Prescription:
    surfaces = list(p.surfaces)
    i = 0
    for k in v.curvatures:
        c = x[i]; i += 1
        surfaces[k] = replace(surfaces[k], radius=(1.0 / c) if abs(c) > 1e-9 else 0.0)
    for k in v.thicknesses:
        surfaces[k] = replace(surfaces[k], thickness=float(x[i])); i += 1
    if v.focus:
        surfaces[-1] = replace(surfaces[-1], thickness=float(x[i])); i += 1
    for k in v.conics:
        surfaces[k] = replace(surfaces[k], conic=float(x[i])); i += 1
    return p.with_surfaces(surfaces)


def _vector(p: Prescription, v: Variables) -> np.ndarray:
    x = [1.0 / p.surfaces[k].radius if p.surfaces[k].radius else 0.0 for k in v.curvatures]
    x += [p.surfaces[k].thickness for k in v.thicknesses]
    if v.focus:
        x.append(p.surfaces[-1].thickness)
    x += [p.surfaces[k].conic for k in v.conics]
    return np.asarray(x, np.float64)


def _scaled_to_focal(p: Prescription, t: DesignTargets) -> Prescription:
    f = float(p.compound_lens().f_eff)
    if not (math.isfinite(f) and f > 0):
        raise ValueError("negative or infinite focal length")
    return p.scaled(t.focal_length_m / f)


def _realise(p: Prescription, v: Variables, x: np.ndarray, t: DesignTargets) -> Prescription:
    """Variables -> a lens of exactly the target focal length with its stop set for the f-number."""
    trial = _scaled_to_focal(_apply(p, v, x), t)
    return set_aperture(trial, t.f_number, t.object_distance_m)


def optimise(p: Prescription, t: DesignTargets, v: Variables, *, iterations: int = 60,
             log: Optional[Callable[[str], None]] = None) -> Prescription:
    """Damped least squares (Levenberg-Marquardt) on the real-ray merit function."""
    x = _vector(p, v)

    def merit_of(x):
        try:
            trial = _realise(p, v, x, t)
        except (ValueError, ZeroDivisionError, FloatingPointError):
            return None, None
        r = evaluate(trial, t)
        return r, trial

    def step(x,j):
        return 1e-6 * max(1.0, abs(x[j])) if j < len(v.curvatures) else 1e-7 * max(1.0, abs(x[j]) * 1e3)
    best = damped_fit(x, merit_of, step, iterations=iterations, log=log, key=p.key,
                      invalid="the starting form has no positive focal length")
    return fit_semi_diameters(best, t)


def damped_fit(x, merit_of, increment, *, solve=np.linalg.solve, **options):
    """Run the designer using a local linear solver."""
    steps = fit_systems(x,merit_of,increment,**options)
    try:
        system = next(steps)
        while True:
            try:
                result = solve(*system)
            except np.linalg.LinAlgError as error:
                system = steps.throw(error)
            else:
                system = steps.send(result)
    except StopIteration as done:
        return done.value


def fit_systems(x, merit_of, increment, *, iterations, log=None, key="fit", invalid="invalid starting form",
                accepted=None):
    """Yield each damped system and receive its correction from the caller.
    The optional observer sees the initial form and each accepted form only.
    A rejected trial returns (None, None).
    The caller supplies the physical perturbation for each design variable."""
    r, best = merit_of(x)
    if r is None:
        raise ValueError(f"{key}: {invalid}")
    phi = float(r @ r)
    if accepted is not None:
        accepted(0,best)
    lam = 1e-3
    for it in range(iterations):
        J = np.empty((r.size, x.size))
        ok = True
        for j in range(x.size):
            step = increment(x,j)
            xj = x.copy(); xj[j] += step
            rj, _ = merit_of(xj)
            if rj is None or rj.size != r.size:
                ok = False
                break
            J[:, j] = (rj - r) / step
        if not ok:
            lam *= 10
            if lam > 1e6:
                break
            continue
        A, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(8):
            try:
                dx = yield A + lam * np.diag(np.diag(A) + 1e-12), -g
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            rn, trial = merit_of(x + dx)
            if rn is not None and rn.size == r.size and float(rn @ rn) < phi:
                x, r, phi, best = x + dx, rn, float(rn @ rn), trial
                if accepted is not None:
                    accepted(it+1,best)
                lam = max(lam / 3, 1e-9)
                improved = True
                break
            lam *= 4
        if log:
            log(f"{key} iteration {it}: merit {phi:.6g} damping {lam:.2e}")
        if not improved or lam > 1e8:
            break
    return best


def design(p: Prescription, t: DesignTargets, v: Variables, *,
           stages=((2.5, .4), (1.8, .6), (1.35, .8), (1.0, 1.0)), iterations: int = 60,
           log: Optional[Callable[[str], None]] = None) -> Prescription:
    """Open the design up gradually, as designers do: optimise slow and narrow first, then step
    to the full f-number and field. A ray the starting form loses at full aperture is a flat
    penalty the optimiser cannot follow; at a smaller aperture and field it is traced and its
    error steers the form."""
    current = p
    for f_scale, field_scale in stages:
        stage = replace(t, f_number=t.f_number * f_scale, field_half_angle_rad=t.field_half_angle_rad * field_scale)
        current = optimise(current, stage, v, iterations=iterations, log=log)
        # A narrower stage's clear apertures would clip the next, wider one: open them again.
        current = current.with_surfaces([s if s.stop else replace(s, semi_diameter=0.0) for s in current.surfaces])
    current = fit_semi_diameters(set_aperture(current, t.f_number, t.object_distance_m), t)
    # A last pass with the clear apertures of the full design in place (edge limits active).
    return optimise(current, t, v, iterations=iterations, log=log)
