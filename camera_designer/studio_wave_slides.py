"""The Studio's slit slide and ruled grating in the native tracer: their declared metal and film are the solids T4
marches through.

One declaration makes everything: the triangles a ray strikes, the obstacle each T4 window diffracts around, and the
bodies the exporter draws. A coherent laser feeds a window with a regular grid of rays that stand for the beam's own
power there; T4 adds them as one wave and sends out rays drawn from the field that leaves.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SLIDE, GRATING = "phase-slit-slide", "ruled-grating"
FORMS = (SLIDE, GRATING)
#: march planes across one window (its foil and film lie between the first and the last)
MARCH_STEPS = 8
#: rays a coherent beam feeds each window with, per side, and the rays its wave leaves as, per arriving ray
FEED_PER_SIDE, EXITS_PER_RAY = 20, 4


def _box(low, high):
    p = np.array([[x, y, z] for z in (low[2], high[2]) for y in (low[1], high[1]) for x in (low[0], high[0])])
    quads = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    return np.array([p[[q[0], q[i], q[i + 1]]] for q in quads for i in (1, 2)])


def _grating_solids(optic):
    """A metal film ruled across one square of a clear plate: the mask round the square, and its bars as one solid.
    The rulings stand upright, so the orders fan out level. An odd number of whole periods is ruled, a gap in the
    middle; the mask closes what is left of the square."""
    half, ruled, t = .5 * optic["clear_m"], .5 * optic["ruled_m"], .5 * optic["foil_thickness_m"]
    pitch, gap = optic["pitch_m"], optic["slit_width_m"]
    gaps = 2 * int((ruled - .5 * gap) // pitch) + 1
    if gaps < 3 or not 0. < gap < pitch:
        raise ValueError("a ruled grating needs at least three gaps inside its ruled square")
    middles = (np.arange(gaps) - gaps // 2) * pitch
    edge = float(middles[-1]) + .5 * gap
    mask = [((-half, -half, -t), (-edge, half, t)), ((edge, -half, -t), (half, half, t)),
            ((-edge, -half, -t), (edge, -ruled, t)), ((-edge, ruled, -t), (edge, half, t))]
    bars = [((x + .5 * gap, -ruled, -t), (y - .5 * gap, ruled, t)) for x, y in zip(middles[:-1], middles[1:])]
    return [(name, "metal", ("ruling",), np.concatenate([_box(low, high) for low, high in boxes]))
            for name, boxes in (("mask", mask), ("bars", bars))]


def slide_solids(optic):
    """[(name, "metal" or "film", windows it stands in, (n, 3, 3) triangles)] in the declaration's frame: closed boxes
    that share faces and do not overlap."""
    if tuple(optic["axis"]) != (0., 0., 1.):
        raise ValueError("a slit slide is declared about its own +Z")
    if optic["form"] == GRATING:
        center = np.asarray(optic["center_m"], np.float64)
        return [(name, kind, where, tri + center) for name, kind, where, tri in _grating_solids(optic)]
    half, high = .5 * optic["clear_m"], .5 * optic["slit_height_m"]
    inner = .5 * (optic["slit_spacing_m"] - optic["slit_width_m"])
    outer = .5 * (optic["slit_spacing_m"] + optic["slit_width_m"])
    t = .5 * optic["foil_thickness_m"]
    pairs = sorted(optic["pairs"], key=lambda pair: pair["offset_y_m"])
    every = tuple(pair["name"] for pair in pairs)
    boxes = [("left", "metal", every, (-half, -half, -t), (-outer, half, t)),
             ("right", "metal", every, (outer, -half, -t), (half, half, t))]
    below = -half
    for index, pair in enumerate(pairs):
        y = pair["offset_y_m"]
        around = tuple(p["name"] for p in pairs[max(index - 1, 0):index + 1])
        boxes.append((f"land_{index}", "metal", around, (-outer, below, -t), (outer, y - high, t)))
        boxes.append((f"strip_{pair['name']}", "metal", (pair["name"],), (-inner, y - high, -t), (inner, y + high, t)))
        if pair["film_on"] is not None:
            x = {"+x": (inner, outer), "-x": (-outer, -inner)}[pair["film_on"]]
            boxes.append((f"film_{pair['name']}", "film", (pair["name"],), (x[0], y - high, t),
                          (x[1], y + high, t + optic["film_thickness_m"])))
        below = y + high
    boxes.append((f"land_{len(pairs)}", "metal", (pairs[-1]["name"],), (-outer, below, -t), (outer, half, t)))
    center = np.asarray(optic["center_m"], np.float64)
    return [(name, kind, where, _box(low, high_) + center) for name, kind, where, low, high_ in boxes]


@dataclass(frozen=True)
class PlacedWaveSlide:
    part: str
    optic: dict
    rotation: np.ndarray
    origin_m: np.ndarray

    def world(self, points):
        return np.asarray(points, np.float64) @ self.rotation.T + self.origin_m

    @property
    def axis(self):
        return self.rotation[:, 2]

    def solids(self):
        return [(name, kind, where, self.world(tri)) for name, kind, where, tri in slide_solids(self.optic)]

    def windows(self):
        """[(name, centre)] of its T4 windows, all of half-width optic["wave_window_m"]."""
        center = np.asarray(self.optic["center_m"], np.float64)
        if self.optic["form"] == GRATING:
            return [("ruling", self.world(center))]
        return [(pair["name"], self.world(center + (0., pair["offset_y_m"], 0.))) for pair in self.optic["pairs"]]

    @property
    def half_depth_m(self):
        return .5 * self.optic["foil_thickness_m"] + self.optic.get("film_thickness_m", 0.)


#: the native T4 window's sample spacing unless an optic declares a finer one, and the most samples it has on a side
WAVE_GRID_M, WAVE_GRID_SAMPLES = 2e-6, 256


def wave_grid_m(slides):
    """The sample spacing of the slides' wave windows: the finest any of them declares. The native window keeps its
    whole width and drops samples past its limit, which would alias a ruling into orders it does not have, so a window
    that does not fit is refused."""
    grid = min([slide.optic.get("wave_grid_m", WAVE_GRID_M) for slide in slides], default=WAVE_GRID_M)
    for slide in slides:
        samples = 2. * slide.optic["wave_window_m"] / grid + 1.
        if samples > WAVE_GRID_SAMPLES + 1e-6:
            raise ValueError(f"{slide.part}: its wave window needs {samples:.0f} samples of {grid * 1e6:.3g} um a side "
                             f"and the native window has {WAVE_GRID_SAMPLES}")
        if slide.optic["form"] == GRATING and slide.optic["pitch_m"] < 4. * grid * (1. - 1e-9):
            raise ValueError(f"{slide.part}: {grid * 1e6:.3g} um samples do not resolve its {slide.optic['pitch_m'] * 1e6:.3g} um ruling")
    return grid


def placed_wave_slides(elements):
    slides = []
    for item in elements:
        if item["kind"] != "optic" or item["declaration"].get("form") not in FORMS:
            continue
        rotation = np.asarray(item["frame"]["rotation"], np.float64)
        origin = np.asarray(item["frame"]["origin_m"], np.float64)
        if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or origin.shape != (3,)):
            raise ValueError("a placed slit slide needs a rigid frame")
        slides.append(PlacedWaveSlide(str(item["part"]), item["declaration"], rotation, origin))
    return tuple(slides)


def scene_with_wave_slides(scene, slides, wavelengths_um):
    """(scene, [[first triangle per solid] per slide]): the scene with each slide's solids and their materials' complex
    indices at the transport lanes appended. They absorb and scatter nothing themselves."""
    if not slides:
        return scene, []
    from camera_software.physical_aperture import LivePhysicalAperture
    from .glass_catalog import glass

    geom, shade, materials, triangles, contexts, context_map, bounds, sources = scene
    table = np.asarray(materials, np.float32).reshape(-1, 32, 12)
    rows, added, owner, firsts, count = [], [], [], [], len(triangles)
    for slide in slides:
        metal, film = np.zeros((2, 32, 12), np.float32)
        metal[:, 7], metal[:, 8] = LivePhysicalAperture._material_index(slide.optic["foil_material"], None, None)
        film[:, 7] = 1.
        if "film_glass" in slide.optic:
            film[:len(wavelengths_um), 7] = [glass(slide.optic["film_glass"]).n(float(w)) for w in wavelengths_um]
        first_row = len(table) + len(rows)
        rows += [metal, film]
        firsts.append([])
        for _, kind, _, tri in slide.solids():
            firsts[-1].append(count)
            count += len(tri)
            added.append(tri)
            owner.append(np.full(len(tri), first_row + (kind == "film"), np.uint32))
    added, owner = np.concatenate(added), np.concatenate(owner)
    new_geom, new_shade = np.zeros((2, len(added), 16), np.float32)
    normal = np.cross(added[:, 1] - added[:, 0], added[:, 2] - added[:, 0])
    new_geom[:, 12:15] = normal / np.linalg.norm(normal, axis=1)[:, None]
    new_shade[:, 14] = owner.view(np.float32)
    low, high = (np.asarray(v, np.float32) for v in bounds)
    return ((np.concatenate([geom, new_geom]), np.concatenate([shade, new_shade]),
             np.concatenate([table, np.stack(rows)]).reshape(np.asarray(materials).shape[:-2] + (-1, 12))
             if np.asarray(materials).ndim == 2 else np.concatenate([table, np.stack(rows)]),
             np.concatenate([np.asarray(triangles, np.float64), added]), contexts, context_map,
             (np.minimum(low, added.min((0, 1)).astype(np.float32)), np.maximum(high, added.max((0, 1)).astype(np.float32))),
             sources), firsts)


def install_wave_slides(tracer, slides, firsts):
    """Register every window as a T4 region that receives a laser as one coherent field."""
    from camera_software.optical_transport_graph import (WaveReceptionContract, WaveReceptionPolicy,
                                                         wave_solid_trailer)
    feed = FEED_PER_SIDE ** 2
    # A window's wave marches when its whole grid has arrived: other light never joins it.
    reception = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES, capacity=feed,
                                      exit_rays_per_contribution=float(EXITS_PER_RAY),
                                      max_exit_rays=EXITS_PER_RAY * feed).trailer()
    for slide, first in zip(slides, firsts):
        solids = slide.solids()
        for pair, center in slide.windows():
            ranges = [(start, len(tri)) for start, (_, _, where, tri) in zip(first, solids) if pair in where]
            payload = np.concatenate([center, slide.axis, reception, wave_solid_trailer(ranges)])
            # Centred on the foil, as deep as its film on either side.
            tracer.add_scale_context(pos=center, radius=slide.optic["wave_window_m"], scale_type=1,
                                     dt_m=2. * slide.half_depth_m / MARCH_STEPS, n_substeps=MARCH_STEPS, n_real=1.,
                                     n_imag=0., context_kind=1, payload=payload)


# ---- the coherent light that reaches a window ----------------------------------------------------------------------

#: draws, and the budget of each, that find once how much of a laser falls on a window and along which direction
APERTURE_DRAWS, APERTURE_BUDGET = 16, 1 << 17


def _entering(rows, center, axis, half_m):
    """Which rays cross the window's square, and where across it: (mask, (n, 2) metres from its centre)."""
    origin, direction = rows[:, :3].astype(np.float64), rows[:, 4:7].astype(np.float64)
    side, up = _across(axis)
    speed = direction @ axis
    with np.errstate(divide="ignore", invalid="ignore"):
        far = ((center - origin) @ axis) / speed
        at = origin + far[:, None] * direction - center
    across = np.stack([at @ side, at @ up], 1)
    return (speed > 0) & (far > 0) & (np.abs(across) <= half_m).all(1), across


def _across(axis):
    up = np.array((0., 1., 0.)) - axis[1] * axis
    if np.linalg.norm(up) < 1e-6:
        raise ValueError("a slit slide stands upright")
    up /= np.linalg.norm(up)
    return np.cross(up, axis), up


@dataclass(frozen=True)
class _WindowLight:
    """One laser on one window: the waves it holds (a spectral lane and a polarization mode each), which never
    interfere with one another."""
    source: str
    window: int            # among all windows, slide by slide
    rows: np.ndarray       # (waves, grid, 12) SourceRec12 rows; beta filled per burst
    share: np.ndarray      # (waves,) share of the source's emitted power
    modes: np.ndarray      # (waves,) source-mode index


@dataclass(frozen=True)
class CoherentFeed:
    """A laser's own light on every window, as grids of rays that T4 adds into one wave per window."""
    slides: tuple
    lights: tuple
    block: object

    def outside(self, roots, groups):
        """The roots the grids do not stand for: a fed source's rays that would cross a window are taken out."""
        names = np.array([groups[int(t) - 1] for t in roots[:, 7]])
        keep = np.ones(len(roots), bool)
        for name in {light.source for light in self.lights}:
            own = np.flatnonzero(names == name)
            for slide in self.slides:
                for _, center in slide.windows():
                    keep[own] &= ~_entering(roots[own], center, slide.axis, slide.optic["wave_window_m"])[0]
        return roots[keep]

    def every(self):
        """[(window, source, frequency, rows, modes)]: each wave of each window by itself, as unit power of its
        source."""
        waves = []
        for light in self.lights:
            for rows, share, mode in zip(light.rows, light.share, light.modes):
                rows = rows.copy()
                rows[:, 10] = share / len(rows)
                waves.append((light.window, light.source, float(rows[0, 8]), rows,
                              np.full(len(rows), mode, np.uint32)))
        return waves

    def draw(self, power, seed):
        """(root rows, the source mode of each) of one wave per window, all of one colour. The colour, then each
        window's polarization, is drawn by power and carries the power of all of them, so repeated draws add up to
        every wave's own share. `power`: {source: what the source emits}."""
        rng = np.random.default_rng([int(seed), len(self.lights)])
        colours = {float(f) for light in self.lights for f in light.rows[:, 0, 8]}
        total = {f: sum(power[light.source] * light.share[light.rows[:, 0, 8] == f].sum() for light in self.lights)
                 for f in sorted(colours)}
        chances = np.array(list(total.values())) / sum(total.values())
        colour = rng.choice(len(chances), p=chances)
        frequency, rows, modes = list(total)[colour], [], []
        for light in self.lights:
            here = np.flatnonzero(light.rows[:, 0, 8] == frequency)
            if not len(here):
                continue
            share = light.share[here].sum()
            wave = rng.choice(here, p=light.share[here] / share)
            grid = light.rows[wave].copy()
            grid[:, 10] = power[light.source] * share / chances[colour] / len(grid)
            rows.append(grid)
            modes.append(np.full(len(grid), light.modes[wave], np.uint32))
        return np.concatenate(rows), np.concatenate(modes)


def coherent_feed(slides, launch_scene, native_ids, native_to_laser, wavelengths_um):
    """The CoherentFeed of the placed lasers on the placed slides, or None. A source is fed when its declared profile
    is coherent; other light meets a window ray by ray."""
    from camera_software.complex_optical_operators import (ComplexOperatorStateBlock, ComplexOpticalOperator,
                                                           ComplexSourceMode, TransverseBasis)
    from .emitter_ray_bundles import BundleCoherence
    from .studio_native_emitters import material_ray_bundle, native_emissive_sources
    if not slides:
        return None
    scene, shade = launch_scene, np.asarray(launch_scene[1], np.float32)
    names = np.array([native_to_laser[int(i)] for i in native_ids])
    block, lights = ComplexOperatorStateBlock(), []
    block.add_operator(ComplexOpticalOperator())
    placed_windows = [(slide.part, tuple(center)) for slide in slides for _, center in slide.windows()]
    added = 0
    for name in np.unique(names):
        chosen = names == name
        material = np.unique(np.ascontiguousarray(shade[chosen, 14]).view(np.uint32))
        contract = material_ray_bundle(int(material[0]), wavelengths_um) if len(material) == 1 else None
        if contract is None or contract.coherence is not BundleCoherence.COHERENT:
            continue
        own = scene[0][chosen], shade[chosen], scene[2], scene[3][chosen]
        drawn = np.concatenate([native_emissive_sources(own, wavelengths_um, ray_budget=APERTURE_BUDGET, seed=draw,
                                                        triangle_seeds=True) for draw in range(APERTURE_DRAWS)])
        power = drawn[:, 10].astype(np.float64)
        for slide in slides:
            half = slide.optic["wave_window_m"]
            side, up = _across(slide.axis)
            pitch = 2. * half / FEED_PER_SIDE
            grid = -half + pitch * (np.arange(FEED_PER_SIDE) + .5)
            x, y = (v.ravel() for v in np.meshgrid(grid, grid))
            for _, center in slide.windows():
                window = placed_windows.index((slide.part, tuple(center)))
                crossing, _ = _entering(drawn, center, slide.axis, half)
                waves = []
                for frequency in np.unique(drawn[crossing, 8]):
                    inside = crossing & (drawn[:, 8] == frequency)
                    direction = power[inside] @ drawn[inside, 4:7].astype(np.float64)
                    direction /= np.linalg.norm(direction)
                    start = float(np.average((center - drawn[inside, :3]) @ direction, weights=power[inside]))
                    grid_rows = np.tile(drawn[np.flatnonzero(inside)[0]], (len(x), 1))
                    grid_rows[:, :3] = center + x[:, None] * side + y[:, None] * up - start * direction
                    grid_rows[:, 4:7] = direction
                    grid_rows[:, 7] = np.asarray(native_ids)[np.flatnonzero(chosen)[int(grid_rows[0, 7]) - 1]] + 1
                    for fraction, jones in contract.polarization_modes:
                        block.add_basis(TransverseBasis.from_direction(tuple(slide.axis)))
                        block.add_source_mode(ComplexSourceMode(
                            jones=jones, power_weight=1., coherence_id=added + 1, basis_id=added,
                            tube_area_m2=pitch * pitch, tube_solid_angle_sr=0.))
                        waves.append((grid_rows, fraction * power[inside].sum() / power.sum(), added))
                        added += 1
                if waves:
                    grids, shares, modes = zip(*waves)
                    lights.append(_WindowLight(str(name), window, np.stack(grids), np.array(shares), np.array(modes)))
    return CoherentFeed(tuple(slides), tuple(lights), block) if lights else None
