"""Light through any closed body, traced event by event: the analytical volume march.

A body is a watertight triangle mesh filled with one medium. A ray that meets it reflects or refracts at the face
(Fresnel, Snell), flies a straight chord, scatters inside where the medium scatters, loses power where it absorbs, and
leaves with its place, direction, optical path and power. Every ray has a wavelength of its own: nothing is binned.

The arithmetic is SymPy laws (volume_march_equations) compiled by Turing into native batch kernels. The nearest face
along a ray is the native tracer's own BVH query (Body.nearest). Nothing here is fitted.

This is the reference a baked transport network is trained on and measured against. Light is unpolarized: the two
polarizations' reflectances are averaged at every face.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def volume_march_equations():
    """The march's laws, authored once in SymPy.

    face: a ray of index n1 meeting a face of index n2 at cosine ci. `cosine` is the refracted ray's; past the
        critical angle it is 0, where both polarizations' reflectances are 1 by the same formula.
    turn: the reflected and refracted directions; m is the unit normal against the ray.
    flight: the chord to the next scattering event, exponentially distributed with the scattering coefficient.
    rayleigh: the scattering coefficient of spheres far smaller than the wavelength, volume fraction f, radius r,
        index np in a host nh: 2 f k^4 r^3 ((m^2 - 1) / (m^2 + 2))^2, k = 2 pi nh / wavelength, m = np / nh.
    rayleigh_angle: the scattering cosine whose share of 3/8 (1 + mu^2) is u.
    henyey_angle: the same for the Henyey-Greenstein phase function, g not 0.
    bend: the direction at cosine mu and azimuth phi about d; s is the sign of dz.
    """
    import sympy as sp
    S, Eq = sp.Symbol, lambda name, value: sp.Eq(sp.Symbol(name), value, evaluate=False)     # noqa: E731
    n1, n2, ci, ct, u, sigma, wavelength, f, r, nh, np_, g, mu, phi, s = sp.symbols(
        "n1 n2 ci ct u sigma wavelength f r nh np g mu phi s", real=True)
    d, m = sp.symbols("dx dy dz", real=True), sp.symbols("mx my mz", real=True)
    cosine = sp.sqrt(sp.Max(1 - (n1 / n2) ** 2 * (1 - ci ** 2), 0))
    across = ((n1 * ci - n2 * cosine) / (n1 * ci + n2 * cosine)) ** 2
    along = ((n1 * cosine - n2 * ci) / (n1 * cosine + n2 * ci)) ** 2
    k, ratio = 2 * sp.pi * nh / wavelength, (np_ / nh) ** 2
    q = 4 * u - 2
    root = (q + sp.sqrt(q ** 2 + 1)) ** sp.Rational(1, 3)
    # the basis about d of Duff et al., without a branch
    a = -1 / (s + d[2])
    b = d[0] * d[1] * a
    first, second = (1 + s * d[0] ** 2 * a, s * b, -s * d[0]), (b, s + d[1] ** 2 * a, -d[1])
    side = sp.sqrt(sp.Max(1 - mu ** 2, 0))
    return {
        "face": (Eq("cosine", cosine), Eq("reflectance", (across + along) / 2)),
        "turn": (*(Eq(f"r{x}", d[i] + 2 * ci * m[i]) for i, x in enumerate("xyz")),
                 *(Eq(f"t{x}", n1 / n2 * d[i] + (n1 / n2 * ci - ct) * m[i]) for i, x in enumerate("xyz"))),
        "flight": (Eq("chord", -sp.log(u) / sigma),),
        "rayleigh": (Eq("scattering", 2 * f * k ** 4 * r ** 3 * ((ratio - 1) / (ratio + 2)) ** 2),),
        "rayleigh_angle": (Eq("mu", root - 1 / root),),
        "henyey_angle": (Eq("mu", (1 + g ** 2 - ((1 - g ** 2) / (1 - g + 2 * g * u)) ** 2) / (2 * g)),),
        "bend": tuple(Eq(f"b{x}", side * (sp.cos(phi) * first[i] + sp.sin(phi) * second[i]) + mu * d[i])
                      for i, x in enumerate("xyz")),
    }


LAWS = None
#: the kernels' batches: few rays are left near the end of a march, and a batch costs its whole length
LAW_BATCHES = (65536, 4096, 256)


def law(name, **columns):
    """One of the laws over columns of any length."""
    global LAWS
    from camera_designer.beam_diagram import _chunked, _Laws
    if LAWS is None:
        LAWS = _Laws(volume_march_equations, "volume_march")
    length = max(np.size(value) for value in columns.values())
    if not length:
        raise ValueError("A law needs at least one row")
    full = {key: np.broadcast_to(np.asarray(value, np.float64), (length,)) for key, value in columns.items()}
    parts, first = [], 0
    while first < length:
        left = length - first
        batch = min((size for size in LAW_BATCHES if size >= left), default=LAW_BATCHES[0])
        parts.append(_chunked(name, batch, laws=LAWS, **{key: c[first:first + batch] for key, c in full.items()}))
        first += batch
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


# ------------------------------------------------------------------------------------------------ what fills a body
@dataclass(frozen=True)
class Medium:
    """index, scattering and absorption (per metre) as functions of wavelength in metres, and how it scatters:
    ("rayleigh",) or ("henyey-greenstein", g)."""
    name: str
    index: object
    scattering: object = None
    absorption: object = None
    phase: tuple = ("rayleigh",)


def glass(name):
    """A clear catalogue glass."""
    from camera_designer.optical_material import _catalog
    row = _catalog(name)
    B, C = np.asarray(row.B, np.float64), np.asarray(row.C, np.float64)

    def index(wavelength_m):
        square = (np.asarray(wavelength_m, np.float64)[..., None] * 1e6) ** 2
        return np.sqrt(1. + (B * square / (square - C)).sum(-1))
    return Medium(name, index)


def library_medium(key):
    """The medium of a material library entry (configs/materials/<key>.yaml) that states its `volume`."""
    import yaml
    path = Path(__file__).resolve().parents[1] / f"configs/materials/{key}.yaml"
    volume = yaml.safe_load(path.read_text(encoding="utf-8")).get("volume") or {}
    if volume.get("schema") != "rayleigh-inclusions-v1":
        raise ValueError(f"The material {key} does not state a volume this march knows")
    host = glass(volume["host_glass"])

    def scattering(wavelength_m):
        return law("rayleigh", wavelength=wavelength_m, nh=host.index(wavelength_m), np=volume["inclusion_index"],
                   r=volume["inclusion_radius_m"], f=volume["inclusion_volume_fraction"])["scattering"]
    return Medium(key, host.index, scattering)


# ------------------------------------------------------------------------------------------------ the body
class Body:
    """A mesh, in metres: closed, with every face looking out, unless `closed` is false; then it can be searched but not
    marched into. Call close() to stop its tracer."""

    #: the size the mesh is traced at. The tracer's own shortest step is a fixed length, tiny beside this
    TRACED_RADIUS = 100.

    def __init__(self, triangles_m, closed=True):
        import _spectral_kernels as native
        from mat_flags import MAX_SPECTRAL_BANDS
        t = np.asarray(triangles_m, np.float64).reshape(-1, 3, 3)
        across = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = np.linalg.norm(across, axis=1)
        t, across, area = t[area > 0], across[area > 0], area[area > 0]
        if closed:
            _check_closed(t)
        self.triangles_m, self.normals, self.areas_m2 = t, across / area[:, None], area / 2
        low, high = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
        self.center_m, self.radius_m = (low + high) / 2, float(np.linalg.norm(high - low) / 2)
        self._scale = self.TRACED_RADIUS / self.radius_m
        self._corner = (t[:, 0] - self.center_m) * self._scale
        traced = (t - self.center_m) * self._scale
        self._tracer = native.RayTracer(
            len(t), np.ascontiguousarray(traced.reshape(-1, 9)), np.ascontiguousarray(self.normals),
            np.zeros(len(t), np.int32), np.zeros((MAX_SPECTRAL_BANDS, 12), np.float32), 1, np.array([5e14]),
            299792458., np.zeros(1))
        self._tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12, seed=1)

    def nearest(self, origin_m, direction, clear_m=0.):
        """(face, distance in metres) of the first face along each ray; face -1 and an infinite distance for none.
        The search sets off `clear_m` from the origin, so a ray does not meet the face it stands on; the distance is
        still from the origin itself."""
        o = (np.asarray(origin_m, np.float64) - self.center_m) * self._scale
        d, count = np.ascontiguousarray(direction, np.float64), len(origin_m)
        face, seen = np.full(count, -1, np.int64), np.zeros(count, bool)
        if count:
            self._tracer.submit_rays(np.ascontiguousarray(o + clear_m * self._scale), d, np.ones((count, 1), np.complex128), src_ids=np.arange(count, dtype=np.int32),
                                     max_bounces=1, min_amplitude=1e-12, max_children=1, seed=1)
        while count:
            # asked before the drain: a ray that ends after it would otherwise be missed
            idle = not self._tracer.in_flight_count()
            got = self._tracer.drain_records(200000)
            if len(got["kind"]):
                struck = got["kind"] == 0
                face[got["src_id"][struck]] = got["hit_tri"][struck]
                seen[got["src_id"]] = True
            elif idle:
                break
            else:
                time.sleep(.0002)
        if not seen.all():
            raise RuntimeError(f"The tracer answered {int(seen.sum())} of {count} rays")
        # the face is the tracer's; its distance is taken again in double precision
        hit = np.flatnonzero(face >= 0)
        n, distance = self.normals[face[hit]], np.full(count, np.inf)
        distance[hit] = (((self._corner[face[hit]] - o[hit]) * n).sum(1) / (d[hit] * n).sum(1)) / self._scale
        return face, distance

    def close(self):
        self._tracer.stop_pipeline()


def _check_closed(t):
    corners, index = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
    face = index.reshape(-1, 3)
    edges = np.concatenate([face[:, [0, 1]], face[:, [1, 2]], face[:, [2, 0]]])
    code = edges[:, 0].astype(np.int64) * len(corners) + edges[:, 1]
    back = edges[:, 1].astype(np.int64) * len(corners) + edges[:, 0]
    if len(np.unique(code)) != len(code) or not np.array_equal(np.sort(code), np.sort(back)):
        raise ValueError("The mesh is not closed with every face turned the same way")
    if (t[:, 0] * np.cross(t[:, 1], t[:, 2])).sum() < 0:
        raise ValueError("The mesh's faces look inward")


def obj_triangles(path):
    """(faces, 3, 3) of a triangle OBJ, in its own units."""
    corners, faces = [], []
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            if line.startswith("v "):
                corners.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    return np.asarray(corners, np.float64)[np.asarray(faces)]


# ------------------------------------------------------------------------------------------------ the march
#: how a ray ended
LEFT, MISSED, UNFINISHED, LOST, STRAYED = 0, 1, 2, 3, 4


def march(body, medium, origin_m, direction, wavelength_m, *, seed=0, max_events=4096, inside=False, sink=None,
          to_first_scattering=False):
    """Follow each ray until it leaves the body for good. Returns arrays, one row per ray:

      position_m, direction   where it last left the body, and which way (the start, for a ray that missed)
      power                   what absorption left of its unit power
      path_m                  optical path from its start to position_m
      ending                  LEFT, MISSED (it never met the body), UNFINISHED (still inside after max_events), or
                              LOST (a ray inside found no face ahead: it slipped through an edge)
      entries, scatterings, faces   how often it entered, scattered, and met a face

    `sink(row, start_m, end_m, power, inside)` gets every straight flight but the last, endless one. A choice between
    reflecting and refracting is drawn, not split, so a ray's power only ever falls by absorption.
    `to_first_scattering` ends a ray where it would first scatter, as STRAYED, still flying its old way.
    """
    draw = np.random.default_rng(seed)
    p, d = np.array(origin_m, np.float64), np.array(direction, np.float64)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    count = len(p)
    wavelength = np.broadcast_to(np.asarray(wavelength_m, np.float64), (count,))
    index = medium.index(wavelength)
    zeros = np.zeros(count)
    scattering = zeros if medium.scattering is None else np.asarray(medium.scattering(wavelength), np.float64)
    absorption = zeros if medium.absorption is None else np.asarray(medium.absorption(wavelength), np.float64)
    within = np.broadcast_to(np.asarray(inside, bool), (count,)).copy()
    power, path, ending = np.ones(count), np.zeros(count), np.full(count, UNFINISHED)
    entries, scatterings, faces = (np.zeros(count, np.int64) for _ in range(3))
    entries += within
    # the search for the next face sets off this far from the last one, on the ray's own side: far above the search's
    # rounding. Positions and paths do not contain it
    clear, away = 2e-7 * body.radius_m, np.zeros((count, 3))
    live = np.arange(count)
    for _ in range(max_events):
        if not len(live):
            break
        face, distance = body.nearest(p[live], d[live], away[live])
        gone = face < 0
        ending[live[gone & within[live]]] = LOST
        out = live[gone & ~within[live]]
        ending[out] = np.where(faces[out] > 0, LEFT, MISSED)
        live, face, distance = live[~gone], face[~gone], np.maximum(distance[~gone], 0.)
        if not len(live):
            break
        chord, strays = distance.copy(), np.zeros(len(live), bool)
        cloudy = np.flatnonzero(within[live] & (scattering[live] > 0))
        if len(cloudy):
            free = law("flight", u=1. - draw.random(len(cloudy)), sigma=scattering[live[cloudy]])["chord"]
            strays[cloudy] = free < distance[cloudy]
            chord[cloudy] = np.minimum(free, distance[cloudy])
        end = p[live] + chord[:, None] * d[live]
        if sink:
            sink(live, p[live], end, power[live], within[live])
        path[live] += chord * np.where(within[live], index[live], 1.)
        power[live] *= np.exp(-absorption[live] * chord * within[live])
        p[live] = end

        stray = live[strays]
        if to_first_scattering:
            ending[stray] = STRAYED
        elif len(stray):
            u, phi = draw.random(len(stray)), 2 * np.pi * draw.random(len(stray))
            if medium.phase[0] == "rayleigh":
                mu = law("rayleigh_angle", u=u)["mu"]
            elif medium.phase[1] == 0:
                mu = 2 * u - 1
            else:
                mu = law("henyey_angle", u=u, g=medium.phase[1])["mu"]
            d[stray] = _unit(law("bend", dx=d[stray, 0], dy=d[stray, 1], dz=d[stray, 2], mu=mu, phi=phi,
                                 s=np.where(d[stray, 2] >= 0, 1., -1.)), "b")
            scatterings[stray] += 1
            away[stray] = 0.

        met = live[~strays]
        if len(met):
            n = body.normals[face[~strays]]
            leaving = within[met]
            ci = np.abs((d[met] * n).sum(1))
            m = np.where(leaving[:, None], -n, n)
            n1, n2 = np.where(leaving, index[met], 1.), np.where(leaving, 1., index[met])
            at = law("face", n1=n1, n2=n2, ci=ci)
            both = law("turn", n1=n1, n2=n2, ci=ci, ct=at["cosine"], dx=d[met, 0], dy=d[met, 1], dz=d[met, 2],
                       mx=m[:, 0], my=m[:, 1], mz=m[:, 2])
            back = draw.random(len(met)) < at["reflectance"]
            d[met] = np.where(back[:, None], _unit(both, "r"), _unit(both, "t"))
            within[met] = leaving == back
            entries[met] += ~leaving & ~back
            faces[met] += 1
            away[met] = np.where(within[met], -clear, clear)[:, None] * n
        if to_first_scattering:
            live = met
    return {"position_m": p, "direction": d, "power": power, "path_m": path, "ending": ending, "entries": entries,
            "scatterings": scatterings, "faces": faces}


def _unit(columns, letter):
    v = np.stack([columns[letter + x] for x in "xyz"], 1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)
