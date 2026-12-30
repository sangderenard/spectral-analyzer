"""A body on some ground under lamps, photographed: the volume march in a scene.

The ground is a round matte plate here; bench_stage.py has one that is a whole light table.

Light goes both ways. Photons leave the lamps, march through the body and land on the ground, which keeps what lands
(its light map: the body's shadow, its caustics and the glow of a cloudy one) and passes it on. Then camera rays march
the same way backward and read the lamps and the ground where they come out. Every ray has its own wavelength; only the
ground's light map is binned, tent-weighted between neighbouring wavelengths.

Three things keep the grain down without an approximation. Lamp light that reaches the ground unhindered is not stored:
each look at the ground asks the lamps for it. Light that has met no glass is the same at every wavelength, so it is
kept, and seen, as white. And light inside a cloudy body is kept on a grid as its fluence tensor
M = (integral of L w w^T over directions w), whose trace is the fluence: Rayleigh's phase function 3/(16 pi)(1 + (d.w)^2)
needs nothing more, so where a camera ray looking along d first scatters it reads 3/(16 pi)(tr M + d.M d). What is
approximate is the size of the cells.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from camera_designer import volume_march as vm

VISIBLE_M = (400e-9, 700e-9)


@dataclass(frozen=True)
class Lamp:
    """A round one-sided panel of even radiance, the same at every wavelength."""
    center_m: tuple
    toward_m: tuple
    radius_m: float
    radiance: float

    def axes(self):
        n = np.subtract(self.toward_m, self.center_m).astype(float)
        n /= np.linalg.norm(n)
        a = np.cross(n, (0., 1., 0.) if abs(n[1]) < .9 else (1., 0., 0.))
        a /= np.linalg.norm(a)
        return a, np.cross(n, a), n


@dataclass(frozen=True)
class Matte:
    """An opaque surface that scatters evenly (Lambert) and returns `albedo` of the light."""
    albedo: float


class Plate:
    """A round matte plate; its top is y = 0 and the body stands on it, so nothing of it is ever before the body."""
    before_body = False

    def __init__(self, radius_m=.14, albedo=.7, cells=560):
        self.radius, self.albedo, self.across = radius_m, albedo, cells
        self.cells, self.cell_area = cells ** 2, (2 * radius_m / cells) ** 2

    def land(self, p, d):
        """(which rays land here, where, the normal there, how much of each colour it returns, the light map's cell)."""
        down = np.flatnonzero(d[:, 1] < 0)
        at = p[down] - (p[down, 1] / d[down, 1])[:, None] * d[down]
        on = np.hypot(at[:, 0], at[:, 2]) < self.radius
        at = at[on]
        return down[on], at, np.tile([0., 1., 0.], (len(at), 1)), np.full((len(at), 3), self.albedo), self._cell(at)

    def _cell(self, at):
        row, column = (np.clip(((at[:, i] + self.radius) / (2 * self.radius) * self.across).astype(int), 0, self.across - 1)
                       for i in (2, 0))
        return row * self.across + column

    def soften(self, at, normal, cell, draw):
        """The cell to read at a point: of a place drawn within half a cell of it, so that looks blend the cells."""
        return self._cell(at + draw.uniform(-.5, .5, at.shape) * 2 * self.radius / self.across)

    def shadows(self, p, to, far):
        """Which straight ways of length `far` this ground blocks."""
        return np.zeros(len(p), bool)

    def aim(self, body, lamp):
        """(centre, radius) of the level disc that lamp rays must be aimed at to light all of the plate and the body."""
        u, v, _ = lamp.axes()
        corners, far = body.triangles_m.reshape(-1, 3), self.radius
        for turn in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            source = np.asarray(lamp.center_m) + lamp.radius_m * (np.cos(turn) * u + np.sin(turn) * v)
            if source[1] <= corners[:, 1].max():
                raise ValueError("A lamp has to stand higher than the body")
            along = source[1] / (source[1] - corners[:, 1])
            at = source + along[:, None] * (corners - source)
            far = max(far, np.hypot(at[:, 0], at[:, 2]).max())
        return np.zeros(3), 1.01 * far


class Stage:
    def __init__(self, body, material, lamps, ground=None, *, bins=13, voxel_m=1e-3):
        self.body, self.material, self.lamps = body, material, lamps
        self.ground = ground or Plate()
        self.bins_m = np.linspace(*VISIBLE_M, bins)
        #: W/m^2 in each cell of the ground, per unit of spectral radiance: by wavelength, and of light alike at all
        self.light_map, self.white_map = np.zeros((bins, self.ground.cells)), np.zeros(self.ground.cells)
        self.cloudy = not isinstance(material, Matte) and material.scattering is not None
        if self.cloudy:
            if material.phase != ("rayleigh",) or material.absorption is not None:
                raise ValueError("The stage reads the light inside a body by Rayleigh's law, without absorption")
            corners = body.triangles_m.reshape(-1, 3)
            self.low, self.size = corners.min(0), voxel_m
            self.grid = np.ceil((corners.max(0) - self.low) / voxel_m).astype(int) + 1
            self.inside = np.zeros((bins, int(np.prod(self.grid)), 6))
            self.filled = self._filled()

    def _voxel(self, at):
        return np.ravel_multi_index(tuple(((at - self.low) / self.size).astype(int).clip(0, self.grid - 1).T), self.grid)

    def _filled(self, rays=400000):
        """The volume of the body in every voxel, by the lengths of evenly spread parallel rays inside it."""
        draw, total = np.random.default_rng(7), np.zeros(int(np.prod(self.grid)))
        across = 2 * self.body.radius_m

        def sink(row, start, end, power, within):
            a, b = start[within], end[within]
            np.add.at(total, self._voxel(a + draw.random((len(a), 1)) * (b - a)), np.linalg.norm(b - a, axis=1))
        for axis in range(3):
            p = self.body.center_m + across * (draw.random((rays, 3)) - .5)
            p[:, axis] = self.body.center_m[axis] - across
            vm.march(self.body, vm.Medium("nothing", lambda w: np.ones(np.shape(w))), p,
                     np.tile(np.eye(3)[axis], (rays, 1)), 550e-9, sink=sink)
        return total * across ** 2 / (3 * rays)

    def _lit(self, p, n, away, draw, albedo):
        """The radiance a matte surface sends from points on it by the lamps' own light: one point on each lamp."""
        seen = np.zeros(len(p))
        for lamp in self.lamps:
            u, v, facing = lamp.axes()
            to = np.asarray(lamp.center_m) + _disc(draw, len(p), lamp.radius_m) @ np.stack([u, v]) - p
            far = np.linalg.norm(to, axis=1)
            to /= far[:, None]
            gain = np.clip((to * n).sum(1), 0, None) * np.clip(-to @ facing, 0, None) / far ** 2
            some = np.flatnonzero(gain)
            clear = self.body.nearest(p[some], to[some], away[some])[1] > far[some]
            clear &= ~self.ground.shadows(p[some] + away[some], to[some], far[some])
            seen[some] += clear * gain[some] * lamp.radiance * lamp.radius_m ** 2
        return seen * albedo

    def _through(self, p, d, wavelength, seed, lit=False, **more):
        """March the rays; `coloured` says which of them met glass."""
        if not isinstance(self.material, Matte):
            got = vm.march(self.body, self.material, p, d, wavelength, seed=seed, **more)
            return {**got, "coloured": got["faces"] > 0}
        draw = np.random.default_rng(seed)
        p, d, power, live, away = p.copy(), d.copy(), np.ones(len(p)), np.arange(len(p)), np.zeros_like(p)
        glow, touched = np.zeros(len(p)), np.zeros(len(p), bool)
        while len(live):
            face, distance = self.body.nearest(p[live], d[live], away[live])
            hit = face >= 0
            live, n = live[hit], self.body.normals[face[hit]]
            p[live] += np.maximum(distance[hit], 0.)[:, None] * d[live]
            away[live] = 2e-7 * self.body.radius_m * n
            if lit:
                glow[live] += power[live] * self._lit(p[live], n, away[live], draw, self.material.albedo)
            power[live] *= self.material.albedo
            touched[live] = True
            d[live] = _lambert(n, draw)
        return {"position_m": p, "direction": d, "power": power, "coloured": np.zeros(len(p), bool),
                "glow": glow, "touched": touched}

    def _follow(self, p, d, wavelength, seed, **more):
        """Through the body, as often as the way leads there before the ground. Returns _through's record and what
        ground.land says of each ray's end."""
        got = self._through(p, d, wavelength, seed, **more) if not self.ground.before_body else None
        if got is None:
            got = {"position_m": p.copy(), "direction": d.copy(), "power": np.ones(len(p)),
                   "coloured": np.zeros(len(p), bool), "ending": np.full(len(p), vm.MISSED),
                   "glow": np.zeros(len(p)), "touched": np.zeros(len(p), bool)}
            live = np.arange(len(p))
            for again in range(4):
                near = self.body.nearest(got["position_m"][live], got["direction"][live])[1]
                live = live[near < self.ground.distance(got["position_m"][live], got["direction"][live])]
                if not len(live):
                    break
                kept = more
                if "sink" in more:
                    rows, tell, held = live, more["sink"], got["power"].copy()
                    kept = {**more, "sink": lambda row, a, b, power, within: tell(rows[row], a, b, power * held[rows[row]], within)}
                part = self._through(got["position_m"][live], got["direction"][live], wavelength[live], seed + again, **kept)
                if "glow" in part:
                    got["glow"][live] += got["power"][live] * part["glow"]
                    got["touched"][live] |= part["touched"]
                got["power"][live] *= part["power"]
                for key in ("position_m", "direction"):
                    got[key][live] = part[key]
                got["coloured"][live] |= part["coloured"]
                if "ending" in part:
                    got["ending"][live] = part["ending"]
                    live = live[part["ending"] == vm.LEFT]
                got["position_m"][live] += 4e-7 * self.body.radius_m * got["direction"][live]
        return got, self.ground.land(got["position_m"], got["direction"])

    def _bin(self, wavelength):
        x = (wavelength - self.bins_m[0]) / (self.bins_m[1] - self.bins_m[0])
        low = np.clip(x.astype(int), 0, len(self.bins_m) - 2)
        return low, x - low

    def light(self, photons, *, seed=0, bounces=4, batch=60000):
        """Fill the light map, and a cloudy body's inside. Photons go out in two kinds: three of four are aimed at the
        body and followed if they meet it, the rest at the plate and followed if they do not meet the body first.
        Returns the power (sent, taken in by the plate, left for the room, taken by the body, landed on the plate
        straight from a lamp), each per unit of spectral radiance, averaged over wavelength."""
        draw, ledger = np.random.default_rng([seed, 1]), np.zeros(5)
        for lamp in self.lamps:
            for at_body in (True, False):
                each = photons * (3 if at_body else 1) // (4 * len(self.lamps))
                for first in range(0, each, batch):
                    self._shine(lamp, at_body, min(batch, each - first), each, draw, bounces, ledger)
        return ledger

    def _shine(self, lamp, at_body, count, each, draw, bounces, ledger):
        u, v, n = lamp.axes()
        p = np.asarray(lamp.center_m) + _disc(draw, count, lamp.radius_m) @ np.stack([u, v])
        if at_body:     # through the disc, square to the way there from each lamp point, that just holds the body
            m = self.body.center_m - p
            far = np.linalg.norm(m, axis=1)
            if far.min() <= self.body.radius_m:
                raise ValueError("A lamp stands in the body's sphere")
            m /= far[:, None]
            a = np.cross(m, np.eye(3)[np.abs(m).argmin(1)])
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            reach = self.body.radius_m / np.sqrt(1 - (self.body.radius_m / far) ** 2)
            on = _disc(draw, count, 1.) * reach[:, None]
            aim = self.body.center_m + on[:, :1] * a + on[:, 1:] * np.cross(m, a)
        else:
            (center, reach), m = self.ground.aim(self.body, lamp), np.array([[0., -1., 0.]])
            aim = center + _disc(draw, count, reach) @ np.array([[1., 0., 0.], [0., 0., 1.]])
        d = aim - p
        far = np.linalg.norm(d, axis=1)
        d /= far[:, None]
        power = (lamp.radiance * np.clip(d @ n, 0, None) * (d * m).sum(1) / far ** 2
                 * np.pi * lamp.radius_m ** 2 * np.pi * reach ** 2 / each)
        near = self.body.nearest(p, d)[1]
        meets = np.isfinite(near) & ~self.ground.shadows(p, d, near)
        kept = meets == at_body
        p, d, power = p[kept], d[kept], power[kept]
        self._fly(p, d, power, draw.uniform(*VISIBLE_M, len(p)), draw, bounces, ledger, stored=at_body)

    def _fly(self, p, d, power, wavelength, draw, bounces, ledger, *, stored=True, coloured=False, see=None):
        """Follow photons over the ground and through the body. Their first landing is kept only if `stored`. `see(a, b,
        power, wavelength)` gets the straight ways through the air."""
        # a bin's share of evenly drawn wavelengths
        share = np.full(len(self.bins_m), 1. / (len(self.bins_m) - 1))
        share[[0, -1]] /= 2
        coloured = np.full(len(p), coloured)
        ledger[0] += power.sum()

        def sink(row, start, end, now, within):
            if see:
                see(start[~within], end[~within], (power[row] * now)[~within], wavelength[row[~within]])
            if not self.cloudy:
                return
            row, a, b = row[within], start[within], end[within]
            way = b - a
            length = np.maximum(np.linalg.norm(way, axis=1), 1e-300)
            way /= length[:, None]
            held = power[row] * now[within]
            voxel, (low, part) = self._voxel(a + draw.random((len(a), 1)) * (b - a)), self._bin(wavelength[row])
            moments = way[:, [0, 1, 2, 0, 0, 1]] * way[:, [0, 1, 2, 1, 2, 2]] * (held * length)[:, None]
            for step, weight in ((0, 1 - part), (1, part)):
                np.add.at(self.inside, (low + step, voxel), moments * (weight / share[low + step])[:, None])

        for leg in range(bounces + 1):
            if not len(p):
                break
            got, (on, at, normal, colour, cell) = self._follow(
                p, d, wavelength, int(draw.integers(2 ** 62)), **({"sink": sink} if self.cloudy or see else {}))
            coloured |= got["coloured"]
            ledger[3] += (power * (1 - got["power"])).sum()
            power = power * got["power"]
            if see:
                see(got["position_m"][on], at, power[on], wavelength[on])
            ledger[2] += power.sum() - power[on].sum()
            power, wavelength, coloured = power[on], wavelength[on], coloured[on]
            if leg or stored:
                self._keep(self.white_map, cell[~coloured], power[~coloured])
                low, part = self._bin(wavelength[coloured])
                for step, weight in ((0, 1 - part), (1, part)):
                    self._keep(self.light_map, cell[coloured], power[coloured] * weight / share[low + step], low + step)
            else:
                ledger[4] += power.sum()
            back = colour.mean(1)
            ledger[1] += (power * (1 - back)).sum()
            power, p, d = power * back, at, _lambert(normal, draw)
            if self.ground.before_body:
                p = p + 4e-7 * self.body.radius_m * normal
        ledger[2] += power.sum()        # what still flew after the last bounce

    def _keep(self, light, cell, power, low=None):
        """Add landed power to a map; light in a cell the ground does not keep (-1) is let go."""
        some = cell >= 0
        area = self.ground.cell_area if np.isscalar(self.ground.cell_area) else self.ground.cell_area[cell[some]]
        np.add.at(light, cell[some] if low is None else (low[some], cell[some]), power[some] / area)

    def look(self, p, d, wavelength, seed, colour, white):
        """The colour of the light that comes in along each ray from p, looking along d. `colour(wavelengths)` gives
        rows of three; `white` is its mean, for light that is alike at every wavelength."""
        matte = isinstance(self.material, Matte)
        got, (on, at, normal, albedo, cell) = self._follow(
            p, d, wavelength, seed, **({"to_first_scattering": True} if self.cloudy else {"lit": True} if matte else {}))
        # rays whose lamps are already counted: in the light inside a cloudy body, or by a matte one's _lit
        counted = got["touched"] if matte else got["ending"] == vm.STRAYED
        p, d, seen = got["position_m"], got["direction"], np.zeros((len(p), 3))
        strayed = got["ending"] == vm.STRAYED if self.cloudy else np.zeros(len(p), bool)
        keep = ~strayed[on]
        on, at, normal, albedo, cell = (value[keep] for value in (on, at, normal, albedo, cell))
        cell = self.ground.soften(at, normal, cell, np.random.default_rng([seed % 2 ** 32, 6]))
        low, part = self._bin(wavelength[on])
        kept = cell >= 0        # elsewhere only the lamps' own light is known
        landed = kept * (self.light_map[low, cell] * (1 - part) + self.light_map[low + 1, cell] * part)
        straight = self._lit(at, normal, 2e-7 * self.body.radius_m * normal, np.random.default_rng([seed % 2 ** 32, 4]), 1.)
        white_seen = straight + kept * self.white_map[cell] / np.pi
        seen[on] = albedo * (white_seen + landed / np.pi)[:, None]
        for lamp in self.lamps:
            n = lamp.axes()[2]
            facing = d @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                far = ((np.asarray(lamp.center_m) - p) @ n) / facing
                off = np.linalg.norm(p + far[:, None] * d - lamp.center_m, axis=1)
            free = np.ones(len(p), bool)
            free[on] = False
            seen += np.where((facing < 0) & (far > 0) & (off < lamp.radius_m) & ~counted & free, lamp.radiance, 0.)[:, None]
        if strayed.any():
            seen[strayed] = self._glow(p[strayed], d[strayed], wavelength[strayed], seed)[:, None]
        out = seen * got["power"][:, None] * np.where(got["coloured"][:, None], colour(wavelength), white)
        # a bare look at the ground sees all of the light map's wavelengths at once
        plain = ~got["coloured"][on]
        full = np.einsum("bk,bc->kc", self.light_map[:, cell[plain]], self._bin_colour(colour)) * kept[plain][:, None]
        out[on[plain]] = (got["power"][on[plain]][:, None] * albedo[plain]
                          * (white_seen[plain][:, None] * white + full / np.pi))
        return out + got["glow"][:, None] * white if matte else out

    def _bin_colour(self, colour):
        """(bins, 3): the mean colour each bin's tent stands for."""
        fine = np.linspace(*VISIBLE_M, 1201)
        low, part = self._bin(fine)
        tents = np.zeros((len(self.bins_m), len(fine)))
        tents[low, np.arange(len(fine))] = 1 - part
        tents[low + 1, np.arange(len(fine))] += part
        return tents @ colour(fine) / len(fine)

    def _glow(self, at, d, wavelength, seed):
        """Rayleigh's source at points inside the body, as radiance outside it (the glass holds n^2 as much)."""
        draw = np.random.default_rng([seed % 2 ** 32, 3])
        near = self._voxel(at + self.size * (draw.random(at.shape) - .5))       # a blur of one voxel
        voxel = np.where(self.filled[near] > .2 * self.size ** 3, near, self._voxel(at))
        low, part = self._bin(wavelength)
        m = self.inside[low, voxel] * (1 - part)[:, None] + self.inside[low + 1, voxel] * part[:, None]
        along = (m[:, :3] * d ** 2).sum(1) + 2 * (m[:, 3] * d[:, 0] * d[:, 1] + m[:, 4] * d[:, 0] * d[:, 2]
                                                  + m[:, 5] * d[:, 1] * d[:, 2])
        volume = self.filled[voxel]
        source = 3 / (16 * np.pi) * (m[:, :3].sum(1) + along)
        return np.divide(source, volume, out=np.zeros(len(at)), where=volume > 0) / self.material.index(wavelength) ** 2

    def photograph(self, camera, passes, *, seed=0, report=None):
        """(height, width, 3) linear sRGB sum over `passes` rays per pixel; divide by the passes. A lamp's own spectrum
        is white."""
        from camera_designer.spectral_upsampling import cie_linear_srgb_observer
        nm, observer = cie_linear_srgb_observer()
        fine = np.linspace(*VISIBLE_M, 2001) * 1e9
        mean = np.array([np.interp(fine, nm, observer[:, i]).mean() for i in range(3)])

        def colour(wavelength_m):
            return np.stack([np.interp(wavelength_m * 1e9, nm, observer[:, i]) for i in range(3)], 1) / mean
        right, up, forward = camera.axes()
        draw, total = np.random.default_rng([seed, 2]), np.zeros((camera.height, camera.width, 3))
        rows, columns = np.mgrid[:camera.height, :camera.width].reshape(2, -1)
        first = draw.random(len(rows))
        for number in range(passes):
            x = (columns + draw.random(len(columns)) - .5 * camera.width) / camera.focal_px
            y = (.5 * camera.height - rows - draw.random(len(rows))) / camera.focal_px
            d = x[:, None] * right + y[:, None] * up + forward
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            # each pixel's wavelengths step by the golden ratio, which spreads any number of them evenly
            wavelength = VISIBLE_M[0] + (first + number * (5 ** .5 - 1) / 2) % 1 * (VISIBLE_M[1] - VISIBLE_M[0])
            total += self.look(np.tile(np.asarray(camera.eye_m, float), (len(d), 1)), d, wavelength,
                               draw.integers(2 ** 62), colour, np.ones(3)).reshape(total.shape)
            if report:
                report(number + 1, total)
        return total


def _disc(draw, count, radius):
    r, turn = radius * np.sqrt(draw.random(count)), 2 * np.pi * draw.random(count)
    return np.stack([r * np.cos(turn), r * np.sin(turn)], 1)


def _lambert(n, draw):
    v = draw.normal(size=n.shape)
    d = n + v / np.linalg.norm(v, axis=1, keepdims=True)
    return d / np.linalg.norm(d, axis=1, keepdims=True)
