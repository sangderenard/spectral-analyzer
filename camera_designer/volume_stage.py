"""A body on a round matte plate under lamps, photographed: the volume march in a small scene of its own.

Light goes both ways. Photons leave the lamps, march through the body and land on the plate, which keeps what lands
(its light map: the body's shadow, its caustics and the glow of a cloudy one) and passes it on. Then camera rays march
the same way backward and read the lamps and the plate where they come out. Every ray has its own wavelength; only the
plate's light map is binned, tent-weighted between neighbouring wavelengths.

Two things keep the grain down without an approximation. Light that has met no glass is the same at every wavelength,
so it is kept, and seen, as white. And light inside a cloudy body is kept on a grid as its fluence tensor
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


class Stage:
    """The plate's top is y = 0; the body stands on it."""

    def __init__(self, body, material, lamps, *, plate_radius_m=.14, plate_albedo=.7, cells=560, bins=13,
                 voxel_m=1e-3):
        self.body, self.material, self.lamps = body, material, lamps
        self.plate, self.albedo, self.cells = plate_radius_m, plate_albedo, cells
        self.bins_m = np.linspace(*VISIBLE_M, bins)
        self.light_map = np.zeros((bins, cells, cells))     # W/m^2 per unit of spectral radiance
        self.white_map = np.zeros((cells, cells))           # the same, of light that is alike at every wavelength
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

    def _lit(self, p, n, away, draw):
        """The radiance a matte body sends from points on it by the lamps' own light: one point on each lamp."""
        seen = np.zeros(len(p))
        for lamp in self.lamps:
            u, v, facing = lamp.axes()
            to = np.asarray(lamp.center_m) + _disc(draw, len(p), lamp.radius_m) @ np.stack([u, v]) - p
            far = np.linalg.norm(to, axis=1)
            to /= far[:, None]
            gain = np.clip((to * n).sum(1), 0, None) * np.clip(-to @ facing, 0, None) / far ** 2
            some = np.flatnonzero(gain)
            clear = self.body.nearest(p[some], to[some], away[some])[1] > far[some]
            seen[some] += clear * gain[some] * lamp.radiance * lamp.radius_m ** 2 * self.material.albedo
        return seen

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
                glow[live] += power[live] * self._lit(p[live], n, away[live], draw)
            power[live] *= self.material.albedo
            touched[live] = True
            d[live] = _lambert(n, draw)
        return {"position_m": p, "direction": d, "power": power, "coloured": np.zeros(len(p), bool),
                "glow": glow, "touched": touched}

    def _landing(self, p, d):
        """(which rays land on the plate, where)."""
        down = np.flatnonzero(d[:, 1] < 0)
        at = p[down] - (p[down, 1] / d[down, 1])[:, None] * d[down]
        on = np.hypot(at[:, 0], at[:, 2]) < self.plate
        return down[on], at[on]

    def _cell(self, at):
        return tuple(np.clip(((at[:, i] + self.plate) / (2 * self.plate) * self.cells).astype(int), 0, self.cells - 1)
                     for i in (2, 0))

    def _bin(self, wavelength):
        x = (wavelength - self.bins_m[0]) / (self.bins_m[1] - self.bins_m[0])
        low = np.clip(x.astype(int), 0, len(self.bins_m) - 2)
        return low, x - low

    def light(self, photons, *, seed=0, bounces=4, batch=60000):
        """Fill the light map. Returns the power (sent, taken in by the plate, left for the room, taken by the body),
        each per unit of spectral radiance, averaged over wavelength."""
        draw = np.random.default_rng([seed, 1])
        area = (2 * self.plate / self.cells) ** 2
        # a bin's share of evenly drawn wavelengths
        share = np.full(len(self.bins_m), 1. / (len(self.bins_m) - 1))
        share[[0, -1]] /= 2
        ledger, each = np.zeros(4), photons // len(self.lamps)
        for lamp in self.lamps:
            u, v, n = lamp.axes()
            reach = self._reach(lamp)
            for first in range(0, each, batch):
                count = min(batch, each - first)
                p = np.asarray(lamp.center_m) + _disc(draw, count, lamp.radius_m) @ np.stack([u, v])
                aim = (_disc(draw, count, reach) @ np.array([[1., 0., 0.], [0., 0., 1.]]))
                d = aim - p
                far = np.linalg.norm(d, axis=1)
                d /= far[:, None]
                power = (lamp.radiance * np.clip(d @ n, 0, None) * np.clip(-d[:, 1], 0, None) / far ** 2
                         * np.pi * lamp.radius_m ** 2 * np.pi * reach ** 2 / each)
                wavelength = draw.uniform(*VISIBLE_M, count)
                ledger[0] += power.sum()
                coloured = np.zeros(count, bool)

                def sink(row, start, end, _, within):
                    row, a, b = row[within], start[within], end[within]
                    way = b - a
                    length = np.maximum(np.linalg.norm(way, axis=1), 1e-300)
                    way /= length[:, None]
                    voxel, (low, part) = self._voxel(a + draw.random((len(a), 1)) * (b - a)), self._bin(wavelength[row])
                    moments = way[:, [0, 1, 2, 0, 0, 1]] * way[:, [0, 1, 2, 1, 2, 2]] * (power[row] * length)[:, None]
                    for step, weight in ((0, 1 - part), (1, part)):
                        np.add.at(self.inside, (low + step, voxel), moments * (weight / share[low + step])[:, None])

                for _ in range(bounces + 1):
                    got = self._through(p, d, wavelength, draw.integers(2 ** 62), **({"sink": sink} if self.cloudy else {}))
                    coloured |= got["coloured"]
                    ledger[3] += (power * (1 - got["power"])).sum()
                    power = power * got["power"]
                    on, at = self._landing(got["position_m"], got["direction"])
                    ledger[2] += power.sum() - power[on].sum()
                    power, wavelength, coloured = power[on], wavelength[on], coloured[on]
                    np.add.at(self.white_map, self._cell(at[~coloured]), power[~coloured] / area)
                    low, part = self._bin(wavelength[coloured])
                    for step, weight in ((0, 1 - part), (1, part)):
                        np.add.at(self.light_map, (low + step, *self._cell(at[coloured])),
                                  power[coloured] * weight / share[low + step] / area)
                    ledger[1] += power.sum() * (1 - self.albedo)
                    power, p = power * self.albedo, at
                    d = _lambert(np.tile([0., 1., 0.], (len(p), 1)), draw)
                    if not len(p):
                        break
                ledger[2] += power.sum()        # what still flew after the last bounce
        return ledger

    def _reach(self, lamp):
        """The radius on the table that lamp rays must be aimed within to light all of the plate and the body."""
        u, v, _ = lamp.axes()
        corners, far = self.body.triangles_m.reshape(-1, 3), self.plate
        for turn in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            source = np.asarray(lamp.center_m) + lamp.radius_m * (np.cos(turn) * u + np.sin(turn) * v)
            if source[1] <= corners[:, 1].max():
                raise ValueError("A lamp has to stand higher than the body")
            along = source[1] / (source[1] - corners[:, 1])
            at = source + along[:, None] * (corners - source)
            far = max(far, np.hypot(at[:, 0], at[:, 2]).max())
        return 1.01 * far

    def look(self, p, d, wavelength, seed, colour, white):
        """The colour of the light that comes in along each ray from p, looking along d. `colour(wavelengths)` gives
        rows of three; `white` is its mean, for light that is alike at every wavelength."""
        matte = isinstance(self.material, Matte)
        got = self._through(p, d, wavelength, seed, **({"to_first_scattering": True} if self.cloudy else
                                                       {"lit": True} if matte else {}))
        # rays whose lamps are already counted: in the light inside a cloudy body, or by a matte one's _lit
        counted = got["touched"] if matte else got["ending"] == vm.STRAYED
        p, d, seen = got["position_m"], got["direction"], np.zeros(len(p))
        strayed = got["ending"] == vm.STRAYED if self.cloudy else np.zeros(len(p), bool)
        on, at = self._landing(p, d)
        on, at = on[~strayed[on]], at[~strayed[on]]
        row, column = self._cell(at)
        low, part = self._bin(wavelength[on])
        landed = self.light_map[low, row, column] * (1 - part) + self.light_map[low + 1, row, column] * part
        seen[on] = self.albedo / np.pi * (self.white_map[row, column] + landed)
        for lamp in self.lamps:
            n = lamp.axes()[2]
            facing = d @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                far = ((np.asarray(lamp.center_m) - p) @ n) / facing
                off = np.linalg.norm(p + far[:, None] * d - lamp.center_m, axis=1)
            seen += np.where((facing < 0) & (far > 0) & (off < lamp.radius_m) & ~counted, lamp.radiance, 0.)
        if strayed.any():
            seen[strayed] = self._glow(p[strayed], d[strayed], wavelength[strayed], seed)
        out = (seen * got["power"])[:, None] * np.where(got["coloured"][:, None], colour(wavelength), white)
        # a bare look at the plate sees all of the light map's wavelengths at once
        plain = ~got["coloured"][on]
        full = np.einsum("bk,bc->kc", self.light_map[:, row[plain], column[plain]], self._bin_colour(colour))
        out[on[plain]] = (self.albedo / np.pi * got["power"][on[plain]])[:, None] * (
            self.white_map[row[plain], column[plain]][:, None] * white + full)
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
