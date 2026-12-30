"""A body standing on a baked light table, in the table's own light.

The ground of the stage (volume_stage.py) is everything the bake's job holds, and a stand for the body. The lamps are
the room's. The beams are rays the bake already traced: `beam_rays` takes a source's rays out of the bake where they
cross a plane before the body, and `BenchStage.shine_rays` sends them on. What they then light, body or bench, is kept
where it lands, in small cells of space around the body.

The bench's parts are matte here, each in its material's colour. Its lenses and prism stand there as they look; they do
not bend this light. A coloured surface returns each wavelength by its red, green and blue, not by a spectrum.
"""
from __future__ import annotations

import numpy as np

from camera_designer import volume_march as vm
from camera_designer.volume_stage import VISIBLE_M, Stage, _lambert


class Bench:
    """A light bake's triangles, and more, as a stage's ground. Light is kept within `radius_m` of `center_m`, in cells
    `size_m` wide, apart for the six ways a surface can mostly face."""
    before_body = True

    def __init__(self, config, extra, center_m, radius_m=.22, size_m=1.5e-3, samples=6000000):
        fixtures = config["fixtures"]
        t = np.asarray(fixtures["vertices"], np.float64).reshape(-1, 3, 3)
        materials = np.asarray(fixtures["pbr"], np.float64).reshape(-1, 16)
        colour = materials[np.asarray(fixtures["material_ids"]), :3]
        for triangles, albedo in extra:
            t = np.concatenate([t, triangles])
            colour = np.concatenate([colour, np.tile(np.broadcast_to(albedo, 3), (len(triangles), 1))])
        self.colour = colour[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 0]
        self.mesh = vm.Body(t, closed=False)
        self.center, self.radius, self.size = np.asarray(center_m, float), radius_m, size_m
        self.side = int(np.ceil(2 * radius_m / size_m))
        self._codes, self.cells = np.zeros(0, np.int64), 0
        self._measure(samples)

    def _measure(self, samples):
        """Which cells hold surface, and how much, by even samples of the triangles near the centre."""
        t, draw = self.mesh.triangles_m, np.random.default_rng(3)
        near = np.flatnonzero(((t.min(1) < self.center + self.radius) & (t.max(1) > self.center - self.radius)).all(1))
        # one huge triangle would take all the samples: cut every triangle's share to what lies in the box
        parts, normals = [t[near]], [self.mesh.normals[near]]
        while True:
            now, n = parts.pop(), normals.pop()
            edge = np.linalg.norm(now - np.roll(now, -1, 1), axis=2)
            big = edge.max(1) > .1 * self.radius
            parts.append(now[~big])
            normals.append(n[~big])
            if not big.any():
                break
            now, n, longest = now[big], n[big], edge[big].argmax(1)
            row = np.arange(len(now))
            a, b, c = now[row, longest], now[row, (longest + 1) % 3], now[row, (longest + 2) % 3]
            half = np.concatenate([np.stack([a, (a + b) / 2, c], 1), np.stack([(a + b) / 2, b, c], 1)])
            inside = ((half.min(1) < self.center + self.radius) & (half.max(1) > self.center - self.radius)).all(1)
            parts.append(half[inside])
            normals.append(np.concatenate([n, n])[inside])
        t, n = np.concatenate(parts), np.concatenate(normals)
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        whole, codes = np.cumsum(area), []
        for first in range(0, samples, 1000000):
            pick = np.searchsorted(whole, draw.random(min(1000000, samples - first)) * whole[-1]).clip(0, len(t) - 1)
            a, b = np.sqrt(draw.random(len(pick))), draw.random(len(pick))
            at = (t[pick] * np.stack([1 - a, a * (1 - b), a * b], 1)[:, :, None]).sum(1)
            for face in (n[pick], -n[pick]):
                codes.append(self._code(at, face))
        codes, count = np.unique(np.concatenate(codes), return_counts=True)
        count, codes = count[codes >= 0], codes[codes >= 0]
        self._codes, self.cells = codes, len(codes)
        # a cell with a sliver of surface would divide by next to nothing
        self.cell_area = np.maximum(count * whole[-1] / samples, .15 * self.size ** 2)

    def _code(self, at, normal):
        """A number for the cell of space and facing; -1 out of range."""
        # surfaces like to lie at round numbers: the odd shift keeps them off the cells' borders
        step = np.floor((at - self.center + self.radius) / self.size + (.3719, .4142, .4487)).astype(np.int64)
        axis = np.abs(normal).argmax(1)
        facing = 2 * axis + (normal[np.arange(len(at)), axis] > 0)
        code = ((step[:, 0] * self.side + step[:, 1]) * self.side + step[:, 2]) * 6 + facing
        return np.where(((step >= 0) & (step < self.side)).all(1), code, -1)

    def distance(self, p, d):
        return self.mesh.nearest(p, d)[1]

    def land(self, p, d):
        face, far = self.mesh.nearest(p, d)
        on = np.flatnonzero(face >= 0)
        at, normal = p[on] + far[on, None] * d[on], self.mesh.normals[face[on]]
        normal = np.where((normal * d[on]).sum(1, keepdims=True) > 0, -normal, normal)
        return on, at, normal, self.colour[face[on]], self._cell(at, normal)

    def _cell(self, at, normal):
        code = self._code(at, normal)
        cell = np.searchsorted(self._codes, code).clip(0, self.cells - 1)
        return np.where(self._codes[cell] == code, cell, -1)

    def soften(self, at, normal, cell, draw):
        """The cell to read at a point: of a place drawn within half a cell of it along the surface, so that looks
        blend the cells; its own where that place holds no surface."""
        step = draw.uniform(-.5, .5, at.shape) * self.size
        step -= (step * normal).sum(1, keepdims=True) * normal
        other = self._cell(at + step, normal)
        return np.where(other >= 0, other, cell)

    def shadows(self, p, to, far):
        return self.mesh.nearest(p, to)[1] < far * (1 - 1e-9)

    def aim(self, body, lamp):
        return self.center, .7 * self.radius

    def close(self):
        self.mesh.close()


class BenchStage(Stage):
    def shine_rays(self, rays, lanes_um, scale, repeats, *, seed=0, spread_m=0., spread_rad=0., bounces=2, see=None):
        """Send recorded rays on, each `repeats` times with a wavelength drawn anew within its lane's band and its
        place and direction blurred by the given amounts, which stand in for the rays between the recorded ones.
        `scale` is watts per unit of recorded power. Returns light()'s ledger."""
        draw, ledger = np.random.default_rng([seed, 5]), np.zeros(5)
        lanes = np.asarray(lanes_um) * 1e-6
        order = np.sort(np.unique(lanes))
        middle = (order[1:] + order[:-1]) / 2
        low = np.concatenate([[2 * order[0] - middle[0]], middle])[np.searchsorted(order, lanes)]
        high = np.concatenate([middle, [2 * order[-1] - middle[-1]]])[np.searchsorted(order, lanes)]
        for _ in range(repeats):
            count = len(rays["power"])
            wavelength = draw.uniform(low[rays["lane"]], high[rays["lane"]])
            seen = (wavelength > VISIBLE_M[0]) & (wavelength < VISIBLE_M[1])
            p = rays["start_m"] + spread_m * draw.normal(size=(count, 3))
            d = rays["direction"] + spread_rad * draw.normal(size=(count, 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            self._fly(p[seen], d[seen], (rays["power"] * scale / repeats)[seen], wavelength[seen], draw, bounces, ledger,
                      coloured=True, see=see)
        return ledger


def beam_rays(bake, source, x_m, center_m, radius_m):
    """The source's recorded rays that cross the plane x = x_m, going +x, within radius_m of center_m:
    {start_m (on the plane), direction, wavelength lane, power}, and the roots they came from."""
    found, roots = [], 0
    name = bake.meta["sources"].index(source)
    for _, _, path in bake.chunks():
        with np.load(path) as chunk:
            roots += int(chunk["roots"])
            a, b = chunk["start_m"].astype(np.float64), chunk["end_m"].astype(np.float64)
            row = np.flatnonzero((chunk["source"] == name) & (a[:, 0] < x_m) & (b[:, 0] > x_m))
            way = b[row] - a[row]
            at = a[row] + ((x_m - a[row, 0]) / way[:, 0])[:, None] * way
            near = np.linalg.norm(at - center_m, axis=1) < radius_m
            way /= np.linalg.norm(way, axis=1, keepdims=True)
            found.append((at[near], way[near], chunk["lane"][row[near]], chunk["power"][row[near]].astype(np.float64)))
    at, way, lane, power = (np.concatenate(part) for part in zip(*found))
    return {"start_m": at, "direction": way, "lane": lane, "power": power}, roots
