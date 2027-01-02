"""A light bake: a folder that keeps every ray, so a picture can be resumed, redrawn, recoloured or exported.

    <name>.lightbake/
      bake.json                 what was traced: schema, units, sources, lanes, what was changed or left out, digests
      job/subject.npz           the exact tracer input, as studio_beam_preview_worker reads it
      job/config.json
      bench/document.json       the machine graph the job was built from (optional; for editing and export)
      rays/rays-<seed>-<n>.npz  n bursts of ray segments; a chunk is written once and never changed
      fields/<window>.npz       the complex wave leaving a T4 window, per wavelength and polarization
      views/<view>/view.json    a camera
      views/<view>/film.npz     its light sums per channel, and the chunks already in them
      pictures/                 finished pictures, each beside the exposures that made it
      export/                   USD and other hand-overs

The rays are the master. Resuming a bake adds chunks with seeds no chunk has used. Two bakes of the same job merge
by copying chunks. Views, pictures and exports can always be made again from bake.json, job and rays.

Lengths are metres, the house frame is right-handed with +Y up. A segment's power is the share of its root's emitted
power it carries, so a picture is a sum over rays divided by the rays traced.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from camera_designer.studio_t5_scene import INSIDE

SCHEMA = "light-bake-v2"
#: v1 kept no phase and counted every drawn ray alike, whatever its lane's share of the source: light() puts that right
OLD_SCHEMA = "light-bake-v1"
DRAWN_FIELDS = ("start_m", "end_m", "power", "lane", "source", "bounce", "hit_triangle")
#: phase_rad: the wave's phase at end_m, modulo a turn; d metres before it, in air, it is 2 pi d / wavelength less.
#: path_m: the light's optical path from its source to end_m
RAY_FIELDS = (*DRAWN_FIELDS, "phase_rad", "path_m")
#: what each segment's 1/(1 + path) from the native tracer's acoustic T1 law becomes in the bake
DISTANCE_FADE = ("divided-out", "kept")


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(part, path)


def _write_arrays(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part.npz")
    np.savez(part, **arrays)
    os.replace(part, path)


def _sha256(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _without_distance_fade(rays):
    """What undoes 1/(1 + path) at every strike up to each segment, so a ray keeps its power until a surface takes
    some. A burst's whole ray history must be in `rays`. A wave window fades nothing itself. The rays it sends out share
    a tag, so there a segment is known by the path it sets out at, which is exactly the path its parent struck at. One
    that met an optic or a volume body in between does not match: it gets 0 and ends there."""
    strike = rays["hit_triangle"] >= 0
    tags = np.unique(rays["ray_tag"].astype(np.int64), return_inverse=True)[1]
    bounces, ends = rays["bounce"].astype(np.int64), rays["path_len_m"]
    pair, count = np.unique(np.stack([tags[strike], bounces[strike]], 1), axis=0, return_counts=True)
    shared = np.isin(tags, pair[count > 1, 0])
    factor = np.ones((int(tags.max()) + 1, int(bounces.max()) + 1))
    factor[tags[strike], bounces[strike]] = 1. + ends[strike]
    undo = np.cumprod(factor, 1)[tags, bounces]
    rows = np.flatnonzero(shared)
    first = {}
    for tag, bounce in zip(tags[rows], bounces[rows]):
        first[tag] = min(first.get(tag, bounce), bounce)
    struck = {}
    for row in rows[np.argsort(bounces[rows], kind="stable")]:
        tag, bounce = tags[row], bounces[row]
        sets_out = float(rays["path_at_seg_m"][row] if strike[row] else ends[row])
        if rays["hit_triangle"][row] == INSIDE:
            undo[row] = 0.
            continue
        before = 1. if bounce == first[tag] else struck.get((tag, bounce - 1, sets_out), 0.)
        undo[row] = before * (1. + ends[row]) if strike[row] else before
        if strike[row]:
            key = (tag, bounce, float(ends[row]))
            # Two strikes at one path are alike unless their histories differ.
            undo_here = undo[row] if struck.get(key, undo[row]) == undo[row] else 0.
            struck[key] = undo_here
    return undo


class LightBake:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "bake.json").read_text(encoding="utf-8"))
        if self.meta.get("schema") not in (SCHEMA, OLD_SCHEMA):
            raise ValueError(f"{self.folder} is not a {SCHEMA} folder")
        self._lane_weight = None
        self._unlinked = 0
        self._seen = {}         # the surfaces of the last view drawn
        #: {source: what one of its drawn rays emits}, once traced: a film times it has the sources' true strengths
        self.source_mean_beta = {}

    # ---- save -------------------------------------------------------------------------------------------------

    @classmethod
    def create(cls, folder, arrays, config, *, document=None, distance_fade="divided-out", thinning=None,
               notes=None):
        """A new, empty bake of one beam job. `thinning` {"source", "inside_m": [low, high], "one_in"} keeps one
        segment in `one_in` of a source's rays inside its own housing, at that many times the power."""
        folder = Path(folder)
        if distance_fade not in DISTANCE_FADE:
            raise ValueError(f"distance_fade is one of {DISTANCE_FADE}")
        if (folder / "bake.json").exists():
            raise FileExistsError(f"{folder} already holds a bake; open it to add rays")
        (folder / "job").mkdir(parents=True, exist_ok=True)
        np.savez(folder / "job/subject.npz", **arrays)
        (folder / "job/config.json").write_text(json.dumps(config), encoding="utf-8")
        files = ["job/subject.npz", "job/config.json"]
        if document is not None:
            _write_json(folder / "bench/document.json", document)
            files.append("bench/document.json")
        from camera_designer.studio_beam_preview_worker import _prepare
        from camera_designer.studio_t5_scene import _group_names
        job = _prepare(folder / "job/subject.npz", folder / "job/config.json", None)
        if job is None:
            raise ValueError("A light bake needs a placed source")
        _write_json(folder / "bake.json", {
            "schema": SCHEMA, "unit": "m", "frame": "right-handed, +Y up",
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sources": _group_names(job["native_to_laser"]),
            "lanes_um": [float(v) for v in job["wavelengths"]], "bounds_m": job["bounds"],
            "contract": {"distance_fade": distance_fade, "thinning": thinning,
                         "power": "in mean drawn rays of its source"},
            "notes": notes or {}, "sha256": {name: _sha256(folder / name) for name in files}})
        return cls(folder)

    def verify(self):
        """The job files are the ones the bake was made from."""
        changed = [name for name, digest in self.meta["sha256"].items() if _sha256(self.folder / name) != digest]
        if changed:
            raise ValueError(f"{self.folder}: changed since the bake was made: {changed}")

    def chunks(self):
        """[(first seed, bursts, path)] in seed order."""
        found = []
        for path in (self.folder / "rays").glob("rays-*-*.npz"):
            if path.name.endswith(".part.npz"):
                continue
            _, seed, bursts = path.stem.split("-")
            found.append((int(seed), int(bursts), path))
        return sorted(found)

    def next_seed(self):
        return max((seed + bursts for seed, bursts, _ in self.chunks()), default=0)

    def rays_traced(self):
        total = 0
        for _, _, path in self.chunks():
            with np.load(path) as chunk:
                total += int(chunk["roots"])
        return total

    # ---- resume -----------------------------------------------------------------------------------------------

    def trace(self, *, seconds=None, rays=None, ray_budget=4096, first_seed=None, chunk_bursts=100, gpu=True,
              report=None):
        """Trace for about `seconds`, or until `rays` more are in (to the burst), and add them. Workers sharing a
        bake give each its own `first_seed`, far enough apart that no two bursts share a seed. `report(traced, seed)`
        is called as each chunk is saved; what it raises stops the trace with the saved chunks kept."""
        if (seconds is None) == (rays is None):
            raise ValueError("trace takes seconds or rays")
        from camera_designer.studio_beam_preview_worker import BeamBursts
        self.verify()
        if self.meta["schema"] != SCHEMA:
            raise ValueError(f"{self.folder} is a {OLD_SCHEMA} bake: it can be drawn, not added to")
        seed = self.next_seed() if first_seed is None else int(first_seed)
        bursts = BeamBursts(self.folder / "job/subject.npz", self.folder / "job/config.json", gpu=gpu)
        traced, stop = 0, None if seconds is None else time.monotonic() + seconds
        more = lambda roots: traced + roots < rays if stop is None else time.monotonic() < stop    # noqa: E731
        try:
            while more(0):
                kept, roots, count, self._unlinked = [], 0, 0, 0
                while count < chunk_bursts and more(roots):
                    drawn, columns = self.burst(bursts, seed + count, ray_budget)
                    roots += drawn
                    if columns:
                        kept.append(columns)
                    count += 1
                if any(first < seed + count and seed < first + n for first, n, _ in self.chunks()):
                    raise ValueError(f"Seeds {seed}..{seed + count - 1} are already in this bake")
                _write_arrays(self.folder / f"rays/rays-{seed:012d}-{count:05d}.npz", roots=roots,
                              ray_budget=ray_budget, unlinked=self._unlinked,
                              **{key: np.concatenate([part[key] for part in kept]) for key in RAY_FIELDS})
                seed, traced = seed + count, traced + roots
                if report:
                    report(traced, seed)
        finally:
            bursts.close()
        return traced

    def burst(self, bursts, seed, ray_budget):
        """(roots, columns) of one burst on open tracers, its rays as a chunk keeps them; None when none was seen."""
        batches = []
        roots = bursts.burst(seed, ray_budget, batches.append)
        self.source_mean_beta = dict(bursts.mean_beta)
        if not batches:
            return roots, None
        rays = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
        return roots, self._columns(rays, self.meta["contract"]["thinning"], seed)

    def _columns(self, rays, thin, seed):
        power = np.square(rays["bands"])
        if self.meta["contract"]["distance_fade"] == "divided-out":
            unfaded = _without_distance_fade(rays)
            self._unlinked += int((unfaded == 0.).sum())
            power = np.square(rays["bands"] * unfaded[:, None])
        power /= rays["source_mean_beta"][:, None]
        if thin:
            low, high = np.asarray(thin["inside_m"], np.float64)
            inside = rays["source_group"] == self.meta["sources"].index(thin["source"])
            for end in ("start_m", "end_m"):
                inside &= ((rays[end] >= low) & (rays[end] <= high)).all(1)
            chosen = (rays["ray_tag"].astype(np.int64) * 7919 + seed * 31) % thin["one_in"] == 0
            power[inside] *= thin["one_in"]
            power[inside & ~chosen] = 0.
        row, lane = np.nonzero(power)
        return {"start_m": rays["start_m"][row].astype(np.float32), "end_m": rays["end_m"][row].astype(np.float32),
                "power": power[row, lane].astype(np.float32), "lane": lane.astype(np.uint8),
                "source": rays["source_group"][row].astype(np.uint8), "bounce": rays["bounce"][row].astype(np.uint8),
                "hit_triangle": rays["hit_triangle"][row].astype(np.int32),
                "phase_rad": rays["phase_rad"][row, lane].astype(np.float32),
                "path_m": rays["path_at_end_m"][row].astype(np.float32)}

    def lane_weight(self):
        """(sources, lanes) factors for the powers of an old bake: each lane's share of its source, over the even
        share its rays were counted with. Ones for a new bake."""
        if self._lane_weight is None:
            weight = np.ones((len(self.meta["sources"]), len(self.meta["lanes_um"])))
            if self.meta["schema"] == OLD_SCHEMA:
                from camera_designer.studio_beam_preview_worker import _prepare, _roots
                job = _prepare(self.folder / "job/subject.npz", self.folder / "job/config.json", None)
                roots, _ = _roots(job, 0, 4096, None, triangle_seeds=True)
                lane = np.argmin(np.abs(roots[:, 8, None] - 299792458. / (np.asarray(job["wavelengths"]) * 1e-6)), 1)
                source = np.array([self.meta["sources"].index(job["native_to_laser"][int(t) - 1])
                                   for t in roots[:, 7]])
                power, count = np.zeros_like(weight), np.zeros_like(weight)
                np.add.at(power, (source, lane), roots[:, 10])
                np.add.at(count, (source, lane), 1.)
                with np.errstate(invalid="ignore"):
                    weight = np.where(count > 0, power / count, 0.) / (power.sum(1) / count.sum(1))[:, None]
            self._lane_weight = weight
        return self._lane_weight

    def save_wave_fields(self, *, gpu=True):
        """March every wave window once and keep its complex field: fields/<window>.npz (wave_film.WaveFieldRecord)."""
        from camera_designer.studio_beam_preview_worker import BeamBursts
        self.verify()
        bursts = BeamBursts(self.folder / "job/subject.npz", self.folder / "job/config.json", gpu=gpu)
        try:
            records = bursts.wave_fields()
        finally:
            bursts.close()
        for record in records:
            record.save(self.folder / f"fields/{record.window}.npz")
        return records

    def wave_fields(self):
        from camera_designer.wave_film import WaveFieldRecord
        return [WaveFieldRecord.load(path) for path in sorted((self.folder / "fields").glob("*.npz"))]

    def ribbons(self, *, per_source=1500, seed=0):
        """{column: array}: a fair sample of the bake's ray segments, the same one the export and the Phong view draw.
        Segments are drawn by power times length, so each stands for an equal share of its source's light; `strength`
        is that share per metre, per ray traced, and drawing every ribbon that bright adds up to the whole film."""
        chunks = self.chunks()
        if not chunks:
            return {}
        with np.load(chunks[0][2]) as chunk:
            rays = {key: chunk[key] for key in chunk.files if chunk[key].ndim}
            roots = int(chunk["roots"])
        length = np.linalg.norm(rays["end_m"].astype(np.float64) - rays["start_m"], axis=1)
        light = rays["power"].astype(np.float64) * self.lane_weight()[rays["source"], rays["lane"]] * length
        draw, rows, strength = np.random.default_rng(seed), [], []
        for source in range(len(self.meta["sources"])):
            its = np.flatnonzero((rays["source"] == source) & (length > 1e-6) & (light > 0.))
            if len(its):
                total = light[its].sum()
                chosen, times = np.unique(draw.choice(its, per_source, p=light[its] / total), return_counts=True)
                rows.append(chosen)
                strength.append(total * times / (per_source * roots * length[chosen]))
        rows = np.concatenate(rows)
        return {**{key: value[rows] for key, value in rays.items()}, "strength": np.concatenate(strength)}

    # ---- views ------------------------------------------------------------------------------------------------

    def add_view(self, name, camera):
        """An OverheadPlane or a PerspectiveView the bake can be drawn from. A name given another camera loses the
        film and surfaces drawn with the last one."""
        from dataclasses import asdict
        kind = type(camera).__name__
        camera = _camera({"kind": kind, **asdict(camera)})
        folder = self.folder / f"views/{name}"
        if (folder / "view.json").exists() and self.view(name) != camera:
            for drawn in ("film.npz", "surfaces.npz"):
                (folder / drawn).unlink(missing_ok=True)
            self._seen.pop(name, None)
        _write_json(self.folder / f"views/{name}/view.json", {"kind": kind, **asdict(camera)})

    def view(self, name):
        return _camera(json.loads((self.folder / f"views/{name}/view.json").read_text(encoding="utf-8")))

    def fixtures(self):
        """(the job's fixtures, their triangles, which of them belong to a volume body, which are clear: a body's, or
        of a surface that lets light through)."""
        fixture = json.loads((self.folder / "job/config.json").read_text(encoding="utf-8"))["fixtures"]
        if "vertices" not in fixture:
            with np.load(self.folder / "job/subject.npz") as saved:
                fixture.update(vertices=saved["fixture_vertices"], material_ids=saved["fixture_material_ids"])
        triangles = np.asarray(fixture["vertices"], np.float64).reshape(-1, 3, 3)
        body = np.zeros(len(triangles), bool)
        for row in fixture.get("volume_bodies") or ():
            body[int(row["start"]):int(row["start"]) + int(row["count"])] = True
        pbr = np.asarray(fixture["pbr"], np.float32).reshape(-1, 16)
        clear = body | (pbr[np.asarray(fixture["material_ids"], np.int64), 5] > 0.)
        return fixture, triangles, body, clear

    def surfaces(self, name, *, omit_roles=()):
        """What the view sees of the traced scene: depth_m along the view (infinite where nothing is), normal,
        albedo and material per pixel. Drawn once per view and kept beside its film. Glass and volume bodies are seen
        through, as lenses and prisms are: the light inside is drawn where it flies, not bent on its way to the eye."""
        if name in self._seen:
            return self._seen[name]
        path = self.folder / f"views/{name}/surfaces.npz"
        camera = self.view(name)
        if path.exists():
            with np.load(path) as saved:
                self._seen = {name: {key: saved[key] for key in saved.files}}
            return self._seen[name]
        fixture, triangles, _, clear = self.fixtures()
        # A diagram cutaway changes only the hardware raster, never the optical scene.
        if omit_roles:
            for part in self.meta["notes"]["parts"]:
                if part["role"] in omit_roles:
                    clear[part["start"]:part["start"] + part["count"]] = True
        seen = _raster(camera, triangles[~clear])
        pbr = np.asarray(fixture["pbr"], np.float32).reshape(-1, 16)
        material = np.asarray(fixture["material_ids"], np.int64)[~clear]
        index = seen.pop("triangle")
        seen["material"] = np.where(index >= 0, material[index], -1).astype(np.int32)
        seen["albedo"] = np.where(index[..., None] >= 0, pbr[material[index], :3], 0.).astype(np.float32)
        _write_arrays(path, **seen)
        self._seen = {name: seen}
        return seen

    def draw(self, name, *, chunks=None):
        """This view's film of the given chunks (all by default): {"roots", "chunks", "<layer>/<source>/<lane>":
        (height, width) light sums}, one layer entry per source and lane that has light. The air layer is light
        scattered by haze along the beams; a perspective view also has surface, light landing on what it sees."""
        camera, film = self.view(name), {}
        roots, drawn = 0, []
        for _, _, path in (self.chunks() if chunks is None else chunks):
            with np.load(path) as chunk:
                rays = {key: chunk[key] for key in DRAWN_FIELDS}
                roots += int(chunk["roots"])
            for key, pixel, weight in self.deposits(name, rays):
                if key not in film:
                    film[key] = np.zeros(camera.height * camera.width, np.float32)
                np.add.at(film[key], pixel, weight.astype(np.float32))
            drawn.append(path.name)
        return {**{key: value.reshape(camera.height, camera.width) for key, value in film.items()},
                "roots": roots, "chunks": drawn}

    def deposits(self, name, rays):
        """What these rays add to the view's film: ("<layer>/<source>/<lane>", pixels, light) a piece at a time."""
        from camera_designer.beam_diagram import OverheadPlane, burst_deposit, view_deposit
        camera, lanes = self.view(name), len(self.meta["lanes_um"])
        channel = rays["source"].astype(np.int64) * lanes + rays["lane"]

        def split(layer, which, pixel, weight):
            for one in np.unique(which):
                chosen = which == one
                yield f"{layer}/{one // lanes}/{one % lanes}", pixel[chosen], weight[chosen]

        if isinstance(camera, OverheadPlane):
            for first in range(0, len(channel), 20000):
                for one in np.unique(channel[first:first + 20000]):
                    rows = np.flatnonzero(channel[first:first + 20000] == one) + first
                    pixel, weight = burst_deposit(camera, rays["start_m"][rows], rays["end_m"][rows],
                                                  rays["power"][rows], np.ones(len(rows)), 1.)
                    yield f"air/{one // lanes}/{one % lanes}", pixel, weight
            return
        seen = self.surfaces(name)
        depth, facing = seen["depth_m"], seen["normal"]
        for first in range(0, len(channel), 20000):
            part = slice(first, first + 20000)
            row, pixel, weight = view_deposit(camera, depth, rays["start_m"][part], rays["end_m"][part],
                                              rays["power"][part])
            yield from split("air", channel[part][row], pixel, weight)
        hit = rays["hit_triangle"] >= 0
        pixel, weight, kept = _landing(camera, depth, facing, rays["start_m"][hit], rays["end_m"][hit],
                                       rays["power"][hit])
        yield from split("surface", channel[hit][kept], pixel, weight)

    def develop(self, name, workers=1):
        """Bring this view's saved film up to date with the bake's rays and return it."""
        path = self.folder / f"views/{name}/film.npz"
        film = None
        if path.exists():
            with np.load(path) as saved:
                film = {key: saved[key] for key in saved.files}
        done = set() if film is None else set(film["chunks"].tolist())
        todo = [chunk for chunk in self.chunks() if chunk[2].name not in done]
        if not todo:
            if film is None:
                raise ValueError("The bake has no rays to draw")
            return film
        if not isinstance(self.view(name), _camera_kinds()["OverheadPlane"]):
            self.surfaces(name)
        if workers > 1 and len(todo) > 1:
            from concurrent.futures import ProcessPoolExecutor
            groups = [todo[i::workers] for i in range(min(workers, len(todo)))]
            with ProcessPoolExecutor(len(groups)) as pool:
                parts = list(pool.map(_draw_part, [str(self.folder)] * len(groups), [name] * len(groups), groups))
        else:
            parts = [self.draw(name, chunks=todo)]
        total = {}
        for part in ([] if film is None else [film]) + parts:
            for key in part:
                if key not in ("roots", "chunks"):
                    total[key] = total[key] + part[key] if key in total else part[key]
        film = {**total,
                "roots": np.int64(sum(p["roots"] for p in parts) + (0 if not done else int(film["roots"]))),
                "chunks": np.asarray(sorted(done | {c for p in parts for c in p["chunks"]}))}
        _write_arrays(path, **film)
        return film

    def light(self, film, layer="air"):
        """{source: (height, width, 3) linear sRGB} of a film: its sums over the rays traced, in lane colours."""
        from camera_designer.beam_diagram import lane_colours
        colours, weights, out = lane_colours(self.meta["lanes_um"]), self.lane_weight(), {}
        for key, value in film.items():
            if key.startswith(layer + "/"):
                source, lane = map(int, key.split("/")[1:])
                image = out.setdefault(self.meta["sources"][source], np.zeros((*value.shape, 3), np.float32))
                image += value[..., None] * (colours[lane] * weights[source, lane] / float(film["roots"])).astype(np.float32)
        return out


def _camera_kinds():
    from camera_designer.beam_diagram import OverheadPlane, PerspectiveView
    return {"OverheadPlane": OverheadPlane, "PerspectiveView": PerspectiveView}


def _camera(row):
    row = dict(row)
    return _camera_kinds()[row.pop("kind")](**{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()})


def _draw_part(folder, name, chunks):
    return LightBake(folder).draw(name, chunks=chunks)


def _raster_overhead(plane, triangles_m):
    W, H = plane.width, plane.height
    (x0, x1), (z0, z1) = plane.x_m, plane.z_m
    depth, index = np.full((H, W), np.inf), np.full((H, W), -1, np.int64)
    corner = plane.local(triangles_m)
    U, V = (corner[..., 0] - x0) / (x1 - x0) * W, (corner[..., 2] - z0) / (z1 - z0) * H
    for i, (u, v, y) in enumerate(zip(U, V, corner[..., 1])):
        left, right = max(int(np.floor(u.min())), 0), min(int(np.ceil(u.max())) + 1, W)
        top, bottom = max(int(np.floor(v.min())), 0), min(int(np.ceil(v.max())) + 1, H)
        area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0])
        if right <= left or bottom <= top or abs(area) < 1e-12:
            continue
        X, Y = np.meshgrid(np.arange(left, right) + .5, np.arange(top, bottom) + .5)
        s = ((X - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (Y - v[0])) / area
        t = ((u[1] - u[0]) * (Y - v[0]) - (X - u[0]) * (v[1] - v[0])) / area
        below = -((1 - s - t) * y[0] + s * y[1] + t * y[2])
        box = np.s_[top:bottom, left:right]
        nearer = (s >= 0) & (t >= 0) & (s + t <= 1) & (below < depth[box])
        depth[box][nearer], index[box][nearer] = below[nearer], i
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    normal = np.where(normal[:, 1:2] < 0, -normal, normal)
    return {"depth_m": depth.astype(np.float32), "triangle": index,
            "normal": np.where(index[..., None] >= 0, normal[index], 0.).astype(np.float32)}


def _landing(camera, depth_m, facing, from_m, points_m, power):
    """(pixel, weight, row) of light landing on surfaces the view sees: power over the picture area it lands in.
    A landing counts when the surface drawn at its pixel is the one it struck, to the depth one pixel spans there,
    and the light came in on the side the view sees."""
    seen = camera.camera_space(points_m)
    front = np.flatnonzero(seen[:, 2] > 0)
    x, y, z = seen[front].T
    u = np.floor(.5 * camera.width + camera.focal_px * x / z).astype(np.int64)
    v = np.floor(.5 * camera.height - camera.focal_px * y / z).astype(np.int64)
    inside = (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    front, z, pixel = front[inside], z[inside], v[inside] * camera.width + u[inside]
    depth = np.asarray(depth_m)
    # the drawn surface's own change of depth across a pixel, both ways, is how well it is known there
    steps = [np.abs(np.diff(depth, axis=axis, append=np.take(depth, [-1], axis))) for axis in (0, 1)]
    with np.errstate(invalid="ignore"):
        slack = np.nan_to_num(steps[0] + steps[1], nan=0., posinf=0.).reshape(-1)[pixel]
    near = np.abs(depth.reshape(-1)[pixel] - z) <= slack + z / camera.focal_px
    arriving = np.asarray(points_m, np.float64)[front] - np.asarray(from_m, np.float64)[front]
    near &= (arriving * np.asarray(facing).reshape(-1, 3)[pixel]).sum(1) < 0
    return pixel[near], power[front[near]] / np.square(z[near]), front[near]


def _raster(camera, triangles_m):
    """The nearest triangle per pixel of a view: its depth along the view, normal and index. An overhead plane looks
    straight down, and its depth is the height below y = 0."""
    if isinstance(camera, _camera_kinds()["OverheadPlane"]):
        return _raster_overhead(camera, triangles_m)
    space = camera.camera_space(triangles_m.reshape(-1, 3)).reshape(-1, 3, 3)
    normal = np.cross(triangles_m[:, 1] - triangles_m[:, 0], triangles_m[:, 2] - triangles_m[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    W, H, f = camera.width, camera.height, camera.focal_px
    depth = np.full((H, W), np.inf)
    index = np.full((H, W), -1, np.int64)
    from camera_designer.beam_diagram import NEAR_M
    if not len(space):
        return {"depth_m": depth.astype(np.float32), "triangle": index, "normal": np.zeros((H, W, 3), np.float32)}
    ahead = space[..., 2] >= NEAR_M
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u, v = .5 * W + f * space[..., 0] / space[..., 2], .5 * H - f * space[..., 1] / space[..., 2]
    # One whole before the eye is drawn only if its box on the picture holds a pixel's centre.
    first, last = np.stack([u.min(1), v.min(1)]), np.stack([u.max(1), v.max(1)])
    held = ((np.ceil(np.maximum(first, 0.) - .5) <= np.floor(np.minimum(last, [[W], [H]]) - .5))).all(0)
    for i in np.flatnonzero(np.where(ahead.all(1), held, ahead.any(1))):
        corners = space[i]
        ahead = corners[:, 2] >= NEAR_M
        if not ahead.all():
            points = []
            for a, b in zip(corners, np.roll(corners, -1, 0)):
                if a[2] >= NEAR_M:
                    points.append(a)
                if (a[2] >= NEAR_M) != (b[2] >= NEAR_M):
                    points.append(a + (b - a) * (NEAR_M - a[2]) / (b[2] - a[2]))
        else:
            points = corners
        for k in range(1, len(points) - 1):
            p = np.asarray((points[0], points[k], points[k + 1]))
            u, v = .5 * W + f * p[:, 0] / p[:, 2], .5 * H - f * p[:, 1] / p[:, 2]
            x0, x1 = max(int(np.floor(u.min())), 0), min(int(np.ceil(u.max())) + 1, W)
            y0, y1 = max(int(np.floor(v.min())), 0), min(int(np.ceil(v.max())) + 1, H)
            area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0])
            if x1 <= x0 or y1 <= y0 or abs(area) < 1e-12:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
            s = ((X - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (Y - v[0])) / area
            t = ((u[1] - u[0]) * (Y - v[0]) - (X - u[0]) * (v[1] - v[0])) / area
            covered = (s >= 0) & (t >= 0) & (s + t <= 1)
            if not covered.any():
                continue
            # 1/depth is what is linear on the picture
            z = 1. / np.where(covered, (1 - s - t) / p[0, 2] + s / p[1, 2] + t / p[2, 2], 1.)
            box = np.s_[y0:y1, x0:x1]
            nearer = covered & (z < depth[box])
            depth[box][nearer], index[box][nearer] = z[nearer], i
    facing = normal[index]
    toward = np.asarray(camera.eye_m) - triangles_m[index].mean(2)
    facing = np.where(((facing * toward).sum(-1) < 0)[..., None], -facing, facing)
    return {"depth_m": depth.astype(np.float32), "triangle": index,
            "normal": np.where(index[..., None] >= 0, facing, 0.).astype(np.float32)}
