"""Hand a light bake to other programs: the bench, its glass, a sample of its beams and its cameras.

    export/scene.usda    open this in Blender, Houdini or usdview: bench + beams + cameras
    export/bench.usdc    every part as its own named mesh, with its material
    export/beams.usdc    ray segments as thin glowing tubes, one mesh per source and wavelength lane
    export/ribbons.json  the same segments for the Studio's Phong view, with colour, phase and path
    export/scene.glb     the same meshes in one file for glTF viewers
    export/<view>-<source>.tif   a view's film, 32-bit linear sRGB, one file per source

Metres, +Y up, as in the bake. Surfaces are the material records the tracer used (studio_materials.transport_row).
The beams are drawn, not traced again: another renderer shows where the light went, not new light.
"""
from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Surface:
    name: str
    albedo: tuple
    rough: float = .5
    metal: float = 0.
    ior: float = 1.5
    transmission: float = 0.
    opacity: float = 1.
    emission: tuple = (0., 0., 0.)


@dataclass
class Body:
    path: tuple          # group names, then the body's own
    points: np.ndarray   # (V, 3)
    faces: np.ndarray    # (F, 3)
    surface: str
    identity: str = ""
    data: dict = field(default_factory=dict)    # {name: one float per face}


def _name(text):
    word = re.sub(r"[^A-Za-z0-9_]+", "_", str(text)).strip("_") or "part"
    return "_" + word if word[0].isdigit() else word


# ---- glass, drawn from its declaration ----------------------------------------------------------------------------

def _basis(axis):
    axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    side = np.cross(axis, (0., 1., 0.) if abs(axis[1]) < .9 else (1., 0., 0.))
    side /= np.linalg.norm(side)
    return side, np.cross(axis, side), axis


def _lathe(center, axis, profile, around=96):
    """A closed solid of revolution: profile rows (distance along axis, radius) from pole to pole."""
    side, up, axis = _basis(axis)
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    ring = np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * up
    points = [np.asarray(center) + profile[0][0] * axis]
    for along, radius in profile[1:-1]:
        points.extend(np.asarray(center) + along * axis + radius * ring)
    points.append(np.asarray(center) + profile[-1][0] * axis)
    faces, rings = [], len(profile) - 2
    at = lambda r, k: 1 + r * around + k % around
    for k in range(around):
        faces.append((0, at(0, k + 1), at(0, k)))
        faces.append((len(points) - 1, at(rings - 1, k), at(rings - 1, k + 1)))
        for r in range(rings - 1):
            faces += [(at(r, k), at(r, k + 1), at(r + 1, k + 1)), (at(r, k), at(r + 1, k + 1), at(r + 1, k))]
    return np.asarray(points), np.asarray(faces, np.int64)


def _sag(radius_m, conic, heights):
    if not np.isfinite(radius_m):
        return np.zeros_like(heights)
    c = 1. / radius_m
    return c * heights ** 2 / (1. + np.sqrt(1. - (1. + conic) * (c * heights) ** 2))


def _disc(first, second):
    """Pole-to-pole profile between two surfaces, each a function of height over the same heights."""
    heights, a, b = first[0], first[1], second[1]
    return [*zip(a, heights), *zip(b[::-1], heights[::-1])]


def optic_bodies(optic):
    """[(suffix, glass, points, faces)] of a declared Studio optic, in its declaration's own frame."""
    form = optic["form"]
    if form == "equilateral-prism":
        base = np.asarray(optic["vertices_m"], np.float64)
        top = base + np.asarray(optic["axis"], np.float64) * optic["height_m"]
        faces = [(0, 1, 2), (5, 4, 3)]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            faces += [(a, b + 3, b), (a, a + 3, b + 3)]
        return [("", optic["glass"], np.concatenate([base, top]), np.asarray(faces, np.int64))]
    if form == "beamsplitter-cube":
        # two right-angle prisms joined on the coated diagonal
        half, normal = .5 * optic["side_m"], np.asarray(optic["diagonal_normal"], np.float64)
        up = np.array((0., 1., 0.)) * half
        edge, across = np.cross(normal, (0., 1., 0.)) * half * np.sqrt(2.), normal * half * np.sqrt(2.)
        halves = []
        for name, sign in (("front", 1.), ("back", -1.)):
            base = np.asarray(optic["center_m"]) - up + np.stack([edge, -edge, sign * across])
            faces = [(0, 1, 2), (5, 4, 3)]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                faces += [(a, b + 3, b), (a, a + 3, b + 3)]
            halves.append((name, optic["glass"], np.concatenate([base, base + 2 * up]), np.asarray(faces, np.int64)))
        return halves
    if form in ("phase-slit-slide", "ruled-grating"):
        from camera_designer.studio_wave_slides import slide_solids
        # The same closed boxes the tracer's wave marches through, turned with the part: a composed document gives the
        # optic's axis and centre as it stands, and its slits or lines stay upright.
        axis, up = np.asarray(optic["axis"], np.float64), np.array((0., 1., 0.))
        if abs(axis @ up) > 1e-9:
            raise ValueError("a slit slide or a grating stands upright")
        turn = np.column_stack([np.cross(up, axis), up, axis])
        own = {**optic, "axis": [0., 0., 1.], "center_m": [0., 0., 0.]}
        return [(name, optic["foil_material"] if kind == "metal" else optic["film_glass"],
                 tri.reshape(-1, 3) @ turn.T + np.asarray(optic["center_m"], np.float64),
                 np.arange(len(tri) * 3).reshape(-1, 3)) for name, kind, _, tri in slide_solids(own)]
    heights = np.linspace(0., .5 * optic["diameter_m"], 25)
    if form == "plano-convex":
        # the curved face's vertex, and the axis along which light leaves it: the flat lies the other way or along it
        vertex, flat = np.asarray(optic["vertex_m"], np.float64), np.asarray(optic["flat_m"], np.float64)
        inward = (flat - vertex) / np.linalg.norm(flat - vertex)
        curved = _sag(optic["radius_of_curvature_m"], optic.get("conic_constant", 0.), heights)
        back = np.full_like(heights, np.linalg.norm(flat - vertex))
        return [("", optic["glass"], *_lathe(vertex, inward, _disc((heights, curved), (heights, back))))]
    if form == "achromat-doublet":
        r1, r2, r3 = optic["radii_m"]
        crown, flint = optic["crown_thickness_m"], optic["flint_thickness_m"]
        start = -.5 * (crown + flint)
        faces = [start + _sag(r1, 0., heights), start + crown + _sag(r2, 0., heights),
                 start + crown + flint + _sag(r3, 0., heights)]
        make = lambda a, b: _lathe(optic["center_m"], optic["axis"], _disc((heights, a), (heights, b)))
        return [("crown", optic["crown_glass"], *make(faces[0], faces[1])),
                ("flint", optic["flint_glass"], *make(faces[1], faces[2]))]
    raise ValueError(f"No drawing for optic form {form!r}")


# ---- what is exported ---------------------------------------------------------------------------------------------

def bench_bodies(document):
    """([Body], {name: Surface}) of a machine document: the machine mesher's solids and the Studio's glass."""
    import engine_mesh
    from studio_materials import transport_row

    nodes = {"node_" + "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in n["identity"]): n
             for n in document["nodes"]}
    bodies, surfaces = [], {}

    def surface(material):
        if material not in surfaces:
            row = transport_row(material)
            surfaces[material] = Surface(material, row["albedo"], row["rough"], row["metal"], row["ior"],
                                         row["trans"] if row["glass"] is None else 1., row["opacity"]
                                         if row["glass"] is None else 1.)
        return material

    def group(node):
        return (node.get("placement") or document["identity"],)

    for mesh in engine_mesh.build_engine_mesh(document):
        for name, (first, last) in zip(mesh.part_names, mesh.part_ranges):
            node = nodes.get(name)
            if node is None or last <= first:
                continue
            used, faces = np.unique(mesh.triangles[first:last], return_inverse=True)
            bodies.append(Body((*group(node), node["identity"].rsplit("/", 1)[-1]), np.asarray(mesh.vertices)[used],
                               faces.reshape(-1, 3), surface(node["material"]), node["identity"]))
    for node in document["nodes"]:
        if node.get("drawn_by") != "studio-optic":
            continue
        for suffix, glass, points, faces in optic_bodies(node["optic"]):
            label = node["identity"].rsplit("/", 1)[-1] + (f"_{suffix}" if suffix else "")
            bodies.append(Body((*group(node), label), points, faces, surface(glass), node["identity"]))
    return bodies, surfaces


def beam_bodies(bake, *, segments=1500, radius_m=1.5e-4, seed=0):
    """([Body], {name: Surface}): the bake's ribbons, `segments` drawn per source, as three-sided tubes."""
    from camera_designer.beam_diagram import lane_colours

    rays = bake.ribbons(per_source=segments, seed=seed)
    if not rays:
        return [], {}
    colours = lane_colours(bake.meta["lanes_um"])
    length = np.linalg.norm(rays["end_m"] - rays["start_m"], axis=1)
    bodies, surfaces = [], {}
    for index, source in enumerate(bake.meta["sources"]):
        rows = np.flatnonzero(rays["source"] == index)
        for lane in np.unique(rays["lane"][rows]):
            chosen = rows[rays["lane"][rows] == lane]
            a, b = rays["start_m"][chosen].astype(np.float64), rays["end_m"][chosen].astype(np.float64)
            along = (b - a) / length[chosen, None]
            side = np.cross(along, np.where(np.abs(along[:, 1:2]) < .9, (0., 1., 0.), (1., 0., 0.)))
            side /= np.linalg.norm(side, axis=1)[:, None]
            up = np.cross(along, side)
            corners = [radius_m * (np.cos(t) * side + np.sin(t) * up) for t in (0., 2 * np.pi / 3, 4 * np.pi / 3)]
            points = np.stack([*(a + c for c in corners), *(b + c for c in corners)], 1).reshape(-1, 3)
            tube = np.array([(i, (i + 1) % 3, (i + 1) % 3 + 3) for i in range(3)]
                            + [(i, (i + 1) % 3 + 3, i + 3) for i in range(3)])
            faces = (np.arange(len(chosen))[:, None, None] * 6 + tube).reshape(-1, 3)
            name = f"{source}_{bake.meta['lanes_um'][lane] * 1000:.0f}nm"
            surfaces[name] = Surface(name, (0., 0., 0.), 1., opacity=.35, emission=tuple(colours[lane]))
            wave = {"wavelength_um": np.full(len(chosen), bake.meta["lanes_um"][lane])}
            wave.update({key: rays[key][chosen] for key in ("strength", "phase_rad", "path_m") if key in rays})
            bodies.append(Body(("beams", source, name), points, faces, name, name,
                               {key: np.repeat(value, len(tube)) for key, value in wave.items()}))
    return bodies, surfaces


def write_ribbons(path, bake, *, segments=1500, seed=0):
    """The ribbons as the Studio's Phong view reads them (marble_laser_ribbons.js)."""
    from camera_designer.beam_diagram import lane_colours
    rays = bake.ribbons(per_source=segments, seed=seed)
    colours = lane_colours(bake.meta["lanes_um"])
    rows = [{"laser_id": bake.meta["sources"][int(rays["source"][i])], "start_m": rays["start_m"][i].tolist(),
             "end_m": rays["end_m"][i].tolist(), "strength": float(rays["strength"][i]), "source_beta": 1.,
             "color_rgb": colours[rays["lane"][i]].tolist(),
             "wavelength_um": bake.meta["lanes_um"][int(rays["lane"][i])],
             **{key: float(rays[key][i]) for key in ("phase_rad", "path_m") if key in rays}}
            for i in range(len(rays.get("lane", ())))]
    Path(path).write_text(json.dumps({"schema": "light-bake-ribbons-v1", "unit": "m", "segments": rows}),
                          encoding="utf-8")
    return Path(path)


# ---- writers ------------------------------------------------------------------------------------------------------

def write_usd(path, bodies, surfaces, cameras=()):
    """One USD layer: bodies grouped as Xforms, UsdPreviewSurface materials, optional [(name, PerspectiveView)]."""
    from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade, Vt

    path = Path(path)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(path.as_posix())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, "/" + _name(path.stem))
    Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
    stage.SetDefaultPrim(root.GetPrim())
    base = root.GetPath()
    bound = {}
    for name, surface in surfaces.items():
        material = UsdShade.Material.Define(stage, base.AppendPath("materials/" + _name(name)))
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        put = lambda key, kind, value: shader.CreateInput(key, kind).Set(value)
        put("diffuseColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*map(float, surface.albedo)))
        put("emissiveColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*map(float, surface.emission)))
        put("roughness", Sdf.ValueTypeNames.Float, float(surface.rough))
        put("metallic", Sdf.ValueTypeNames.Float, float(surface.metal))
        put("ior", Sdf.ValueTypeNames.Float, float(surface.ior))
        # UsdPreviewSurface has no transmission: clear glass is a mostly open surface with its own index
        put("opacity", Sdf.ValueTypeNames.Float, float(min(surface.opacity, 1. - .85 * surface.transmission)))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        bound[name] = material
    taken = set()
    for body in bodies:
        at = base
        for part in body.path[:-1]:
            at = at.AppendChild(_name(part))
            if not stage.GetPrimAtPath(at):
                UsdGeom.Xform.Define(stage, at)
        leaf, copy = _name(body.path[-1]), 1
        while at.AppendChild(leaf) in taken:
            copy += 1
            leaf = f"{_name(body.path[-1])}_{copy}"
        taken.add(at.AppendChild(leaf))
        mesh = UsdGeom.Mesh.Define(stage, at.AppendChild(leaf))
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(body.points, np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(body.faces), 3))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(body.faces.reshape(-1), np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, body.points.min(0))),
                                             Gf.Vec3f(*map(float, body.points.max(0)))]))
        for key, value in body.data.items():
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(key, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform).Set(
                Vt.FloatArray.FromNumpy(np.ascontiguousarray(value, np.float32)))
        for key, value in (("identity", body.identity), ("material", body.surface)):
            mesh.GetPrim().CreateAttribute(f"userProperties:{key}", Sdf.ValueTypeNames.String).Set(value)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bound[body.surface])
    for name, view in cameras:
        camera = UsdGeom.Camera.Define(stage, base.AppendChild(_name(name)))
        right, up, forward = view.axes()
        frame = np.eye(4)
        frame[:3, :3], frame[3, :3] = (right, up, -forward), view.eye_m
        camera.AddTransformOp().Set(Gf.Matrix4d(*frame.reshape(-1).tolist()))
        # a 36 mm wide film; USD writes camera sizes in tenths of the stage unit
        camera.CreateHorizontalApertureAttr(.36)
        camera.CreateVerticalApertureAttr(.36 * view.height / view.width)
        camera.CreateFocalLengthAttr(float(.36 * view.focal_px / view.width))
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
    stage.GetRootLayer().Save()
    return path


def write_glb(path, bodies, surfaces):
    """The same bodies as one glTF 2.0 binary file."""
    chunks, views, accessors, meshes, nodes = [], [], [], [], []
    offset = 0

    def store(array, target, **extra):
        nonlocal offset
        data = array.tobytes()
        data += b"\0" * (-len(data) % 4)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": array.nbytes, "target": target})
        accessors.append({"bufferView": len(views) - 1, "count": len(array), **extra})
        chunks.append(data)
        offset += len(data)
        return len(accessors) - 1

    names = list(surfaces)
    materials, used = [], set()
    for surface in surfaces.values():
        row = {"name": surface.name, "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [*map(float, surface.albedo), float(surface.opacity)],
            "metallicFactor": float(surface.metal), "roughnessFactor": float(surface.rough)}}
        if any(surface.emission):
            row["emissiveFactor"] = [*map(float, surface.emission)]
        if surface.opacity < 1.:
            row["alphaMode"] = "BLEND"
        if surface.transmission > 0.:
            row["extensions"] = {"KHR_materials_transmission": {"transmissionFactor": float(surface.transmission)},
                                 "KHR_materials_ior": {"ior": float(surface.ior)}}
            used |= set(row["extensions"])
        materials.append(row)
    groups = {}
    for body in bodies:
        points = body.points.astype("<f4")
        position = store(points, 34962, componentType=5126, type="VEC3",
                         min=points.min(0).tolist(), max=points.max(0).tolist())
        index = store(body.faces.reshape(-1).astype("<u4"), 34963, componentType=5125, type="SCALAR")
        meshes.append({"name": body.path[-1], "primitives": [
            {"attributes": {"POSITION": position}, "indices": index, "material": names.index(body.surface)}]})
        nodes.append({"name": body.path[-1], "mesh": len(meshes) - 1, "extras": {"identity": body.identity}})
        groups.setdefault(body.path[-2] if len(body.path) > 1 else "scene", []).append(len(nodes) - 1)
    tops = []
    for name, children in groups.items():
        nodes.append({"name": name, "children": children})
        tops.append(len(nodes) - 1)
    head = {"asset": {"version": "2.0", "generator": "light-bake"}, "scene": 0, "scenes": [{"nodes": tops}],
            "nodes": nodes, "meshes": meshes, "materials": materials, "accessors": accessors, "bufferViews": views,
            "buffers": [{"byteLength": offset}], **({"extensionsUsed": sorted(used)} if used else {})}
    text = json.dumps(head, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + offset))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", offset, b"BIN\0"))
        out.writelines(chunks)
    return Path(path)


def export(bake, *, segments=1500):
    """Write the bake's export folder and return the files written."""
    from pxr import Kind, Usd, UsdGeom
    from camera_designer.beam_diagram import PerspectiveView

    source = bake.folder / "bench/document.json"
    if not source.exists():
        raise ValueError("This bake kept no bench document to export")
    folder = bake.folder / "export"
    folder.mkdir(exist_ok=True)
    bench, bench_surfaces = bench_bodies(json.loads(source.read_text(encoding="utf-8")))
    beams, beam_surfaces = beam_bodies(bake, segments=segments)
    views = [(path.parent.name, bake.view(path.parent.name)) for path in sorted(bake.folder.glob("views/*/view.json"))]
    written = [write_usd(folder / "bench.usdc", bench, bench_surfaces),
               write_usd(folder / "beams.usdc", beams, beam_surfaces),
               write_usd(folder / "cameras.usda", [], {}, [v for v in views if isinstance(v[1], PerspectiveView)])]
    scene = folder / "scene.usda"
    scene.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(scene.as_posix())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, "/light_bake")
    Usd.ModelAPI(root).SetKind(Kind.Tokens.assembly)
    stage.SetDefaultPrim(root.GetPrim())
    for layer in written:
        UsdGeom.Xform.Define(stage, f"/light_bake/{layer.stem}").GetPrim().GetReferences().AddReference("./" + layer.name)
    stage.GetRootLayer().Save()
    written.append(scene)
    written.append(write_ribbons(folder / "ribbons.json", bake, segments=segments))
    written.append(write_glb(folder / "scene.glb", bench + beams, {**bench_surfaces, **beam_surfaces}))
    import tifffile
    for name, _ in views:
        film = bake.folder / f"views/{name}/film.npz"
        if not film.exists():
            continue
        with np.load(film) as saved:
            light = bake.light({key: saved[key] for key in saved.files})
        for label, image in light.items():
            path = folder / f"{name}-{_name(label)}.tif"
            tifffile.imwrite(path, image.astype(np.float32), photometric="rgb",
                             description="linear sRGB, light per ray traced")
            written.append(path)
    return written
