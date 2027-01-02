"""Lower Studio's placed machine optic declarations to the exact native T2 lens.

The declarations and rigid frames arrive from the engine_toy catalogue through
Studio's validated photo fixtures. No lens mesh or refractive law is authored
here: CompoundLens and the glass catalogue remain the transport truth.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .compound_optics import BezierSurface, CompoundLens, ConicSurface, FlatSurface
from .glass_catalog import glass


@dataclass(frozen=True)
class PlacedStudioLens:
    part: str
    body: str
    lens: CompoundLens
    origin_m: tuple[float, float, float]
    axes_world: tuple[tuple[float, float, float], ...]
    context_center_m: tuple[float, float, float]
    context_radius_m: float
    payload_f32: np.ndarray
    #: Sides of each trigger polygon, drawn about the clear aperture. Small optics in
    #: tight seats want it round, so its corners stay out of their neighbours.
    proxy_sides: int = 4

    def proxy_triangles_m(self) -> np.ndarray:
        """Trigger T2 from either end surface; the conics remain exact.

        Each trigger plane stands at its face's innermost point (a convex face's
        rim, a concave face's vertex), so light leaving the glass never crosses it
        and enters the lens again. An arriving ray rolls back to the exact conic."""
        local = []
        for face, inward in ((self.lens.elements[0], 1.), (self.lens.elements[-1], -1.)):
            x = float(face.x_pos)
            r = float(face.aperture_r)
            curvature = 1. / float(face.R_curvature) if getattr(face, "R_curvature", None) else 0.
            conic = float(getattr(face, "conic_k", 0.))
            rim = curvature * r * r / (1. + np.sqrt(1. - (1. + conic) * (curvature * r) ** 2))
            x += inward * max(0., inward * rim)
            if isinstance(face, BezierSurface):
                x += inward * max(0., float((inward * np.asarray(face.ordinates_m)).max()))
            if self.proxy_sides != 4:
                turn = (np.arange(self.proxy_sides + 1) + .5) * 2 * np.pi / self.proxy_sides
                edge = np.column_stack((np.cos(turn), np.sin(turn))) * r / np.cos(np.pi / self.proxy_sides)
                edge[-1] = edge[0]
                local.extend([[x, 0., 0.], [x, *a], [x, *b]] for a, b in zip(edge[:-1], edge[1:]))
                continue
            local.extend((
                [[x, -r, -r], [x, r, -r], [x, r, r]],
                [[x, -r, -r], [x, r, r], [x, -r, r]],
            ))
        return np.asarray(self.origin_m) + np.asarray(local, np.float64) @ np.asarray(self.axes_world)

    def register_native_context(self, tracer, proxy_triangle_ids: Sequence[int]) -> tuple[int, int]:
        """Bind the proxy group and its authored sphere to native T1/T2."""
        import _spectral_kernels as kernels

        ids = np.asarray(proxy_triangle_ids, np.int32).reshape(-1)
        count = 4 if self.proxy_sides == 4 else 2 * self.proxy_sides
        if ids.size != count or len(set(ids.tolist())) != count or np.any(ids < 0):
            raise ValueError(f"this placed lens needs {count} distinct end-surface proxy triangle IDs")
        group = tracer.register_tri_group(
            0, kernels.TRI_GROUP_SAMPLE_AREA, np.ascontiguousarray(ids),
            parametric_surface={
                "kind": kernels.TRI_PARAM_SURFACE_PARAMETRIC_LENS,
                "payload_f32": self.payload_f32,
            },
        )
        context = tracer.add_scale_context(
            np.asarray(self.context_center_m, np.float64), self.context_radius_m,
            0, 1e-6, 1000, 1., 0.,
            kernels.SCALE_CONTEXT_KIND_PARAMETRIC_LENS, self.payload_f32,
        )
        return int(group), int(context)


def placed_plano_convex_lenses(
    elements: Sequence[Mapping[str, object]], wavelengths_um: Sequence[float],
) -> tuple[PlacedStudioLens, ...]:
    """Read exact singlets and their geometric spheres from one Studio photo fixture."""
    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    if not len(wavelengths) or not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
        raise ValueError("lens transport needs finite positive wavelength lanes")
    groups: dict[tuple[str, str], dict[str, Mapping[str, object]]] = {}
    for item in elements:
        if item["kind"] not in ("optic", "context_spheres"):
            continue
        key = (str(item["part"]), str(item["body"]))
        group = groups.setdefault(key, {})
        kind = str(item["kind"])
        if kind in group:
            raise ValueError(f"duplicate {kind} declaration for {key}")
        group[kind] = item
    result = []
    for (part, body), group in groups.items():
        if "optic" not in group:
            continue
        record = group["optic"]
        optic = record["declaration"]
        form = optic.get("form")
        if form in SURFACE_OPTIC_FORMS:
            continue
        if form in PENDING_KERNEL_FORMS:
            raise ValueError(f"{part}: {form} needs its {PENDING_KERNEL_FORMS[form]}, "
                             "which the native lane does not carry yet")
        if form == "achromat-doublet":
            result.append(_placed_achromat(part, body, group, wavelengths))
            continue
        if form == "turned-lens":
            result.append(_placed_turned_lens(part, body, group, wavelengths))
            continue
        if form != "plano-convex":
            raise ValueError(f"unsupported Studio optic form for {part}: {form}")
        context_record = group.get("context_spheres")
        if context_record is None:
            raise ValueError(f"placed optic {part}/{body} lacks its context sphere")
        if context_record["frame"] != record["frame"]:
            raise ValueError("placed optic and context frames disagree")
        spheres = context_record["declaration"]
        matching = [s for s in spheres if s.get("kind") == "geometric" and s.get("role") == "lens"]
        if len(matching) != 1:
            raise ValueError("placed singlet needs one geometric lens context")
        sphere = matching[0]
        frame = record["frame"]
        rotation = np.asarray(frame["rotation"], np.float64)
        placement = np.asarray(frame["origin_m"], np.float64)
        vertex = np.asarray(optic["vertex_m"], np.float64)
        flat = np.asarray(optic["flat_m"], np.float64)
        curved_axis = np.asarray(optic["axis"], np.float64)
        if (rotation.shape != (3, 3) or placement.shape != (3,) or vertex.shape != (3,)
                or flat.shape != (3,) or curved_axis.shape != (3,)):
            raise ValueError("invalid placed singlet frame or surface points")
        flow = rotation[:, 2]  # engine_toy's part optical axis is +Z
        up = rotation[:, 1]
        axes = np.stack((flow, up, np.cross(flow, up)))
        midpoint = (vertex + flat) * .5
        origin = placement + rotation @ midpoint
        vertex_x = float(np.dot(vertex - midpoint, (0., 0., 1.)))
        flat_x = float(np.dot(flat - midpoint, (0., 0., 1.)))
        radius = float(optic["radius_of_curvature_m"])
        conic_k = float(optic.get("conic_constant", 0.))  # 0 is a sphere
        aperture = .5 * float(optic["diameter_m"])
        center_thickness = float(optic["center_thickness_m"])
        axial_direction = np.dot(curved_axis, (0., 0., 1.))
        if not (radius > aperture > 0 and center_thickness > 0 and np.isfinite(conic_k)
                and abs(abs(flat_x - vertex_x) - center_thickness) < 2e-6
                and abs(abs(axial_direction) - 1.) < 1e-6
                and np.allclose(curved_axis, (0., 0., axial_direction), atol=1e-6)
                and np.sign(vertex_x - flat_x) == np.sign(axial_direction)):
            raise ValueError("placed singlet dimensions or curved axis disagree")
        index = np.asarray([glass(str(optic["glass"])).n(float(w)) for w in wavelengths])
        reference = float(glass(str(optic["glass"])).n(.5875618))
        if vertex_x < flat_x:
            surfaces = (
                ConicSurface(vertex_x, radius, 1., reference, aperture,
                             conic_k=conic_k, n_after_spectral=index),
                FlatSurface(flat_x, reference, 1., aperture,
                            n_before_spectral=index),
            )
        else:
            surfaces = (
                FlatSurface(flat_x, 1., reference, aperture,
                            n_after_spectral=index),
                ConicSurface(vertex_x, -radius, reference, 1., aperture,
                             conic_k=conic_k, n_before_spectral=index),
            )
        lens = CompoundLens()
        for surface in surfaces:
            lens.add(surface)
        sphere_center = placement + rotation @ np.asarray(sphere["center_m"], np.float64)
        sphere_radius = float(sphere["radius_m"])
        if sphere_radius <= 0 or not np.isfinite(sphere_radius):
            raise ValueError("placed singlet context radius must be positive")
        payload = lens.build_native_payload(origin_m=origin, axes_world=axes)
        result.append(PlacedStudioLens(
            part, body, lens, tuple(origin), tuple(tuple(row) for row in axes),
            tuple(sphere_center), sphere_radius, payload,
        ))
    _separate(result)
    return tuple(result)


#: Optic forms that are surfaces, not T2 contexts: the prism has its own
#: lowering, and a flat mirror is its meshed body's T1 conductor surface.
SURFACE_OPTIC_FORMS = ("equilateral-prism", "flat-mirror", "phase-slit-slide", "ruled-grating")
#: Forms whose transport kernel is not in the native lane yet; refused by name.
PENDING_KERNEL_FORMS = {
    "grating": "ruled film declared (diffraction_grating_mount(ruled_m=...))",
    "beamsplitter-cube": "coating kernel (thin-film or T4 painted)",
    "dichroic-mirror": "coating kernel (thin-film or T4 painted)",
}


def _placed_frame(record, centre_local, axis_local):
    """World origin and T2 axes (rows: flow, up, side) of a part-local +/-Z optic."""
    frame = record["frame"]
    rotation = np.asarray(frame["rotation"], np.float64)
    placement = np.asarray(frame["origin_m"], np.float64)
    centre = np.asarray(centre_local, np.float64)
    axis = np.asarray(axis_local, np.float64)
    if rotation.shape != (3, 3) or placement.shape != (3,) or centre.shape != (3,) or axis.shape != (3,):
        raise ValueError("invalid placed optic frame or centre")
    if not np.allclose(np.abs(axis), (0., 0., 1.), atol=1e-6):
        raise ValueError("placed optic axis must be the part optical axis +/-Z")
    flow = rotation[:, 2]
    up = rotation[:, 1]
    axes = np.stack((flow, up, np.cross(flow, up)))
    return placement + rotation @ centre, axes, float(np.sign(axis[2])), rotation, placement


def _separate(lenses) -> None:
    """A ray is inside one T2 region at a time, so turned lenses' regions never overlap."""
    for i, a in enumerate(lenses):
        for b in lenses[:i]:
            if a.proxy_sides == b.proxy_sides == 4:
                continue
            gap = math.dist(a.context_center_m, b.context_center_m) - a.context_radius_m - b.context_radius_m
            if gap <= 0.:
                raise ValueError(f"T2 regions of {a.part}/{a.body} and {b.part}/{b.body} overlap by {-gap * 1e6:.1f} um")


def _placed_turned_lens(part, body, group, wavelengths):
    """One turned piece of glass: two exact faces of revolution on any axis.

    Each face is a conic (curvature 0: a plane) with an optional piecewise cubic
    Bezier departure. Positions run along the declared axis from ``center_m``."""
    record = group["optic"]
    optic = record["declaration"]
    context = group.get("context_spheres")
    if context is None or context["frame"] != record["frame"]:
        raise ValueError(f"placed optic {part}/{body} lacks its matching context sphere")
    sphere, = (s for s in context["declaration"]
               if s.get("kind") == "geometric" and s.get("role") == "lens")
    rotation = np.asarray(record["frame"]["rotation"], np.float64)
    placement = np.asarray(record["frame"]["origin_m"], np.float64)
    flow = rotation @ np.asarray(optic["axis"], np.float64)
    flow = flow / np.linalg.norm(flow)
    up = np.cross(flow, np.eye(3)[np.argmin(np.abs(flow))])
    up /= np.linalg.norm(up)
    axes = np.stack((flow, up, np.cross(flow, up)))
    front, back = optic["faces"]
    material = glass(str(optic["glass"]))
    index = np.asarray([material.n(float(w)) for w in wavelengths])
    reference = float(material.n(.5875618))
    lens = CompoundLens()
    lens.bare = bool(optic["bare"])
    for face, sides in ((front, dict(n_before=1., n_after=reference, n_after_spectral=index)),
                        (back, dict(n_before=reference, n_after=1., n_before_spectral=index))):
        x, curvature = float(face["x_m"]), float(face["curvature_per_m"])
        aperture, conic = float(face["aperture_m"]), float(face.get("conic", 0.))
        if not (aperture > 0. and np.isfinite((x, curvature, conic)).all()
                and (1. + conic) * (curvature * aperture) ** 2 <= 1. + 1e-9):
            raise ValueError(f"{part}/{body}: a face does not reach its own rim")
        radius = 1. / curvature if curvature else 0.
        if "ordinates_m" in face:
            lens.add(BezierSurface(x, radius, aperture_r=aperture, conic_k=conic,
                                   breakpoints=tuple(face["breakpoints_m"]),
                                   ordinates_m=face["ordinates_m"],
                                   squared=bool(face.get("squared", False)), **sides))
        elif curvature:
            lens.add(ConicSurface(x, radius, aperture_r=aperture, conic_k=conic, **sides))
        else:
            lens.add(FlatSurface(x, aperture_r=aperture, **sides))
    if not float(front["x_m"]) < float(back["x_m"]):
        raise ValueError(f"{part}/{body}: the glass has no thickness on its axis")
    origin = placement + rotation @ np.asarray(optic["center_m"], np.float64)
    center = placement + rotation @ np.asarray(sphere["center_m"], np.float64)
    return PlacedStudioLens(part, body, lens, tuple(origin), tuple(tuple(r) for r in axes),
                            tuple(center), float(sphere["radius_m"]),
                            lens.build_native_payload(origin_m=origin, axes_world=axes, double_frame=True), 24)


def _placed_achromat(part, body, group, wavelengths):
    """A cemented crown/flint doublet as one exact three-conic T2 lens."""
    record = group["optic"]
    optic = record["declaration"]
    context_record = group.get("context_spheres")
    if context_record is None or context_record["frame"] != record["frame"]:
        raise ValueError(f"placed achromat {part}/{body} lacks its matching context sphere")
    matching = [x for x in context_record["declaration"]
                if x.get("kind") == "geometric" and x.get("role") == "achromat"]
    if len(matching) != 1:
        raise ValueError("placed achromat needs one geometric achromat context")
    origin, axes, sign, rotation, placement = _placed_frame(record, optic["center_m"], optic["axis"])
    r1, r2, r3 = (float(r) for r in optic["radii_m"])
    t1, t2 = float(optic["crown_thickness_m"]), float(optic["flint_thickness_m"])
    aperture = .5 * float(optic["diameter_m"])
    if not (t1 > 0 and t2 > 0 and aperture > 0
            and abs(t1 + t2 - float(optic["center_thickness_m"])) < 2e-9
            and min(abs(r1), abs(r2), abs(r3)) > aperture):
        raise ValueError("placed achromat prescription is inconsistent")
    crown, flint = glass(str(optic["crown_glass"])), glass(str(optic["flint_glass"]))
    n1 = np.asarray([crown.n(float(w)) for w in wavelengths])
    n2 = np.asarray([flint.n(float(w)) for w in wavelengths])
    d1, d2 = float(crown.n(.5875618)), float(flint.n(.5875618))
    x0 = -.5 * (t1 + t2)
    xs = np.asarray((x0, x0 + t1, x0 + t1 + t2)) * sign
    rs = np.asarray((r1, r2, r3)) * sign
    if sign > 0:
        surfaces = (
            ConicSurface(xs[0], rs[0], 1., d1, aperture, n_after_spectral=n1),
            ConicSurface(xs[1], rs[1], d1, d2, aperture, n_before_spectral=n1, n_after_spectral=n2),
            ConicSurface(xs[2], rs[2], d2, 1., aperture, n_before_spectral=n2),
        )
    else:
        surfaces = (
            ConicSurface(xs[2], rs[2], 1., d2, aperture, n_after_spectral=n2),
            ConicSurface(xs[1], rs[1], d2, d1, aperture, n_before_spectral=n2, n_after_spectral=n1),
            ConicSurface(xs[0], rs[0], d1, 1., aperture, n_before_spectral=n1),
        )
    lens = CompoundLens()
    for surface in surfaces:
        lens.add(surface)
    sphere = matching[0]
    sphere_center = placement + rotation @ np.asarray(sphere["center_m"], np.float64)
    sphere_radius = float(sphere["radius_m"])
    if not (sphere_radius > 0 and np.isfinite(sphere_radius)):
        raise ValueError("placed achromat context radius must be positive")
    payload = lens.build_native_payload(origin_m=origin, axes_world=axes)
    return PlacedStudioLens(part, body, lens, tuple(origin), tuple(tuple(r) for r in axes),
                            tuple(sphere_center), sphere_radius, payload)


@dataclass(frozen=True)
class PlacedStudioPrism:
    part: str
    body: str
    vertices_m: tuple[tuple[float, float, float], ...]
    height_m: float
    origin_m: tuple[float, float, float]
    rotation: tuple[tuple[float, float, float], ...]
    context_center_m: tuple[float, float, float]
    context_radius_m: float
    payload_f32: np.ndarray

    def proxy_triangles_m(self) -> np.ndarray:
        """Eight planar trigger triangles from the declared three edges and height."""
        base = np.asarray(self.vertices_m, np.float64)
        top = base + (0., self.height_m, 0.)
        faces = []
        for i in range(3):
            j = (i + 1) % 3
            faces.extend(((base[i], base[j], top[j]),
                          (base[i], top[j], top[i])))
        faces.extend(((base[2], base[1], base[0]),
                      (top[0], top[1], top[2])))
        return np.asarray(self.origin_m) + np.asarray(faces) @ np.asarray(self.rotation).T

    def register_native_context(self, tracer, proxy_triangle_ids: Sequence[int]) -> tuple[int, int]:
        import _spectral_kernels as kernels

        ids = np.asarray(proxy_triangle_ids, np.int32).reshape(-1)
        if ids.size != 8 or len(set(ids.tolist())) != 8 or np.any(ids < 0):
            raise ValueError('one placed prism needs eight distinct planar proxy triangle IDs')
        group = tracer.register_tri_group(
            0, kernels.TRI_GROUP_SAMPLE_AREA, np.ascontiguousarray(ids),
            parametric_surface={
                'kind': kernels.TRI_PARAM_SURFACE_PARAMETRIC_PRISM,
                'payload_f32': self.payload_f32,
            },
        )
        context = tracer.add_scale_context(
            np.asarray(self.context_center_m, np.float64), self.context_radius_m,
            0, 1e-6, 1000, 1., 0.,
            kernels.SCALE_CONTEXT_KIND_PARAMETRIC_PRISM, self.payload_f32,
        )
        return int(group), int(context)


def placed_equilateral_prisms(
    elements: Sequence[Mapping[str, object]], wavelengths_um: Sequence[float],
) -> tuple[PlacedStudioPrism, ...]:
    """Lower canonical SF5 prism planes to a framed exact T2 prescription."""
    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    if not len(wavelengths) or not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
        raise ValueError('prism transport needs finite positive wavelength lanes')
    contexts = {(str(row['part']), str(row['body'])): row
                for row in elements if row['kind'] == 'context_spheres'}
    result = []
    for row in elements:
        if row['kind'] != 'optic' or row['declaration'].get('form') != 'equilateral-prism':
            continue
        part, body = str(row['part']), str(row['body'])
        optic = row['declaration']
        context = contexts.get((part, body))
        if context is None or context['frame'] != row['frame']:
            raise ValueError('placed prism lacks its matching geometric context frame')
        matching = [s for s in context['declaration']
                    if s.get('kind') == 'geometric' and s.get('role') == 'prism']
        if len(matching) != 1:
            raise ValueError('placed prism needs one geometric prism context')
        vertices = np.asarray(optic['vertices_m'], np.float64)
        height = float(optic['height_m'])
        side = float(optic['side_m'])
        axis = np.asarray(optic['axis'], np.float64)
        rotation = np.asarray(row['frame']['rotation'], np.float64)
        origin = np.asarray(row['frame']['origin_m'], np.float64)
        if (vertices.shape != (3, 3) or not np.all(np.isfinite(vertices))
                or not np.allclose(vertices[:, 1], 0., atol=1e-9)
                or not np.allclose(axis, [0., 1., 0.], atol=1e-9)
                or not np.allclose(np.linalg.norm(vertices[:, [0, 2]]
                    - np.roll(vertices[:, [0, 2]], -1, axis=0), axis=1), side, atol=1e-8)
                or not np.cross(vertices[1]-vertices[0], vertices[2]-vertices[0])[1] > 0
                or height <= 0 or side <= 0
                or rotation.shape != (3, 3) or origin.shape != (3,)
                or not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(origin))
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
            raise ValueError('placed equilateral prism has invalid planes or rigid frame')
        sphere = matching[0]
        center = origin + rotation @ np.asarray(sphere['center_m'], np.float64)
        radius = float(sphere['radius_m'])
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('placed prism context radius must be positive')
        indices = [glass(str(optic['glass'])).n(float(w)) for w in wavelengths]
        payload = np.asarray([
            14954., 1., float(len(wavelengths)), height,
            *vertices[:, [0, 2]].reshape(-1),
            *indices, *origin, *rotation[:, 0], *rotation[:, 1], *rotation[:, 2],
        ], np.float32)
        result.append(PlacedStudioPrism(
            part, body, tuple(tuple(v) for v in vertices), height,
            tuple(origin), tuple(tuple(r) for r in rotation), tuple(center), radius,
            np.ascontiguousarray(payload)))
    return tuple(result)


@dataclass(frozen=True)
class PlacedStudioAperture:
    part: str
    body: str
    aperture: object
    center_m: tuple[float, float, float]
    axis_world: tuple[float, float, float]
    context_center_m: tuple[float, float, float]
    context_radius_m: float


def placed_circular_apertures(
    elements: Sequence[Mapping[str, object]],
    catalogue: Mapping[str, Mapping[str, object]],
) -> tuple[PlacedStudioAperture, ...]:
    """Lower canonical meshed machine bores to live physical T4 materials."""
    from camera_software.physical_aperture import LivePhysicalAperture

    contexts = {(str(row['part']), str(row['body'])): row
                for row in elements if row['kind'] == 'context_spheres'}
    result = []
    for row in elements:
        if row['kind'] != 'apertures':
            continue
        part, body_id, key = str(row['part']), str(row['body']), str(row['catalogue'])
        entry = catalogue[key]
        bodies = entry['bodies']
        body_index = next((i for i, body in enumerate(bodies)
                           if body['identity'] == body_id), None)
        if body_index is None:
            raise ValueError(f'placed aperture body {body_id} is absent from {key}')
        body = bodies[body_index]
        if body.get('apertures') != row['declaration']:
            raise ValueError('placed aperture differs from the canonical machine body')
        context = contexts.get((part, body_id))
        if context is None or context['frame'] != row['frame']:
            raise ValueError('placed aperture lacks its matching context frame')
        frame = row['frame']
        rotation = np.asarray(frame['rotation'], np.float64)
        placement = np.asarray(frame['origin_m'], np.float64)
        triangle_owner = np.asarray(entry['triangles']['body'], np.int32)
        triangles = np.asarray(entry['triangles']['vertices_m'], np.float64).reshape(-1, 3, 3)
        body_vertices = triangles[triangle_owner == body_index].reshape(-1, 3)
        if not len(body_vertices):
            raise ValueError('physical aperture has no canonical material mesh')
        spheres = context['declaration']
        for index, aperture in enumerate(row['declaration']):
            if aperture.get('pattern') not in ('circle', 'iris'):
                raise ValueError('Studio T4 aperture requires a canonical circle or iris polygon')
            local_center = np.asarray(aperture['center_m'], np.float64)
            local_axis = np.asarray(aperture['axis'], np.float64)
            local_axis = local_axis / np.linalg.norm(local_axis)
            delta = body_vertices - local_center
            radial = delta - np.outer(delta @ local_axis, local_axis)
            assembly_radius = float(np.max(np.linalg.norm(radial, axis=1)))
            matching = [sphere for sphere in spheres
                        if sphere['kind'] == 'wave'
                        and np.allclose(sphere['center_m'], local_center, atol=1e-9)]
            if len(matching) != 1:
                raise ValueError('placed aperture needs one wave context at its opening')
            world_axis = rotation @ local_axis
            if aperture['pattern'] == 'iris':
                # The axis alone loses roll. Express the rotated local x direction
                # in the same transverse frame used by the mask and blade patches.
                local_x, _, _ = LivePhysicalAperture.frame(local_axis)
                ex, ey, _ = LivePhysicalAperture.frame(world_axis)
                placed_x = rotation @ local_x
                roll = math.atan2(placed_x @ ey, placed_x @ ex)
                physical = LivePhysicalAperture.iris(
                    f'{part}/{body_id}/{index}',
                    blade_count=int(aperture['blade_count']),
                    opening_radius_m=float(aperture['radius_m']),
                    assembly_radius_m=assembly_radius,
                    thickness_m=float(aperture['depth_m']),
                    rotation_rad=float(aperture['rotation_rad']) + roll,
                    material_name=str(body['material']),
                )
            else:
                physical = LivePhysicalAperture.circular_hole(
                    f'{part}/{body_id}/{index}',
                    opening_radius_m=float(aperture['radius_m']),
                    assembly_radius_m=assembly_radius,
                    thickness_m=float(aperture['depth_m']),
                    material_name=str(body['material']),
                )
            world_center = placement + rotation @ local_center
            sphere = matching[0]
            world_sphere = placement + rotation @ np.asarray(sphere['center_m'], np.float64)
            result.append(PlacedStudioAperture(
                part, body_id, physical, tuple(world_center), tuple(world_axis),
                tuple(world_sphere), float(sphere['radius_m']),
            ))
    return tuple(result)


def compile_aperture_rim_graph(
    apertures: Sequence[PlacedStudioAperture], *, lane_count: int,
    patch_radius_m: float, longitudinal_steps: int,
):
    """Compile every placed circular rim into the existing T4 wave graph."""
    from camera_software.optical_transport_graph import (
        OpticalTransportGraphSpec, compile_optical_graph,
        stop_rim_wave_regions, wave_context_nodes,
    )
    from camera_software.physical_aperture import LivePhysicalAperture

    if (not apertures or type(lane_count) is not int or lane_count < 1
            or not np.isfinite(patch_radius_m) or patch_radius_m <= 0
            or type(longitudinal_steps) is not int or longitudinal_steps < 1):
        raise ValueError('placed T4 rim graph needs apertures, lanes, patch and steps')
    from camera_software.optical_transport_graph import iris_edge_wave_regions
    from camera_software.physical_aperture import AperturePattern
    nodes, links, entries, products = [], [], [], []
    for item in apertures:
        center = np.asarray(item.center_m, np.float64)
        ex, ey, axis = LivePhysicalAperture.frame(item.axis_world)
        physical = item.aperture
        if physical.pattern is AperturePattern.IRIS_POLYGON:
            # Blade-edge patches, already in the world frame of the placed iris.
            edge = 2. * physical.opening_x_m * math.sin(math.pi / physical.element_count)
            for key, parameters in iris_edge_wave_regions(
                    physical.key, physical, center, axis,
                    patch_radius_m=min(patch_radius_m, edge * .25),
                    longitudinal_step_m=physical.thickness_m / longitudinal_steps,
                    longitudinal_steps=longitudinal_steps, edge_aligned=True):
                wave_nodes, wave_links = wave_context_nodes(key, lane_count, **parameters)
                nodes.extend(wave_nodes)
                links.extend(wave_links)
                entries.append(wave_nodes[0].key)
                products.append(wave_nodes[-1].key)
            continue
        regions = stop_rim_wave_regions(
            physical.key, 0., physical.opening_x_m, physical,
            patch_radius_m=min(patch_radius_m, physical.opening_x_m * .5),
            longitudinal_step_m=physical.thickness_m / longitudinal_steps,
            longitudinal_steps=longitudinal_steps, edge_aligned=True,
        )
        for key, local in regions:
            offset = np.asarray(local['center_m'], np.float64)
            parameters = dict(local)
            parameters['center_m'] = tuple(center + offset[0]*axis + offset[1]*ex + offset[2]*ey)
            parameters['axis'] = tuple(axis)
            parameters['aperture_center_m'] = tuple(center)
            tangent = np.asarray(local['aperture_frame_x'], np.float64)
            parameters['aperture_frame_x'] = tuple(tangent[0]*axis + tangent[1]*ex + tangent[2]*ey)
            wave_nodes, wave_links = wave_context_nodes(key, lane_count, **parameters)
            nodes.extend(wave_nodes)
            links.extend(wave_links)
            entries.append(wave_nodes[0].key)
            products.append(wave_nodes[-1].key)
    return compile_optical_graph(OpticalTransportGraphSpec(
        nodes=tuple(nodes), links=tuple(links),
        entry_keys=tuple(entries), product_keys=tuple(products),
    ))


def scene_with_lens_proxies(scene: tuple, lenses: Sequence[PlacedStudioLens | PlacedStudioPrism]) -> tuple:
    """Append declared T2 trigger faces without changing authored Studio triangles."""
    if not lenses:
        return scene
    if len(scene) != 8:
        raise ValueError("packed Studio scene must have eight fields")
    geom, shade, materials, triangles, contexts, context_map, bounds, sources = scene
    tri = np.asarray(triangles, np.float64)
    g = np.asarray(geom, np.float32)
    s = np.asarray(shade, np.float32)
    if (tri.ndim != 3 or tri.shape[1:] != (3, 3)
            or g.shape != (len(tri), 16) or s.shape != g.shape):
        raise ValueError("packed Studio scene geometry does not match lens proxy ABI")
    proxies = np.concatenate([lens.proxy_triangles_m() for lens in lenses])
    proxy_geom = np.zeros((len(proxies), 16), np.float32)
    proxy_shade = np.zeros_like(proxy_geom)
    normals = np.cross(proxies[:, 1] - proxies[:, 0],
                       proxies[:, 2] - proxies[:, 0])
    proxy_geom[:, 12:15] = normals / np.linalg.norm(normals, axis=1)[:, None]
    all_tri = np.concatenate((tri, proxies))
    lo, hi = (np.asarray(value, np.float32) for value in bounds)
    all_bounds = (np.minimum(lo, proxies.min(axis=(0, 1))),
                  np.maximum(hi, proxies.max(axis=(0, 1))))
    return (np.concatenate((g, proxy_geom)), np.concatenate((s, proxy_shade)),
            materials, all_tri, contexts, context_map, all_bounds, sources)


def placed_vector_back(
    elements: Sequence[Mapping[str, object]],
    catalogue: Mapping[str, Mapping[str, object]],
):
    """Bind one placed sensor declaration to its own meshed front face and port."""
    from camera_software.sensor_back import VectorBack

    sensors = [row for row in elements if row['kind'] == 'sensor']
    if not sensors:
        return None
    if len(sensors) != 1:
        raise ValueError('one Studio photograph supports one placed vector sensor card')
    row = sensors[0]
    part, body_id, key = str(row['part']), str(row['body']), str(row['catalogue'])
    entry = catalogue[key]
    bodies = entry['bodies']
    body_index = next((i for i, body in enumerate(bodies)
                       if body['identity'] == body_id), None)
    if body_index is None:
        raise ValueError(f'placed sensor body {body_id} is absent from {key}')
    body = bodies[body_index]
    declaration = row['declaration']
    if body.get('sensor') != declaration:
        raise ValueError('placed sensor differs from the canonical machine body')
    ports = [port for port in entry['ports']
             if port['part'] == body_id and port['port_role'] == 'sensor-face']
    if len(ports) != 1:
        raise ValueError('placed sensor needs one canonical sensor-face port')
    port = ports[0]
    normal = np.asarray(declaration['face_normal'], np.float64)
    tangent = np.asarray(declaration['tangent'], np.float64)
    center = np.asarray(port['position'], np.float64)
    if (normal.shape != (3,) or tangent.shape != (3,) or center.shape != (3,)
            or not np.all(np.isfinite([*normal, *tangent, *center]))
            or not np.isclose(np.linalg.norm(normal), 1., atol=1e-6)
            or not np.isclose(np.linalg.norm(tangent), 1., atol=1e-6)
            or not np.isclose(normal @ tangent, 0., atol=1e-6)
            or not np.allclose(port['direction'], normal, atol=1e-6)):
        raise ValueError('sensor face, axes and port disagree')
    bitangent = np.cross(normal, tangent)
    triangles = np.asarray(entry['triangles']['vertices_m'], np.float64).reshape(-1, 3, 3)
    owners = np.asarray(entry['triangles']['body'], np.int32)
    face = triangles[owners == body_index]
    if not len(face):
        raise ValueError('placed sensor has no canonical face mesh')
    edges = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
    aligned = (edges @ normal > 0) & np.all(
        np.abs((face - center) @ normal) < 1e-8, axis=1)
    front = face[aligned].reshape(-1, 3)
    if len(front) < 4:
        raise ValueError('sensor-face port is not on a meshed front face')
    offsets = front - center
    s, t = offsets @ tangent, offsets @ bitangent
    half = np.array([min(-s.min(), s.max()), min(-t.min(), t.max())])
    if (np.any(half <= 0) or not np.all(np.isfinite(half))
            or float(port['radius_m']) > float(half.min()) + 1e-8):
        raise ValueError('sensor-face port lies outside the meshed sensor region')
    frame = row['frame']
    rotation = np.asarray(frame['rotation'], np.float64)
    origin = np.asarray(frame['origin_m'], np.float64)
    if (rotation.shape != (3, 3) or origin.shape != (3,)
            or not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(origin))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError('placed sensor needs a rigid Studio frame')
    return part, VectorBack(origin + rotation @ center,
                            rotation @ normal, rotation @ tangent, half)
