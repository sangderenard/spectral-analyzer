"""Closed-form transport parity scenes, authored as ordinary Studio photo jobs.

Each builder returns ``(config, payload, geometry)``: ``config`` and ``payload``
are exactly what ``marble_preview_worker`` reads (config.json, payload.npz);
``geometry`` names the analytic features a check needs (mirror plane, lamps,
sphere).  The floor (and the glass sphere, in world metres) is the subject mesh
at scale 1; lamps and the mirror are fixtures, as in the measured caustic runs
of 2026-12-03.  y is up; a triangle's front is (v1-v0) x (v2-v0).

Scenes:
  mirror / virtual / direct  -- a lamp, a dark floor and a flat mirror; virtual
      replaces the mirror by the lamp's mirror image, direct removes both.  The
      reflected caustic (mirror - direct) must equal the mirror reflectance times
      (virtual - direct) on the floor.
  glass_facet / glass_exact / glass_open -- a 5 cm n=1.5 glass sphere 2.5 cm above
      an 0.8 floor under a 4 cm lamp 1.6 m up (faceted mesh, exact sphere, none).
"""
import copy

import numpy as np

SCENES = ("mirror", "virtual", "direct", "glass_facet", "glass_exact", "glass_open",
          "furnace", "recip_a", "recip_b", "superpose_both", "superpose_led", "superpose_laser",
          "prism_633", "prism_532", "prism_405", "prism_bk7_633", "prism_bk7_532", "prism_bk7_405")

# Prism scenes: one laser line each, named emitter profiles (studio_named_emitters).
PRISM_LASERS = {"prism_633": "laser_633nm_HeNe", "prism_532": "laser_532nm_green", "prism_405": "laser_405nm_violet"}
PRISM_LASERS.update({k.replace("prism_", "prism_bk7_"): v for k, v in list(PRISM_LASERS.items())})
# BK7 knots for the canonical volume document: the glass catalog's Sellmeier law
# (camera_designer.optical_material, N-BK7), 400-700 nm every 10 nm.
BK7_KNOTS_NM = tuple(range(400, 701, 10))


def bk7_volume_document():
    """A canonical n/k volume material (canonical_material_documents) carrying N-BK7's
    dispersion as spectral bands; the Studio canonical-volume route projects it onto the
    transport grid (material_db.build_mat_buf)."""
    from canonical_material_documents import MaterialDocument
    from .optical_material import MATERIAL_CATALOG
    bk7, c = MATERIAL_CATALOG["BK7"], 299792458.0
    lines = ["name: parity_bk7", "description: N-BK7 dispersion, glass catalog Sellmeier", "ior: 1.5168",
             "opacity: 0.0", "pbr:", "  albedo: [1.0, 1.0, 1.0]", "  roughness: 0.0", "  metallic: 0.0",
             "  transmission: 1.0", "spectral_bands:"]
    for nm in BK7_KNOTS_NM:
        f = c / (nm * 1e-9); half = c / ((nm - 5) * 1e-9) - f
        lines += [f"- center_hz: {f!r}", f"  bandwidth_hz: {half!r}", "  reflectance: 0.0",
                  "  transmittance: 1.0", f"  ior_real: {float(bk7.n_at(nm / 1000)):.6f}", "  ior_imag: 0.0"]
    return MaterialDocument("parity_bk7", "studio_parity_scenes", ("\n".join(lines) + "\n").encode())

LED_COOL_WHITE = {"filter": [1.0, 1.0, 1.0], "gain": 1.0, "profile": "led_cool_white",
                  "revision": "25ec75b6cde0b87163676676daaef4c8b0f7648df99f6520a4b1ce6b0d64066e"}

# The b1 rig fields the 2026-12-03 caustic runs carried (camera intrinsics are
# re-aimed per scene below; the remaining lens fields are the rig's).
BASE = {
    "boundary_transport": "studio-region-media-v1",
    "camera": {"aperture_blades": 0, "aperture_radius_m": 0.0005, "aperture_rotation_radians": 0.0,
               "back_reference_fov_degrees": 51.42857142857143, "film_irradiance_ratio": 0.008482500058310898,
               "focal_length_m": 0.02491825675886804, "image_distance_m": 0.03848956442671558,
               "lens_magnification": 0.5446331097386141, "lens_tilt": [0.0, 0.0], "optical_mode": "analytical",
               "resolution": 256, "tilt_shift": [0.0, 0.0], "working_f_number": 9.622391106678895},
    "camera_focus_semantics": "axial-planar-focus-min-1mm-v1",
    "camera_geometry_version": "native-housing-behind-thin-lens-v1",
    "camera_visible": False,
    "exposure_seconds": 3600.0, "exposure_substeps": 216000,
    "film_response": {"centers_nm": [650.0, 550.0, 450.0], "sigmas_oct": [0.06, 0.06, 0.06], "version": 1},
    "gamma": 1.0,
    "lights": [{"dir": [-0.14, -0.1, 0.13], "filter_rgb": None, "label": "preview-stage",
                "pos": [0.14, 0.1, 0.17], "power": 1.0, "shape": "bare"}],
    "orbit_frames": 1, "output_color_profile": "marble-fixed3-cie1931-d65-v1",
    "transport": "fixed:3", "triangle_budget": 1000000,
    "bounce_mode": "manual", "sphere_coverage": "mesh", "scale_m": 1.0, "object_center_m": [0.0, 0.0, 0.0],
}


def quad(c, u, v):
    c, u, v = (np.asarray(x, float) for x in (c, u, v))
    a, b, cc, d = c - u - v, c + u - v, c + u + v, c - u + v
    return [[a, b, cc], [a, cc, d]]


def uv_sphere(c, r, n):
    """Closed UV sphere, outward front faces."""
    c = np.asarray(c, float); tris = []
    th = np.linspace(0, np.pi, n + 1); ph = np.linspace(0, 2 * np.pi, 2 * n + 1)
    P = lambda t, p: c + r * np.array([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)])
    for i in range(n):
        for j in range(2 * n):
            a, b, cc, d = P(th[i], ph[j]), P(th[i + 1], ph[j]), P(th[i + 1], ph[j + 1]), P(th[i], ph[j + 1])
            if i > 0: tris.append([a, d, b])
            if i < n - 1: tris.append([b, d, cc])
    tris = np.asarray(tris, float)
    w = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    inward = np.einsum('ij,ij->i', w, tris[:, 0] - c) < 0
    tris[inward] = tris[inward][:, [0, 2, 1]]
    return tris


def pbr_row(albedo=(.8, .8, .8), rough=1., metal=0., trans=0., ior=1.5, opacity=1., emit=0.):
    return [*albedo, rough, metal, trans, ior, opacity, emit, emit, emit, 0, 0, 0, 0, 0]


def _group(tris, row, verts, ids, rows):
    ids += [len(rows)] * len(tris); rows.append(row)
    verts += [np.asarray(t, float).ravel().tolist() for t in tris]


def box_inward(half):
    """Closed cube of side 2*half centred at the origin, front faces pointing inward."""
    h = float(half); tris = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            c = np.zeros(3); c[axis] = sign * h
            u = np.zeros(3); u[(axis + 1) % 3] = h
            v = np.zeros(3); v[(axis + 2) % 3] = h
            if sign > 0:                      # u x v points +axis: flip to face -axis (inward)
                u, v = v, u
            tris += quad(c, u, v)
    return tris


def prism_tris(apex_xy, side, half_z):
    """Equilateral prism, axis along z, apex up, outward faces."""
    ax, ay = apex_xy; h = side * np.sqrt(3) / 2
    p = [np.array([ax - side / 2, ay - h]), np.array([ax + side / 2, ay - h]), np.array([ax, ay])]
    P = lambda q, z: np.array([q[0], q[1], z])
    tris = [[P(p[0], -half_z), P(p[2], -half_z), P(p[1], -half_z)],      # z- cap
            [P(p[0], half_z), P(p[1], half_z), P(p[2], half_z)]]         # z+ cap
    for a, b in ((0, 1), (1, 2), (2, 0)):
        tris += [[P(p[a], -half_z), P(p[b], -half_z), P(p[b], half_z)], [P(p[a], -half_z), P(p[b], half_z), P(p[a], half_z)]]
    tris = np.asarray(tris, float); c = np.array([ax, ay - h / 3, 0.0])
    w = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    inward = np.einsum('ij,ij->i', w, tris.mean(1) - c) < 0
    tris[inward] = tris[inward][:, [0, 2, 1]]
    return tris, [p[0].tolist(), p[1].tolist(), p[2].tolist()]


def build(name, *, samples_per_output_pixel=256):
    if name not in SCENES:
        raise ValueError(f"unknown parity scene {name!r}; expected one of {SCENES}")
    cfg = copy.deepcopy(BASE)
    s_verts, s_ids, s_rows = [], [], []          # subject (world metres, scale 1)
    f_verts, f_ids, f_rows, emitters = [], [], [], []   # emitters: (fixture material, profile, gain)
    geometry = {"name": name}
    LED = "led_cool_white"
    if name in ("mirror", "virtual", "direct"):
        _group(quad((0.2, 0.0, 0.0), (1.2, 0, 0), (0, 0, -1.0)), pbr_row(albedo=(.1, .1, .1)), s_verts, s_ids, s_rows)
        lamp = dict(center=[0.3, 0.4, 0.0], half=0.05, normal=[-1.0, 0.0, 0.0])
        _group(quad(lamp["center"], (0, 0, 0.05), (0, 0.05, 0)), pbr_row(emit=30.), f_verts, f_ids, f_rows)
        emitters.append((0, LED, 1.0))
        geometry.update(floor_y=0.0, lamp=lamp, mirror_x=-0.3,
                        image_lamp=dict(center=[-0.9, 0.4, 0.0], half=0.05, normal=[1.0, 0.0, 0.0]))
        if name == "mirror":
            _group(quad((-0.3, 0.4, 0.0), (0, 0, -0.5), (0, 0.4, 0)), pbr_row(albedo=(1, 1, 1), rough=0., metal=1.),
                   f_verts, f_ids, f_rows)
            geometry["mirror"] = dict(x=-0.3, y=[0.0, 0.8], z=[-0.5, 0.5], normal=[1.0, 0.0, 0.0])
        elif name == "virtual":
            _group(quad((-0.9, 0.4, 0.0), (0, 0, -0.05), (0, 0.05, 0)), pbr_row(emit=30.), f_verts, f_ids, f_rows)
            emitters.append((1, LED, 1.0))
        eye, target, fov = (1.1, 0.9, 0.9), (0.55, 0.0, 0.0), 50.0
        cfg["max_bounces"] = 2
    elif name.startswith("glass") or name.startswith("superpose"):
        R, center = 0.05, [0.0, 0.075, 0.0]
        _group(quad((0.0, 0.0, 0.0), (0.6, 0, 0), (0, 0, -0.6)), pbr_row(), s_verts, s_ids, s_rows)
        if name != "glass_open":
            start = len(s_ids)
            sphere = uv_sphere(center, R, 64)
            _group(sphere, pbr_row(albedo=(1, 1, 1), rough=0., ior=1.5, opacity=0.), s_verts, s_ids, s_rows)
            geometry["sphere"] = dict(center=center, radius=R, ior=1.5)
            if name == "glass_exact":
                cfg["sphere_coverage"] = "exact"
                cfg["analytic_spheres"] = {"version": 1, "spheres": [
                    {"start": start, "count": len(sphere), "center": center, "radius": R}]}
        lamp = dict(center=[0.0, 1.6, 0.0], half=0.04, normal=[0.0, -1.0, 0.0])
        _group(quad(lamp["center"], (0.04, 0, 0), (0, 0, 0.04)), pbr_row(emit=30.), f_verts, f_ids, f_rows)
        emitters.append((0, LED, 0.0 if name == "superpose_laser" else 1.0))
        geometry.update(floor_y=0.0, lamp=lamp)
        if name.startswith("superpose"):
            # A second lamp, the 532 nm laser line, off to the side: its caustic lands elsewhere.
            laser = dict(center=[0.35, 1.2, 0.0], half=0.04, normal=[0.0, -1.0, 0.0])
            _group(quad(laser["center"], (0.04, 0, 0), (0, 0, 0.04)), pbr_row(emit=30.), f_verts, f_ids, f_rows)
            emitters.append((1, "laser_532nm_green", 0.0 if name == "superpose_led" else 1.0))
            geometry["laser"] = laser
        eye, target, fov = (0.0, 0.3, 0.45), (0.0, 0.0, 0.0), 14.0 if name.startswith("glass") else 30.0
        cfg["max_bounces"] = 8          # L S S D needs depth beyond the default 2
    elif name == "furnace":
        # A closed box whose inner walls emit uniformly and reflect nothing.  Inside it a lossless
        # glass sphere must vanish, an albedo-a diffuse sphere must read a*L, a mirror its reflectance.
        _group(sphere_tris := uv_sphere((-0.12, 0.0, 0.0), 0.06, 48),
               pbr_row(albedo=(1, 1, 1), rough=0., ior=1.5, opacity=0.), s_verts, s_ids, s_rows)
        _group(uv_sphere((0.12, 0.0, 0.0), 0.06, 48), pbr_row(albedo=(.5, .5, .5)), s_verts, s_ids, s_rows)
        _group(box_inward(0.5), pbr_row(albedo=(0, 0, 0), emit=30.), f_verts, f_ids, f_rows)
        emitters.append((0, LED, 1.0))
        _group(quad((0.0, 0.14, -0.1), (0.05, 0, 0), (0, 0.05, 0)), pbr_row(albedo=(1, 1, 1), rough=0., metal=1.),
               f_verts, f_ids, f_rows)
        geometry.update(box_half=0.5, glass=dict(center=[-0.12, 0.0, 0.0], radius=0.06),
                        diffuse=dict(center=[0.12, 0.0, 0.0], radius=0.06, albedo=0.5),
                        mirror=dict(center=[0.0, 0.14, -0.1], half=0.05, normal=[0.0, 0.0, 1.0]))
        eye, target, fov = (0.0, 0.02, 0.4), (0.0, 0.02, 0.0), 50.0
        cfg["max_bounces"] = 8
    elif name in ("recip_a", "recip_b"):
        # Two coplanar patches (both facing -x, so they never see each other) exchange light only
        # through a flat mirror.  Swapping which one emits must swap the received power exactly.
        A = dict(center=[0.2, 0.2, -0.12], half=0.04); B = dict(center=[0.2, 0.2, 0.12], half=0.08)
        for patch, lit in ((A, name == "recip_a"), (B, name == "recip_b")):
            h = patch["half"]
            _group(quad(patch["center"], (0, 0, -h), (0, h, 0)),
                   pbr_row(albedo=(0, 0, 0), emit=30.) if lit else pbr_row(albedo=(.8, .8, .8)), f_verts, f_ids, f_rows)
        emitters.append((0 if name == "recip_a" else 1, LED, 1.0))
        _group(quad((-0.3, 0.2, 0.0), (0, 0, -0.4), (0, 0.3, 0)), pbr_row(albedo=(1, 1, 1), rough=0., metal=1.),
               f_verts, f_ids, f_rows)
        geometry.update(patch_x=0.2, A=A, B=B, mirror_x=-0.3, receiver="B" if name == "recip_a" else "A")
        # A small dark subject far below keeps the subject mesh non-empty without entering any path.
        _group(quad((0.0, -5.0, 0.0), (0.01, 0, 0), (0, 0, -0.01)), pbr_row(albedo=(0, 0, 0)), s_verts, s_ids, s_rows)
        eye, target, fov = (-0.15, 0.45, 0.0), (0.2, 0.2, 0.0), 60.0
        cfg["max_bounces"] = 4
    else:   # prism_633 / prism_532 / prism_405
        # A small laser-line lamp behind a black-felt slit; the beam crosses an equilateral prism
        # (n = 1.5 authored) and lands on a white floor.  The spot's floor position per line is
        # the dispersion receipt.
        lamp = dict(center=[-0.5, 0.3, 0.0], half=0.004, normal=[1.0, 0.0, 0.0])
        _group(quad(lamp["center"], (0, 0.004, 0), (0, 0, 0.004)), pbr_row(emit=30.), f_verts, f_ids, f_rows)
        emitters.append((0, PRISM_LASERS[name], 1.0))
        slit = dict(x=-0.3, y=0.3, half_y=0.008, half_z=0.03)
        felt = pbr_row(albedo=(.012, .012, .013))          # catalog black_felt
        X, big = slit["x"], 0.4
        for c, hy, hz in (((X, slit["y"] + slit["half_y"] + big / 2, 0.0), big / 2, big),
                          ((X, slit["y"] - slit["half_y"] - big / 2, 0.0), big / 2, big),
                          ((X, slit["y"], slit["half_z"] + big / 2), slit["half_y"], big / 2),
                          ((X, slit["y"], -slit["half_z"] - big / 2), slit["half_y"], big / 2)):
            _group(quad(c, (0, 0, -hz), (0, hy, 0)), felt, f_verts, f_ids, f_rows)   # faces -x, toward the lamp
        prism, corners = prism_tris((-0.14, 0.3239), 0.12, 0.06)
        _group(prism, pbr_row(albedo=(1, 1, 1), rough=0., ior=1.5, opacity=0.), s_verts, s_ids, s_rows)
        dispersive = name.startswith("prism_bk7")
        if dispersive:
            # The same prism as a tagged boundary (outside air, inside material 0) whose index
            # comes from N-BK7 per transport band: the discrete-dispersion route.
            cfg["boundary_media"] = {"version": 1, "ranges": [
                {"start": 0, "count": len(prism), "positive": -1, "negative": 0}]}
            cfg["material_authoring"] = {"version": 1, "records": [
                {"material": 0, "source": bk7_volume_document().snapshot(), "overrides": []}]}
            cfg["canonical_volume_optics"] = {"version": 1, "source": "native_spectral_bands"}
        _group(quad((0.4, -0.3, 0.0), (0.7, 0, 0), (0, 0, -0.4)), pbr_row(), s_verts, s_ids, s_rows)
        geometry.update(lamp=lamp, slit=slit, prism=dict(corners_xy=corners, half_z=0.06, ior=1.5,
                                                         dispersion="N-BK7" if dispersive else None),
                        floor_y=-0.3, line_nm=float(PRISM_LASERS[name].split("_")[1][:-2]))
        eye, target, fov = (0.3, 0.6, 0.7), (0.3, -0.3, 0.0), 45.0
        cfg["max_bounces"] = 8
    records = []
    for m, profile, gain in emitters:
        r = copy.deepcopy(LED_COOL_WHITE); r.update(material=m, profile=profile, gain=gain)
        if profile != LED_COOL_WHITE["profile"]:
            from .studio_named_emitters import named_emitter
            r["revision"] = named_emitter(profile)[0]["revision"]
        records.append(r)
    cfg["fixtures"] = {"emitter_profiles": {"version": 1, "records": records}, "material_ids": f_ids,
                       "pbr": [x for r in f_rows for x in r], "vertices": [x for t in f_verts for x in t]}
    cfg["camera"].update(eye_m=list(eye), target_m=list(target), fov_degrees=fov,
                         focus_distance_m=float(np.linalg.norm(np.subtract(eye, target))))
    cfg["samples_per_output_pixel"] = int(samples_per_output_pixel)
    payload = {"vertices": np.asarray(s_verts, np.float32).reshape(-1, 3, 3),
               "material_ids": np.asarray(s_ids, np.int32), "pbr": np.asarray(s_rows, np.float32)}
    return cfg, payload, geometry
