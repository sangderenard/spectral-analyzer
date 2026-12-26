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
  painted_iris_6 / painted_iris_5 -- the Studio -> T4 route (studio_wave_route): a 532 nm laser
      quad lights a 0.3 mm iris whose blade edges and opening are painted wave regions (native
      T4 solves them); a white screen behind is a vector back.  The native calibration
      painted_iris (wave_t4_calibrations) in a Studio photograph.
"""
import copy

import numpy as np

SCENES = ("mirror", "virtual", "direct", "glass_facet", "glass_exact", "glass_open",
          "furnace", "recip_a", "recip_b", "superpose_both", "superpose_led", "superpose_laser",
          "prism_633", "prism_532", "prism_405", "prism_bk7_633", "prism_bk7_532", "prism_bk7_405",
          "prism_line_633", "prism_line_532", "prism_line_405", "newton_sf5", "newton_sf5_card", "newton_sf5_vector",
          "painted_iris_6", "painted_iris_5")

# Prism scenes: one laser line each, named emitter profiles (studio_named_emitters).
PRISM_LASERS = {"prism_633": "laser_633nm_HeNe", "prism_532": "laser_532nm_green", "prism_405": "laser_405nm_violet"}
PRISM_LASERS.update({k.replace("prism_", f"prism_{family}_"): v for family in ("bk7", "line")
                     for k, v in list(PRISM_LASERS.items())})
# BK7 knots for the canonical volume document: the glass catalog's Sellmeier law
# (camera_designer.optical_material, N-BK7), 31 knots over 380-750 nm (the Studio
# dispersion-knot range, material_db.DISPERSION_KNOT_RANGE_NM).
BK7_KNOTS_NM = tuple(float(x) for x in np.linspace(380.0, 750.0, 31))


def catalog_volume_document(key="BK7"):
    """A canonical n/k volume material (canonical_material_documents) carrying a glass
    catalog entry's dispersion (camera_designer.optical_material) as spectral bands; the
    Studio canonical-volume route projects it onto the transport grid plus the dispersion
    knots (material_db.build_mat_buf)."""
    from canonical_material_documents import MaterialDocument
    from .optical_material import MATERIAL_CATALOG
    glass, c = MATERIAL_CATALOG[key], 299792458.0
    name = "parity_" + key.lower().replace("-", "_")
    lines = [f"name: {name}", f"description: {key} dispersion, glass catalog Sellmeier",
             f"ior: {float(glass.n_at(0.5875618)):.6f}",
             "opacity: 0.0", "pbr:", "  albedo: [1.0, 1.0, 1.0]", "  roughness: 0.0", "  metallic: 0.0",
             "  transmission: 1.0", "spectral_bands:"]
    for nm in BK7_KNOTS_NM:
        f = c / (nm * 1e-9); half = c / ((nm - 6.0) * 1e-9) - f
        lines += [f"- center_hz: {f!r}", f"  bandwidth_hz: {half!r}", "  reflectance: 0.0",
                  "  transmittance: 1.0", f"  ior_real: {float(glass.n_at(nm / 1000)):.6f}", "  ior_imag: 0.0"]
    return MaterialDocument(name, "studio_parity_scenes", ("\n".join(lines) + "\n").encode())


def bk7_volume_document():
    return catalog_volume_document("BK7")


# White-light spectrum (Newton's experiment): a vertical line lamp behind a black-felt slit,
# an upright SF5 flint prism turned to minimum deviation at 550 nm, the dispersed fan on a
# white card standing on a black-felt table, a dim warm overhead fill.  World y is up; the
# table is y = 0.  Dispersion is in the table plane.
NEWTON = dict(
    glass="SF5", prism_side=0.1, prism_height=0.08, prism_turn_deg=27.0,
    lamp=dict(center=[-0.30, 0.04, 0.0], half_y=0.008, half_z=0.0002),
    slit=dict(x=-0.15, y=0.04, half_y=0.012, half_z=0.001, plate_half_y=0.3, plate_half_z=0.5),
    card=dict(distance=0.6, half_width=0.1, height=0.14, albedo=0.9),
    fill=dict(center=[0.1, 1.0, 0.2], half=0.2, profile="led_cool_white", share=0.025),
    # newton_sf5: the bench (prism in the foreground, the card beyond); newton_sf5_card: the
    # card face-on from off the beam, offsets (normal, tangent, up) from the card centre.
    eye=(-0.10, 0.20, -0.40), target=(0.24, 0.05, 0.36), fov=46.0,
    card_view=dict(offset=(0.30, 0.12, 0.05), fov=40.0))


def newton_prism_xz(turn_deg, side):
    """Equilateral triangle (x, z) vertices, turned about +y by turn_deg about its centroid at
    the origin (the orientation newton_spectrum_reference was designed with)."""
    h = side * np.sqrt(3) / 2
    p = np.array([[-side / 2, h / 3], [side / 2, h / 3], [0.0, -2 * h / 3]])
    t = np.radians(turn_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return p @ R.T


def upright_prism_tris(xz, y0, y1):
    """Prism with a vertical axis: triangle xz extruded over y0..y1, outward faces."""
    P = lambda q, y: np.array([q[0], y, q[1]])
    tris = [[P(xz[0], y0), P(xz[1], y0), P(xz[2], y0)], [P(xz[0], y1), P(xz[2], y1), P(xz[1], y1)]]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        tris += [[P(xz[a], y0), P(xz[b], y0), P(xz[b], y1)], [P(xz[a], y0), P(xz[b], y1), P(xz[a], y1)]]
    tris = np.asarray(tris, float); c = np.array([xz[:, 0].mean(), (y0 + y1) / 2, xz[:, 1].mean()])
    w = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    inward = np.einsum('ij,ij->i', w, tris.mean(1) - c) < 0
    tris[inward] = tris[inward][:, [0, 2, 1]]
    return tris


# The painted iris (Studio -> T4 route): painted_iris's iris (0.3 mm corner radius, assembly
# 0.2 mm beyond it, 2 um blades: the "several planes" form) centred on the origin, its axis +x
# (y up), lit by a laser quad 4 cm before it whose half-width keeps every ray, with the beam's
# divergence, on the assembly (its corners at 0.48 mm of the 0.5 mm assembly); the screen 10 cm
# behind spans +-0.46 rad, past the 150 mrad the far field is read within.
PAINTED_IRIS = dict(radius=0.3e-3, assembly_margin=0.2e-3, thickness=2e-6, axis=(1.0, 0.0, 0.0),
                    center=(0.0, 0.0, 0.0), laser_distance=0.04, laser_half=0.34e-3,
                    screen_distance=0.1, screen_half=0.05, laser="laser_532nm_green",
                    eye=(0.03, 0.02, 0.06), fov=45.0)


def painted_iris_aperture(blades, P=PAINTED_IRIS):
    from camera_software.physical_aperture import LivePhysicalAperture
    return LivePhysicalAperture.iris(f"studio.painted_iris{blades}", blade_count=int(blades),
                                     opening_radius_m=P["radius"], assembly_radius_m=P["radius"] + P["assembly_margin"],
                                     thickness_m=P["thickness"])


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
    elif name.startswith("prism"):   # prism_633 / prism_532 / prism_405 / prism_bk7_* / prism_line_*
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
        dispersive = name.startswith(("prism_bk7", "prism_line"))
        if name.startswith("prism_line"):
            # Continuous photons: each at its own wavelength inside its band's bin.
            cfg["caustic_photons"] = {"spectrum": "continuous"}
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
    elif name.startswith("newton_sf5"):
        N = NEWTON; felt = pbr_row(albedo=(.012, .012, .013))          # catalog black_felt
        # Subject: prism (material 0, tagged SF5 volume), black-felt table, white card.
        xz = newton_prism_xz(N["prism_turn_deg"], N["prism_side"])
        prism = upright_prism_tris(xz, 0.0, N["prism_height"])
        _group(prism, pbr_row(albedo=(1, 1, 1), rough=0., ior=1.67, opacity=0.), s_verts, s_ids, s_rows)
        cfg["boundary_media"] = {"version": 1, "ranges": [
            {"start": 0, "count": len(prism), "positive": -1, "negative": 0}]}
        cfg["material_authoring"] = {"version": 1, "records": [
            {"material": 0, "source": catalog_volume_document(N["glass"]).snapshot(), "overrides": []}]}
        cfg["canonical_volume_optics"] = {"version": 1, "source": "native_spectral_bands"}
        _group(quad((0.0, 0.0, 0.1), (0.9, 0, 0), (0, 0, -0.9)), felt, s_verts, s_ids, s_rows)
        exit_xz, u = newton_spectrum_reference(N)["central_exit"]
        card_c = np.array([exit_xz[0] + N["card"]["distance"] * u[0], N["card"]["height"] / 2,
                           exit_xz[1] + N["card"]["distance"] * u[1]])
        tangent = np.array([-u[1], 0.0, u[0]])          # tangent x up = -dir: the front faces the prism
        a = N["card"]["albedo"]
        _group(quad(card_c, tangent * N["card"]["half_width"], (0, N["card"]["height"] / 2, 0)),
               pbr_row(albedo=(a, a, a)), s_verts, s_ids, s_rows)
        # Fixtures: line lamp (0), fill panel (1), black-felt slit plate.
        L = N["lamp"]
        _group(quad(L["center"], (0, L["half_y"], 0), (0, 0, L["half_z"])), pbr_row(emit=30.), f_verts, f_ids, f_rows)
        emitters.append((0, "led_cool_white", 1.0))
        F = N["fill"]
        _group(quad(F["center"], (F["half"], 0, 0), (0, 0, F["half"])), pbr_row(emit=30.), f_verts, f_ids, f_rows)
        lamp_area, fill_area = 4 * L["half_y"] * L["half_z"], 4 * F["half"] ** 2
        emitters.append((1, F["profile"], F["share"] * lamp_area / fill_area))
        S = N["slit"]; X = S["x"]; hy, hz = S["plate_half_y"], S["plate_half_z"]
        top = S["y"] + S["half_y"]; bottom = S["y"] - S["half_y"]
        for c, qy, qz in (((X, (top + hy) / 2, 0.0), (hy - top) / 2, hz),          # above the slit
                          ((X, bottom / 2, 0.0), bottom / 2, hz),                    # below, down to the table
                          ((X, S["y"], (S["half_z"] + hz) / 2), S["half_y"], (hz - S["half_z"]) / 2),
                          ((X, S["y"], -(S["half_z"] + hz) / 2), S["half_y"], (hz - S["half_z"]) / 2)):
            _group(quad(c, (0, 0, -qz), (0, qy, 0)), felt, f_verts, f_ids, f_rows)
        geometry.update(newton=N, card=dict(center=card_c.tolist(), tangent=tangent.tolist(),
                                            normal=[float(-u[0]), 0.0, float(-u[1])], half_width=N["card"]["half_width"]),
                        beam_y=S["y"])
        eye, target, fov = N["eye"], N["target"], N["fov"]
        if name in ("newton_sf5_card", "newton_sf5_vector"):
            o = N["card_view"]["offset"]; nrm = np.array([-u[0], 0.0, -u[1]])
            eye = tuple(card_c + o[0] * nrm + o[1] * tangent + np.array([0, o[2], 0]))
            target, fov = tuple(card_c), N["card_view"]["fov"]
        cfg["max_bounces"] = 8
        cfg["caustic_photons"] = {"spectrum": "continuous", "rays": 262144, "radius_fraction": 0.0015}
        cfg["camera"]["resolution"] = 384
        if name == "newton_sf5_vector":
            # The card is a vector back's sensor (camera_software.sensor_back.VectorBack):
            # every photon arriving on its front face, with position, direction and wavelength.
            from camera_software.sensor_back import VectorBack
            cfg["vector_back"] = VectorBack(card_c, [-u[0], 0.0, -u[1]], tangent,
                                            (N["card"]["half_width"], N["card"]["height"] / 2)).mapping()
    elif name.startswith("painted_iris"):
        from camera_software.sensor_back import VectorBack
        P = PAINTED_IRIS; blades = int(name.rsplit("_", 1)[1])
        axis, centre = np.asarray(P["axis"], float), np.asarray(P["center"], float)
        if not np.allclose(axis, (1.0, 0.0, 0.0)):
            raise ValueError("the painted iris scene is authored along +x")
        iris = painted_iris_aperture(blades)
        # Subject: the iris solid (absorbing; the native solve holds the same triangles with the
        # blade's complex index) and the white screen.
        mesh_v, _mesh_n = iris.triangle_mesh(axis=axis, center_m=centre)
        _group(np.asarray(mesh_v, float).reshape(-1, 3, 3), pbr_row(albedo=(0, 0, 0)), s_verts, s_ids, s_rows)
        screen_c = centre + P["screen_distance"] * axis
        h = P["screen_half"]
        _group(quad(screen_c, (0, 0, h), (0, h, 0)), pbr_row(albedo=(.9, .9, .9)), s_verts, s_ids, s_rows)   # faces -x
        # Fixture: the laser quad, facing +x.
        laser_c = centre - P["laser_distance"] * axis; q = P["laser_half"]
        _group(quad(laser_c, (0, q, 0), (0, 0, q)), pbr_row(emit=30.), f_verts, f_ids, f_rows)
        emitters.append((0, P["laser"], 1.0))
        parameters = iris.graph_parameters()
        cfg["wave_route"] = {"version": 1, "crossing_capacity": 1 << 19, "apertures": [
            {"aperture": parameters, "center_m": centre.tolist(), "axis": axis.tolist()}]}
        # One photon per root: the coherent route traces every root once per population.
        cfg["caustic_photons"] = {"rays": 258048, "capacity": 1 << 22, "radius_fraction": 0.0015}
        cfg["vector_back"] = VectorBack(screen_c, -axis, (0.0, 0.0, 1.0), (h, h)).mapping()
        geometry.update(painted_iris=dict(aperture=parameters, blades=blades, center=centre.tolist(),
                                          axis=axis.tolist(), laser=P["laser"]),
                        screen=dict(center=screen_c.tolist(), normal=(-axis).tolist(), half=h))
        eye, target, fov = P["eye"], tuple(screen_c), P["fov"]
        cfg["max_bounces"] = 4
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


def newton_spectrum_reference(N=NEWTON, wavelengths_nm=None, elevation_rad=0.0):
    """Trace of a beam ray through the Newton prism: exit point (x, z) and direction for the
    550 nm ray ('central_exit'), and exit points / directions per wavelength.  The ray enters
    along +x at z = 0, raised by ``elevation_rad`` out of the x-z plane (0: the central ray).
    The prism is an upright extrusion, so a skew ray keeps its elevation on leaving, but its
    in-plane deviation grows (the curvature of a prism spectrograph's slit image).
    'direction' is the unit in-plane (x, z) direction; 'direction_3d' the full (x, y, z) one."""
    from .optical_material import MATERIAL_CATALOG
    glass = MATERIAL_CATALOG[N["glass"]]
    P = newton_prism_xz(N["prism_turn_deg"], N["prism_side"])

    def trace(nm):
        n = float(glass.n_at(nm / 1000)); o = np.array([-0.5, 0.0])
        d3 = np.array([np.cos(elevation_rad), np.sin(elevation_rad), 0.0]); inside = False
        for _ in range(2):
            d = d3[[0, 2]]; best = None
            for k in range(3):
                a, b = P[k], P[(k + 1) % 3]; e = b - a
                m = np.array([[d[0], -e[0]], [d[1], -e[1]]])
                if abs(np.linalg.det(m)) < 1e-15: continue
                t, w = np.linalg.solve(m, a - o)
                if t > 1e-9 and 0 <= w <= 1 and (best is None or t < best[0]): best = (t, a, b)
            t, a, b = best; p = o + t * d; e = b - a; nn = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            if nn @ (p - P.mean(0)) < 0: nn = -nn
            nf2, eta = (-nn, n) if inside else (nn, 1 / n)
            nf = np.array([nf2[0], 0.0, nf2[1]])
            ci = -d3 @ nf; s2 = eta * eta * (1 - ci * ci)
            if s2 > 1: raise ValueError("total internal reflection in the Newton prism")
            d3 = eta * d3 + (eta * ci - np.sqrt(1 - s2)) * nf; d3 /= np.linalg.norm(d3); o = p; inside = not inside
        return o, d3

    def planar(e):
        d = e[1][[0, 2]]
        return e[0], d / np.linalg.norm(d)

    grid = np.arange(380.0, 751.0, 1.0) if wavelengths_nm is None else np.asarray(wavelengths_nm, float)
    exits = [trace(nm) for nm in grid]
    return {"central_exit": planar(trace(550.0)), "wavelengths_nm": grid,
            "exit": np.array([e[0] for e in exits]), "direction": np.array([planar(e)[1] for e in exits]),
            "direction_3d": np.array([e[1] for e in exits])}
