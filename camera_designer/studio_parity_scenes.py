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

SCENES = ("mirror", "virtual", "direct", "glass_facet", "glass_exact", "glass_open")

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
    "checker": {"center_m": [0.0, 0.0, 0.3], "checks": 4, "normal_sign": -1, "width_m": 0.15},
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


def build(name, *, samples_per_output_pixel=256):
    if name not in SCENES:
        raise ValueError(f"unknown parity scene {name!r}; expected one of {SCENES}")
    cfg = copy.deepcopy(BASE)
    s_verts, s_ids, s_rows = [], [], []          # subject (world metres, scale 1)
    f_verts, f_ids, f_rows, emitters = [], [], [], []
    geometry = {"name": name}
    if name in ("mirror", "virtual", "direct"):
        _group(quad((0.2, 0.0, 0.0), (1.2, 0, 0), (0, 0, -1.0)), pbr_row(albedo=(.1, .1, .1)), s_verts, s_ids, s_rows)
        lamp = dict(center=[0.3, 0.4, 0.0], half=0.05, normal=[-1.0, 0.0, 0.0])
        _group(quad(lamp["center"], (0, 0, 0.05), (0, 0.05, 0)), pbr_row(emit=30.), f_verts, f_ids, f_rows)
        emitters.append(0)
        geometry.update(floor_y=0.0, lamp=lamp, mirror_x=-0.3,
                        image_lamp=dict(center=[-0.9, 0.4, 0.0], half=0.05, normal=[1.0, 0.0, 0.0]))
        if name == "mirror":
            _group(quad((-0.3, 0.4, 0.0), (0, 0, -0.5), (0, 0.4, 0)), pbr_row(albedo=(1, 1, 1), rough=0., metal=1.),
                   f_verts, f_ids, f_rows)
            geometry["mirror"] = dict(x=-0.3, y=[0.0, 0.8], z=[-0.5, 0.5], normal=[1.0, 0.0, 0.0])
        elif name == "virtual":
            _group(quad((-0.9, 0.4, 0.0), (0, 0, -0.05), (0, 0.05, 0)), pbr_row(emit=30.), f_verts, f_ids, f_rows)
            emitters.append(1)
        eye, target, fov = (1.1, 0.9, 0.9), (0.55, 0.0, 0.0), 50.0
        cfg["max_bounces"] = 2
    else:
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
        emitters.append(0)
        geometry.update(floor_y=0.0, lamp=lamp)
        eye, target, fov = (0.0, 0.3, 0.45), (0.0, 0.0, 0.0), 14.0
        cfg["max_bounces"] = 8          # L S S D needs depth beyond the default 2
    records = []
    for m in emitters:
        r = copy.deepcopy(LED_COOL_WHITE); r["material"] = m; records.append(r)
    cfg["fixtures"] = {"emitter_profiles": {"version": 1, "records": records}, "material_ids": f_ids,
                       "pbr": [x for r in f_rows for x in r], "vertices": [x for t in f_verts for x in t]}
    cfg["camera"].update(eye_m=list(eye), target_m=list(target), fov_degrees=fov,
                         focus_distance_m=float(np.linalg.norm(np.subtract(eye, target))))
    cfg["samples_per_output_pixel"] = int(samples_per_output_pixel)
    payload = {"vertices": np.asarray(s_verts, np.float32).reshape(-1, 3, 3),
               "material_ids": np.asarray(s_ids, np.int32), "pbr": np.asarray(s_rows, np.float32)}
    return cfg, payload, geometry
