"""A bare sensor: a declared mesh sensor as the Studio camera, with no lens in front of it.

Tracing from a bare sensor is diffuse scattering, not a pixel/thin-lens launch (owner,
2026-12-04): each sample is a point on the sensor's own triangles and a direction over its
surface; everything after the launch is the existing camera integrator (NEE, caustic photon
gather, forward field, media), unchanged.  The camera's thin-lens shot is a different launch,
so a sensor never reacts to it; a bare-sensor shot has no thin-lens camera, so the thin-lens
housing is not in its scene.

The sensor is a ``MeshBack`` of the multisensor declaration (camera_software.multisensor).  Its
image is a plenoptic mosaic: texel (u, v) of the declared bins is a macro-pixel of direction cells,

    x = u_cell * n_phi + phi_cell,    y = v_row * n_cos + cos_cell    (v_row 0 at v = 1)

so the camera's ordinary film accumulates the light field and its exposure is the texture.

* With ``direction`` bins [n_cos, n_phi]: a sample is uniform in solid angle within its cell
  over the whole sphere in the triangle frame (t, b, n), cos_theta = wi . n, phi = atan2(wi . b,
  wi . t), wi pointing toward where the light comes from -- MeshBack's own convention.  A cell
  holds the mean radiance arriving from it.
* Without them: one cell, the cosine-weighted front hemisphere (the diffuse sensor); a texel
  holds irradiance / pi.

Storage: no block of its own.  The triangle table rides in the camera pass's CompoundLensBuf
(binding 3), which only a compound lens reads (uUseManifold 2) and a bare sensor has none;
uUseManifold 3 selects this launch.  Payload (float32)::

    [0] MAGIC [1] triangles [2] n_u [3] n_v [4] n_cos [5] n_phi [6] direction declared [7] 0
    per triangle, 24 floats: v0 xyz, e1 xyz, e2 xyz, uv0, uv1, uv2, t xyz, b xyz, n xyz
"""
from __future__ import annotations

import json

import numpy as np

from camera_software.sensor_back import MeshBack

MAGIC = 14960.0
HEADER_FLOATS = 8
TRIANGLE_FLOATS = 24
MODE = 3                      # uUseManifold: 0 thin lens, 2 compound lens, 3 bare sensor

BARE_SENSOR_GLSL = r"""
// Bare sensor launch (studio_bare_sensor): a point on the declared triangles at this texel's
// (u, v) and a direction in this pixel's cell; lens_payload holds the triangle table.
bool studio_bare_sensor_ray(ivec2 px, inout uint rng, out vec3 ro, out vec3 rd) {
    ro = vec3(0.0); rd = vec3(0.0, 0.0, 1.0);
    if (abs(lens_payload[0] - 14960.0) > 0.5) return false;
    int count = int(lens_payload[1]);
    int n_u = int(lens_payload[2]), n_v = int(lens_payload[3]);
    int n_cos = int(lens_payload[4]), n_phi = int(lens_payload[5]);
    bool cells = lens_payload[6] > 0.5;
    int u_cell = px.x / n_phi, phi_cell = px.x - u_cell * n_phi;
    int v_row = px.y / n_cos, cos_cell = px.y - v_row * n_cos;
    if (u_cell >= n_u || v_row >= n_v) return false;
    vec2 uv = vec2((float(u_cell) + rand01(rng)) / float(n_u),
                   1.0 - (float(v_row) + rand01(rng)) / float(n_v));
    for (int i = 0; i < count; ++i) {
        int o = 8 + i * 24;
        vec2 a = vec2(lens_payload[o + 9], lens_payload[o + 10]);
        vec2 d1 = vec2(lens_payload[o + 11], lens_payload[o + 12]) - a;
        vec2 d2 = vec2(lens_payload[o + 13], lens_payload[o + 14]) - a;
        float det = d1.x * d2.y - d2.x * d1.y;
        if (abs(det) < 1e-20) continue;
        vec2 q = uv - a;
        float b1 = (q.x * d2.y - d2.x * q.y) / det, b2 = (d1.x * q.y - q.x * d1.y) / det;
        if (b1 < -1e-6 || b2 < -1e-6 || b1 + b2 > 1.0 + 1e-6) continue;
        vec3 v0 = vec3(lens_payload[o], lens_payload[o + 1], lens_payload[o + 2]);
        vec3 e1 = vec3(lens_payload[o + 3], lens_payload[o + 4], lens_payload[o + 5]);
        vec3 e2 = vec3(lens_payload[o + 6], lens_payload[o + 7], lens_payload[o + 8]);
        vec3 t = vec3(lens_payload[o + 15], lens_payload[o + 16], lens_payload[o + 17]);
        vec3 b = vec3(lens_payload[o + 18], lens_payload[o + 19], lens_payload[o + 20]);
        vec3 n = vec3(lens_payload[o + 21], lens_payload[o + 22], lens_payload[o + 23]);
        float cos_t, phi;
        if (cells) {
            cos_t = -1.0 + 2.0 * (float(cos_cell) + rand01(rng)) / float(n_cos);
            phi = -PI + 2.0 * PI * (float(phi_cell) + rand01(rng)) / float(n_phi);
        } else {
            cos_t = sqrt(1.0 - rand01(rng));            // cosine-weighted front hemisphere
            phi = 2.0 * PI * rand01(rng);
        }
        float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        rd = normalize(sin_t * cos(phi) * t + sin_t * sin(phi) * b + cos_t * n);
        ro = v0 + b1 * e1 + b2 * e2 + rd * 1e-5;
        return true;
    }
    return false;                                   // this (u, v) is outside the mesh's UVs
}
"""

_MAIN = "\nvoid main() {\n    ivec2 tile_xy = ivec2(gl_GlobalInvocationID.xy);"
_LAUNCH = "        if (uUseManifold == 2) {\n            compound_band = int("


def with_bare_sensor(shader: str) -> str:
    """Install the bare-sensor launch in the Studio camera pass (after the compound lens)."""
    if "studio_bare_sensor_ray" in shader:
        raise ValueError("bare sensor launch already installed")
    if "buffer CompoundLensBuf" not in shader:
        raise ValueError("bare sensor rides on the camera pass's CompoundLensBuf")
    for anchor in (_MAIN, _LAUNCH):
        if shader.count(anchor) != 1:
            raise ValueError("Studio sensor lost a bare sensor seam")
    shader = shader.replace(_MAIN, "\n" + BARE_SENSOR_GLSL + _MAIN, 1)
    return shader.replace(_LAUNCH, "        if (uUseManifold == 3) {\n"
                                   "            if (!studio_bare_sensor_ray(sensor_px, rng, ro, rd)) continue;\n"
                                   "        } else " + _LAUNCH.lstrip(), 1)


def layout(back: MeshBack) -> dict:
    """The mosaic: macro-pixels of direction cells over the (u, v) bins."""
    n_cos, n_phi = back.bins.get("direction", [1, 1])
    return {"version": 1, "n_u": back.bins["u"], "n_v": back.bins["v"], "n_cos": int(n_cos),
            "n_phi": int(n_phi), "direction": "direction" in back.bins,
            "width": back.bins["u"] * int(n_phi), "height": back.bins["v"] * int(n_cos)}


def payload(back: MeshBack) -> np.ndarray:
    """The triangle table of a bound MeshBack (float32, in CompoundLensBuf)."""
    if not isinstance(back, MeshBack):
        raise ValueError("a bare sensor is a MeshBack")
    for k in ("wavelength_nm", "path_m"):
        if k in back.bins:
            raise ValueError(f"a bare sensor's image holds (u, v) and direction only: no {k} bins")
    v0, e1, e2, frame = back.geometry()
    lay = layout(back)
    head = np.array([MAGIC, len(v0), lay["n_u"], lay["n_v"], lay["n_cos"], lay["n_phi"],
                     1.0 if lay["direction"] else 0.0, 0.0], np.float32)
    rows = np.concatenate([v0, e1, e2, back.uv.reshape(-1, 6), frame.reshape(-1, 9)], axis=1)
    return np.ascontiguousarray(np.concatenate([head, rows.astype(np.float32).reshape(-1)]))


def light_field(exposure, stats) -> np.ndarray:
    """(n_v, n_u, n_cos, n_phi, bands) from the shot's linear mosaic (h, w, bands) and its
    geometry stats (``geometry_stats['bare_sensor']``, a dict or the exposure's JSON)."""
    if isinstance(stats, (str, bytes, np.ndarray)):
        stats = json.loads(str(stats))
    lay = stats["bare_sensor"]["layout"]
    image = np.asarray(exposure)
    if image.shape[:2] != (lay["height"], lay["width"]):
        raise ValueError("exposure is not this bare sensor's mosaic")
    field = image.reshape(lay["n_v"], lay["n_cos"], lay["n_u"], lay["n_phi"], -1)
    return field.transpose(0, 2, 1, 3, 4)
