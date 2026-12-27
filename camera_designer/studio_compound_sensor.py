"""Exact compound camera launch for the existing Studio sensor integrator.

The input is CompoundLens.build_gpu_payload(), the same 14949 spectral conic
contract consumed by native T2 and ray_refine.comp.glsl.  The resulting ray
starts beyond the front glass, so the scene integrator owns every later hit.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=4)
def _base_lens(wavelengths: tuple[float, ...]):
    from thick_lens_focus_lab import (
        SceneConfig, FreeFrequencySidecar, _compound_lens_from_scene,
    )

    sidecar = FreeFrequencySidecar.from_prepared(np.asarray(wavelengths) * 1000.0)
    return _compound_lens_from_scene(SceneConfig(), sidecar)


@lru_cache(maxsize=32)
def _manifest_lens(wavelengths: tuple[float, ...], zoom: float, glass: str):
    """Use the original six-by-six camera manifest and optical-design solve."""
    from dataclasses import replace
    from camera_designer.camera_preset import GLASS_CATALOG
    from camera_software.camera_manifest import default_camera_manifest
    from camera_software.camera_preparation import apply_camera_manifest_to_lab_scene
    from thick_lens_focus_lab import (
        SceneConfig, FreeFrequencySidecar, _scene_lenses, _compound_lens_from_stack,
    )

    material = GLASS_CATALOG[glass]
    manifest = default_camera_manifest()
    manifest["lens"].update(zoom=zoom, glass=glass, default_ior=float(material.n_d))
    scene = SceneConfig()
    apply_camera_manifest_to_lab_scene(scene, manifest)
    scene.focus_distance_m = 1.0  # Keep the original validated group solve.
    stack = _scene_lenses(scene)
    if len(stack) != 4 or getattr(scene, "_exact_fixed_back_design_id", None) != id(scene.optical_design):
        raise ValueError("the original four-group design did not solve this zoom/material")
    stack = [replace(group, glass=glass) for group in stack]
    sidecar = FreeFrequencySidecar.from_prepared(np.asarray(wavelengths) * 1000.0)
    return _compound_lens_from_stack(stack, scene.iris_aperture, sidecar)


def _film_camera(lens, wavelengths: np.ndarray, distance: float,
                 aperture_radius_m: float) -> dict:
    front = min(element.x_pos for element in lens.elements)
    front_x = -0.06
    for element in lens.elements:
        element.x_pos += front_x - front
    stops = [element for element in lens.elements if hasattr(element, "r_clear")]
    if len(stops) != 1:
        raise ValueError("the optical train must have one physical stop")
    stop = stops[0]
    requested_radius = float(aperture_radius_m)
    if not np.isfinite(requested_radius) or requested_radius <= 0.0:
        raise ValueError("compound aperture radius must be positive")
    stop.r_clear = min(stop.r_clear, requested_radius)

    # A paraxial scene ray through the exact surfaces lands at the film gate.
    origin = np.asarray([front_x - distance, 0.0, 0.0], np.float64)
    direction = np.asarray([distance, 0.001, 0.0], np.float64)
    traced = lens.trace(origin, direction)
    if traced.reason.name != "PASSED" or abs(traced.direction[1]) < 1e-8:
        raise ValueError("the compound camera cannot focus this distance")
    film_x = float(traced.origin[0] - traced.origin[1] *
                   traced.direction[0] / traced.direction[1])
    if film_x <= max(element.x_pos for element in lens.elements):
        raise ValueError("compound film plane intersects the optical train")
    payload = np.ascontiguousarray(lens.build_gpu_payload(), np.float32)
    if payload[0] != np.float32(14949) or int(payload[5]) != wavelengths.size:
        raise ValueError("compound lens payload disagrees with the sensor bands")
    return dict(payload=payload, film_x=film_x, front_x=front_x,
                stop_x=float(stop.x_pos), stop_radius=float(stop.r_clear),
                film_width=0.0336, focal_length_m=float(lens.f_eff),
                focus_distance_m=distance)


def prescription_camera(wavelengths_um, focus_distance_m: float,
                        aperture_radius_m: float, prescription: dict, film_width_m: float = .0336) -> dict:
    """Load a refractive prescription into the existing spectral film camera."""
    from camera_designer.compound_optics import ConicSurface
    from camera_designer.lens_prescription import Prescription

    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    distance = float(focus_distance_m)
    if wavelengths.size != 3 or not np.all(np.isfinite(wavelengths) & (wavelengths > 0)):
        raise ValueError("the Studio compound camera requires fixed:3 wavelength lanes")
    if not np.isfinite(distance) or distance < .10:
        raise ValueError("compound focus distance must be at least 0.10 m")

    optic = Prescription.from_dict(prescription)
    if len(optic.surfaces) > 24 or any(
            surface.mirror or surface.obscuration or surface.semi_diameter <= 0
            or not np.isfinite(surface.semi_diameter) or surface.thickness <= 0
            for surface in optic.surfaces):
        raise ValueError("Studio requires a clear, sequential refractive prescription of at most 24 surfaces")
    lens = optic.compound_lens()
    previous = np.ones(wavelengths.size)
    for i, element in enumerate(lens.elements):
        if isinstance(element, ConicSurface):
            current = np.array([optic.index_after(i, wave) for wave in wavelengths])
            element.n_before_spectral = previous
            element.n_after_spectral = current
            previous = current

    result = _film_camera(lens, wavelengths, distance, aperture_radius_m)
    film_width = float(film_width_m)
    scene_half_angle = np.arctan(film_width / (np.sqrt(2) * lens.f_eff))
    if not np.isfinite(film_width) or film_width <= 0 or scene_half_angle > optic.field_half_angle_rad:
        raise ValueError("film gate exceeds the field of the prescription")
    result.update(source=optic.key, film_width=film_width,
                  f_number=float(lens.f_eff / (2 * lens.entrance_pupil[1])))
    return result

def manifest_four_group_camera(wavelengths_um, focus_distance_m: float,
                               aperture_radius_m: float, zoom: float,
                               glass: str = "BK7") -> dict:
    """Original manifest zoom/group geometry and named glass dispersion."""
    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    if wavelengths.size != 3 or not np.all(np.isfinite(wavelengths)):
        raise ValueError("the Studio compound camera requires fixed:3 wavelength lanes")
    distance = float(focus_distance_m)
    if not np.isfinite(distance) or distance < .10:
        raise ValueError("compound focus distance must be at least 0.10 m")
    zoom = float(zoom)
    if not np.isfinite(zoom) or not .5 <= zoom <= 1.0:
        raise ValueError("validated original four-group zoom is 0.5–1.0")
    if glass not in ("BK7", "SiO2"):
        raise ValueError("the original Studio glass must be BK7 or SiO2")
    lens = deepcopy(_manifest_lens(tuple(float(w) for w in wavelengths), zoom, glass))
    result = _film_camera(lens, wavelengths, distance, aperture_radius_m)
    result.update(source="camera_software.camera_manifest", zoom=zoom, glass=glass)
    return result


def four_group_camera(wavelengths_um, focus_distance_m: float,
                      aperture_radius_m: float,
                      focal_length_m: float = 0.0493781064) -> dict:
    """Scale the repository's solved positive-power optical train to the chosen focal length.

    Focusing intersects a near-axis real ray from the selected scene distance
    with the film plane.  This moves the film every frame; it does not alter the
    authored conics or replace them with a thin-lens focus formula.
    """
    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    if wavelengths.size != 3 or not np.all(np.isfinite(wavelengths)):
        raise ValueError("the Studio compound camera requires fixed:3 wavelength lanes")
    distance = float(focus_distance_m)
    if not np.isfinite(distance) or distance < 0.10:
        raise ValueError("compound focus distance must be at least 0.10 m")
    target_focal = float(focal_length_m)
    if not np.isfinite(target_focal) or not 0.035 <= target_focal <= 0.085:
        raise ValueError("compound focal length must be 35–85 mm")
    lens = deepcopy(_base_lens(tuple(float(w) for w in wavelengths)))
    front = min(element.x_pos for element in lens.elements)
    scale = target_focal / float(lens.f_eff)
    for element in lens.elements:
        element.x_pos = front + (element.x_pos - front) * scale
        for field in ("R_curvature", "aperture_r", "r_clear"):
            if hasattr(element, field):
                setattr(element, field, float(getattr(element, field)) * scale)
    return _film_camera(lens, wavelengths, distance, aperture_radius_m)


COMPOUND_SENSOR_GLSL = r"""
// Same PLENS 14949 conic/stop table and reverse face order as native T2.
// Local -X points into the scene. The Studio camera eye is the front vertex.
bool studio_compound_exit(float pu, float pv, int band, inout uint rng,
                          out vec3 world_origin, out vec3 world_dir,
                          out float transmission) {
    int count = int(lens_payload[1]);
    if (abs(lens_payload[0] - 14949.0) > 0.5 || count < 1 || count > 24)
        return false;
    int spectral_count = int(lens_payload[5]);
    int spectral_offset = int(lens_payload[6]);
    int spectral_stride = int(lens_payload[7]);
    if (band < 0 || band >= spectral_count || spectral_stride < 2 * spectral_count)
        return false;

    // The 33.6 mm film width; aspect sets the corresponding film height.
    vec3 p = vec3(uCompoundFilmX,
                 -(pu - 0.5 + 0.5*uTiltShift.x) * uCompoundFilmWidth,
                 -(0.5 - pv + 0.5*uTiltShift.y) * uCompoundFilmWidth / uCamAspect);
    float a = 6.28318530718 * rand01(rng);
    float r = uCompoundStopRadius * sqrt(rand01(rng));
    vec3 pupil = vec3(uCompoundStopX, r * cos(a), r * sin(a));
    vec3 d = normalize(pupil - p);
    transmission = 1.0;

    for (int si = 0; si < count; ++si) {
        int s = count - 1 - si;
        int base = 8 + 8 * s;
        float vertex = lens_payload[base];
        float radius = lens_payload[base + 1];
        float aperture = lens_payload[base + 4];
        float k = lens_payload[base + 5];
        bool stop = (int(lens_payload[base + 6]) & 1) != 0;
        int spectral_base = spectral_offset + s * spectral_stride;
        float ni = lens_payload[spectral_base + spectral_count + band];
        float nt = lens_payload[spectral_base + band];
        float t;
        if (abs(radius) < 1e-7) {
            if (abs(d.x) < 1e-7) return false;
            t = (vertex - p.x) / d.x;
            if (t <= 1e-7) return false;
        } else {
            float c = 1.0 / radius, kp = 1.0 + k;
            float ox = p.x - vertex;
            float A = c * (d.y*d.y + d.z*d.z + kp*d.x*d.x);
            float B = 2.0 * (c * (p.y*d.y + p.z*d.z + kp*ox*d.x) - d.x);
            float C = c * (p.y*p.y + p.z*p.z + kp*ox*ox) - 2.0*ox;
            if (abs(A) < 1e-7) {
                if (abs(B) < 1e-7) return false;
                t = -C / B;
            } else {
                float disc = B*B - 4.0*A*C;
                if (disc < 0.0) return false;
                float sq = sqrt(disc);
                float t1 = (-B - sq) / (2.0*A);
                float t2 = (-B + sq) / (2.0*A);
                float x1 = p.x + t1*d.x, x2 = p.x + t2*d.x;
                if (t1 > 2e-7 && abs(x1 - vertex) <= abs(x2 - vertex)) t = t1;
                else if (t2 > 2e-7) t = t2;
                else return false;
            }
            if (t <= 1e-7) return false;
        }
        p += t * d;
        if (aperture > 0.0 && length(p.yz) > aperture) return false;
        if (stop) continue;
        vec3 n = abs(radius) < 1e-7 ? vec3(1.0, 0.0, 0.0) :
            normalize(vec3(-1.0 + (1.0+k)*(p.x-vertex)/radius,
                           p.y/radius, p.z/radius));
        if (dot(d,n) > 0.0) n = -n;
        float ci = -dot(d,n), eta = ni/nt;
        float st2 = eta*eta*max(0.0, 1.0-ci*ci);
        if (st2 > 1.0) return false;
        float ct = sqrt(1.0-st2);
        float rs = (ni*ci-nt*ct)/(ni*ci+nt*ct);
        float rp = (nt*ci-ni*ct)/(nt*ci+ni*ct);
        transmission *= 1.0 - 0.5*(rs*rs+rp*rp);
        d = normalize(eta*d + (eta*ci-ct)*n);
    }
    // Push past the front shell before entering ordinary Studio scene tracing.
    p += d * 0.00001;
    world_origin = uCamEye + uCamFwd * (uCompoundFrontX - p.x)
                 + uCamRight * p.y + uCamUp * p.z;
    world_dir = normalize(uCamFwd * (-d.x)
                        + uCamRight * d.y + uCamUp * d.z);
    return true;
}
"""


def with_compound_sensor(shader: str) -> str:
    marker = "__STUDIO_COMPOUND_LENS_HELPERS__"
    if shader.count(marker) != 1:
        raise ValueError("Studio sensor lost compound lens insertion point")
    return shader.replace(marker, COMPOUND_SENSOR_GLSL)
