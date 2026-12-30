"""Camera-only continuous spectrum for the opt-in Studio surface experiment."""

import re

import numpy as np


PACKET = "continuous-packet-8"
CONTROL = "fixed-3-surface"
WAVELENGTH_RANGE_NM = (400.0, 700.0)
_C_NM_HZ = 299_792_458.0e9


def film_quadrature_scale(layer_specs):
    """Calibrate each filter to unit response to a flat wavelength spectrum."""
    wavelengths = np.linspace(*WAVELENGTH_RANGE_NM, 3001)
    frequencies = _C_NM_HZ / wavelengths
    scales = []
    for layer in layer_specs:
        response = np.exp(-0.5 * (
            np.log2(frequencies / layer["center_hz"]) / layer["width_oct"]
        ) ** 2)
        mean_response = np.trapezoid(response, wavelengths) / np.ptp(wavelengths)
        if not np.isfinite(mean_response) or mean_response <= 1e-12:
            raise ValueError("packet film filter has no usable response in 400–700 nm")
        scales.append(1.0 / (8.0 * mean_response))
    return scales


def capture_metadata(mode):
    if mode == CONTROL:
        return {"mode": mode, "lanes": 3, "field": "surface paths and area NEE"}
    return {
        "mode": mode, "lanes": 8, "wavelength_range_nm": list(WAVELENGTH_RANGE_NM),
        "proposal": "one uniform wavelength sample per equal-width stratum",
        "film": "three normalized filter integrals, developed with the Studio film matrix",
        "field": "surface paths and area NEE",
    }


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Studio spectral packet shader seam changed: {old[:80]}")
    return source.replace(old, new, 1)


_HELPERS = r"""
uniform vec3 uPacketFilmScale;
layout(std430, binding = 20) buffer PacketTraceStats { uint packet_stats[]; };

// Interpolate the existing native emitter table at the sampled frequency.
// Outside its authored span use the nearest endpoint, as for the medium table.
float studio_packet_emission(Tri t, float frequency) {
    int base = int(floatBitsToUint(t.emissive.z)) * 32 * 12;
    float below = 0.0, above = 1e30;
    float low = 0.0, high = 0.0;
    for (int i = 0; i < 32; ++i) {
        float f = mat_buf[base + i * 12];
        if (f <= 0.0) continue;
        float emission = max(0.0, mat_buf[base + i * 12 + 5]);
        if (f <= frequency && f > below) { below = f; low = emission; }
        if (f >= frequency && f < above) { above = f; high = emission; }
    }
    if (below == 0.0) return high;
    if (above == 1e30 || above == below) return low;
    return mix(low, high, (frequency - below) / (above - below));
}

float studio_packet_direct(int area_tri, float area_factor, float frequency) {
    if (area_tri < 0) return 0.0;
    return area_factor * studio_packet_emission(load_tri(area_tri), frequency)
        * studio_emitter_law(area_tri, studio_nee_normal, studio_nee_out, frequency);
}
"""

_BEGIN = r"""
        float packet_frequency[8];
        uint spectral_rng = hash_u(rng ^ 0x69a82fe3u);
        for (int i = 0; i < 8; ++i) {
            float wavelength = 400.0 + (float(i) + rand01(spectral_rng)) * 37.5;
            packet_frequency[i] = 2.99792458e17 / wavelength;
        }
        // Record a spatial subsample so the diagnostics do not serialize the image.
        bool count_packet = (hash_u(uint(sensor_px.x) + uint(sensor_px.y) * uint(full_size.x)) & 63u) == 0u;
        if (count_packet) atomicAdd(packet_stats[0], 1u);
        vec3 split_point = vec3(0.0);
        vec3 split_direction[8];
        int split_medium[8];
        float split_weight[8];
        int split_bounce = -1;
        uint split_rng = 0u;
        bool split_emission = true;
        float lum[8];
        for (int i = 0; i < 8; ++i) {
            lum[i] = 0.0;
            split_weight[i] = 0.0;
            split_direction[i] = vec3(0.0);
            split_medium[i] = -1;
        }
        int entrance_medium = studio_origin_medium(ro, rd);
        for (int branch = -1; branch < 8; ++branch) {
            if (branch >= 0 && split_bounce < 0) break;
            int first_lane = branch < 0 ? 0 : branch;
            int end_lane = branch < 0 ? 8 : branch + 1;
            float throughput[8];
            int currentMedium = entrance_medium;
            bool emission_via_bsdf = true;
            if (branch < 0) {
                for (int i = 0; i < 8; ++i) throughput[i] = 1.0;
            } else {
                if (split_weight[branch] <= 0.0) continue;
                rd = split_direction[branch];
                ro = split_point + rd * 1e-6;
                throughput[branch] = split_weight[branch];
                currentMedium = split_medium[branch];
                emission_via_bsdf = split_emission;
                rng = hash_u(split_rng + uint(branch));
                if (count_packet) atomicAdd(packet_stats[3], 1u);
            }
            for (int bounce = branch < 0 ? 0 : split_bounce + 1; bounce <= uMaxBounces; ++bounce) {
                if (count_packet) {
                    if (branch < 0) atomicAdd(packet_stats[1], 1u);
                    else atomicAdd(packet_stats[4], 1u);
                }
"""

_BOUNDARY = r"""
            if(studio_boundary(tri)) {
                float xi = rand01(rng);
                if (branch < 0) {
                    bool have_direction = false;
                    bool separate = false;
                    bool optical_crossing = false;
                    vec3 common_direction = rd;
                    int common_medium = currentMedium;
                    for (int i = 0; i < 8; ++i) {
                        vec3 direction = rd;
                        int medium = currentMedium;
                        float factor;
                        bool accepted = studio_boundary_step(tri, direction, packet_frequency[i], xi, medium, factor);
                        optical_crossing = optical_crossing || (accepted && studio_boundary_optical);
                        split_weight[i] = accepted ? throughput[i] * factor : 0.0;
                        split_direction[i] = direction;
                        split_medium[i] = medium;
                        if (split_weight[i] <= 0.0) continue;
                        if (have_direction) {
                            separate = separate || medium != common_medium || any(notEqual(direction, common_direction));
                        } else {
                            common_direction = direction;
                            common_medium = medium;
                            have_direction = true;
                        }
                    }
                    if (!have_direction) break;
                    emission_via_bsdf = emission_via_bsdf || optical_crossing;
                    if (separate) {
                        split_point = hp;
                        split_bounce = bounce;
                        split_rng = rng;
                        split_emission = emission_via_bsdf;
                        if (count_packet) atomicAdd(packet_stats[2], 1u);
                        break;
                    }
                    for (int i = 0; i < 8; ++i) throughput[i] = split_weight[i];
                    rd = common_direction;
                    currentMedium = common_medium;
                } else {
                    float factor;
                    if (!studio_boundary_step(tri, rd, packet_frequency[branch], xi, currentMedium, factor)) break;
                    emission_via_bsdf = emission_via_bsdf || studio_boundary_optical;
                    throughput[branch] *= factor;
                }
                ro = hp + rd * 1e-6;
                continue;
            }

"""

_FILM = r"""
        }
        for (int i = 0; i < nl; ++i) {
            float measured = 0.0;
            for (int band = 0; band < 8; ++band) {
                float oct = log2(packet_frequency[band] / uLayerCentersHz[i]);
                float width = max(uLayerWidthsOct[i], 1e-3);
                measured += lum[band] * exp(-0.5 * oct * oct / (width * width));
            }
            layer_acc[i] += max(0.0, measured * uPacketFilmScale[i] * uSensorLayerGains[i]);
        }
"""


def configure_camera_shader(source, mode):
    """Use Studio's existing thin launch and shading with packet path state."""
    if mode not in (PACKET, CONTROL):
        raise ValueError("unknown Studio spectral camera experiment")
    # Neither side of the comparison consumes a frozen three-line field.
    source = source.replace(
        "STUDIO_CAUSTICS == 0 && in_box && currentMedium<0", "false")
    source = source.replace(
        "throughput[i] * sample_layer_energy(hp, i) * refl * cos_in", "0.0")
    if mode == CONTROL:
        return source
    source = source.replace("#version 430 core", "#version 430 core\n#pragma optimize(off)", 1)
    source = _replace(source, "void main() {", _HELPERS + "\nvoid main() {")
    main = source.index("void main() {")
    start = source.index("        float lum[8];", main)
    first_hit = source.index("            float surf_t;", start)
    next_surface = source.index("            vec3  geom_n", first_hit)
    boundary = source.index("            if(studio_boundary(tri)) {", first_hit)
    film = source.index("        for (int i = 0; i < nl; i++) {\n            float measured", next_surface)
    end_sample = source.index("\n    }", film)
    trace = source[first_hit:boundary] + _BOUNDARY + source[next_surface:film]
    # All shared shading stays in the same shader. After splitting, it sees
    # just the active lane, with its original frequency and accumulated beta.
    trace = re.sub(r"for\s*\(int i\s*=\s*0;\s*i\s*<\s*nl;\s*\+?\+?i\+?\+?\)",
                   "for (int i = first_lane; i < end_lane; ++i)", trace)
    trace = trace.replace("uFixed3Transport!=0?studio_band_frequency(i):uLayerCentersHz[i]", "packet_frequency[i]")
    trace = trace.replace("uFixed3Transport != 0 ? studio_band_frequency(i) : uLayerCentersHz[i]", "packet_frequency[i]")
    trace = trace.replace("studio_band_frequency(i)", "packet_frequency[i]")
    trace = trace.replace("studio_emitter_radiance(tri,f)", "studio_packet_emission(tri,f)")
    trace = trace.replace("layer_transmit_spectrum(tri, i)", "studio_surface_spectrum(tri, packet_frequency[i])")
    trace = trace.replace("direct_bands[i]*STUDIO_PBR_PI*f",
                          "studio_packet_direct(area_tri,area_factor,packet_frequency[i])*STUDIO_PBR_PI*f")
    direct_start = trace.index("                    float freqW = 1.0;")
    direct_end = trace.index("                    lum[i] += throughput[i] * direct_layer", direct_start)
    trace = (trace[:direct_start] + "                    float direct_layer = "
             "studio_packet_direct(area_tri, area_factor, packet_frequency[i]) * diff;\n"
             + trace[direct_end:])
    return source[:start] + _BEGIN + trace + _FILM + source[end_sample:]
