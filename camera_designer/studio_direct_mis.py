"""Opt-in multiple importance sampling for Studio's native area emitters."""

import numpy as np


def light_area_pdf_rows(records, triangle_count):
    """Pack the camera proposal after the roots and optional angular laws."""
    ids = records[:, 9].astype(np.intp) - 1
    if np.any(ids < 0) or np.any(ids >= triangle_count) or np.any(records[:, 10] <= 0):
        raise ValueError("MIS needs valid native area emitter records")
    result = np.zeros((triangle_count + 11) // 12 * 12, dtype=np.float32)
    result[ids] = 1.0 / (len(records) * records[:, 10])
    return result.reshape(-1, 12)


GLSL = r"""
uniform int uStudioLightPdfWord;

float studio_light_solid_angle_pdf(int triangle, float distance_squared, float light_cosine) {
    if (uStudioLightPdfWord <= 0 || triangle < 0 || light_cosine <= 0.0) return 0.0;
    return studio_law_word(uStudioLightPdfWord + triangle) * distance_squared / light_cosine;
}

float studio_mis_power(float selected_pdf, float alternative_pdf) {
    if (selected_pdf <= 0.0) return 0.0;
    if (alternative_pdf <= 0.0) return 1.0;
    float scale = max(selected_pdf, alternative_pdf);
    float a = selected_pdf / scale, b = alternative_pdf / scale;
    return a * a / (a * a + b * b);
}
"""


def with_direct_mis(source):
    from .studio_opaque_pbr import _once

    source = _once(source, "float sample_direct_light(", GLSL + "\nfloat sample_direct_light(")
    # Select a triangle using the native roots' allocation, then resample
    # position uniformly on its face. A frozen point set has no finite
    # solid-angle density that can compete against a BSDF direction.
    source = _once(source, "    vec3  to_src = src.pos_weight.xyz - p;", r"""
    vec3 light_position = src.pos_weight.xyz;
    if (uNEEAreaSources != 0) {
        Tri light_triangle = load_tri(int(src.packet.y) - 1);
        float u = sqrt(rand01(rng)), v = rand01(rng);
        light_position = light_triangle.v0.xyz
            + light_triangle.e1.xyz * (u * (1.0 - v)) + light_triangle.e2.xyz * (u * v);
    }
    vec3  to_src = light_position - p;""")
    # Emitters reached after a continuous BSDF sample have a competing light
    # proposal only for the unobstructed same segment.
    source = _once(source, "        bool emission_via_bsdf = true;", r"""        bool emission_via_bsdf = true;
        float studio_previous_bsdf_pdf = 0.0;
        vec3 studio_previous_scatter = vec3(0.0);""")
    source = _once(source, "                if(dot(rd,tri.normal.xyz)<0.0 && emission_via_bsdf)", r"""
                float emitter_weight = 1.0;
                if (studio_previous_bsdf_pdf > 0.0) {
                    vec3 connection = hp - studio_previous_scatter;
                    float light_pdf = studio_light_solid_angle_pdf(
                        hit_id, dot(connection, connection), max(0.0, dot(tri.normal.xyz, -rd)));
                    emitter_weight = studio_mis_power(studio_previous_bsdf_pdf, light_pdf);
                }
                if(dot(rd,tri.normal.xyz)<0.0 && (emission_via_bsdf || studio_previous_bsdf_pdf > 0.0))""")
    source = _once(source, "*studio_emitter_law(hit_id,tri.normal.xyz,-rd,f);",
                   "*studio_emitter_law(hit_id,tri.normal.xyz,-rd,f)*emitter_weight;")
    source = _once(source, "            if(studio_boundary(tri)) {",
                   "            studio_previous_bsdf_pdf = 0.0;\n            if(studio_boundary(tri)) {")
    # area_factor = cos_receiver / (pi * light_pdf), from the existing sampler.
    source = _once(source, "lum[i]+=throughput[i]*direct_bands[i]*STUDIO_PBR_PI*f;", r"""
                        float light_pdf = area_factor > 0.0
                            ? max(0.0, dot(n, light_direction)) / (STUDIO_PBR_PI * area_factor) : 0.0;
                        lum[i] += throughput[i] * direct_bands[i] * STUDIO_PBR_PI * f
                            * studio_mis_power(light_pdf, pdf);""")
    return _once(source, "                if(!(largest>0.0)||isinf(largest)||isnan(largest))break;", r"""
                if(!(largest>0.0)||isinf(largest)||isnan(largest))break;
                studio_previous_bsdf_pdf = delta ? 0.0 : pdf;
                studio_previous_scatter = hp;""")
