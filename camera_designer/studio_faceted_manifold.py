"""Local two-facet manifold connections using Studio ray and medium laws."""

import numpy as np


def validate_faceted_media(vertices, boundary_media):
    from .studio_boundary_media import validate_boundary_ranges

    if not isinstance(boundary_media, dict) or not boundary_media.get("ranges"):
        raise ValueError("Faceted manifold NEE requires authored boundary media")
    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 3, 3)
    ids = {row[side] for row in boundary_media["ranges"] for side in ("positive", "negative")}
    pairs = validate_boundary_ranges(boundary_media, len(points), max(ids) + 1)
    tagged = pairs[pairs[:, 0] != -2]
    if np.any(tagged[:, 0] != -1) or np.any(tagged[:, 1] < 0):
        raise ValueError("Faceted manifold NEE expects outside-facing dielectric surfaces in air")


GLSL = r"""
uniform vec3 uStudioFacetCenter;
uniform vec3 uStudioFacetRadius;

struct StudioFacetPair {
    ivec2 triangles;
    vec3 entrance_point;
    vec3 entrance_normal;
    vec3 exit_point;
    vec3 exit_normal;
    vec3 exit_crossing;
    int medium;
};

// Entry visibility is wavelength-independent. Its intersection can be
// shared across the film bands even when the exit refractions split.
int studio_facet_entry(vec3 point, vec3 direction, out float distance) {
    return nearest_hit(point + direction * STUDIO_MANIFOLD_EPSILON, direction, distance);
}

bool studio_facet_seed_from_entry(vec3 point, vec3 direction, float frequency, bool diagnostics,
                                  int first, float distance, out StudioFacetPair pair) {
    vec3 origin = point + direction * STUDIO_MANIFOLD_EPSILON;
    if (first < 0) return false;
    Tri entry = load_tri(first);
    if (!studio_boundary(entry) || entry.v0.w != 1.0 || dot(direction, entry.normal.xyz) >= 0.0)
        return false;
    if (diagnostics) atomicAdd(studio_manifold_stats[1], 1u);
    vec3 crossing = origin + direction * distance;
    int medium = -1;
    float factor;
    if (!studio_boundary_step(entry, direction, frequency, 1.0, medium, factor) || medium < 0)
        return false;
    origin = crossing + direction * STUDIO_MANIFOLD_EPSILON;
    int second = nearest_hit(origin, direction, distance);
    if (second < 0) return false;
    Tri exit_face = load_tri(second);
    if (!studio_boundary(exit_face) || exit_face.v0.w != 1.0
        || int(exit_face.e1.w) - 2 != medium || dot(direction, exit_face.normal.xyz) <= 0.0)
        return false;
    if (diagnostics) atomicAdd(studio_manifold_stats[2], 1u);
    pair = StudioFacetPair(ivec2(first, second), entry.v0.xyz, entry.normal.xyz,
                           exit_face.v0.xyz, exit_face.normal.xyz, origin + direction * distance, medium);
    return true;
}

bool studio_facet_seed(vec3 point, vec3 direction, float frequency, bool diagnostics,
                       out StudioFacetPair pair) {
    float distance;
    int first = studio_facet_entry(point, direction, distance);
    return studio_facet_seed_from_entry(point, direction, frequency, diagnostics, first, distance, pair);
}

// Plane continuation is used only to differentiate inside the candidate
// facet cell. The final proposed path is checked against the actual BVH.
bool studio_facet_plane_endpoint(vec3 point, vec3 direction, StudioFacetPair pair,
                                 float index, vec3 light_position, vec3 light_normal,
                                 out vec3 endpoint) {
    float c0 = dot(pair.entrance_normal, direction);
    if (c0 >= -1e-6) return false;
    float t0 = dot(pair.entrance_point - point, pair.entrance_normal) / c0;
    if (t0 <= 0.0) return false;
    point += t0 * direction;
    bool sent;
    studio_smooth_dielectric(direction, pair.entrance_normal, 1.0, index, 1.0, sent);
    if (!sent) return false;
    float c1 = dot(pair.exit_normal, direction);
    if (c1 <= 1e-6) return false;
    float t1 = dot(pair.exit_point - point, pair.exit_normal) / c1;
    if (t1 <= 0.0) return false;
    point += t1 * direction;
    studio_smooth_dielectric(direction, -pair.exit_normal, index, 1.0, 1.0, sent);
    if (!sent) return false;
    float cos_exit = dot(light_normal, direction);
    if (cos_exit >= -1e-6) return false;
    float t2 = dot(light_position - point, light_normal) / cos_exit;
    if (t2 <= 0.0) return false;
    endpoint = point + t2 * direction;
    return true;
}

vec3 studio_facet_tangent(vec3 normal) {
    return normalize(cross(abs(normal.z) < 0.9 ? vec3(0,0,1) : vec3(0,1,0), normal));
}

bool studio_facet_candidate(vec3 point, vec3 light_position, vec3 light_normal, float frequency,
                            int emitter_id, vec3 axis, StudioFacetPair pair, bool diagnostics, out vec3 wi,
                            out vec3 emitter_out, out float solid_angle_per_area, out float transmission,
                            out bool change_chart) {
    change_chart = false;
    vec3 tangent = studio_facet_tangent(axis), bitangent = cross(axis, tangent);
    vec3 u = studio_facet_tangent(light_normal), v = cross(light_normal, u);
    vec2 slopes = vec2(0.0);
    const float step = 4e-4;
    for (int iteration = 0; iteration < 9; ++iteration) {
        vec3 f, fx, fy;
        vec3 projected = axis + tangent * slopes.x + bitangent * slopes.y;
        wi = normalize(projected);
        float index = studio_medium_optics(pair.medium, frequency).x;
        if (!studio_facet_plane_endpoint(point, wi, pair, index, light_position, light_normal, f)
            || !studio_facet_plane_endpoint(point, normalize(projected + step*tangent), pair,
                                           index, light_position, light_normal, fx)
            || !studio_facet_plane_endpoint(point, normalize(projected + step*bitangent), pair,
                                           index, light_position, light_normal, fy)) return false;
        if (diagnostics && iteration == 0) atomicAdd(studio_manifold_stats[3], 1u);
        vec3 du = (fx-f)/step, dv = (fy-f)/step;
        mat2 jac = mat2(vec2(dot(u,du), dot(v,du)), vec2(dot(u,dv), dot(v,dv)));
        float det = abs(determinant(jac));
        if (!(det > 1e-8)) return false;
        vec3 residual = f-light_position;
        if (dot(residual,residual) < 2.5e-9) {
            if (diagnostics) atomicAdd(studio_manifold_stats[4], 1u);
            vec3 origin = point + wi * STUDIO_MANIFOLD_EPSILON, direction = wi;
            int medium = -1;
            transmission = 1.0;
            for (int i = 0; i < 2; ++i) {
                float t;
                int hit = nearest_hit(origin, direction, t);
                if (hit < 0) {
                    if (diagnostics) atomicAdd(studio_manifold_stats[8], 1u);
                    return false;
                }
                Tri actual = load_tri(hit);
                vec3 plane_normal = i == 0 ? pair.entrance_normal : pair.exit_normal;
                vec3 plane_point = i == 0 ? pair.entrance_point : pair.exit_point;
                // The two triangles of the same planar patch share a chart.
                if (hit != pair.triangles[i] &&
                    (!studio_boundary(actual) || int(actual.e1.w) - 2 != pair.medium
                     || dot(actual.normal.xyz, plane_normal) < 0.999999
                     || abs(dot(actual.v0.xyz - plane_point, plane_normal)) > 5e-6)) {
                    if (diagnostics) atomicAdd(studio_manifold_stats[6 + i], 1u);
                    change_chart = true;
                    return false;
                }
                transmission *= studio_medium_transmittance(medium, frequency, t);
                vec3 crossing = origin + direction*t;
                float factor;
                if (!studio_boundary_step(actual, direction, frequency, 1.0, medium, factor)
                        || (i == 0 ? medium != pair.medium : medium != -1)) {
                    if (diagnostics) atomicAdd(studio_manifold_stats[9], 1u);
                    return false;
                }
                transmission *= factor * (1.0 - studio_last_fresnel);
                origin = crossing + direction * STUDIO_MANIFOLD_EPSILON;
            }
            if (dot(direction, light_normal) >= -1e-6) {
                if (diagnostics) atomicAdd(studio_manifold_stats[10], 1u);
                return false;
            }
            float t = dot(light_position-origin, light_normal) / dot(direction, light_normal);
            float visible_t;
            int hit = nearest_hit(origin, direction, visible_t);
            if (t <= 0.0 || length(origin + direction*t - light_position) > 6e-5) {
                if (diagnostics) atomicAdd(studio_manifold_stats[11], 1u);
                return false;
            }
            if (hit != emitter_id) {
                if (diagnostics) atomicAdd(studio_manifold_stats[12], 1u);
                return false;
            }
            if (diagnostics) atomicAdd(studio_manifold_stats[13], 1u);
            float projection = inversesqrt(1.0 + dot(slopes, slopes));
            solid_angle_per_area = projection * projection * projection / det;
            emitter_out = -direction;
            return solid_angle_per_area > 0.0 && transmission > 0.0;
        }
        vec2 correction = inverse(jac) * vec2(dot(u,residual), dot(v,residual));
        slopes -= correction * min(1.0, 0.16/max(length(correction), 1e-6));
    }
    return false;
}

bool studio_facet_solve(vec3 point, vec3 light_position, vec3 light_normal, float frequency,
                        int emitter_id, bool diagnostics, int first, float distance,
                        out vec3 wi, out vec3 emitter_out,
                        out float solid_angle_per_area, out float transmission) {
    vec3 sight = normalize(light_position - point);
    StudioFacetPair shadow_pair;
    if (!studio_facet_seed_from_entry(point, sight, frequency, diagnostics, first, distance, shadow_pair))
        return false;
    // Use receiver and emitter side visibility to select initial charts.
    // The two planes and the crossing retained by a reverse Snell ray are
    // valid initial data for the same forward receiver-to-emitter solve.
    for (int seed = 0; seed < 2; ++seed) {
        StudioFacetPair pair;
        vec3 axis = sight;
        if (seed == 0) {
            pair = shadow_pair;
        } else {
            StudioFacetPair reverse_pair;
            if (!studio_facet_seed(light_position, normalize(uStudioFacetCenter-light_position),
                                   frequency, diagnostics, reverse_pair)) continue;
            axis = normalize(reverse_pair.exit_crossing-point);
            pair = StudioFacetPair(reverse_pair.triangles.yx,
                                   reverse_pair.exit_point, reverse_pair.exit_normal,
                                   reverse_pair.entrance_point, reverse_pair.entrance_normal,
                                   reverse_pair.entrance_point, reverse_pair.medium);
        }
        for (int chart = 0; chart < 2; ++chart) {
            bool change_chart;
            if (studio_facet_candidate(point, light_position, light_normal, frequency, emitter_id,
                                       axis, pair, diagnostics, wi, emitter_out, solid_angle_per_area,
                                       transmission, change_chart)) return true;
            if (!change_chart || length(wi-axis) < 1e-5) break;
            axis = wi;
            if (!studio_facet_seed(point, axis, frequency, diagnostics, pair)) break;
        }
    }
    return false;
}

bool studio_facet_owns_path(vec3 point, vec3 direction, vec3 light_position,
                            vec3 light_normal, int emitter_id, float frequency) {
    vec3 proposal, light_out;
    float jacobian, transmission;
    float distance;
    int first = studio_facet_entry(point, normalize(light_position-point), distance);
    return studio_facet_solve(point, light_position, light_normal, frequency, emitter_id, false, first, distance,
                             proposal, light_out, jacobian, transmission)
           && length(proposal-direction) <= 8e-5;
}

void studio_manifold_light(vec3 hp, vec3 n, vec3 wo, Tri receiver,
                           inout uint rng, out vec3 values) {
    values = vec3(0.0);
    bool diagnostics = (rng & 31u) == 0u;
    if (diagnostics) atomicAdd(studio_manifold_stats[0], 1u);
    int root = min(int(rand01(rng) * float(uSourceCount)), uSourceCount - 1);
    SourceRec src = bdpt_sources[root];
    int triangle = int(src.packet.y) - 1;
    Tri emitter = load_tri(triangle);
    float u = sqrt(rand01(rng)), v = rand01(rng);
    vec3 target = emitter.v0.xyz + emitter.e1.xyz * (u*(1.0-v)) + emitter.e2.xyz * (u*v);
    vec3 light_normal = vec3(src.pos_weight.w, src.dir_kind.w, src.packet.w);
    // No point in the tagged bounds lies within the receiver or light hemisphere.
    if (dot(n, uStudioFacetCenter-hp) + dot(abs(n), uStudioFacetRadius) <= 0.0
        || dot(light_normal, uStudioFacetCenter-target)
           + dot(abs(light_normal), uStudioFacetRadius) <= 0.0) return;
    float distance;
    int first = studio_facet_entry(hp, normalize(target-hp), distance);
    if (first < 0 || !studio_boundary(load_tri(first))) return;
    for (int i = 0; i < 3; ++i) {
        float frequency = studio_band_frequency(i);
        vec3 wi, light_out;
        float jacobian, transmission;
        if (studio_facet_solve(hp, target, light_normal, frequency, triangle, diagnostics, first, distance,
                               wi, light_out, jacobian, transmission)) {
            float pdf;
            float f = studio_pbr_eval(receiver, wo, wi, n, frequency, pdf);
            values[i] = max(dot(n,wi), 0.0) * f * transmission * jacobian
                * float(uSourceCount) * src.packet.z * src.dir_kind[i]
                * studio_emitter_law(triangle, light_normal, light_out, frequency);
            if (diagnostics && values[i] > 0.0) atomicAdd(studio_manifold_stats[5], 1u);
        }
    }
}
"""
