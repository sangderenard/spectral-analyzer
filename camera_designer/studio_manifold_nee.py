"""A two-interface transmission connection through Studio's existing mesh."""

import numpy as np


def validate_parallel_medium(vertices, boundary_media):
    """Require one explicitly tagged finite slab for the one-solution experiment."""
    if not isinstance(boundary_media, dict) or not boundary_media.get("ranges"):
        raise ValueError("Manifold NEE requires explicit boundary ownership")
    from .studio_boundary_media import validate_boundary_ranges

    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 3, 3)
    ids = {row[side] for row in boundary_media["ranges"] for side in ("positive", "negative")}
    if len(ids) != 2 or -1 not in ids:
        raise ValueError("Manifold NEE currently supports one dielectric in air")
    pairs = validate_boundary_ranges(boundary_media, len(points), max(ids) + 1)
    tagged = pairs[:, 0] != -2
    if not np.all(pairs[tagged, 0] == -1):
        raise ValueError("Manifold NEE requires outside-facing glass triangles")
    faces = points[tagged]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if not len(lengths) or np.any(lengths == 0):
        raise ValueError("Manifold NEE needs nondegenerate glass faces")
    normals /= lengths[:, None]
    alignment = normals @ normals[0]
    if (not np.allclose(abs(alignment), 1.0, atol=1e-7, rtol=0.0)
            or np.all(alignment > 0) or np.all(alignment < 0)):
        raise ValueError("Manifold NEE needs two opposing parallel faces")
    depths = faces @ normals[0]
    depth = [depths[alignment > 0], depths[alignment < 0]]
    if any(np.ptp(face) > 2e-6 for face in depth) or abs(depth[0].mean() - depth[1].mean()) < 1e-4:
        raise ValueError("Manifold NEE requires two distinct planar interfaces")


SHARED_GLSL = r"""
const float STUDIO_MANIFOLD_EPSILON = 2e-6;
layout(std430, binding = 20) buffer StudioManifoldStats { uint studio_manifold_stats[]; };
"""

GLSL = SHARED_GLSL + r"""
// Trace through exactly two tagged interfaces using the normal Studio BVH and
// its smooth dielectric transmission. Unknown paths are left outside this
// bounded estimator. The final path checks visibility to the emitter sample.
bool studio_manifold_endpoint(vec3 origin, vec3 direction, float frequency,
                              vec3 light_position, vec3 light_normal,
                              out vec3 endpoint, out vec3 exit_direction,
                              out vec3 exit_origin, out float transmission) {
    int medium = -1;
    vec3 first_normal = vec3(0.0);
    transmission = 1.0;
    for (int i = 0; i < 2; ++i) {
        float distance;
        int triangle = nearest_hit(origin, direction, distance);
        if (triangle < 0) { atomicAdd(studio_manifold_stats[6], 1u); return false; }
        Tri face = load_tri(triangle);
        if (!studio_boundary(face)) { atomicAdd(studio_manifold_stats[7], 1u); return false; }
        if (i == 0) first_normal = face.normal.xyz;
        else {
            if (dot(first_normal, face.normal.xyz) > -0.9999) {
                atomicAdd(studio_manifold_stats[8], 1u);
                return false;
            }
            transmission *= studio_medium_transmittance(medium, frequency, distance);
        }
        vec3 point = origin + direction * distance;
        float camera_factor;
        if (!studio_boundary_step(face, direction, frequency, 1.0, medium, camera_factor)) {
            atomicAdd(studio_manifold_stats[9], 1u);
            return false;
        }
        if (i == 0 ? medium < 0 : medium != -1) {
            atomicAdd(studio_manifold_stats[10], 1u);
            return false;
        }
        transmission *= (1.0 - studio_last_fresnel) * camera_factor;
        origin = point + direction * STUDIO_MANIFOLD_EPSILON;
    }
    float cosine = dot(light_normal, direction);
    if (cosine >= -1e-6) { atomicAdd(studio_manifold_stats[11], 1u); return false; }
    float distance = dot(light_normal, light_position - origin) / cosine;
    if (distance <= 0.0) { atomicAdd(studio_manifold_stats[12], 1u); return false; }
    endpoint = origin + distance * direction;
    exit_origin = origin;
    exit_direction = direction;
    if (transmission > 0.0) return true;
    atomicAdd(studio_manifold_stats[13], 1u);
    return false;
}

bool studio_manifold_connect(vec3 point, vec3 light_position, vec3 light_normal,
                             int emitter_triangle, float frequency, vec3 axis,
                             float air_depth, float glass_depth, int medium,
                             out vec3 incoming, out vec3 emitter_out,
                             out float solid_angle_per_area, out float transmission) {
    vec3 displacement = light_position - point;
    vec3 lateral = displacement - axis * dot(axis, displacement);
    float radius = length(lateral);
    float index = studio_medium_optics(medium, frequency).x;
    // The tangential optical momentum p = n sin(theta) is conserved across
    // parallel planes. Solve the monotone radial endpoint equation for p.
    float lo = 0.0, hi = min(1.0, index) - 1e-7;
    for (int iteration = 0; iteration < 24; ++iteration) {
        float p = 0.5 * (lo + hi);
        float offset = p * (air_depth * inversesqrt(1.0 - p*p)
                            + glass_depth * inversesqrt(index*index - p*p));
        if (offset < radius) lo = p;
        else hi = p;
    }
    float p = radius < 1e-7 ? 0.0 : 0.5 * (lo + hi);
    float air_z = sqrt(1.0 - p*p);
    float glass_z = sqrt(index*index - p*p);
    incoming = axis * air_z + lateral * (p / max(radius, 1e-7));
    vec3 endpoint, exit_direction, exit_origin;
    if (!studio_manifold_endpoint(point + incoming * STUDIO_MANIFOLD_EPSILON, incoming,
            frequency, light_position, light_normal, endpoint, exit_direction, exit_origin, transmission))
        return false;
    atomicAdd(studio_manifold_stats[3], 1u);
    if (length(endpoint - light_position) > 2e-5) return false;
    atomicAdd(studio_manifold_stats[4], 1u);
    float shadow_t;
    int hit = nearest_hit(exit_origin, exit_direction, shadow_t);
    if (hit < 0 || (hit != emitter_triangle && shadow_t < length(endpoint - exit_origin) - 2e-5))
        return false;
    atomicAdd(studio_manifold_stats[5], 1u);
    // Surface area is radius * d(radius)/dp * dp * d(phi).
    // Receiver solid angle in the same coordinates is p/cos(theta) * dp * d(phi).
    float radial_scale = air_depth / air_z + glass_depth / glass_z;
    float radial_derivative = air_depth / (air_z*air_z*air_z)
                            + glass_depth * index*index / (glass_z*glass_z*glass_z);
    solid_angle_per_area = 1.0 / (air_z * radial_scale * radial_derivative);
    emitter_out = -exit_direction;
    return true;
}

void studio_manifold_light(vec3 hp, vec3 n, vec3 wo, Tri receiver,
                          inout uint rng, out vec3 values) {
    values = vec3(0.0);
    atomicAdd(studio_manifold_stats[0], 1u);
    int root = min(int(rand01(rng) * float(uSourceCount)), uSourceCount - 1);
    SourceRec src = bdpt_sources[root];
    int triangle = int(src.packet.y) - 1;
    Tri emitter = load_tri(triangle);
    float u = sqrt(rand01(rng)), v = rand01(rng);
    vec3 target = emitter.v0.xyz + emitter.e1.xyz * (u * (1.0 - v)) + emitter.e2.xyz * (u * v);
    vec3 light_normal = vec3(src.pos_weight.w, src.dir_kind.w, src.packet.w);
    vec3 axis = normalize(target - hp);
    if (dot(n,axis) <= 0.0 || dot(light_normal,axis) >= 0.0) return;
    float distance;
    int first = nearest_hit(hp + axis * STUDIO_MANIFOLD_EPSILON, axis, distance);
    if (first < 0 || distance >= length(target - hp)) return;
    Tri entry = load_tri(first);
    vec3 slab_axis = -entry.normal.xyz;
    if (!studio_boundary(entry) || dot(slab_axis,axis) <= 0.0 || dot(slab_axis,light_normal) > -0.9999)
        return;
    atomicAdd(studio_manifold_stats[1], 1u);
    vec3 inside = hp + axis * (distance + 2.0 * STUDIO_MANIFOLD_EPSILON);
    float inside_distance;
    int second = nearest_hit(inside, axis, inside_distance);
    if (second < 0) return;
    Tri exit_face = load_tri(second);
    if (!studio_boundary(exit_face) || dot(entry.normal.xyz,exit_face.normal.xyz) > -0.9999
        || int(entry.e1.w) != int(exit_face.e1.w)) return;
    float glass_depth = dot(slab_axis, exit_face.v0.xyz - entry.v0.xyz);
    float air_depth = dot(slab_axis, target - hp) - glass_depth;
    if (glass_depth <= 0.0 || air_depth <= 0.0) return;
    atomicAdd(studio_manifold_stats[2], 1u);
    for (int i = 0; i < 3; ++i) {
        float frequency = studio_band_frequency(i);
        vec3 wi, light_out;
        float jacobian, transmission;
        if (studio_manifold_connect(hp, target, light_normal, triangle, frequency,
                                    slab_axis, air_depth, glass_depth, int(entry.e1.w) - 2,
                                    wi, light_out, jacobian, transmission)) {
            float pdf;
            float f = studio_pbr_eval(receiver, wo, wi, n, frequency, pdf);
            values[i] = max(dot(n,wi), 0.0) * f * transmission * jacobian
                * float(uSourceCount) * src.packet.z * src.dir_kind[i]
                * studio_emitter_law(triangle, light_normal, light_out, frequency);
        }
    }
}
"""


def with_manifold_nee(source, mode="parallel-slab"):
    from .studio_opaque_pbr import _once

    faceted = mode == "faceted-two-interface"
    helpers = GLSL
    if faceted:
        from .studio_faceted_manifold import GLSL as facet_glsl
        helpers = SHARED_GLSL + facet_glsl
    source = _once(source, "void main() {", helpers + "\nvoid main() {")
    source = _once(source, "        bool emission_via_bsdf = true;", r"""
        bool emission_via_bsdf = true;
        int studio_manifold_events = 0;
        vec3 studio_manifold_first_normal = vec3(0.0);""")
    # A diffuse/continuous BSDF path that then transmits through both slab
    # faces is estimated at that BSDF vertex by the manifold connection.
    start = source.index("            if(uNEEAreaSources != 0 &&", source.index("void main() {"))
    end = source.index("            if(studio_boundary(tri)) {", start)
    emitter = source[start:end]
    if faceted:
        emitter = _once(emitter, "                        lum[i]+=throughput[i]*studio_emitter_radiance", r"""
                        if (studio_manifold_events == 3 && throughput[i] > 0.0
                            && studio_facet_owns_path(studio_manifold_origin, studio_manifold_direction,
                                                     hp, tri.normal.xyz, hit_id, f)) continue;
                        lum[i]+=throughput[i]*studio_emitter_radiance""")
    else:
        emitter = _once(emitter, "if(dot(rd,tri.normal.xyz)<0.0 &&",
                        "if((studio_manifold_events != 3 || dot(studio_manifold_first_normal,tri.normal.xyz) < 0.9999)"
                        " && dot(rd,tri.normal.xyz)<0.0 &&")
    source = source[:start] + emitter + source[end:]
    source = _once(source,
        "                if(!studio_boundary_step(tri,rd,frequency,rand01(rng),currentMedium,factor)) break;", r"""
                int incident_medium = currentMedium;
                if(!studio_boundary_step(tri,rd,frequency,rand01(rng),currentMedium,factor)) break;
                if (studio_manifold_events == 1 && incident_medium < 0 && currentMedium >= 0) {
                    studio_manifold_first_normal = tri.normal.xyz;
                    studio_manifold_events = 2;
                } else if (studio_manifold_events == 2 && incident_medium >= 0 && currentMedium < 0
                           && dot(studio_manifold_first_normal, tri.normal.xyz) <= -0.9999) {
                    studio_manifold_events = 3;
                } else studio_manifold_events = 0;""")
    source = _once(source, "            if(studio_pbr_opaque(tri)) {", r"""
            studio_manifold_events = 0;
            if(studio_pbr_opaque(tri)) {
                if (uNEEAreaSources != 0 && currentMedium < 0 && bounce + 3 <= uMaxBounces) {
                    vec3 manifold;
                    studio_manifold_light(hp, n, -rd, tri, rng, manifold);
                    for (int i = 0; i < 3; ++i) lum[i] += throughput[i] * manifold[i];
                }""")
    state = "                studio_manifold_events = !delta && currentMedium < 0 && bounce + 3 <= uMaxBounces ? 1 : 0;\n"
    if faceted:
        source = _once(source, "        vec3 studio_manifold_first_normal = vec3(0.0);",
                       "        vec3 studio_manifold_first_normal = vec3(0.0);\n"
                       "        vec3 studio_manifold_origin = vec3(0.0), studio_manifold_direction = vec3(0.0);")
        source = _once(source,
                      "else if (studio_manifold_events == 2 && incident_medium >= 0 && currentMedium < 0\n"
                      "                           && dot(studio_manifold_first_normal, tri.normal.xyz) <= -0.9999)",
                      "else if (studio_manifold_events == 2 && incident_medium >= 0 && currentMedium < 0)")
        source = _once(source, "if (uNEEAreaSources != 0 && currentMedium < 0 && bounce + 3 <= uMaxBounces) {",
                       "if (uNEEAreaSources != 0 && currentMedium < 0 && bounce == 0 && bounce + 3 < uMaxBounces) {")
        state = state.replace("bounce + 3 <= uMaxBounces", "bounce == 0 && bounce + 3 < uMaxBounces")
        state += "                studio_manifold_origin = hp; studio_manifold_direction = outgoing;\n"
    return _once(source, "                rd=outgoing;ro=hp+rd*(studio_media_enabled()?1e-6:1e-5);",
                 state + "                rd=outgoing;ro=hp+rd*(studio_media_enabled()?1e-6:1e-5);")
