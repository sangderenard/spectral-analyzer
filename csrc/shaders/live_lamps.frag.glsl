#version 430 core
/*
 * live_lamps.frag.glsl -- fills one layer of the lamp box.
 *
 * The lamp box is a block of cells over the house holding the light of every
 * lamp in the air at each cell, so a surface reads all the lamps in two
 * filtered fetches. It is filled only when a lamp changes: draw one
 * full-target triangle a layer (live_fullscreen.vert.glsl), each layer bound
 * as the two colour targets.
 *
 *   target 0  rgb all lamps summed (inverse square), a how much sky is seen
 *   target 1  xyz mean direction to the lamps; its length says how one-sided
 *
 *   uLamps      2 texels a lamp: (position, emitter size term), (light at one metre, first shadow picture or -1)
 *   uLampShadows  six square depth pictures a shadowed lamp (+x -x +y -y +z -z), drawn as Marble Studio Phong
 *               draws a point light's; read only while uShadowedLamps is set (the SHADOWS switch on FULL)
 *   uSkyDepth   the house seen straight down (a depth picture, compared)
 */
in vec2 vAt;

uniform samplerBuffer uLamps;
uniform int uLampCount;
uniform vec3 uLampBoxLow;      // the box's low corner, metres
uniform vec3 uLampBoxSize;     // the box's size, metres
uniform float uLayer;          // this layer's centre, 0..1 up the box's third axis
uniform mat4 uSkyView;         // house -> the straight-down picture's clip space
uniform sampler2DArrayShadow uSkyDepth;   // layer 0 of the house's sky depth array
uniform float uSkyStep;        // metres between the 25 sky samples
uniform bool uSkipSkyOcclusion; // fill the box with open sky without reading sky depth
uniform sampler2DArray uLampShadows;
uniform int uShadowedLamps;    // 0: no lamp's shadow pictures are read
uniform vec2 uShadowPlanes;    // near, far of the shadow pictures, metres

layout(location = 0) out vec4 LampLight;
layout(location = 1) out vec4 LampAim;

// How much of a lamp a place sees, 0..1: the lamp's picture the place lies in (found as Marble Studio Phong's
// studioPointVisibility finds it), the four nearest depths weighed by how near they are.
float lampSees(vec3 lamp, vec3 at, int layer) {
    vec3 ray = at - lamp;
    vec3 size = abs(ray);
    float reach = max(max(size.x, size.y), size.z);
    if (reach <= uShadowPlanes.x || reach >= uShadowPlanes.y) return 1.0;
    vec3 forward;
    if (size.x >= max(size.y, size.z)) {
        forward = vec3(sign(ray.x), 0.0, 0.0);
        layer += ray.x >= 0.0 ? 0 : 1;
    } else if (size.y >= size.z) {
        forward = vec3(0.0, sign(ray.y), 0.0);
        layer += ray.y >= 0.0 ? 2 : 3;
    } else {
        forward = vec3(0.0, 0.0, sign(ray.z));
        layer += ray.z >= 0.0 ? 4 : 5;
    }
    vec3 up = abs(forward.y) > 0.5 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    vec3 side = cross(up, -forward);
    vec3 vertical = cross(-forward, side);
    vec2 uv = 0.5 + vec2(dot(ray, side), dot(ray, vertical)) * (0.5 * 0.7002075382 / reach);

    ivec2 last = textureSize(uLampShadows, 0).xy - 1;
    vec2 texel = uv * vec2(last + 1) - 0.5;
    ivec2 corner = ivec2(floor(texel));
    vec2 part = texel - vec2(corner);
    // A picture's depth is that of the nearest surface over a whole texel, and a texel widens with distance.
    float nearest = reach - (0.02 + 0.015 * reach);
    float span = uShadowPlanes.y - uShadowPlanes.x;
    vec4 seen;
    for (int k = 0; k < 4; ++k) {
        ivec2 p = clamp(corner + ivec2(k & 1, k >> 1), ivec2(0), last);
        float depth = texelFetch(uLampShadows, ivec3(p, layer), 0).r;
        seen[k] = nearest <= uShadowPlanes.x * uShadowPlanes.y / (uShadowPlanes.y - depth * span) ? 1.0 : 0.0;
    }
    return mix(mix(seen[0], seen[1], part.x), mix(seen[2], seen[3], part.x), part.y);
}

void main() {
    vec3 at = uLampBoxLow + vec3(vAt, uLayer) * uLampBoxSize;

    vec3 sum = vec3(0.0);
    vec3 aim = vec3(0.0);
    float weight = 0.0;
    for (int i = 0; i < uLampCount; ++i) {
        vec4 place = texelFetch(uLamps, i * 2);   // xyz its place, w its emitter's size term
        vec3 to = place.xyz - at;
        float r2 = dot(to, to);
        vec4 power = texelFetch(uLamps, i * 2 + 1);   // rgb its light at one metre, a its first shadow picture
        vec3 light = power.rgb / (r2 + place.w);
        if (uShadowedLamps != 0 && power.a >= 0.0) light *= lampSees(place.xyz, at, int(power.a + 0.5));
        float w = dot(light, vec3(0.2126, 0.7152, 0.0722));
        sum += light;
        aim += to * (w * inversesqrt(r2 + 1e-6));
        weight += w;
    }

    float sky = 1.0;
    if (!uSkipSkyOcclusion) {
        sky = 0.0;
        for (int a = -2; a <= 2; ++a) {
            for (int b = -2; b <= 2; ++b) {
                // 0.35 m up: a cell lying on a roof or on open ground still sees the sky.
                vec4 clip = uSkyView * vec4(at + vec3(float(a) * uSkyStep, 0.35, float(b) * uSkyStep), 1.0);
                sky += texture(uSkyDepth, vec4(clip.xy * 0.5 + 0.5, 0.0, clip.z * 0.5 + 0.5));
            }
        }
        sky = max(sky / 25.0, 0.04);
    }

    LampLight = vec4(sum, sky);
    LampAim = vec4(weight > 0.0 ? aim / weight : vec3(0.0), 0.0);
}
