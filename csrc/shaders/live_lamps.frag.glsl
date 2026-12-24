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
 *   uLamps      2 texels a lamp: (position, -), (light at one metre, -)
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

layout(location = 0) out vec4 LampLight;
layout(location = 1) out vec4 LampAim;

void main() {
    vec3 at = uLampBoxLow + vec3(vAt, uLayer) * uLampBoxSize;

    vec3 sum = vec3(0.0);
    vec3 aim = vec3(0.0);
    float weight = 0.0;
    for (int i = 0; i < uLampCount; ++i) {
        vec4 place = texelFetch(uLamps, i * 2);   // xyz its place, w its emitter's size term
        vec3 to = place.xyz - at;
        float r2 = dot(to, to);
        vec3 light = texelFetch(uLamps, i * 2 + 1).rgb / (r2 + place.w);
        float w = dot(light, vec3(0.2126, 0.7152, 0.0722));
        sum += light;
        aim += to * (w * inversesqrt(r2 + 1e-6));
        weight += w;
    }

    float sky = 0.0;
    for (int a = -2; a <= 2; ++a) {
        for (int b = -2; b <= 2; ++b) {
            // 0.35 m up: a cell lying on a roof or on open ground still sees the sky.
            vec4 clip = uSkyView * vec4(at + vec3(float(a) * uSkyStep, 0.35, float(b) * uSkyStep), 1.0);
            sky += texture(uSkyDepth, vec4(clip.xy * 0.5 + 0.5, 0.0, clip.z * 0.5 + 0.5));
        }
    }

    LampLight = vec4(sum, max(sky / 25.0, 0.04));
    LampAim = vec4(weight > 0.0 ? aim / weight : vec3(0.0), 0.0);
}
