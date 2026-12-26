#version 430 core
/*
 * live_base.vert.glsl -- the vertex stage of the live shaders (base and cel).
 *
 * Written from the ground up for speed; it shares no text with base_material.
 * It takes the house's instance record exactly as the house already uploads
 * it, so the host adds no per-instance data:
 *
 *   per vertex     0 aPos, 1 aNorm
 *   per instance   2 aMaterial, 8..11 aPlacement, 12 aPose, 13 aSegment,
 *                  15 aGlowGain
 *
 * What is the same across an instance is read here, once a vertex, and handed
 * on flat: a pixel never reads a table.
 *
 *   uPoseRows     4 texels a pose: its columns
 *   uSurfaces     2 texels a material: (base rgb, coverage), (glow rgb, gloss)
 *
 * Light is worked out in the house frame, so no light is moved per frame.
 * The lamps' light is read by the pixel stage from the lamp box; this stage
 * only says where in the box the vertex is.
 */
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in int aMaterial;
layout(location = 8) in mat4 aPlacement;
layout(location = 12) in int aPose;
layout(location = 13) in int aSegment;
layout(location = 15) in float aGlowGain;

uniform samplerBuffer uPoseRows;
uniform samplerBuffer uSurfaces;
uniform vec3 uLampBoxLow;          // the box's low corner, metres
uniform vec3 uLampBoxPerMetre;     // 1 / the box's size
uniform vec3 uLampReadOff;         // how far off a surface the box is read, along its normal, in box lengths
uniform mat4 uViewProj;            // house -> clip
uniform mat4 uSunShadow;           // house -> the sun's shadow map clip space (orthographic)
uniform vec3 uEye;                 // the eye, house frame
uniform float uHazeDensity;        // per metre
uniform float uShadowNormalOffset; // metres along the normal before the shadow lookup
uniform int uPhongDigits[30];      // the lit segments of the digit displays, one bit each
uniform int uPhongLedOn;           // the material a lit segment shows

out vec3 vNormal;
out vec3 vToEye;
out vec3 vShadow;
out vec3 vLampAt;                  // where the vertex is in the lamp box, 0..1 each way
out float vClear;                  // 1 near, falling to 0 in the haze
flat out vec4 vBase;
flat out vec4 vGlow;
flat out float vCell;              // one value an instance, for the ink pass
out vec3 vMarkAt;                  // the vertex on its own part, metres: shade marks stay on a part that moves
out vec3 vMarkFacing;              // the part's own normal there

void main() {
    int row = aPose * 4;
    mat4 pose = mat4(texelFetch(uPoseRows, row), texelFetch(uPoseRows, row + 1),
                     texelFetch(uPoseRows, row + 2), texelFetch(uPoseRows, row + 3));
    mat4 model = pose * aPlacement;
    vec4 world = model * vec4(aPos, 1.0);
    vec3 normal = normalize(mat3(model) * aNorm);
    vec3 toEye = uEye - world.xyz;
    vec4 shadow = uSunShadow * vec4(world.xyz + normal * uShadowNormalOffset, 1.0);

    int material = aMaterial;
    if (aSegment >= 0 && (uPhongDigits[aSegment / 8] & (1 << (aSegment % 8))) != 0) material = uPhongLedOn;
    vec4 glow = texelFetch(uSurfaces, material * 2 + 1);


    vNormal = normal;
    vToEye = toEye;
    vShadow = shadow.xyz * 0.5 + 0.5;
    // 0.2 m off the surface: a wall reads the room it faces, not the wall's inside.
    vLampAt = (world.xyz - uLampBoxLow) * uLampBoxPerMetre + normal * uLampReadOff;
    vClear = exp(-uHazeDensity * length(toEye));
    vBase = texelFetch(uSurfaces, material * 2);
    vGlow = vec4(glow.rgb * aGlowGain, glow.a);
    vCell = fract(dot(model[3].xyz, vec3(0.731, 0.517, 0.293)) + float(aMaterial) * 0.6180339);
    vMarkAt = aPos * vec3(length(aPlacement[0].xyz), length(aPlacement[1].xyz), length(aPlacement[2].xyz));
    vMarkFacing = aNorm;
    gl_Position = uViewProj * world;
}
