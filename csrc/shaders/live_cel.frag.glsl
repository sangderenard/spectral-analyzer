#version 430 core
/*
 * live_cel.frag.glsl -- the cartoon shader, pixel stage (vertex stage:
 * live_base.vert.glsl).
 *
 * The same light as the base shader (sun with its shadow, sky, lamps), but
 * the light only picks one of three flat tones: shade, mid, lit. The edges
 * between tones are sharp at any size on screen. Colours are pushed away from
 * grey; shade leans cool and lit leans warm; pen strokes cross the shade; a
 * hard white spark sits on glossy things; distance fades in flat steps.
 *
 * It writes two targets. The second is what live_cel_ink.frag.glsl reads to
 * draw the lines:
 *   target 0  the paint, premultiplied, display values
 *   target 1  rgb the surface's facing, a one value an instance
 * Draw the solid surfaces to both targets; draw glass to target 0 only.
 */
in vec3 vNormal;
in vec3 vToEye;
in vec3 vShadow;
in vec3 vLampAt;
in float vClear;
flat in vec4 vBase;
flat in vec4 vGlow;
flat in float vCell;

uniform vec3 uSunDir;       // unit, toward the sun, house frame
uniform vec3 uSunColor;
uniform vec3 uSkyUp;
uniform vec3 uSkyDown;
uniform vec3 uHazeColor;    // display values
uniform float uSolid;       // 1: the solid draw, coverage is whole
uniform float uExposure;    // the eye's exposure: the bands follow it
uniform sampler2DArrayShadow uSunShadowMap;   // the house's shadow array, with the card's compare
uniform float uSunShadowLayer;                // the sun's layer in it
uniform float uShadowBias;                    // depth taken off before the compare
uniform sampler3D uLampLight;   // the lamp box: rgb all lamps summed, a how much sky the cell sees
uniform sampler3D uLampAim;     // xyz mean direction to the lamps, its length how one-sided
uniform float uLampBounce;      // the share of lamp light that comes off the room, the same on every facing
uniform vec2 uBands;        // the light levels where shade turns to mid, and mid to lit
uniform vec3 uShadeTint;    // what shade does to a paint
uniform vec3 uMidTint;
uniform vec3 uLitTint;      // what full light does to a paint
uniform float uPunch;       // how far colours are pushed from grey (1 leaves them)
uniform float uHatch;       // how dark the pen strokes in the shade are (0 none)

// The layers. Each is the host's to switch, by the names Studio Phong
// already uses where it has the same term, so one set of switches drives
// whichever shader draws.
uniform bool uShadowEnabled;    // the sun's shadow
uniform bool uEnableSpecular;   // the sun's highlight
uniform bool uSkyLight;         // light from the sky
uniform bool uLampsEnabled;       // light from the lamps
uniform bool uGlow;             // emitting surfaces show their colour
uniform bool uStudioAlbedoOnly; // the surface's colour alone, no light

layout(location = 0) out vec4 Paint;
layout(location = 1) out vec4 Cell;

// The sun's lit share of this pixel: the house's own sun depth picture (a
// layer of its shadow array), compared and filtered by the card. Outside the
// picture nothing shades.
float sunLit() {
    if (!uShadowEnabled) return 1.0;
    if (any(lessThanEqual(vShadow, vec3(0.0))) || any(greaterThanEqual(vShadow, vec3(1.0)))) return 1.0;
    return texture(uSunShadowMap, vec4(vShadow.xy, uSunShadowLayer, vShadow.z - uShadowBias));
}

void main() {
    vec3 N = normalize(gl_FrontFacing ? vNormal : -vNormal);
    vec3 V = normalize(vToEye);

    float sun = max(dot(N, uSunDir), 0.0) * sunLit();
    // The lamps: all of them, already summed in the box. A one-sided light
    // falls by the cosine; light from all round gives a quarter of its sum;
    // and some reaches every facing off the room.
    vec4 box = texture(uLampLight, vLampAt);
    vec3 aim = texture(uLampAim, vLampAt).xyz;
    vec3 lamps = uLampsEnabled ? box.rgb * (0.25 * (1.0 - length(aim)) + max(dot(N, aim), 0.0) + uLampBounce) : vec3(0.0);
    vec3 sky = uSkyLight ? mix(uSkyDown, uSkyUp, N.y * 0.5 + 0.5) * box.a : vec3(0.0);
    vec3 light = uStudioAlbedoOnly ? vec3(1.0) : uSunColor * sun + sky + lamps;
    float level = dot(light, vec3(0.2126, 0.7152, 0.0722)) * uExposure;

    // Three tones. The step is one pixel wide wherever it falls.
    float soft = fwidth(level) * 0.75 + 1e-5;
    float tone = smoothstep(uBands.x - soft, uBands.x + soft, level)
               + smoothstep(uBands.y - soft, uBands.y + soft, level);
    vec3 tint = mix(mix(uShadeTint, uMidTint, min(tone, 1.0)), uLitTint, max(tone - 1.0, 0.0));

    // The paint: the surface's colour as display values, pushed from grey,
    // and leaning toward the colour of the light that reaches it.
    vec3 paint = pow(clamp(vBase.rgb, 0.0, 1.0), vec3(1.0 / 2.2));
    float grey = dot(paint, vec3(0.299, 0.587, 0.114));
    paint = clamp(grey + (paint - grey) * uPunch, 0.0, 1.0);
    vec3 hue = light / max(max(light.r, light.g), max(light.b, 1e-4));
    vec3 color = paint * tint * mix(vec3(1.0), hue, 0.45);

    // Pen strokes across the shade.
    float stroke = step(0.55, fract((gl_FragCoord.x + gl_FragCoord.y) * 0.125));
    color *= 1.0 - uHatch * stroke * (1.0 - min(tone, 1.0));

    // A hard spark on glossy things in the sun, and a bright edge on lit rims.
    float gloss = vGlow.a;
    float spark = pow(max(dot(N, normalize(uSunDir + V)), 0.0), mix(8.0, 160.0, gloss)) * gloss * sun;
    if (uEnableSpecular) color = mix(color, vec3(1.0), 0.85 * smoothstep(0.30, 0.34, spark));
    color += 0.10 * smoothstep(0.66, 0.70, 1.0 - max(dot(N, V), 0.0)) * max(tone - 1.0, 0.0);

    // Emitting surfaces show their colour. Distance fades in four flat steps.
    if (uGlow) color = max(color, pow(clamp(vGlow.rgb, 0.0, 1.0), vec3(1.0 / 2.2)));
    color = mix(uHazeColor, color, floor(vClear * 4.0 + 0.5) * 0.25);

    float away = 1.0 - max(dot(N, V), 0.0);
    float away2 = away * away;
    float through = max(vBase.a, uSolid);
    float coverage = through + (1.0 - through) * (0.04 + 0.96 * away2 * away2 * away);
    Paint = vec4(color * coverage, coverage);
    Cell = vec4(N * 0.5 + 0.5, vCell);
}
