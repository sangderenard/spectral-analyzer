#version 430 core
/*
 * live_base.frag.glsl -- the base shader for live play, pixel stage.
 *
 * No table reads, no loops, three filtered fetches: the sun's shadow and the
 * two halves of the lamp box. Light on a surface is:
 *   the sun            Lambert, times its shadow
 *   the sky            a hemisphere: one colour from above, one from below,
 *                      times how much sky reaches the place
 *   the lamps          all of them, from the lamp box, whatever their number
 *   a sun highlight    Blinn-Phong, strength and width from the gloss
 * Emitting surfaces show their own colour on top. Then haze toward the sky's
 * colour, exposure, the ACES curve and the sRGB step.
 *
 * Output is premultiplied. The solid draw sets uSolid to 1; glass is drawn
 * after it, back to front, with uSolid 0 and ONE, ONE_MINUS_SRC_ALPHA.
 */
in vec3 vNormal;
in vec3 vToEye;
in vec3 vShadow;
in vec3 vLampAt;
in float vClear;
flat in vec4 vBase;
flat in vec4 vGlow;

uniform vec3 uSunDir;       // unit, toward the sun, house frame
uniform vec3 uSunColor;     // the sun's light on a surface facing it
uniform vec3 uSkyUp;        // the sky's light on a surface facing up
uniform vec3 uSkyDown;      // the ground's light on a surface facing down
uniform vec3 uHazeColor;
uniform float uExposure;
uniform float uSolid;       // 1: the solid draw, coverage is whole
uniform sampler2DArrayShadow uSunShadowMap;   // the house's shadow array, with the card's compare
uniform float uSunShadowLayer;                // the sun's layer in it
uniform float uShadowBias;                    // depth taken off before the compare
uniform sampler3D uLampLight;   // the lamp box: rgb all lamps summed, a how much sky the cell sees
uniform sampler3D uLampAim;     // xyz mean direction to the lamps, its length how one-sided
uniform float uLampBounce;      // the share of lamp light that comes off the room, the same on every facing

// The layers. Each is the host's to switch, by the names Studio Phong
// already uses where it has the same term, so one set of switches drives
// whichever shader draws.
uniform bool uShadowEnabled;    // the sun's shadow
uniform bool uEnableSpecular;   // the sun's highlight
uniform bool uSkyLight;         // light from the sky
uniform bool uLampsEnabled;       // light from the lamps
uniform bool uGlow;             // emitting surfaces show their colour
uniform bool uStudioAlbedoOnly; // the surface's colour alone, no light
uniform bool uLinearOutput;     // scene light out, undisplayed: the lens pass exposes it

// The wall projector: its lamp's light with its picture in it, on what its
// beam reaches (Marble Studio Phong's light 1 and wallProjectionColor).
uniform bool uWallOn;
uniform mat4 uWallProj;            // house -> the projector's clip space (the shadow array's layer 1)
uniform sampler2D uWallPicture;
uniform bool uWallFlip;            // live video is held bottom row first
uniform vec3 uWallLamp;            // the lamp's place, house frame
uniform vec3 uWallColor;           // its colour times its strength
uniform float uWallSoft;           // its emitter's size term, added to the squared distance
uniform vec3 uEye;

out vec4 FragColor;

// The sun's lit share of this pixel: the house's own sun depth picture (a
// layer of its shadow array), compared and filtered by the card. Outside the
// picture nothing shades.
float sunLit() {
    if (!uShadowEnabled) return 1.0;
    if (any(lessThanEqual(vShadow, vec3(0.0))) || any(greaterThanEqual(vShadow, vec3(1.0)))) return 1.0;
    // A sun shadow lets 0.18 of the sun through, as Marble Studio Phong's does, so the two pictures agree in the
    // shade when the SHADER switch turns from one to the other.
    return mix(0.18, 1.0, texture(uSunShadowMap, vec4(vShadow.xy, uSunShadowLayer, vShadow.z - uShadowBias)));
}

vec3 wallLight(vec3 world, vec3 N) {
    vec4 clip = uWallProj * vec4(world, 1.0);
    if (clip.w <= 0.0 || abs(clip.z) >= clip.w) return vec3(0.0);
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = 0.5 + 0.5 * ndc.xy * vec2(1.0, -1.0);
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
    if (uWallFlip) uv.y = 1.0 - uv.y;
    vec3 to = uWallLamp - world;
    float r2 = max(dot(to, to), 1e-8);
    float lit = uShadowEnabled
        ? texture(uSunShadowMap, vec4(ndc.xy * 0.5 + 0.5, 1.0, ndc.z * 0.5 + 0.5 - uShadowBias)) : 1.0;
    return uWallColor * texture(uWallPicture, uv).rgb
         * (max(dot(N, to * inversesqrt(r2)), 0.0) * lit / (r2 + uWallSoft));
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
    if (uWallOn && uLampsEnabled) lamps += wallLight(uEye - vToEye, N);
    vec3 color = vBase.rgb * (uStudioAlbedoOnly ? vec3(1.0) : uSunColor * sun + sky + lamps);

    float gloss = vGlow.a;
    float highlight = pow(max(dot(N, normalize(uSunDir + V)), 0.0), mix(8.0, 160.0, gloss));
    if (uEnableSpecular && !uStudioAlbedoOnly) color += uSunColor * (highlight * gloss * sun);

    if (uGlow) color += vGlow.rgb;
    color = mix(uHazeColor, color, vClear);

    // Display: exposure, the ACES curve, sRGB. With a lens pass after
    // this one the light goes out as it is and the lens exposes it.
    color = max(color, vec3(0.0));
    if (!uLinearOutput) {
        color *= uExposure;
        color = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
        color = mix(color * 12.92, 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), color));
    }

    // Glass gains coverage toward grazing angles (Schlick, 4 % head on).
    float away = 1.0 - max(dot(N, V), 0.0);
    float away2 = away * away;
    float through = max(vBase.a, uSolid);
    float coverage = through + (1.0 - through) * (0.04 + 0.96 * away2 * away2 * away);
    FragColor = vec4(color * coverage, coverage);
}
