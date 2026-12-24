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
in vec3 vMarkAt;
in vec3 vMarkFacing;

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
uniform float uHatch;       // how dark the marks in the shade are (0 none)
uniform float uShadeMarks[8];   // the mix: how much of each mark (see shade marks below)
uniform bool uMarkByCell;       // each part takes one mark from the mix; otherwise they lie together
uniform float uBigDots;         // the big dots' spacing over the dots'
uniform float uMarkSize;        // an animal mark's size, metres

// The layers. Each is the host's to switch, by the names Studio Phong
// already uses where it has the same term, so one set of switches drives
// whichever shader draws.
uniform bool uShadowEnabled;    // the sun's shadow
uniform bool uEnableSpecular;   // the sun's highlight
uniform bool uSkyLight;         // light from the sky
uniform bool uLampsEnabled;       // light from the lamps
uniform bool uGlow;             // emitting surfaces show their colour
uniform bool uStudioAlbedoOnly; // the surface's colour alone, no light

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
uniform float uHatchPitch;        // the pen strokes' and the dots' spacing, pixels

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

// ---- shade marks -----------------------------------------------------
// What the shade is drawn with. Eight marks, each with its own share in
// uShadeMarks: 0 pen strokes, 1 dots, 2 big dots, 3 leopard rosettes,
// 4 cheetah spots, 5 zebra stripes, 6 tiger stripes, 7 giraffe patches.
// Strokes and dots are printed on the picture (sizes in pixels, set by the
// host from the picture's height); the animal marks lie on the part itself
// (sizes in metres) and move with it.
vec2 hash2(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.xx + q.yz) * q.zy);
}

// The nearest point of a scattered grid: its distance, the next nearest's,
// its own random number, and the way to it.
vec3 scatter(vec2 p, out vec2 toward) {
    vec2 cell = floor(p), f = p - cell;
    float d1 = 8.0, d2 = 8.0, own = 0.0;
    toward = vec2(0.0);
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        vec2 g = vec2(float(x), float(y));
        vec2 h = hash2(cell + g);
        vec2 r = g + h - f;
        float d = dot(r, r);
        if (d < d1) { d2 = d1; d1 = d; own = h.x; toward = r; }
        else if (d < d2) d2 = d;
    }
    return vec3(sqrt(d1), sqrt(d2), own);
}

// Dots on a grid turned 45 degrees; they grow as the shade deepens.
float dots(vec2 px, float pitch, float depth) {
    vec2 q = mat2(0.7071, -0.7071, 0.7071, 0.7071) * px / pitch;
    float d = length(fract(q) - 0.5);
    float r = mix(0.20, 0.44, depth);
    float soft = 0.75 / pitch;
    return 1.0 - smoothstep(r - soft, r + soft, d);
}

// One mark at this pixel: 1 where it darkens. `at` is the place on the
// part in mark sizes, `soft` one pixel in the same measure.
float shadeMark(int kind, vec2 px, vec2 at, float soft, float depth) {
    // Under five pixels apart a dot is smaller than a pixel and the print turns to moire.
    float pitch = max(uHatchPitch, 5.0);
    if (kind == 0) return step(0.55, fract((px.x + px.y) / pitch));
    if (kind == 1) return dots(px, pitch, depth);
    if (kind == 2) return dots(px, pitch * max(uBigDots, 1.0), depth);
    float m;
    if (kind == 3) {            // leopard: broken rings, some with a spot inside
        vec2 t;
        vec3 c = scatter(at * 1.05, t);
        float turn = atan(t.y, t.x);
        float d = c.x + (0.05 * sin(3.0 * turn + 6.2832 * c.z) + 0.015 * sin(7.0 * turn + 40.0 * c.z)) * smoothstep(0.1, 0.25, c.x);
        float ring = smoothstep(0.20 - soft, 0.20 + soft, d) * (1.0 - smoothstep(0.38 - soft, 0.38 + soft, d));
        float broken = smoothstep(-0.55, -0.35, sin(2.0 * turn + 17.0 * c.z) + 0.45 * sin(5.0 * turn + 31.0 * c.z));
        float middle = step(0.6, c.z) * (1.0 - smoothstep(0.07 - soft, 0.07 + soft, c.x));
        m = max(ring * broken, middle);
    } else if (kind == 4) {     // cheetah: solid spots of several sizes
        vec2 t;
        vec3 c = scatter(at * 2.2, t);
        float r = mix(0.16, 0.30, c.z);
        m = 1.0 - smoothstep(r - 2.2 * soft, r + 2.2 * soft, c.x);
    } else if (kind == 5) {     // zebra: wide stripes that wander and fork
        float bend = 0.35 * sin(at.x * 1.7 + 1.3 * sin(at.y * 0.6)) + 0.18 * sin(at.x * 0.53 + at.y * 0.44 + 1.7);
        float s = sin(6.2832 * (at.y * 0.9 + bend));
        float wide = 0.3 * sin(at.x * 0.8 + at.y * 0.37);
        m = smoothstep(wide - 6.0 * soft, wide + 6.0 * soft, s);
    } else if (kind == 6) {     // tiger: narrow stripes that taper out
        float s = sin(6.2832 * (at.y * 1.4 + 0.5 * sin(at.x * 0.9 + 1.7 * sin(at.y * 0.45))));
        float taper = abs(fract(at.x * 0.35 + 0.25 * sin(at.y * 0.8)) - 0.5) * 2.0;
        float edge = mix(0.15, 0.97, smoothstep(0.0, 1.0, taper));
        m = smoothstep(edge - 8.0 * soft, edge + 8.0 * soft, s);
    } else {                    // giraffe: patches with pale lines between
        vec2 t;
        vec3 c = scatter(at * 0.9, t);
        m = smoothstep(0.07 - soft, 0.07 + soft, c.y - c.x);
    }
    // Far away a mark is smaller than a pixel: it goes to its even share.
    return mix(m, 0.4, smoothstep(0.25, 0.7, soft));
}

// The marks at this pixel, from the mix.
float shadeMarks(float depth) {
    // The part's own surface, flattened along the axis it faces most.
    vec3 facing = abs(vMarkFacing);
    vec2 on = facing.y >= facing.x && facing.y >= facing.z ? vMarkAt.xz : facing.x >= facing.z ? vMarkAt.zy : vMarkAt.xy;
    float size = max(uMarkSize, 0.01);
    vec2 at = on / size + 37.0 * hash2(vec2(vCell * 4096.0, 0.37));    // every part starts its marks somewhere else
    float soft = clamp(length(fwidth(vMarkAt)) / size, 0.002, 1.0);
    vec2 px = gl_FragCoord.xy;
    float total = 0.0;
    for (int i = 0; i < 8; ++i) total += max(uShadeMarks[i], 0.0);
    if (total <= 0.0) return 0.0;
    if (uMarkByCell) {
        // Each part takes one mark, drawn from the mix by its own number.
        float pick = hash2(vec2(vCell * 4096.0, 0.71)).x * total;
        int kind = 7;
        for (int i = 0; i < 8; ++i) {
            float share = max(uShadeMarks[i], 0.0);
            if (pick < share) { kind = i; break; }
            pick -= share;
        }
        return shadeMark(kind, px, at, soft, depth);
    }
    // All of them laid together, each as strong as its share.
    float m = 0.0;
    for (int i = 0; i < 8; ++i)
        if (uShadeMarks[i] > 0.0) m = max(m, min(uShadeMarks[i], 1.0) * shadeMark(i, px, at, soft, depth));
    return m;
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
    vec3 light = uStudioAlbedoOnly ? vec3(1.0) : uSunColor * sun + sky + lamps;
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);

    // Three tones: 0 shade, 1 mid, 2 lit. The sun cuts them hard: its
    // shadow's edge and the turn of a surface away from it are steps one
    // pixel wide. Lamps and the sky fade with distance, and a step in a fade
    // is an arc across a flat floor; their light raises the tone evenly
    // instead, and the shade's marks thin out toward them.
    float sunLevel = uStudioAlbedoOnly ? 1.0 : dot(uSunColor, luma) * sun * uExposure;
    float soft = fwidth(sunLevel) * 0.75 + 1e-5;
    float tone = smoothstep(uBands.x - soft, uBands.x + soft, sunLevel)
               + smoothstep(uBands.y - soft, uBands.y + soft, sunLevel);
    float roomLevel = dot(sky + lamps, luma) * uExposure;
    tone = max(tone, clamp(roomLevel / uBands.x, 0.0, 1.0)
                   + clamp((roomLevel - uBands.x) / (uBands.y - uBands.x), 0.0, 1.0));
    vec3 tint = mix(mix(uShadeTint, uMidTint, min(tone, 1.0)), uLitTint, max(tone - 1.0, 0.0));

    // The paint: the surface's colour as display values, pushed from grey,
    // and leaning toward the colour of the light that reaches it.
    vec3 paint = pow(clamp(vBase.rgb, 0.0, 1.0), vec3(1.0 / 2.2));
    float grey = dot(paint, vec3(0.299, 0.587, 0.114));
    paint = clamp(grey + (paint - grey) * uPunch, 0.0, 1.0);
    vec3 hue = light / max(max(light.r, light.g), max(light.b, 1e-4));
    vec3 color = paint * tint * mix(vec3(1.0), hue, 0.45);

    // The shade is drawn with marks: full in the shade, half in the mid tone, none in the light.
    float depth = 1.0 - 0.5 * tone;
    if (uHatch > 0.0 && depth > 0.0) color *= 1.0 - uHatch * shadeMarks(depth) * depth;

    // A hard spark on glossy things in the sun, and a bright edge on lit rims.
    float gloss = vGlow.a;
    float spark = pow(max(dot(N, normalize(uSunDir + V)), 0.0), mix(8.0, 160.0, gloss)) * gloss * sun;
    if (uEnableSpecular) color = mix(color, vec3(1.0), 0.85 * smoothstep(0.30, 0.34, spark));
    // The rim is where a rounded surface turns from the eye. A flat face has none, however low the eye looks
    // along it: there the same test draws an arc across a floor.
    float rounded = smoothstep(0.002, 0.02, length(fwidth(N)));
    color += 0.10 * smoothstep(0.66, 0.70, 1.0 - max(dot(N, V), 0.0)) * max(tone - 1.0, 0.0) * rounded;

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
