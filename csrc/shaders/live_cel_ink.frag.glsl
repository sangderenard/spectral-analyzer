#version 430 core
/*
 * live_cel_ink.frag.glsl -- the cartoon shader's lines: one pass over the
 * finished picture (live_fullscreen.vert.glsl), ten fetches a pixel, whatever
 * the house holds.
 *
 * A line is drawn where, across a pixel's diagonals,
 *   the depth bends     an outline: one thing in front of another. The test
 *                       is the depth's second difference, which is zero
 *                       across any flat surface however slanted, so floors
 *                       and walls stay clean to the horizon
 *   the facing turns    a crease or corner
 *   the instance changes  a cell: every part gets its own line, so small
 *                       detail stays drawn. Cell lines are lighter than
 *                       outlines (uCellInk) and fade out by uInkReach, so
 *                       dense or far-off detail does not clot into black
 * The pen wanders a little and its width varies; uBoil steps a few times a
 * second so the lines redraw themselves like hand animation.
 *
 * With a camera lens the picture is made in three steps, so that what is out of
 * focus blurs and the ink over it stays sharp: this shader's paint and sky alone
 * (uPart 1), the lens pass, then the lines alone over it (uPart 2). Without one
 * it is a single pass (uPart 0).
 */
in vec2 vAt;

uniform sampler2D uPaint;   // live_cel target 0
uniform sampler2D uCells;   // live_cel target 1
uniform sampler2D uDepth;   // the depth the solid surfaces left
uniform vec2 uPixel;        // 1 / the picture's size
uniform vec2 uPlanes;       // near, far, metres
uniform float uLine;        // the line's half width, pixels
uniform float uWobble;      // how far the pen wanders, pixels (0 steady)
uniform float uBoil;        // any number that changes a few times a second
uniform float uInkReach;    // metres to where cell lines have faded out
uniform float uCellInk;     // how strong a cell line is beside an outline, 0..1
uniform vec3 uInk;          // the line's colour, display values
uniform vec3 uSkyLow;       // the backdrop at the bottom of the picture
uniform vec3 uSkyHigh;      // and at the top
uniform int uPart;          // 0 the whole picture; 1 paint and sky, no lines; 2 the lines alone, premultiplied

out vec4 FragColor;

// How much ink is on this pixel, 0..1.
float lines() {
    vec2 wander = vec2(sin(vAt.y * 61.0 + uBoil * 1.7) + sin(vAt.x * 37.0 - uBoil),
                       cos(vAt.x * 53.0 + uBoil * 1.3) + cos(vAt.y * 29.0 + uBoil * 0.7));
    vec2 at = vAt + wander * (0.5 * uWobble) * uPixel;
    vec2 o = uPixel * uLine * (1.0 + 0.35 * sin(vAt.x * 17.0 + vAt.y * 23.0 + uBoil));
    // Whole pixels, from a pixel's centre. A flat surface's depth then has no second difference at all, however
    // steeply it runs from the eye; between pixels the nearest ones are read unevenly, and a far floor inks itself.
    at = (floor(at / uPixel) + 0.5) * uPixel;
    o = max(floor(o / uPixel + 0.5), vec2(1.0)) * uPixel;

    float zc = texture(uDepth, at).r;
    float za = texture(uDepth, at - o).r;
    float zb = texture(uDepth, at + o).r;
    float zd = texture(uDepth, at + vec2(-o.x, o.y)).r;
    float ze = texture(uDepth, at + vec2(o.x, -o.y)).r;
    vec4 ca = texture(uCells, at - o);
    vec4 cb = texture(uCells, at + o);
    vec4 cd = texture(uCells, at + vec2(-o.x, o.y));
    vec4 ce = texture(uCells, at + vec2(o.x, -o.y));

    float span = uPlanes.y - uPlanes.x;
    float eye = uPlanes.x * uPlanes.y / (uPlanes.y - zc * span);
    float bend = abs(za + zb - 2.0 * zc) + abs(zd + ze - 2.0 * zc);
    float outline = smoothstep(0.015, 0.04, bend * eye * span / (uPlanes.x * uPlanes.y));

    float turn = max(1.0 - dot(ca.rgb * 2.0 - 1.0, cb.rgb * 2.0 - 1.0),
                     1.0 - dot(cd.rgb * 2.0 - 1.0, ce.rgb * 2.0 - 1.0));
    float crease = smoothstep(0.30, 0.55, turn) * (1.0 - smoothstep(uInkReach, 2.5 * uInkReach, eye));
    crease *= mix(uCellInk, 1.0, smoothstep(0.55, 0.95, turn));   // a soft crease is a light line, a square corner a full one

    float cell = step(0.002, abs(ca.a - cb.a) + abs(cd.a - ce.a)) * uCellInk
               * (1.0 - smoothstep(0.5 * uInkReach, uInkReach, eye));

    return max(outline, max(crease, cell));
}

void main() {
    float ink = uPart == 1 ? 0.0 : lines();
    if (uPart == 2) {
        FragColor = vec4(uInk * ink, ink);
        return;
    }
    vec4 paint = texture(uPaint, vAt);
    vec3 color = paint.rgb + (1.0 - paint.a) * mix(uSkyLow, uSkyHigh, vAt.y);
    FragColor = vec4(mix(color, uInk, ink), 1.0);
}
