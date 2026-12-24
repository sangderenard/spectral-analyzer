#version 430 core
/*
 * live_screen.vert.glsl -- a screen in the house: one flat picture.
 *
 * A screen is its own draw of four vertices as a triangle strip, with no
 * vertex buffer. Only the screen's own pixels run a screen shader; no other
 * surface in the house pays for it.
 *
 * Draw it after the solid surfaces, depth test on (LEQUAL), depth write off,
 * with a small polygon offset toward the eye so it sits on its panel.
 */
uniform mat4 uViewProj;      // house -> clip
uniform vec3 uScreenCorner;  // the picture's top left corner, house frame
uniform vec3 uScreenAcross;  // from its left edge to its right edge
uniform vec3 uScreenDown;    // from its top edge to its bottom edge
uniform vec4 uPictureRect;   // the picture coordinate at the top left (xy) and its span (zw)

out vec2 vPicture;

void main() {
    vec2 at = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    vPicture = uPictureRect.xy + at * uPictureRect.zw;
    gl_Position = uViewProj * vec4(uScreenCorner + uScreenAcross * at.x + uScreenDown * at.y, 1.0);
}
