#version 430 core
/*
 * live_fullscreen.vert.glsl -- one triangle over the whole target, no buffers.
 * Draw 3 vertices. Used by the lamp box bake and by the ink pass.
 */
out vec2 vAt;   // 0..1 across the target

void main() {
    vec2 at = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vAt = at;
    gl_Position = vec4(at * 2.0 - 1.0, 0.0, 1.0);
}
