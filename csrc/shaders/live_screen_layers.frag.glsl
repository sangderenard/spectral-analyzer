#version 430 core
/*
 * live_screen_layers.frag.glsl -- the map monitor: a picture with a second
 * picture laid over it by the second's own coverage. Two fetches.
 * Both are display-ready and share one picture coordinate.
 */
in vec2 vPicture;
uniform sampler2D uPicture;
uniform sampler2D uOverlay;
out vec4 FragColor;

void main() {
    vec4 over = texture(uOverlay, vPicture);
    FragColor = vec4(mix(texture(uPicture, vPicture).rgb, over.rgb, over.a), 1.0);
}
