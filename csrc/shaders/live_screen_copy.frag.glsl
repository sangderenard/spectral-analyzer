#version 430 core
/*
 * live_screen_copy.frag.glsl -- the cheapest screen: one fetch, written as is.
 * For a picture that is already display-ready (a video frame, a rendered page).
 */
in vec2 vPicture;
uniform sampler2D uPicture;
out vec4 FragColor;

void main() {
    FragColor = vec4(texture(uPicture, vPicture).rgb, 1.0);
}
