#version 430 core
/*
 * live_screen_linear.frag.glsl -- a screen whose picture holds light, not
 * display values (a camera's linear or HDR frame). One fetch, then the same
 * display step the base shader ends with: exposure, the ACES curve, sRGB.
 */
in vec2 vPicture;
uniform sampler2D uPicture;
uniform float uPictureGain;   // the screen's brightness times the view's exposure
out vec4 FragColor;

void main() {
    vec3 color = max(texture(uPicture, vPicture).rgb, vec3(0.0)) * uPictureGain;
    color = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
    color = mix(color * 12.92, 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), color));
    FragColor = vec4(color, 1.0);
}
