#version 430 core
/*
 * live_screen_linear.frag.glsl -- a screen's picture as the light its face gives off.
 *
 * Marble Studio Phong adds a screen's picture to the surface as emitted
 * light and lets the display curve expose it with the rest of the scene.
 * This does the same for a screen drawn as its own quad: the picture is the
 * light, times the camera's exposure, through the same curve.
 *
 *   uDecode         the picture holds display values that are to be read as
 *                   light (the Lab TV: value ^ 2.2)
 *   uPictureGain    the camera's exposure
 *   uLinearOutput   a lens pass follows: the light goes out as it is and the
 *                   lens exposes it
 */
in vec2 vPicture;

uniform sampler2D uPicture;
uniform float uPictureGain;
uniform bool uDecode;
uniform bool uLinearOutput;

out vec4 FragColor;

void main() {
    vec3 color = max(texture(uPicture, vPicture).rgb, vec3(0.0));
    if (uDecode) color = pow(color, vec3(2.2));
    if (!uLinearOutput) {
        color *= uPictureGain;
        color = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
        color = mix(color * 12.92, 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), color));
    }
    FragColor = vec4(color, 1.0);
}
