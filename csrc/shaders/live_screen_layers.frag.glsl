#version 430 core
/*
 * live_screen_layers.frag.glsl -- the map console's monitor: the map with the
 * people drawn over it.
 *
 * The same picture Marble Studio Phong's monitorEmission gives: the screen's
 * face inset by uInset (outside the inset the bezel's dark blue), the view
 * cropped to uCrop (x, y, width, height of the map), and the overlay laid
 * over the map by its alpha. It goes out as the light the face gives off,
 * exposed as live_screen_linear exposes a picture.
 */
in vec2 vPicture;

uniform sampler2D uPicture;   // the map
uniform sampler2D uOverlay;   // the people and marks over it
uniform vec4 uCrop;
uniform vec2 uInset;
uniform float uPictureGain;
uniform bool uLinearOutput;

out vec4 FragColor;

void main() {
    vec2 uv = (vPicture - vec2(0.5)) / uInset + vec2(0.5);
    vec3 color = vec3(0.013, 0.025, 0.046);
    if (all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)))) {
        uv = uCrop.xy + uv * uCrop.zw;
        vec4 over = texture(uOverlay, uv);
        color = mix(texture(uPicture, uv).rgb, over.rgb, over.a);
    }
    color = max(color, vec3(0.0));
    if (!uLinearOutput) {
        color *= uPictureGain;
        color = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
        color = mix(color * 12.92, 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), color));
    }
    FragColor = vec4(color, 1.0);
}
