"""Directional spectral radiance for rays that leave the scene."""

import numpy as np


_GLSL = """
uniform sampler2D uStudioSky;
uniform vec3 uStudioSkyAzimuth;
vec3 studio_sky_radiance(vec3 direction) {
    if (direction.y < 0.0) return vec3(0.0);
    float elevation = asin(clamp(direction.y, 0.0, 1.0));
    vec3 horizontal = vec3(direction.x, 0.0, direction.z);
    float horizontal_length = length(horizontal);
    float azimuth = horizontal_length > 1e-6
        ? acos(clamp(dot(horizontal, uStudioSkyAzimuth) / horizontal_length, -1.0, 1.0)) : 0.0;
    vec2 samples = vec2(azimuth / PI, sqrt(elevation / (0.5 * PI)));
    vec2 size = vec2(textureSize(uStudioSky, 0));
    return texture(uStudioSky, (samples * (size - 1.0) + 0.5) / size).rgb;
}
"""


def with_sky_boundary(shader):
    miss = "if (hit_id < 0 || tp_max < 0.003) break;"
    main = "\nvoid main() {"
    if shader.count(miss) != 1 or shader.count(main) != 1:
        raise ValueError("The sensor shader has no unique sky boundary")
    return shader.replace(main, _GLSL + main, 1).replace(miss, """
            if (hit_id < 0) {
                vec3 sky = studio_sky_radiance(rd);
                for (int i = 0; i < 3; ++i) lum[i] += throughput[i] * sky[i];
                break;
            }
            if (tp_max < 0.003) break;
""", 1)


def upload(radiance):
    from OpenGL.GL import (GL_CLAMP_TO_EDGE, GL_FLOAT, GL_LINEAR, GL_RGB, GL_RGB32F, GL_TEXTURE_2D,
                           GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T,
                           glBindTexture, glGenTextures, glTexImage2D, glTexParameteri)

    samples = np.ascontiguousarray(radiance, dtype=np.float32)
    height, width, _ = samples.shape
    texture = int(glGenTextures(1))
    glBindTexture(GL_TEXTURE_2D, texture)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, width, height, 0, GL_RGB, GL_FLOAT, samples)
    for parameter, value in ((GL_TEXTURE_MIN_FILTER, GL_LINEAR), (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                             (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)):
        glTexParameteri(GL_TEXTURE_2D, parameter, value)
    return texture
