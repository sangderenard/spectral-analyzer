"""Per-pixel probability of interest for Studio sensor sweeps (owner, 2026-12-05).

"We just want to nudge probability of interest": a sweep traces pixel p with probability q_p and
weighs what it records by 1 / q_p (Horvitz-Thompson), so every pixel's expected contribution is
unchanged and the sensor's running sum keeps its units; a pixel that is already settled costs
q_p of a sweep instead of a whole one.  Unlike stopping, nothing is cut to zero: q never falls
below a declared floor, so a pixel that looked settled by chance keeps being visited.

The decision is one uniform draw per pixel per sweep, from the pixel and the sweep (the
sensor's pass count), independent of the samples the pixel then traces.

q per pixel comes from a basis term's own loops (studio_static_light.basis_frames): the term's
per-loop unit image gives each pixel's standard error of the mean, relative to that mean (the
largest over bands with light).  The sweeps needed to reach the exposure's relative error target
scale as (relative error / target)^2, so q = clip((relative error / target)^2, floor, 1).  A pixel
with fewer than two loops of evidence keeps q = 1; a pixel dark in every loop of the term gets
the floor.  The scorer input is the same uncertainty the native sensor priority uses
(sensor_mipmap.h SensorMipPriorityFeaturesGpu.uncertainty); Studio applies it as a sampling
probability, not a top-k selection, so its sum stays an unbiased exposure.
"""
from __future__ import annotations

import numpy as np

VERSION = 1
BINDING = 29

GLSL = r'''
layout(std430,binding=29) readonly buffer StudioPixelInterest { float studio_pixel_interest[]; };
uniform uint uPixelInterestSeed;
float studio_interest_weight = 1.0;
// One draw per pixel per sweep: traced with probability q and weighed 1/q (studio_sensor_interest).
bool studio_pixel_skipped(ivec2 sensor_px, int width) {
    float q = studio_pixel_interest[sensor_px.y * width + sensor_px.x];
    uint s = hash_u((uint(sensor_px.x) * 0x8da6b343u) ^ (uint(sensor_px.y) * 0xd8163841u) ^ uPixelInterestSeed);
    if (rand01(s) >= q) return true;
    studio_interest_weight = 1.0 / q;
    return false;
}
'''

_STORE_FN = 'void sensor_store(int i, ivec2 px, float lum, float cnt) {'
_PIXEL = '    ivec2 sensor_px = px + (tiled_sampling ? uSensorOrigin : ivec2(0));\n'
_STORE = '    lum *= uExposureIntervalWeight;\n'


def with_pixel_interest(source):
    """Install the per-pixel skip and 1/q weight in a Studio sensor source."""
    if 'StudioPixelInterest' in source:
        raise ValueError('pixel interest already installed')
    for seam in (_STORE_FN, _PIXEL, _STORE):
        if source.count(seam) != 1:
            raise ValueError(f'pixel interest seam changed: {seam.strip()}')
    # Declared ahead of sensor_store, which reads the weight.
    source = source.replace(_STORE_FN, GLSL + '\n' + _STORE_FN, 1)
    source = source.replace(_PIXEL, _PIXEL + '    if (studio_pixel_skipped(sensor_px, int(full_size.x))) return;\n', 1)
    return source.replace(_STORE, _STORE + '    lum *= studio_interest_weight;\n', 1)


def settings(config):
    """``exposure_pixel_interest``: None (every pixel every sweep) or {"version": 1, "floor": f}
    with f in (0, 1]; it needs a per-emitter basis exposure with a relative error target."""
    value = config.get('exposure_pixel_interest')
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {'version', 'floor'} or value['version'] != VERSION:
        raise ValueError('exposure_pixel_interest is {"version": 1, "floor": f}')
    floor = float(value['floor'])
    if not 0.0 < floor <= 1.0:
        raise ValueError('exposure_pixel_interest floor must lie in (0, 1]')
    return {'floor': floor}


def interest(total, total_sq, loops, *, target, floor):
    """q per pixel (h, w) from a term's per-loop unit images: their sum and sum of squares
    (h, w, bands) over ``loops`` loops."""
    total = np.asarray(total, np.float64)
    q = np.ones(total.shape[:2], np.float64)
    if loops < 2:
        return q.astype(np.float32)
    mean = total / loops
    variance = np.maximum(np.asarray(total_sq, np.float64) / loops - mean * mean, 0.0) * loops / (loops - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        relative = np.where(mean > 0, np.sqrt(variance / loops) / mean, -np.inf)
    worst = relative.max(axis=-1)
    lit = np.isfinite(worst)
    q[lit] = np.clip((worst[lit] / float(target)) ** 2, floor, 1.0)
    q[~lit] = floor
    return q.astype(np.float32)


class PixelInterest:
    """The probability buffer of one sensor (full image, row-major, q in [floor, 1])."""

    def __init__(self, width, height):
        from OpenGL.GL import glGenBuffers
        self.width, self.height = int(width), int(height)
        self.buffer = int(glGenBuffers(1))
        self.q = None
        self.set(np.ones((self.height, self.width), np.float32))

    def set(self, q):
        from OpenGL.GL import glBindBuffer, glBufferData, GL_SHADER_STORAGE_BUFFER, GL_DYNAMIC_DRAW
        q = np.ascontiguousarray(q, np.float32)
        if q.shape != (self.height, self.width) or not np.all((q > 0.0) & (q <= 1.0)):
            raise ValueError('pixel interest is (height, width) with every q in (0, 1]')
        self.q = q
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        glBufferData(GL_SHADER_STORAGE_BUFFER, q.nbytes, q, GL_DYNAMIC_DRAW)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)

    @property
    def work_fraction(self):
        """Expected fraction of the pixel work a sweep traces."""
        return float(self.q.mean())

    def bind_camera(self, prog, sweep):
        from OpenGL.GL import glBindBufferBase, glGetUniformLocation, glUniform1ui, GL_SHADER_STORAGE_BUFFER
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BINDING, self.buffer)
        seed = (int(sweep) * 2654435761 + 0x6a09e667) & 0xFFFFFFFF
        glUniform1ui(glGetUniformLocation(prog, b'uPixelInterestSeed'), seed)

    def destroy(self):
        from OpenGL.GL import glDeleteBuffers
        if self.buffer:
            glDeleteBuffers(1, [self.buffer])
            self.buffer = 0
