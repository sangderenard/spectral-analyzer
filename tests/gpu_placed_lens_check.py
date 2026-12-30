"""The T2 compute stage solves a placed lens in its own frame: exact against CompoundLens.

Run directly, on a machine with an OpenGL 4.3 display (pytest's conftest stubs pygame):
    python tests/gpu_placed_lens_check.py
"""
import ctypes
import math
from pathlib import Path
import sys

import numpy as np
from OpenGL import GL
import pygame

sys.path.insert(0, str(Path(__file__).parents[1]))
from camera_designer.compound_optics import CompoundLens, ConicSurface, TerminationReason
from camera_designer.glass_catalog import glass

BANDS = 32
STRIDE = 29 + 2 * BANDS
WAVELENGTHS_UM = (.45, .532, .65)
LIGHT_M_S = 299792458.0


def achromat():
    crown, flint = glass("N-BK7"), glass("SF5")
    n1, n2 = (np.array([g.n(w) for w in WAVELENGTHS_UM]) for g in (crown, flint))
    d1, d2 = crown.n(.5875618), flint.n(.5875618)
    lens = CompoundLens()
    lens.add(ConicSurface(-.004, .0615, 1., d1, .0125, n_after_spectral=n1))
    lens.add(ConicSurface(.002, -.0446, d1, d2, .0125, n_before_spectral=n1, n_after_spectral=n2))
    lens.add(ConicSurface(.0045, -.1295, d2, 1., .0125, n_before_spectral=n2))
    return lens


def frame():
    """A lens standing in the room, its axis off every world axis."""
    x = np.array([.36, .48, .8])
    y = np.cross((0., 0., 1.), x)
    y /= np.linalg.norm(y)
    return np.array([3.1, 1.2, -4.7]), np.stack((x, y, np.cross(x, y)))


def refine():
    pygame.display.init()
    for name, value in ((pygame.GL_CONTEXT_MAJOR_VERSION, 4), (pygame.GL_CONTEXT_MINOR_VERSION, 3)):
        pygame.display.gl_set_attribute(name, value)
    pygame.display.set_mode((16, 16), pygame.OPENGL | pygame.HIDDEN)
    source = Path(__file__).parents[1] / "csrc/shaders/ray_refine.comp.glsl"
    shader = GL.glCreateShader(GL.GL_COMPUTE_SHADER)
    GL.glShaderSource(shader, source.read_text(encoding="utf-8"))
    GL.glCompileShader(shader)
    assert GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS), GL.glGetShaderInfoLog(shader)
    program = GL.glCreateProgram()
    GL.glAttachShader(program, shader)
    GL.glLinkProgram(program)
    assert GL.glGetProgramiv(program, GL.GL_LINK_STATUS), GL.glGetProgramInfoLog(program)
    return program


def dispatch(program, payload, positions, directions, bands, *, events=0):
    count = len(positions)
    hits = np.zeros((count, STRIDE), np.float32)
    hits[:, 0:3], hits[:, 6:9] = positions, directions
    integers = hits.view(np.int32)
    integers[:, 28 + 2 * BANDS] = np.arange(1, count + 1)
    hits[np.arange(count), 28 + bands] = 1.
    counters = np.zeros(32, np.uint32)
    counters[0] = count
    kind, group = np.array([5], np.int32), np.zeros(16, np.float32)
    buffers = [hits, np.zeros(16, np.float32), np.zeros(1, np.int32), kind, group, counters,
               np.asarray(payload, np.float32), np.zeros(max(1, events) * 28, np.float32)]
    names = np.atleast_1d(GL.glGenBuffers(len(buffers)))
    for binding, (name, data) in enumerate(zip(names, buffers)):
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, name)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_COPY)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, binding, name)
    GL.glUseProgram(program)
    where = lambda name: GL.glGetUniformLocation(program, name)
    GL.glUniform1i(where("n_tris"), 1)
    GL.glUniform1i(where("n_groups"), 1)
    GL.glUniform1i(where("n_bands"), len(WAVELENGTHS_UM))
    GL.glUniform1fv(where("freq_hz"), len(WAVELENGTHS_UM),
                    np.array([LIGHT_M_S / (w * 1e-6) for w in WAVELENGTHS_UM], np.float32))
    GL.glUniform1i(where("bdpt_max_optical"), events)
    GL.glUniform1i(where("bdpt_optical_base"), 0)

    query = np.atleast_1d(GL.glGenQueries(1))
    GL.glBeginQuery(GL.GL_TIME_ELAPSED, query[0])
    GL.glDispatchCompute((count + 63) // 64, 1, 1)
    GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)
    GL.glEndQuery(GL.GL_TIME_ELAPSED)

    def read(binding, like):
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, names[binding])
        out = np.empty_like(like)
        GL.glGetBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, out.nbytes, out.ctypes.data_as(ctypes.c_void_p))
        return out
    result = read(0, hits), read(7, buffers[7]).reshape(-1, 28), read(5, counters)
    elapsed = ctypes.c_uint64()
    GL.glGetQueryObjectui64v(query[0], GL.GL_QUERY_RESULT, ctypes.byref(elapsed))
    GL.glDeleteBuffers(len(names), names)
    GL.glDeleteQueries(1, query)
    return *result, elapsed.value


def rays(count, seed=3):
    """Rays entering the front face, in the lens's frame, one wavelength each."""
    rng = np.random.default_rng(seed)
    radius, angle = .009 * np.sqrt(rng.random(count)), 2 * math.pi * rng.random(count)
    origins = np.stack((np.full(count, -.004), radius * np.cos(angle), radius * np.sin(angle)), 1)
    directions = np.concatenate((np.ones((count, 1)), rng.uniform(-.1, .1, (count, 2))), 1)
    return origins, directions / np.linalg.norm(directions, axis=1)[:, None], rng.integers(0, 3, count)


def exact(lens, origins, directions, bands):
    out = []
    for origin, direction, band in zip(origins, directions, bands):
        single = CompoundLens()
        for s in lens.elements:
            before = s.n_before if s.n_before_spectral is None else s.n_before_spectral[band]
            after = s.n_after if s.n_after_spectral is None else s.n_after_spectral[band]
            single.add(ConicSurface(s.x_pos, s.R_curvature, float(before), float(after), s.aperture_r))
        # the exact tracer looks forward only; start the ray a centimetre back
        start = single.trace(origin - .01 * direction, direction)
        assert start.reason is TerminationReason.PASSED
        out.append((*start.intercepts[-1], *start.direction, start.opl - .01))
    return np.array(out)


def check_placed_lens(refine):
    lens, (centre, axes) = achromat(), frame()
    origins, directions, bands = rays(256)
    expected = exact(lens, origins, directions, bands)
    payload = lens.build_native_payload(origin_m=centre, axes_world=axes)
    hits, events, counters, _ = dispatch(
        refine, payload, centre + origins @ axes, directions @ axes, bands, events=256 * 3)
    flags = hits.view(np.uint32)[:, 16]
    assert np.all(flags & 4) and not np.any(flags & 8)
    # float32 holds a point 5 m from the origin to half a micrometre
    grain = float(np.spacing(np.float32(np.abs(centre).max())))
    np.testing.assert_allclose((hits[:, :3] - centre) @ axes.T, expected[:, :3], atol=8 * grain)
    np.testing.assert_allclose(hits[:, 6:9] @ axes.T, expected[:, 3:6], atol=8 * grain / .0446)
    np.testing.assert_allclose(hits[:, 12], expected[:, 6], atol=8 * grain)
    # every recorded crossing lies on its surface, in the world
    assert counters[4] == 256 * 3
    local = (events[:, 3:6] - centre) @ axes.T
    surface = events.view(np.uint32)[:, 1] >> 16
    x, r = np.array([-.004, .002, .0045])[surface], np.array([.0615, -.0446, -.1295])[surface]
    sag = np.sum(local[:, 1:] ** 2, 1) / (r * (1 + np.sqrt(1 - np.sum(local[:, 1:] ** 2, 1) / r ** 2)))
    np.testing.assert_allclose(local[:, 0], x + sag, atol=8 * grain)


def check_unframed_lens(refine):
    lens = achromat()
    origins, directions, bands = rays(64)
    hits = dispatch(refine, lens.build_gpu_payload(), origins, directions, bands)[0]
    expected = exact(lens, origins, directions, bands)
    np.testing.assert_allclose(hits[:, :3], expected[:, :3], atol=1e-6)
    np.testing.assert_allclose(hits[:, 6:9], expected[:, 3:6], atol=1e-5)


def main():
    program = refine()
    print(GL.glGetString(GL.GL_RENDERER).decode())
    check_placed_lens(program)
    check_unframed_lens(program)
    lens, (centre, axes) = achromat(), frame()
    origins, directions, bands = rays(1_000_000)
    payload = lens.build_native_payload(origin_m=centre, axes_world=axes)
    nanoseconds = dispatch(program, payload, centre + origins @ axes, directions @ axes, bands)[3]
    print(f"placed and unframed lenses match; 1,000,000 rays through 3 surfaces: {nanoseconds / 1e6:.2f} ms")
    pygame.display.quit()


if __name__ == "__main__":
    main()
