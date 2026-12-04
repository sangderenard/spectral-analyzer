"""Real-shader check of the camera's declared emitter laws (RayBundleContract); no jobs.

The camera evaluates p(theta) * pi / cos(theta) of the emitting material's declared law from
the rows appended to its area-NEE view. Compare it with the contract's own tables for the
532 nm laser (a 3.4e-4 rad Gaussian beam), the cool-white LED (in-plane dipole die +
Lambertian phosphor), a Lambertian material (exactly 1) and an unset uniform (exactly 1).
"""
from pathlib import Path
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np


def expected(contract, band, theta):
    t, p = contract.angular.theta[band], contract.angular.pdf[band]
    value = np.interp(theta, t, p) * math.pi / np.cos(theta)
    return np.where(theta > t[-1], 0.0, value)


def main():
    import demo_pluck_gl as renderer
    from OpenGL import GL as gl
    from material_db import MaterialDatabase
    from camera_designer.studio_named_emitters import named_ray_bundle
    from camera_designer.studio_native_emitters import (CAMERA_LAW_WAVELENGTHS_NM,
                                                        camera_emitter_law_rows)
    renderer._ensure_worker_gl_context()
    db = MaterialDatabase.instance()
    keys = {}
    for profile in ("laser_532nm_green", "led_cool_white", "fluorescent_cool_white"):
        name = "emitter_law_gpu_check:" + profile
        db.register(name, dict(albedo=[1, 1, 1], roughness=1, metallic=0, transmission=0, ior=1, opacity=1,
                               ray_bundle=dict(version=1, profile=profile)))
        keys[profile] = db.names().index(name)
    rows = camera_emitter_law_rows(len(db.names()))
    wavelengths = np.asarray(CAMERA_LAW_WAVELENGTHS_NM) / 1000.0
    probe = renderer._GPU_SENSOR_CS.replace("void main() {", "void unused_main() {", 1) + r"""
layout(std430, binding = 27) buffer LawProbe { float probe[]; };
layout(std430, binding = 28) readonly buffer LawDirections { vec4 probe_dir[]; };
uniform float probeFrequency;
void main() {
    uint i = gl_GlobalInvocationID.x;
    // Directions come exact from the host: the GPU's fast sin would blur a laser's tail.
    probe[i] = studio_emitter_law(0, vec3(0.0, 0.0, 1.0), probe_dir[i].xyz, probeFrequency);
}
"""
    programs, buffers, results = [], [], []
    try:
        for source in (renderer._GPU_SENSOR_CS, renderer._GPU_SENSOR_REGION_CS):
            program = renderer._prog((source, gl.GL_COMPUTE_SHADER)); programs.append(program)
            assert gl.glGetProgramiv(program, gl.GL_LINK_STATUS)
        program = renderer._prog((probe, gl.GL_COMPUTE_SHADER)); programs.append(program)
        source_buffer, shade_buffer, out_buffer, dir_buffer = (int(b) for b in gl.glGenBuffers(4))
        buffers += [source_buffer, shade_buffer, out_buffer, dir_buffer]
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, source_buffer)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, rows.nbytes, rows, gl.GL_STATIC_DRAW)
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 5, source_buffer)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, out_buffer)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, 1024 * 4, None, gl.GL_DYNAMIC_READ)
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 27, out_buffer)
        gl.glUseProgram(program)
        cases = [("laser_532nm_green", 1, 8 * 0.532 / (math.pi * 500.0), 1),
                 ("led_cool_white", 2, 0.5 * math.pi * 0.999, 1),
                 ("led_cool_white", 0, 0.5 * math.pi * 0.999, 1),
                 ("fluorescent_cool_white", 1, 0.5 * math.pi * 0.999, 1),
                 ("laser_532nm_green", 1, 8 * 0.532 / (math.pi * 500.0), 0)]
        for profile, band, theta_max, law_row in cases:
            shade = np.zeros((1, 16), np.float32)
            shade[0, 14] = np.asarray([keys[profile]], np.uint32).view(np.float32)[0]
            gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, shade_buffer)
            gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, shade.nbytes, shade, gl.GL_STATIC_DRAW)
            gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 9, shade_buffer)
            gl.glUniform1i(gl.glGetUniformLocation(program, b"uEmitterLawRow"), law_row)
            theta64 = theta_max * np.arange(1024) / 1023.0
            dirs = np.zeros((1024, 4), np.float32)
            dirs[:, 0], dirs[:, 2] = np.sin(theta64), np.cos(theta64)
            gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, dir_buffer)
            gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, dirs.nbytes, dirs, gl.GL_STATIC_DRAW)
            gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 28, dir_buffer)
            frequency = 299792458.0 / (wavelengths[band] * 1e-6)
            gl.glUniform1f(gl.glGetUniformLocation(program, b"probeFrequency"), frequency)
            gl.glDispatchCompute(64, 1, 1)
            gl.glMemoryBarrier(gl.GL_SHADER_STORAGE_BARRIER_BIT)
            gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, out_buffer)
            got = np.frombuffer(gl.glGetBufferSubData(gl.GL_SHADER_STORAGE_BUFFER, 0, 1024 * 4), np.float32).astype(float)
            # The angle the float32 directions actually carry.
            theta = np.arctan2(dirs[:, 0].astype(float), dirs[:, 2].astype(float))
            if law_row == 0 or profile == "fluorescent_cool_white":
                want = np.ones(1024)
            else:
                want = expected(named_ray_bundle(profile, wavelengths), band, theta)
            inside = theta < theta_max * 0.98
            err = np.abs(got - want) / np.maximum(np.abs(want), 1e-6 * want.max())
            err[~inside] = 0.0
            rel = float(err.max())
            worst = int(np.argmax(err))
            results.append(dict(profile=profile, band=int(band), law_row=law_row, max_rel=rel,
                                worst_theta=float(theta[worst]), worst_got=float(got[worst]), worst_want=float(want[worst]),
                                peak=float(got.max()), passed=bool(rel < 2e-3)))
    finally:
        for program in programs:
            gl.glDeleteProgram(program)
        if buffers:
            gl.glDeleteBuffers(len(buffers), buffers)
    print(json.dumps(results, indent=1))
    assert all(r["passed"] for r in results), results


if __name__ == "__main__":
    main()
