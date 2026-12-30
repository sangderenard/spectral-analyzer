"""T1.2 in the native tracer: light through a body of the scene, told from the exact ray and from the Python march."""
import numpy as np
import pytest

import _spectral_kernels as native
from camera_designer import volume_march as vm
from camera_designer import volume_march_native as vmn
from mat_flags import MAX_SPECTRAL_BANDS

C = 299792458.
LANES_UM = np.array([.45, .55, .65])


def _box(size, at=(0., 0., 0.)):
    c = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size + at
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([c[[q[i] for i in corner]] for q in quads for corner in ((0, 1, 2), (0, 2, 3))])


def _tracer(triangles, body=None, **stages):
    across = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    tracer = native.RayTracer(
        len(triangles), np.ascontiguousarray(triangles.reshape(-1, 9), np.float64),
        np.ascontiguousarray(across / np.linalg.norm(across, axis=1)[:, None]), np.zeros(len(triangles), np.int32),
        np.zeros((MAX_SPECTRAL_BANDS, 12), np.float32), 1, C / (LANES_UM * 1e-6), C, np.zeros(len(LANES_UM)))
    group = body.register(tracer, LANES_UM) if body else None
    tracer.ensure_pipeline(max_children=2, min_amplitude=1e-12, seed=5, **stages)
    return tracer, group


def _run(tracer, origin, direction, lane, bounces=12):
    """Records of one ray per row, each with its own tag."""
    amplitude = np.zeros((len(origin), len(LANES_UM)), np.complex128)
    amplitude[np.arange(len(origin)), lane] = 1.
    tracer.submit_rays(np.ascontiguousarray(origin, np.float64), np.ascontiguousarray(direction, np.float64), amplitude,
                       tags=np.arange(1, len(origin) + 1, dtype=np.uint64), max_bounces=bounces, min_amplitude=1e-12,
                       max_children=2, seed=5)
    parts = []
    while True:
        idle = not tracer.in_flight_count()
        got = tracer.drain_records(65536)
        if len(got["kind"]):
            parts.append(got)
        elif idle:
            break
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if np.ndim(parts[0][key])}


def _power(records, rows):
    return np.square(records["amp_re"][rows]).sum(1) + np.square(records["amp_im"][rows]).sum(1)


def test_the_header_holds_the_laws_as_they_are_written():
    assert vmn.HEADER.read_text(encoding="utf-8") == vmn.native_laws()


@pytest.mark.parametrize("lane", [0, 2])
def test_a_ray_straight_through_a_tilted_slab_is_the_exact_ray(lane):
    slab = _box((.01, .2, .2))
    tracer, _ = _tracer(slab, vmn.VolumeBody("slab", np.arange(12), vm.glass("N-BK7")))
    count, tilt = 4000, np.radians(35.)
    d = np.array([np.cos(tilt), np.sin(tilt), 0.])
    start = np.array([-.02, 0., .013])
    got = _run(tracer, np.tile(start, (count, 1)), np.tile(d, (count, 1)), np.full(count, lane))
    tracer.stop_pipeline()
    out = np.flatnonzero((got["kind"] == 2) & (got["path_at_seg"] == 0) & (got["pos"][:, 0] > 0) & (got["bounce"] == 1))
    inside = got["kind"] == 4
    # those that crossed once
    once = out[[(inside & (got["tag"] == got["tag"][i])).sum() == 1 for i in out]]
    n = float(vm.glass("N-BK7").index(LANES_UM[lane] * 1e-6))
    within = np.arcsin(np.sin(tilt) / n)
    before, through = .015 / np.cos(tilt), .01 / np.cos(within)
    leaves = np.array([.005, .015 * np.tan(tilt) + .01 * np.tan(within), .013])
    assert got["pos"][once] == pytest.approx(np.tile(leaves, (len(once), 1)), abs=2e-9)
    assert got["dir"][once] == pytest.approx(np.tile(d, (len(once), 1)), abs=2e-7)
    assert got["path_len"][once] == pytest.approx(before + n * through, rel=2e-7)
    strike = {int(got["tag"][i]): i for i in np.flatnonzero((got["kind"] == 0) & (got["bounce"] == 0))}
    first = np.array([strike[int(got["tag"][i])] for i in once])
    a = got["amp_re"][once, lane] + 1j * got["amp_im"][once, lane]
    b = got["amp_re"][first, lane] + 1j * got["amp_im"][first, lane]
    phase = np.exp(2j * np.pi * n * through / (LANES_UM[lane] * 1e-6))
    # the payload holds the index as a 32 bit float: its rounding, over the whole path inside, is all that may differ
    rounding = 2. ** -24 * 2 * np.pi * n * through / (LANES_UM[lane] * 1e-6)
    assert a / b == pytest.approx(np.full(len(once), phase), abs=rounding)
    r = float(vm.law("face", n1=1., n2=n, ci=np.cos(tilt))["reflectance"][0])
    share = (1 - r) ** 2
    assert len(once) / count == pytest.approx(share, abs=4 * np.sqrt(share * (1 - share) / count))


def test_a_cloudy_body_gives_back_every_ray_and_sends_it_where_the_march_does():
    medium = vm.library_medium("opal_glass")
    slab = _box((.012, .05, .05))
    count, lane = 20000, 1
    draw = np.random.default_rng(2)
    start = np.column_stack([np.full(count, -.02), draw.uniform(-.01, .01, (count, 2))])
    d = np.tile([1., 0., 0.], (count, 1))
    tracer, group = _tracer(slab, vmn.VolumeBody("slab", np.arange(12), medium, record=False))
    got = _run(tracer, start, d, np.full(count, lane))
    stats = tracer.get_manifold_gid_stats(group)
    tracer.stop_pipeline()
    assert not (got["kind"] == 4).any()
    out = np.flatnonzero(got["kind"] == 2)
    assert len(out) == count == len(np.unique(got["tag"][out])), stats
    strike = np.flatnonzero((got["kind"] == 0) & (got["bounce"] == 0))
    assert _power(got, out).sum() == pytest.approx(_power(got, strike).sum(), rel=1e-5)
    body = vm.Body(slab)
    told = vm.march(body, medium, start, d, LANES_UM[lane] * 1e-6, seed=9)
    body.close()
    for value, other in ((got["dir"][out], told["direction"]),
                         (got["path_len"][out][:, None], told["path_m"][:, None])):
        error = np.sqrt(value.var(0) / count + other.var(0) / count)
        assert np.all(np.abs(value.mean(0) - other.mean(0)) < 4.5 * error + 1e-9)
    forward, other = (got["dir"][out][:, 0] > 0).mean(), (told["direction"][:, 0] > 0).mean()
    assert abs(forward - other) < 4.5 * np.sqrt(2 * other * (1 - other) / count)


def test_absorption_takes_what_the_chord_says():
    medium = vm.Medium("tinted", vm.glass("N-BK7").index, None, lambda w: np.full(np.shape(w), 40.))
    slab = _box((.01, .2, .2))
    tracer, _ = _tracer(slab, vmn.VolumeBody("slab", np.arange(12), medium))
    got = _run(tracer, np.tile([-.02, .003, .001], (400, 1)), np.tile([1., 0., 0.], (400, 1)), np.full(400, 1))
    tracer.stop_pipeline()
    first = np.flatnonzero((got["kind"] == 4) & (got["seg_start"][:, 0] < 0) & (got["path_at_seg"] < .0151))
    strike = np.flatnonzero((got["kind"] == 0) & (got["bounce"] == 0))
    assert len(first) > 300
    assert _power(got, first) / _power(got, strike).mean() == pytest.approx(np.exp(-.4), rel=1e-5)


def test_the_gpu_stages_refuse_a_body():
    with pytest.raises(Exception):
        tracer, _ = _tracer(_box((.01, .02, .02)), vmn.VolumeBody("slab", np.arange(12), vm.glass("N-BK7")),
                            use_gpu_compute=True, gpu_all_stages=True, shader_dir="csrc/shaders")
        tracer.submit_rays(np.array([[-.02, 0., 0.]]), np.array([[1., 0., 0.]]), np.ones((1, 3), np.complex128),
                           use_gpu_compute=True, gpu_all_stages=True, shader_dir="csrc/shaders")


def test_a_job_body_is_its_own_triangles_and_must_be_closed():
    box = _box((.01, .01, .01))
    scene = np.concatenate([np.zeros((3, 3, 3)), box])
    row = {"part": "cube", "start": 5, "count": 12, "medium": {"glass": "N-BK7"}}
    body, = vmn.placed_volume_bodies({"volume_bodies": [row]}, list(range(5, 17)), 3, scene)
    assert body.triangles.tolist() == list(range(3, 15))
    with pytest.raises(ValueError, match="closed"):
        vmn.placed_volume_bodies({"volume_bodies": [dict(row, count=11)]}, list(range(5, 17)), 3, scene)
    assert vmn.placed_volume_bodies({}, [], 0, scene) == ()
