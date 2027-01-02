"""T2's Bezier faces: the native trace against the same prescription traced in
float64, from both sides, and the derivative-bearing geometry it rests on."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

kernels = pytest.importorskip("_spectral_kernels")

from camera_designer.compound_optics import (
    BezierSurface, CompoundLens, ConicSurface, FlatSurface, TerminationReason)
sys.path.insert(0, str(Path(__file__).parent))
from test_t2_parametric_context import _register, _tracer

UM = 1e-6
ORIGIN = np.array([.01, -.02, .005])
AXES = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])  # local X, Y, Z in the world


def _relief():
    """A wavy etched face: cubic Bezier pieces, continuous in height and slope."""
    edges = np.arange(0, 62, 2.) * UM
    height = 180e-9 * np.cos(edges / (9 * UM)) * (1 - (edges / (60 * UM)) ** 2) ** 2
    slope = np.gradient(height, edges)
    slope[[0, -1]] = 0.
    step = np.diff(edges)
    b = np.column_stack((height[:-1], height[:-1] + slope[:-1] * step / 3,
                         height[1:] - slope[1:] * step / 3, height[1:]))
    return dict(breakpoints=edges, ordinates_m=b)


def _plate(R=0., k=0.):
    lens = CompoundLens()
    lens.add(FlatSurface(-50 * UM, 1., 1.47, 85 * UM))
    lens.add(BezierSurface(0., R, 1.47, 1., 85 * UM, k, **_relief()))
    return lens


def _ball():
    lens = CompoundLens()
    lens.add(ConicSurface(-300 * UM, 300 * UM, 1., 1.52, 300 * UM))
    lens.add(ConicSurface(300 * UM, -300 * UM, 1.52, 1., 300 * UM))
    return lens


def _departed_lens():
    a = .4e-3
    lens = CompoundLens()
    lens.add(BezierSurface(0., 1.2e-3, 1., 1.52, a, -.6, breakpoints=(0., a * a),
                           ordinates_m=((0., 9 * UM, -6 * UM, 0.),), squared=True))
    lens.add(ConicSurface(.3e-3, -1.5e-3, 1.52, 1., a))
    return lens


def _rays(rng, n, x, spread, tilt, sign):
    o = np.column_stack((np.full(n, x), rng.uniform(-spread, spread, (n, 2))))
    d = np.column_stack((np.full(n, sign), rng.uniform(-tilt, tilt, (n, 2))))
    return o, d / np.linalg.norm(d, axis=1)[:, None]


CASES = {
    "etched plate": (_plate, -50 * UM, 90 * UM, 35 * UM, .15, 100 * UM),
    "etched on a curve": (lambda: _plate(-.6e-3, -.5), -50 * UM, 90 * UM, 35 * UM, .15, 100 * UM),
    "ball": (_ball, 0., 300 * UM, 150 * UM, .25, 400 * UM),
    "departed asphere": (_departed_lens, .1e-3, .4e-3, .2e-3, .1, .6e-3),
}


@pytest.mark.parametrize("bare", [False, True])
@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("name", CASES)
def test_native_matches_the_prescription(name, sign, bare):
    build, proxy, reach, spread, tilt, away = CASES[name]
    lens = build()
    lens.bare = bare
    rng = np.random.default_rng(4)
    o, d = _rays(rng, 200, -sign * away, spread, tilt, sign)
    passed = 0
    got = _trace_each(lens, proxy, reach, o, d)
    # T1's own distance falloff is in both, so the ratio is the glass alone.
    lens.bare = False
    coated = _trace_each(lens, proxy, reach, o, d)
    for a, b, native, control in zip(o, d, got, coated):
        want = lens.trace_detailed(a, b)
        if want.reason is not TerminationReason.PASSED:
            assert native is None, want.reason
            continue
        assert native is not None
        passed += 1
        pos, direction, power = native
        # float32 records: compare the exit line, not the record's last digit
        assert np.abs(direction - want.direction).max() < 3e-7
        off = np.cross(pos - want.origin, want.direction)
        assert np.linalg.norm(off) < 8e-9
        keep = 1.
        if bare:
            for e in want.events:
                ci = abs(e.dir_in @ e.normal); ct = abs(e.dir_out @ e.normal)
                rs = (e.n_before*ci - e.n_after*ct) / (e.n_before*ci + e.n_after*ct)
                rp = (e.n_before*ct - e.n_after*ci) / (e.n_before*ct + e.n_after*ci)
                keep *= 1 - .5 * (rs*rs + rp*rp)
        assert power / control[2] == pytest.approx(keep, rel=2e-5)
    assert passed > 150


def _trace_each(lens, proxy_x, reach, origins, directions):
    quad = np.array([[proxy_x, -reach, -reach], [proxy_x, reach, -reach],
                     [proxy_x, reach, reach], [proxy_x, -reach, reach]])
    world = ORIGIN + quad @ AXES
    tracer = _tracer([(world[0], world[1], world[2]), (world[0], world[2], world[3])])
    _register(tracer, 2, lens.build_native_payload(origin_m=ORIGIN, axes_world=AXES, double_frame=True))
    tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12)
    out = []
    for o, d in zip(origins, directions):
        tracer.submit_rays((ORIGIN + o @ AXES)[None], (d @ AXES)[None], np.ones((1, 1), complex),
                           max_bounces=4, min_amplitude=1e-12)
        deadline = time.monotonic() + 10.
        while tracer.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.0002)
        r = tracer.drain_records(16)
        kinds = np.asarray(r["kind"]).tolist()
        if 2 not in kinds:
            out.append(None)
            continue
        i = kinds.index(2)
        amp = np.asarray(r["amp"])[i] if "amp" in r else (
            np.asarray(r["amp_re"])[i] + 1j * np.asarray(r["amp_im"])[i])
        out.append((AXES @ (np.asarray(r["pos"])[i].astype(float) - ORIGIN),
                    AXES @ np.asarray(r["dir"])[i].astype(float), float(np.abs(np.ravel(amp)[0]) ** 2)))
    return out


def test_a_short_table_is_refused():
    payload = _plate().build_gpu_payload()
    with pytest.raises(Exception):
        BezierSurface(0., 0., 1., 1.5, 1e-3, breakpoints=(0., 1., .5), ordinates_m=np.zeros((2, 4)))
    assert payload[1] == 2 and int(payload[8 + 8 + 6]) == 2 and int(payload[8 + 8 + 7]) == 24
    assert payload.size == 24 + 2 + 6 * 30
