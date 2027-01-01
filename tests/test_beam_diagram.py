"""The overhead beam diagram's integrator against its laws written out directly, over every lane and pixel."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_designer.beam_diagram import SAMPLES_PER_PIXEL, BeamIntegrator, OverheadPlane

PLANE = OverheadPlane((0., 2.), (0., 1.), 48)
LANES = (.45, .532, .65)


def _burst(seed, count=40):
    """Segments that cross the plane and leave it, each on one lane but the first, which carries two."""
    rng = np.random.default_rng(seed)
    start, end = rng.uniform(-.2, 2.2, (count, 3)), rng.uniform(-.2, 2.2, (count, 3))
    power = np.zeros((count, len(LANES)))
    power[np.arange(count), rng.integers(0, len(LANES), count)] = rng.uniform(.1, 1., count)
    power[0] = (.3, 0., .4)
    return start, end, power, rng.uniform(1., 2., count)


def _reference(level, start, end, power, beta, roots, history):
    W, H = PLANE.width, PLANE.height
    burst = np.zeros((H, W, len(LANES)))
    for s, e, p, b in zip(start, end, power, beta):
        a, z = (np.array([q[0] / 2. * W, q[2] * H]) for q in (s, e))
        n = max(1, int(np.ceil(np.hypot(*(z - a)) * SAMPLES_PER_PIXEL)))
        for k in range(n):
            u, v = a + (z - a) * (k + .5) / n
            if 0 <= u < W and 0 <= v < H:
                burst[int(v), int(u)] += p / b * np.hypot(*(z - a)) / n
    keep = np.exp(-1. / history)
    return level * keep + burst / roots * (1. - keep)


def test_integrator_matches_the_leak_written_over_every_lane():
    history, roots = 3., 40            # short, so the gain is folded into the store twice
    integrator = BeamIntegrator(PLANE, LANES, history)
    level = np.zeros((PLANE.height, PLANE.width, len(LANES)))
    for seed in range(8):
        burst = _burst(seed)
        integrator.add(*burst, roots)
        level = _reference(level, *burst, roots, history)
    assert level.max() > 0
    np.testing.assert_allclose(integrator.level.reshape(level.shape), level, rtol=1e-12, atol=1e-18)


def test_an_empty_burst_only_fades():
    integrator = BeamIntegrator(PLANE, LANES, 5.)
    integrator.add(*_burst(1), 40)
    before = integrator.level
    integrator.add([], [], [], [], 40)
    np.testing.assert_allclose(integrator.level, before * np.exp(-1. / 5.), rtol=1e-14)


def test_diagram_basis_and_nearest_surface_for_each_side():
    from camera_designer.beam_diagram import DIAGRAM_SIDES,burst_deposit
    from camera_designer.light_bake import _raster
    origin = np.array([.1,.2,-.3])
    for name in DIAGRAM_SIDES:
        plane = OverheadPlane.square(name,origin,2.,40)
        right,front,down = plane.basis
        np.testing.assert_array_equal(np.cross(right,-down),front)
        np.testing.assert_allclose(plane.pixel(origin+plane.shift(.5,.25,2.)),[30.,15.])
        tri = np.array([origin-right-down,origin+right-down,origin+down])
        seen = _raster(plane,np.stack([tri-front,tri+front]))
        assert seen["triangle"][20,20]==1
        # Cross row 13 at the sample centre, away from the shared boundary with row 12.
        start = origin-.325*down-1000*right
        end = origin-.325*down+1000*right
        pixels,power = burst_deposit(plane,[start],[end],[1.],[1.],1.)
        assert set(pixels//40)=={13}
        np.testing.assert_allclose(power.sum(),40.)
