"""The volume march against what is known exactly: a slab, a furnace, the phase functions, and its own ledger."""
import os
from pathlib import Path

import numpy as np
import pytest

from camera_designer import volume_march as vm

RABBIT = Path(os.environ.get("TURING_ROOT", "F:/nogodsnomasters/turing")) / "examples/meowdoku/web/stanford-bunny.obj"


def _box(size):
    x, y, z = np.asarray(size, float) / 2
    c = np.array([[i, j, k] for i in (-x, x) for j in (-y, y) for k in (-z, z)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([c[[q[a] for a in tri]] for q in quads for tri in ((0, 1, 2), (0, 2, 3))])


@pytest.fixture(scope="module")
def rabbit():
    body = vm.Body(vm.obj_triangles(RABBIT) * .06 / 1.6214)
    yield body
    body.close()


def test_a_slab_passes_what_its_two_faces_leave():
    slab, count = vm.Body(_box((.5, .5, .002))), 60000
    try:
        n, angle = 1.5, np.radians(40.)
        medium = vm.Medium("n = 1.5", lambda w: np.full(np.shape(w), n))
        d = np.tile([np.sin(angle), 0., -np.cos(angle)], (count, 1))
        p = np.random.default_rng(0).uniform(-.02, .02, (count, 3)) * (1, 1, 0) + (0, 0, .01)
        got = vm.march(slab, medium, p, d, 550e-9)
    finally:
        slab.close()
    ct = np.sqrt(1 - (np.sin(angle) / n) ** 2)
    ci = np.cos(angle)
    parts = [((ci - n * ct) / (ci + n * ct)) ** 2, ((ct - n * ci) / (ct + n * ci)) ** 2]
    wanted = np.mean([(1 - r) / (1 + r) for r in parts])
    through = (got["direction"][:, 2] < 0)
    # choosing by the mean reflectance at each face differs from two separate polarizations by this much
    r = np.mean(parts)
    drawn = (1 - r) / (1 + r)
    assert abs(drawn - wanted) < .004
    assert through.mean() == pytest.approx(drawn, abs=4 * np.sqrt(drawn * (1 - drawn) / count))
    straight = through & (got["faces"] == 2)
    np.testing.assert_allclose(got["direction"][straight], d[straight], atol=1e-9)
    np.testing.assert_allclose(got["path_m"][straight], .009 / ci + n * .002 / ct, rtol=1e-6)


def _furnace(body, count, seed):
    """Rays of an even, isotropic light, crossing the sphere around the body."""
    draw, radius = np.random.default_rng(seed), body.radius_m * 1.0001
    n = draw.normal(size=(count, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    side = np.cross(n, draw.normal(size=(count, 3)))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    sine = np.sqrt(draw.random(count))[:, None]
    return body.center_m + n * radius, -n * np.sqrt(1 - sine ** 2) + side * sine, 4 * np.pi * radius ** 2


def test_the_mean_path_inside_a_cloudy_rabbit_is_four_n_squared_volume_over_surface(rabbit):
    # equilibrium: light inside a scattering, lossless body is n^2 as bright as outside, whatever its shape
    n, count = 1.5, 40000
    medium = vm.Medium("cloudy", lambda w: np.full(np.shape(w), n), lambda w: np.full(np.shape(w), 120.))
    p, d, sphere = _furnace(rabbit, count, 5)
    inside = np.zeros(count)

    def sink(row, start, end, power, within):
        np.add.at(inside, row[within], np.linalg.norm(end - start, axis=1)[within])

    got = vm.march(rabbit, medium, p, d, 550e-9, seed=2, sink=sink)
    assert set(got["ending"]) <= {vm.LEFT, vm.MISSED} and (got["power"] == 1.).all()
    t = rabbit.triangles_m
    volume = (t[:, 0] * np.cross(t[:, 1], t[:, 2])).sum() / 6
    wanted = 4 * n ** 2 * volume / sphere
    assert inside.mean() == pytest.approx(wanted, abs=3.5 * inside.std() / np.sqrt(count))
    assert inside.std() / np.sqrt(count) < .03 * wanted


def test_no_ray_is_lost_and_absorption_takes_exactly_its_share(rabbit):
    alpha = 30.
    medium = vm.Medium("grey", lambda w: np.full(np.shape(w), 1.5), lambda w: np.full(np.shape(w), 60.),
                       lambda w: np.full(np.shape(w), alpha))
    p, d, _ = _furnace(rabbit, 8000, 9)
    inside = np.zeros(len(p))
    sink = lambda row, a, b, power, within: np.add.at(     # noqa: E731
        inside, row[within], np.linalg.norm(b - a, axis=1)[within])
    got = vm.march(rabbit, medium, p, d, 550e-9, sink=sink)
    assert set(got["ending"]) <= {vm.LEFT, vm.MISSED}
    np.testing.assert_allclose(got["power"], np.exp(-alpha * inside), rtol=1e-9)


def test_the_scattering_angles_have_their_phase_functions_moments():
    u = (np.arange(200000) + .5) / 200000
    mu = vm.law("rayleigh_angle", u=u)["mu"]
    assert abs(mu.mean()) < 1e-9 and (mu ** 2).mean() == pytest.approx(2 / 5, rel=1e-6)
    for g in (-.4, .3, .85):
        assert vm.law("henyey_angle", u=u, g=g)["mu"].mean() == pytest.approx(g, abs=1e-5)
    d = np.random.default_rng(0).normal(size=(5000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    bent = vm._unit(vm.law("bend", dx=d[:, 0], dy=d[:, 1], dz=d[:, 2], mu=mu[:5000], phi=u[:5000] * 6.28,
                           s=np.where(d[:, 2] >= 0, 1., -1.)), "b")
    np.testing.assert_allclose((bent * d).sum(1), mu[:5000], atol=1e-12)


def test_opal_glass_scatters_by_the_fourth_power_of_the_wave_number_in_the_glass():
    opal = vm.library_medium("opal_glass")
    w = np.array([420e-9, 633e-9])
    n, s = opal.index(w), opal.scattering(w)
    contrast = lambda i: ((1 / n[i] ** 2 - 1) / (1 / n[i] ** 2 + 2)) ** 2     # noqa: E731
    assert s[0] / s[1] == pytest.approx((n[0] * w[1] / (n[1] * w[0])) ** 4 * contrast(0) / contrast(1), rel=1e-9)
    with pytest.raises(ValueError, match="does not state a volume"):
        vm.library_medium("schott_ng1")


def test_a_mesh_with_a_hole_or_turned_inside_out_is_refused():
    box = _box((1, 1, 1))
    with pytest.raises(ValueError, match="not closed"):
        vm.Body(box[1:])
    with pytest.raises(ValueError, match="inward"):
        vm.Body(box[:, ::-1])
