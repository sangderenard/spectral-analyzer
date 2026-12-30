"""The body on its lit plate: light is neither made nor lost, and both ways of seeing the glow agree."""
import numpy as np
import pytest

from camera_designer import volume_march as vm
from camera_designer import volume_stage as vs
from tests.test_volume_march import _box

LAMP = vs.Lamp((0., .3, .02), (0., 0., 0.), .15, 2.)
WHITE = np.ones(3)


def _white(wavelength):
    return np.ones((len(wavelength), 3))


@pytest.fixture(scope="module")
def body():
    box = vm.Body(_box((.03, .03, .03)) + (0, .0152, 0))
    yield box
    box.close()


@pytest.mark.parametrize("material", [vm.glass("N-BK7"), vm.library_medium("opal_glass"), vs.Matte(.6)],
                         ids=["clear", "opal", "matte"])
def test_every_photon_is_accounted_for(body, material):
    stage = vs.Stage(body, material, (LAMP,), vs.Plate(.1, cells=50))
    sent, plate, room, taken, straight = stage.light(20000)
    assert plate + room + taken == pytest.approx(sent, rel=1e-9)
    assert (taken > 0) == isinstance(material, vs.Matte)
    lands = (stage.white_map.sum() + stage.light_map.mean(0).sum()) * (.2 / 50) ** 2 * (1 - stage.ground.albedo)
    assert lands == pytest.approx(plate - straight * (1 - stage.ground.albedo), rel=.02)     # the end bins stand for half


def test_the_open_plate_gets_the_lamps_irradiance(body):
    stage = vs.Stage(body, vm.glass("N-BK7"), (vs.Lamp((0., .5, 0.), (0., 0., 0.), .02, 5.),), vs.Plate(.1, cells=20))
    far = np.hypot(.09, .5)
    wanted = 5. * np.pi * .02 ** 2 * (.5 / far) ** 2 / far ** 2 * stage.ground.albedo / np.pi
    p, d = np.tile([.09, .05, 0.], (2000, 1)), np.tile([0., -1., 0.], (2000, 1))
    seen = stage.look(p, d, np.full(2000, 550e-9), 1, _white, WHITE)
    assert seen.mean() == pytest.approx(wanted, rel=2e-3)


def test_both_kinds_of_photon_together_send_what_the_lamp_sends(body):
    stage = vs.Stage(body, vs.Matte(.6), (LAMP,), vs.Plate(.1, cells=50))
    sent = stage.light(400000, bounces=0)[0]
    draw, count = np.random.default_rng(6), 400000
    u, v, n = LAMP.axes()
    p = np.asarray(LAMP.center_m) + vs._disc(draw, count, LAMP.radius_m) @ np.stack([u, v])
    d = vs._lambert(np.tile(n, (count, 1)), draw)
    at = p - (p[:, 1] / d[:, 1])[:, None] * d
    useful = (body.nearest(p, d)[0] >= 0) | (np.hypot(at[:, 0], at[:, 2]) < stage.ground.aim(body, LAMP)[1])
    whole = LAMP.radiance * np.pi * np.pi * LAMP.radius_m ** 2
    assert sent == pytest.approx(whole * useful.mean(), rel=.02)


@pytest.mark.parametrize("material", [vm.library_medium("opal_glass"), vs.Matte(.6)], ids=["opal", "matte"])
def test_the_quick_ways_of_seeing_a_body_agree_with_following_every_ray(body, material):
    stage = vs.Stage(body, material, (LAMP,), vs.Plate(.1, cells=50), voxel_m=2e-3)
    stage.light(150000)
    draw = np.random.default_rng(4)
    rays = 40000
    target = draw.uniform(-.012, .012, (rays, 3)) + (0, .0152, 0)
    eye = np.array([.1, .12, .2])
    d = target - eye
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    wavelength = draw.uniform(*vs.VISIBLE_M, rays)
    quick = stage.look(np.tile(eye, (rays, 1)), d, wavelength, 5, _white, WHITE)[:, 0]
    # the same scene with nothing stored in the body and no lamp sampled: rays find the lamp by themselves
    if stage.cloudy:
        stage.cloudy = False
    else:
        lit = stage._lit
        stage._lit = lambda p, n, away, draw, albedo: (
            np.zeros(len(p)) if np.isscalar(albedo) and albedo == material.albedo else lit(p, n, away, draw, albedo))
        through = stage._through
        stage._through = lambda *a, **k: {**through(*a, **k), "touched": np.zeros(rays, bool)}
    slow = stage.look(np.tile(eye, (rays, 1)), d, wavelength, 6, _white, WHITE)[:, 0]
    error = np.hypot(quick.std(), slow.std()) / np.sqrt(rays)
    assert error < .02 * slow.mean()
    assert abs(quick.mean() - slow.mean()) < 4 * error
