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
    stage = vs.Stage(body, material, (LAMP,), plate_radius_m=.1, cells=50)
    sent, plate, room, taken = stage.light(20000)
    assert plate + room + taken == pytest.approx(sent, rel=1e-9)
    assert (taken > 0) == isinstance(material, vs.Matte)
    lands = (stage.white_map.sum() + stage.light_map.mean(0).sum()) * (.2 / 50) ** 2 * (1 - stage.albedo)
    assert lands == pytest.approx(plate, rel=.02)       # the end bins stand for half as much


def test_the_open_plate_gets_the_lamps_irradiance(body):
    stage = vs.Stage(body, vm.glass("N-BK7"), (vs.Lamp((0., .5, 0.), (0., 0., 0.), .02, 5.),), plate_radius_m=.1, cells=20)
    stage.light(300000, bounces=0)
    far = np.hypot(.09, .5)
    wanted = 5. * np.pi * .02 ** 2 * (.5 / far) ** 2 / far ** 2
    got = np.mean([stage.white_map[10, 0], stage.white_map[10, 1], stage.white_map[0, 10], stage.white_map[1, 10]])
    assert got == pytest.approx(wanted, rel=.06)


@pytest.mark.parametrize("material", [vm.library_medium("opal_glass"), vs.Matte(.6)], ids=["opal", "matte"])
def test_the_quick_ways_of_seeing_a_body_agree_with_following_every_ray(body, material):
    stage = vs.Stage(body, material, (LAMP,), plate_radius_m=.1, cells=50, voxel_m=2e-3)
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
        stage._lit = lambda p, *_: np.zeros(len(p))
        through = stage._through
        stage._through = lambda *a, **k: {**through(*a, **k), "touched": np.zeros(rays, bool)}
    slow = stage.look(np.tile(eye, (rays, 1)), d, wavelength, 6, _white, WHITE)[:, 0]
    error = np.hypot(quick.std(), slow.std()) / np.sqrt(rays)
    assert error < .02 * slow.mean()
    assert abs(quick.mean() - slow.mean()) < 4 * error
