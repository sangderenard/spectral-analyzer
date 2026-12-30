"""What the transport network is fed: entries that obey the laws, and an encoding that loses nothing."""
import numpy as np
import pytest

from camera_designer import volume_march as vm
from camera_designer import volume_transport as vt
from tests.test_volume_march import _box


@pytest.fixture(scope="module")
def sample():
    body, medium = vm.Body(_box((.03, .04, .03))), vm.library_medium("opal_glass")
    yield body, medium, vt.record(body, medium, 4000, 3)
    body.close()


def test_an_exit_is_on_the_surface_and_heads_out(sample):
    body, _, rows = sample
    at = np.abs(rows["exit_m"]) / (.015, .02, .015)
    np.testing.assert_allclose(at.max(1), 1., atol=1e-5)
    face = at.argmax(1)
    n = np.sign(rows["exit_m"][np.arange(len(at)), face])
    assert (rows["leaving"][np.arange(len(at)), face] * n > 0).all()
    assert (rows["path_m"] > 0).all()


def test_the_encoding_gives_back_the_exit_and_knows_the_way_inside(sample):
    body, medium, rows = sample
    code = vt.Encoding.of(body, medium, rows["path_m"])
    point, way, path = code.exit(code.state(rows["exit_m"], rows["leaving"], rows["path_m"]))
    np.testing.assert_allclose(point, rows["exit_m"], atol=1e-8)
    np.testing.assert_allclose(way, rows["leaving"], atol=1e-6)
    np.testing.assert_allclose(path, rows["path_m"], rtol=1e-9)
    point, n, arriving, wavelength, within = vt.entries(body, medium, 500, 8)
    np.testing.assert_allclose(code.entry(point, n, arriving, wavelength)[:, 4, :3], within, atol=1e-9)


def test_the_flow_of_a_known_velocity_ends_at_the_state():
    # one possible exit s: the velocity at (state, t) is (s - state) / (1 - t), and every noise ends at s
    goal = np.zeros((50, 3, 3))
    goal[:, :, 0] = .7

    def velocity(x):
        state, t = x[:, -3:, :3], x[:, 6, 0]
        return (goal - state) / (1 - t)[:, None, None]
    got = vt.flow_sample(velocity, np.zeros((50, vt.TOKENS, vt.FEATURES)), np.random.default_rng(0), steps=8)
    np.testing.assert_allclose(got[:, :2], goal[:, :2], atol=.1)
    assert vt.sliced_distance(got[:, 0], got[:, 0]) == 0
