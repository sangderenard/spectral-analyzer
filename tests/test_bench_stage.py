"""A stage whose ground is any mesh does what the plate does, and beams put their power where they land."""
import numpy as np
import pytest

from camera_designer import bench_stage as bs
from camera_designer import volume_march as vm
from camera_designer import volume_stage as vs
from tests.test_volume_march import _box

WHITE = np.ones(3)


def _white(wavelength):
    return np.ones((len(wavelength), 3))


@pytest.fixture(scope="module")
def scene():
    body = vm.Body(_box((.03, .03, .03)) + (0, .0152, 0))
    slab = _box((.3, .01, .3)) - (0, .005, 0)
    config = {"fixtures": {"vertices": slab.ravel().tolist(), "material_ids": [0] * 12, "pbr": [.7] * 3 + [0.] * 13}}
    bench = bs.Bench(config, [], (0., 0., 0.), radius_m=.1, size_m=4e-3, samples=400000)
    yield body, bench
    body.close()
    bench.close()


def test_the_cells_hold_the_surface_there_is(scene):
    _, bench = scene
    face = bench._codes % 6
    assert bench.cell_area[face == 3].sum() == pytest.approx(2 * .2 ** 2, rel=.05)      # the top, and the bottom's inside
    on, at, normal, colour, cell = bench.land(np.array([[.05, .1, .02], [0., .1, 0.]]), np.array([[0., -1., 0.], [0., 1., 0.]]))
    assert on.tolist() == [0] and cell[0] >= 0
    np.testing.assert_allclose(at[0], (.05, 0, .02), atol=1e-9)
    np.testing.assert_allclose((normal[0], colour[0]), ((0, 1, 0), (.7, .7, .7)), atol=1e-12)


def test_a_slab_as_ground_looks_like_the_plate(scene):
    body, bench = scene
    lamp = vs.Lamp((0., .3, .02), (0., 0., 0.), .1, 2.)
    draw = np.random.default_rng(0)
    rays = 20000
    target = draw.uniform(-.05, .05, (rays, 3)) * (1, 0, 1)
    eye = np.array([.1, .12, .2])
    d = target - eye
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    seen = []
    for ground in (vs.Plate(.14, cells=70), bench):
        stage = vs.Stage(body, vm.library_medium("opal_glass"), (lamp,), ground, voxel_m=2e-3)
        ledger = stage.light(150000)
        assert ledger[1:4].sum() == pytest.approx(ledger[0], rel=1e-9)
        seen.append(stage.look(np.tile(eye, (rays, 1)), d, draw.uniform(*vs.VISIBLE_M, rays), 5, _white, WHITE)[:, 0])
    assert seen[1].mean() == pytest.approx(seen[0].mean(), rel=.03)


def test_a_beam_lands_with_its_power(scene):
    body, bench = scene
    stage = bs.BenchStage(body, vm.glass("N-BK7"), (), bench)
    count = 3000
    rays = {"start_m": np.tile([.05, .1, .05], (count, 1)), "direction": np.tile([0., -1., 0.], (count, 1)),
            "lane": np.zeros(count, int), "power": np.full(count, 1 / count)}
    ways = []
    ledger = stage.shine_rays(rays, [.5, .6], 2., 2, bounces=0, spread_m=2e-3, see=lambda *way: ways.append(way))
    assert ledger[0] == pytest.approx(2.) and ledger[1] == pytest.approx(2. * .3)
    assert (stage.light_map * bench.cell_area).sum() / 12 == pytest.approx(2.)
    assert np.concatenate([w[2] for w in ways]).sum() == pytest.approx(2.)
