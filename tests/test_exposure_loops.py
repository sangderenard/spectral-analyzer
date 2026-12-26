import numpy as np
import pytest

from camera_designer.studio_exposure_loops import ExposureLoops, frame_loops, settings


def test_loops_publish_the_mean_and_measure_their_own_error():
    rng = np.random.default_rng(1)
    truth = np.array([2.0, 1.0, 0.0])
    loops = ExposureLoops(400)
    running = np.zeros((4, 5, 3))
    images = []
    while not loops.finished:
        image = rng.poisson(truth * 3.0, size=(4, 5, 3)) / 3.0       # one noisy loop
        images.append(image)
        running = running + image                                   # the sensor's sum
        loops.add(running)
    assert loops.loops == 400
    mean = running * loops.scale
    assert np.allclose(mean, np.mean(images, axis=0))
    errors = loops.band_relative_errors()
    totals = np.array([im.reshape(-1, 3).sum(axis=0) for im in images])
    expected = totals[:, :2].std(axis=0, ddof=1) / np.sqrt(400) / totals[:, :2].mean(axis=0)
    assert errors[:2] == pytest.approx(expected) and errors[2] is None     # a dark band has none
    cells = loops.cell_relative_errors()
    assert np.isnan(cells[..., 2]).all()
    stack = np.array(images)[..., 0]
    assert cells[..., 0] == pytest.approx(stack.std(axis=0, ddof=1) / np.sqrt(400) / stack.mean(axis=0))


def test_a_declared_error_ends_the_stream_early():
    rng = np.random.default_rng(2)
    loops = ExposureLoops(10_000, relative_error=0.01)
    running = np.zeros((8, 8, 3))
    while not loops.finished:
        running = running + rng.poisson(5.0, size=(8, 8, 3))
        loops.add(running)
    # per-loop total ~ 320 +- sqrt(320): relative error 1/sqrt(320 k) <= 0.01 near k = 32
    assert 2 <= loops.loops < 100 and loops.converged()
    assert max(loops.report()["band_relative_errors"]) <= 0.01


def test_one_loop_is_the_plain_timed_exposure():
    loops = ExposureLoops(1)
    loops.add(np.ones((2, 2, 3)))
    assert loops.finished and loops.scale == 1.0 and loops.band_relative_errors() == [None] * 3
    assert frame_loops({"exposure_state_frames": [{"t0": 0}]}) == [[{"t0": 0}]]
    assert frame_loops({}) is None
    with pytest.raises(ValueError):
        frame_loops({"exposure_state_frames": [{}], "exposure_state_loops": [[{}]]})
    with pytest.raises(ValueError):
        frame_loops({"exposure_state_loops": [[]]})
    with pytest.raises(ValueError):
        settings({"exposure_convergence": {"relative_error": 0.0}}, streamed=False)
    with pytest.raises(ValueError):
        ExposureLoops(0)


def test_the_wall_time_ends_the_stream_whatever_the_error():
    now = [0.0]
    loops = ExposureLoops(1000, relative_error=1e-9, max_wall_seconds=10.0, clock=lambda: now[0])
    running = np.zeros((2, 2, 3))
    rng = np.random.default_rng(3)
    while not loops.finished:
        now[0] += 3.0                                               # a loop takes 3 s
        running = running + rng.random((2, 2, 3))
        loops.add(running, {"scene": 2.0, "emission": 0.5, "sweeps": 0.5})
    # stops after the loop that crosses 10 s, not on the (unreachable) error
    assert loops.loops == 4 and loops.stop_reason == "max_wall_seconds"
    report = loops.report()
    assert report["seconds_per_loop"] == 3.0 and report["seconds_by_part"]["scene"] == 8.0
    assert report["part_shares"]["scene"] == pytest.approx(2.0 / 3.0)


def test_a_streamed_exposure_must_declare_its_wall_time():
    with pytest.raises(ValueError):
        settings({"exposure_convergence": {"relative_error": 0.02}}, streamed=True)
    assert settings({}, streamed=False) == {"relative_error": None, "max_wall_seconds": None}
    assert settings({"exposure_convergence": {"max_wall_seconds": 600}}, streamed=True)["max_wall_seconds"] == 600.0
