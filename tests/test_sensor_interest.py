import numpy as np
import pytest

from camera_designer.studio_sensor_interest import interest, settings, with_pixel_interest


def _source():
    nl = chr(10)
    return ('#version 430 core' + nl + 'void sensor_store(int i, ivec2 px, float lum, float cnt) {' + nl
            + '    lum *= uExposureIntervalWeight;' + nl + '}' + nl + 'void main() {' + nl
            + '    ivec2 sensor_px = px + (tiled_sampling ? uSensorOrigin : ivec2(0));' + nl + '}' + nl)


def test_the_skip_and_its_weight_are_installed_once():
    out = with_pixel_interest(_source())
    assert out.index('float studio_interest_weight') < out.index('void sensor_store(')
    assert out.index('ivec2 sensor_px') < out.index('if (studio_pixel_skipped(sensor_px')
    assert 'lum *= uExposureIntervalWeight;\n    lum *= studio_interest_weight;' in out
    with pytest.raises(ValueError, match='already installed'):
        with_pixel_interest(out)
    with pytest.raises(ValueError, match='seam changed'):
        with_pixel_interest(_source().replace('lum *= uExposureIntervalWeight;', 'lum *= 1.0;'))


def test_settings_need_a_floor():
    assert settings({}) is None
    assert settings({'exposure_pixel_interest': {'version': 1, 'floor': 0.05}}) == {'floor': 0.05}
    for bad in ({'version': 1, 'floor': 0.0}, {'version': 1}, {'version': 2, 'floor': 0.1}):
        with pytest.raises(ValueError):
            settings({'exposure_pixel_interest': bad})


def test_settled_pixels_fall_to_the_floor_and_noisy_ones_stay():
    rng = np.random.default_rng(1)
    loops = 16
    images = np.zeros((loops, 2, 3, 2))
    images[:, 0, 0, :] = 1.0                                          # exact every loop: settled
    images[:, 0, 1, 0] = rng.exponential(1.0, loops)                  # noisy in one band
    images[:, 0, 1, 1] = 1.0
    images[:, 1, :, :] = 0.0                                          # dark in every loop
    images[:, 0, 2, :] = 1.0 + 0.02 * rng.standard_normal((loops, 2))  # near the target
    q = interest(images.sum(0), (images ** 2).sum(0), loops, target=0.01, floor=0.05)
    assert q.dtype == np.float32 and q.shape == (2, 3)
    assert q[0, 0] == pytest.approx(0.05) and np.all(q[1] == pytest.approx(0.05))
    assert q[0, 1] == 1.0                                             # the worst band decides
    relative = images[:, 0, 2, :].std(0, ddof=1).max() / np.sqrt(loops)
    assert 0.05 < q[0, 2] <= 1.0 and q[0, 2] == pytest.approx(min(1.0, (relative / 0.01) ** 2), rel=0.3)
    # fewer than two loops: no evidence, every pixel traced
    assert np.all(interest(images[0], images[0] ** 2, 1, target=0.01, floor=0.05) == 1.0)


def test_skipping_with_the_inverse_weight_keeps_the_expected_sum():
    # the shader's estimator on the CPU: traced with probability q, weighed 1 / q
    rng = np.random.default_rng(7)
    q = np.array([0.05, 0.3, 1.0])
    value = np.array([2.0, 5.0, 7.0])
    draws = rng.random((200000, 3)) < q
    estimate = (draws * value / q).mean(axis=0)
    assert np.allclose(estimate, value, rtol=0.03)
