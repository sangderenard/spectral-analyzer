"""The phase slits: one wave through T4, kept as a complex field, integrated onto a screen and only then exposed."""
import math

import numpy as np
import pytest

from camera_designer import wave_film
from camera_designer.wave_film import WaveFieldRecord, respond, screen_exposure

NM488, APART, SLIT, FAR = 488e-9, 100e-6, 25e-6, .5695


def _slits(second=1.):
    """A unit wave in two slits; the second one's field is multiplied by `second`."""
    pitch, n = 2e-6, 80
    y, x = ((np.arange(n) - .5 * (n - 1)) * pitch for _ in "yx")
    low, high = (np.abs(x + s * .5 * APART) < .5 * SLIT for s in (1, -1))
    field = np.zeros((1, 2, n, n), np.complex128)
    field[0, 0] = (low + second * high) * (np.abs(y) < 60e-6)[:, None]
    field /= math.sqrt((np.abs(field) ** 2).sum() * pitch ** 2)
    return WaveFieldRecord("slits", "laser", field, np.array([0]), np.array([NM488]), pitch,
                           np.array([1., 2., 3.]), np.array([1., 0, 0]), np.array([0., 1, 0]), np.array([0., 0, 1]))


def _line(record, x):
    return record.center_m + FAR * record.axis + x[:, None] * record.side


def test_two_slits_make_fringes_and_a_half_wave_film_swaps_them():
    x = np.linspace(-6e-3, 6e-3, 49)
    sine = x / np.hypot(x, FAR)
    envelope = np.sinc(SLIT * sine / NM488) ** 2
    wave = np.pi * APART * sine / NM488
    for second, fringe in ((1., np.cos(wave) ** 2), (-1., np.sin(wave) ** 2)):
        record = _slits(second)
        light = screen_exposure(record, _line(record, x))[0]
        assert np.corrcoef(light, envelope * fringe)[0, 1] > .995
    assert light[24] < 1e-6 * light.max()


def test_the_kernel_is_the_field_of_a_point_exactly():
    record = _slits()
    at, k = np.array([[3e-3, -2e-3, FAR]]), 2 * np.pi / NM488
    points = record.points().reshape(-1, 3) - record.center_m
    r = np.linalg.norm(at - points, axis=1)
    kernel = FAR / (2 * np.pi * r ** 3) * (1 - 1j * k * r) * np.exp(1j * k * r)
    field = (record.field[0].reshape(2, -1) * kernel).sum(1) * record.pitch_m ** 2
    assert screen_exposure(record, at + record.center_m)[0, 0] == pytest.approx((abs(field) ** 2).sum(), rel=1e-6)


def test_the_marched_wave_is_the_same_light_the_screen_integral_gives():
    from camera_designer.wave_figure import SEEN, march
    record, reach = _slits(-1.), .02
    beam = march(record, 0, reach, 5)
    x = (np.arange(SEEN) - SEEN // 2 + .5 * (1 - record.field.shape[-1] % 2)) * record.pitch_m
    seen = np.arange(SEEN // 2 - 200, SEEN // 2 + 200, 20)
    points = record.center_m + reach * record.axis + x[seen, None] * record.side
    light = screen_exposure(record, points)[0]
    np.testing.assert_allclose(np.abs(beam[-1][seen]) ** 2, light, atol=.02 * light.max())


def test_a_record_comes_back_from_disk(tmp_path):
    record = _slits(1j)
    record.save(tmp_path / "fields/slits.npz")
    again = WaveFieldRecord.load(tmp_path / "fields/slits.npz")
    assert (again.window, again.source, again.pitch_m) == ("slits", "laser", record.pitch_m)
    np.testing.assert_array_equal(again.field, record.field)


def test_film_channels_are_gaussians_in_octaves_and_come_last():
    film = {"version": 1, "centers_nm": [650., 550., 488.], "sigmas_oct": [.1, .1, .2]}
    out = respond(np.array([[2.], [1.]]), np.array([488e-9, 488e-9 * 2 ** .2]), film)
    assert out[0, 2] == pytest.approx(2. + math.exp(-.5))
    assert out[0, 0] == pytest.approx(2. * math.exp(-.5 * (math.log2(650 / 488) / .1) ** 2)
                                      + math.exp(-.5 * ((math.log2(650 / 488) - .2) / .1) ** 2))
