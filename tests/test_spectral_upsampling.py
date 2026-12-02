"""The single RGB-to-spectrum rule round-trips sRGB under D65 (colour audit 2026-12-02, step 5)."""
import itertools

import numpy as np

import material_db as md
from camera_designer import marble_color_profile as mcp
from camera_designer.spectral_upsampling import fit_reflectance, reflectance_at

WAVELENGTHS, CMF = md.cie_1931_2deg()
D65 = np.loadtxt(md._CIE_1931_2DEG_PATH.parent / "CIE_std_illum_D65.csv", delimiter=",")
LIGHT = np.interp(WAVELENGTHS, D65[:, 0], D65[:, 1])


def _seen(rgb):
    r = reflectance_at(rgb, WAVELENGTHS)
    xyz = np.trapezoid(CMF * (LIGHT * r)[:, None], WAVELENGTHS, axis=0) / np.trapezoid(CMF[:, 1] * LIGHT, WAVELENGTHS)
    return mcp.XYZ_TO_SRGB @ xyz, r


def test_srgb_grid_round_trips_under_d65_with_bounded_spectra():
    levels = np.linspace(0, 1, 6)
    for rgb in itertools.product(levels, levels, levels):
        back, r = _seen(rgb)
        assert np.allclose(back, rgb, atol=2e-3), (rgb, back)
        assert r.min() >= 0.0 and r.max() <= 1.0
        assert fit_reflectance(rgb)[1] < 0.5


def test_neutral_is_exactly_flat():
    for v in (0.0, 0.18, 0.8, 1.0):
        assert np.array_equal(reflectance_at((v, v, v), [400, 550, 700]), [v, v, v])


def test_red_reflects_long_wavelengths():
    r = reflectance_at((1, 0, 0), [450, 550, 650])
    assert r[2] > .95 and r[0] < .05 and r[1] < .05
