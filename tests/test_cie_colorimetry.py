"""The CIE 1931 2 degree table is the colour-matching authority (2026-12-02)."""
import numpy as np

import material_db as md
from camera_designer import marble_color_profile as mcp
from camera_designer.studio_named_emitters import named_emitter


def test_profile_grid_uses_tabulated_cie_values():
    for nm, expected in ((450, (.3362, .038, 1.77211)), (550, (.4334499, .9949501, .008749999)),
                         (650, (.2835, .107, 0.0))):
        i = int(np.flatnonzero(md._WL_NM == nm)[0])
        assert np.allclose((md._CMF_X[i], md._CMF_Y[i], md._CMF_Z[i]), expected, rtol=0, atol=1e-9)


def test_colour_profile_three_lines_are_rows_of_the_same_table():
    wavelengths, xyz = md.cie_1931_2deg()
    rows = xyz[[int(np.flatnonzero(wavelengths == nm)[0]) for nm in (650, 550, 450)]].T
    assert np.array_equal(rows, mcp.CIE_FIXED3_XYZ)


def test_equal_energy_white_is_neutral_in_xyz():
    x, y, z = (float(np.sum(v) * 5.0) for v in (md._CMF_X, md._CMF_Y, md._CMF_Z))
    assert abs(x / (x + y + z) - 1 / 3) < 2e-3 and abs(y / (x + y + z) - 1 / 3) < 2e-3


def _xyz(wavelengths_nm, spd):
    w, cmf = md.cie_1931_2deg()
    s = np.interp(w, wavelengths_nm, spd, left=0, right=0)
    return np.trapezoid(cmf * s[:, None], w, axis=0)


def test_lamp_preview_is_its_spectrum_through_the_cie_observer():
    for key in ("led_cool_white", "led_warm_white", "fluorescent_cool_white", "fluorescent_warm_white"):
        definition, _ = named_emitter(key)
        rgb = mcp.XYZ_TO_SRGB @ _xyz(np.asarray(definition["wavelengths_nm"]), np.asarray(definition["spectral_power"]))
        assert np.allclose(definition["preview_chromaticity"], rgb / rgb.max(), atol=0.01), key


def _uv(xyz):
    d = xyz[0] + 15 * xyz[1] + 3 * xyz[2]
    return np.array([4 * xyz[0] / d, 6 * xyz[1] / d])


def test_named_lamps_are_white_at_their_labelled_temperature():
    # ANSI C78.377 allows |Duv| <= 0.006; the authored spectra are solved to Duv 0.
    w, _ = md.cie_1931_2deg()
    for key, kelvin in (("led_cool_white", 6000.), ("led_warm_white", 3000.),
                        ("fluorescent_cool_white", 4100.), ("fluorescent_warm_white", 2900.)):
        definition, _ = named_emitter(key)
        lamp = _uv(_xyz(np.asarray(definition["wavelengths_nm"]), np.asarray(definition["spectral_power"])))
        planck = _uv(_xyz(w, 1 / (w ** 5 * (np.exp(1.4388e7 / (w * kelvin)) - 1))))
        assert np.linalg.norm(lamp - planck) < 0.002, key


def test_laser_lines_between_grid_points_keep_their_colour_and_band():
    # A line narrower than the old 5 nm resampling vanished (632.8 and 532 nm read black).
    from camera_designer.studio_named_emitters import transport_band_power
    w, cmf = md.cie_1931_2deg()
    for key, nm, band in (("laser_633nm_HeNe", 633, 0), ("laser_532nm_green", 532, 1), ("laser_405nm_violet", 405, 2)):
        definition, _ = named_emitter(key)
        expected = np.maximum(mcp.XYZ_TO_SRGB @ cmf[int(np.flatnonzero(w == nm)[0])], 0)
        assert np.allclose(definition["preview_chromaticity"], expected / expected.max(), atol=0.02), key
        bands = transport_band_power(definition, [.65, .55, .45])
        assert bands[band] == 3 and not np.delete(bands, band).any(), key
