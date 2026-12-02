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


def test_led_cool_white_preview_is_its_spectrum_through_the_cie_observer():
    definition, _ = named_emitter("led_cool_white")
    assert np.allclose(definition["preview_chromaticity"], (0.59, 1.0, 0.553), atol=0.01)
