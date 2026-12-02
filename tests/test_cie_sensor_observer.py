"""The native continuous sensor sees through the CIE observer (colour audit 2026-12-02, step 6)."""
import numpy as np
import pytest

import material_db as md
from camera_designer.spectral_upsampling import cie_linear_srgb_observer, configure_colorimetric_sensor


def test_observer_is_the_hashed_cie_table_in_linear_srgb():
    wavelengths, rgb = cie_linear_srgb_observer()
    w, cmf = md.cie_1931_2deg()
    assert np.array_equal(wavelengths, w) and rgb.shape == (len(w), 3)
    d65 = np.loadtxt(md._CIE_1931_2DEG_PATH.parent / "CIE_std_illum_D65.csv", delimiter=",")
    white = np.trapezoid(rgb * np.interp(w, d65[:, 0], d65[:, 1])[:, None], w, axis=0)
    assert np.allclose(white / white.max(), 1.0, atol=2e-3), "D65 is white through the observer"
    i550 = int(np.flatnonzero(w == 550)[0])
    assert rgb[i550, 1] > 0 > rgb[i550, 0], "550 nm is green and outside the sRGB gamut (negative red)"


def test_native_tracer_accepts_the_observer_and_rejects_bad_tables():
    native = pytest.importorskip("_spectral_kernels")
    if not hasattr(native.RayTracer, "configure_sensor_observer"):
        pytest.skip("native module predates the sensor observer")
    tracer = native.RayTracer(0, np.zeros((0, 9)), np.zeros((0, 3)), np.zeros(0, np.int32),
                              np.zeros(32 * 12), 1, np.array([5e14]), 299792458., np.zeros(1))
    configure_colorimetric_sensor(tracer)
    with pytest.raises(ValueError):
        tracer.configure_sensor_observer(np.array([500., 400.]), np.zeros((2, 3)))
    tracer.configure_sensor_observer(np.zeros(0), np.zeros((0, 3)))   # clears it
