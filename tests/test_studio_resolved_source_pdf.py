"""Continuous source samples carry their PDF in frequency measure."""
import numpy as np

from camera_designer import studio_native_emitters as emitters


def test_continuous_root_pdf_matches_wavelength_change_of_variables(monkeypatch):
    c = 299792458.
    wavelengths_um = (.45, .55, .65)
    roots = np.zeros((300, 12), np.float32)
    roots[:, 7] = 1.
    roots[:100, 8] = c / 450e-9
    roots[100:200, 8] = c / 550e-9
    roots[200:, 8] = c / 650e-9
    shade = np.zeros((1, 16), np.float32)
    scene = (None, shade, None, None)
    monkeypatch.setattr(emitters, "emitter_spectrum",
                        lambda material: (np.linspace(350., 750., 401),
                                          np.ones(401)))
    sampled, pdf = emitters.continuous_root_frequencies(
        roots, scene, wavelengths_um, seed=7, return_pdf=True)
    assert np.all(pdf > 0) and np.isfinite(pdf).all()
    from camera_designer.studio_named_emitters import transport_band_edges
    order, edges = transport_band_edges(wavelengths_um)
    band = np.repeat(np.arange(3), 100)
    widths = np.diff(edges)[np.searchsorted(order, band)]
    expected = c * 1e9 / (widths * sampled[:, 8].astype(float)**2)
    np.testing.assert_allclose(pdf, expected, rtol=5e-6)
    np.testing.assert_array_equal(
        emitters.continuous_root_frequencies(
            roots, scene, wavelengths_um, seed=7), sampled)
