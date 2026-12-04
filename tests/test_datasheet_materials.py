"""The data-sheet absorbers in configs/materials hold their data sheets' values in sim.

Each resolved value is held to the data sheet within the data's own uncertainty
(datasheet_materials.reflectance_tolerance / absorption_tolerance), through the real
library path: canonical document -> native_payload -> MaterialDatabase.build_mat_buf on a
transport grid, and Studio's own adapters.
"""
import numpy as np
import pytest

import datasheet_materials as dm
from canonical_material_documents import (MATERIAL_DIRECTORY, native_payload,
                                          native_volume_payload, read_material_document)
from material_db import EmissionProfileDatabase, MaterialDatabase
from spectral_library import load_default_library

LAM = np.linspace(dm.CHECK_RANGE_NM[0], dm.CHECK_RANGE_NM[1], 31)    # a 31-band transport grid
FREQ = dm.C_M_S / (LAM * 1e-9)


def _rows(key):
    load_default_library()
    compiled = native_payload(read_material_document(key))
    assert compiled.uncompiled_fields == () and compiled.warnings == ()
    db = MaterialDatabase(); db.register(key, compiled.payload)
    return compiled, db.build_mat_buf(freq_hz=FREQ).reshape(-1, 12)[:len(FREQ)]


@pytest.mark.parametrize("key", dm.keys())
def test_documents_are_the_generator_output(key):
    assert (MATERIAL_DIRECTORY / f"{key}.yaml").read_text(encoding="utf-8") == dm.render(key)


@pytest.mark.parametrize("key", dm.keys())
def test_transport_reflectance_is_the_data_sheet(key):
    _, rows = _rows(key)
    error = np.abs(rows[:, 2] - dm.reflectance(key, LAM))
    assert np.all(error <= dm.reflectance_tolerance(key, LAM)), (LAM[error.argmax()], error.max())


@pytest.mark.parametrize("key", dm.SURFACES)
def test_surfaces_are_opaque_and_diffuse_as_declared(key):
    compiled, rows = _rows(key)
    assert np.all(rows[:, 3] == 0.0)
    assert np.allclose(rows[:, 4], dm.SURFACES[key]["diffuse_frac"])
    assert compiled.payload["opacity"] == 1.0


@pytest.mark.parametrize("key", dm.GLASSES)
def test_glass_n_and_beer_lambert_are_the_data_sheet(key):
    _, rows = _rows(key)
    assert np.max(np.abs(rows[:, 7] - dm.refractive_index(key, LAM))) < 1e-4
    alpha = 4 * np.pi * rows[:, 8] * FREQ / dm.C_M_S              # Studio's Beer law, per metre
    error = np.abs(alpha - dm.absorption_coefficient(key, LAM))
    assert np.all(error <= dm.absorption_tolerance(key, LAM)), (LAM[error.argmax()], error.max())
    # The tabulated tau_i itself at the reference thickness, at the sheet's own wavelengths.
    sheet = [(lam, tau) for lam, tau, bound in dm.GLASSES[key]["tau"] if 400 <= lam <= 750 and not bound]
    lam = np.array([s[0] for s in sheet], float); tau = np.array([s[1] for s in sheet])
    k = dm.resolved(dm.bands(key), lam, "ior_imag")
    tau_sim = np.exp(-4 * np.pi * k / (lam * 1e-9) * dm.GLASSES[key]["thickness_m"])
    assert np.all(np.abs(np.log(tau_sim / tau))
                  <= dm.absorption_tolerance(key, lam) * dm.GLASSES[key]["thickness_m"])


@pytest.mark.parametrize("key", dm.GLASSES)
def test_glass_sheet_constants(key):
    g = dm.GLASSES[key]
    n_d = float(dm.refractive_index(key, 587.5618))
    assert round(n_d, 2) == g["n_d"]
    assert (1 - dm.fresnel_normal(n_d, 0.0)) ** 2 == pytest.approx(g["Pd"], abs=3e-3)
    if g["glass"]:
        assert round(float(dm.refractive_index(key, 486.13)), 2) == g["n_F"]
        # The sheet prints n_e 1.53; its own Sellmeier gives 1.522 (recorded in provenance).
        assert abs(float(dm.refractive_index(key, 546.07)) - g["n_e"]) < 0.01


@pytest.mark.parametrize("key", dm.GLASSES)
def test_glass_is_a_studio_volume(key):
    from camera_designer.studio_material_authoring import validate_canonical_volume_optics
    load_default_library()
    compiled = native_volume_payload(read_material_document(key))
    peaks = validate_canonical_volume_optics({"version": 1, "source": "native_spectral_bands"},
                                             {0: compiled}, [0], wavelengths_um=(.45, .55, .65))
    assert 0 < peaks[0] <= 1e-3


@pytest.mark.parametrize("key", dm.GLASSES)
def test_optical_material_catalog_carries_the_sheet(key):
    from camera_designer.optical_material import MATERIAL_CATALOG
    m = MATERIAL_CATALOG[dm.GLASSES[key]["label"].split()[-1]]
    assert m.n_at(0.5875618) == pytest.approx(float(dm.refractive_index(key, 587.5618)), abs=1e-9)
    assert -np.log(m.transmittance(1e-3, 0.5875618)) == pytest.approx(
        float(dm.absorption_coefficient(key, 587.5618)) * 1e-3, rel=1e-9)


def _studio_material_reflectance(rows, frequency):
    """studio_boundary_media.studio_material_bracket + studio_material_reflectance, the GLSL
    rule SURFACE_SPECTRUM_GLSL mode 3 evaluates: linear between the bracketing positive rows,
    a row within 1e-4 (log) taken exactly, clamped to the end rows."""
    f = rows[:, 0]; live = f > 0
    out = []
    for nu in np.atleast_1d(frequency):
        error = np.where(live, np.abs(np.log(nu / np.where(live, f, 1.0))), np.inf)
        if error.min() < 1e-4:
            out.append(rows[error.argmin(), 2]); continue
        below = np.where(live & (f <= nu))[0]; above = np.where(live & (f >= nu))[0]
        lo = below[f[below].argmax()] if below.size else None
        hi = above[f[above].argmin()] if above.size else None
        if lo is None or hi is None:
            out.append(rows[hi if lo is None else lo, 2]); continue
        t = (nu - f[lo]) / (f[hi] - f[lo])
        out.append((1 - t) * rows[lo, 2] + t * rows[hi, 2])
    return np.clip(np.array(out), 0.0, 1.0)


@pytest.mark.parametrize("key", dm.SURFACES)
def test_studio_surface_spectrum_is_the_data_sheet(key):
    """Studio's surface spectrum is the band reflectance itself (mode 3), on Studio's three
    transport lines and, through the appended knot rows, at any continuous frequency."""
    from camera_designer.spectral_sensor_basis import FIXED3_WAVELENGTHS_NM
    load_default_library()
    compiled = native_payload(read_material_document(key))
    db = MaterialDatabase(); db.register(key, compiled.payload)
    assert db.build_tensors()["pbr"][0, 15] == 3.0
    grid = dm.C_M_S / (np.asarray(FIXED3_WAVELENGTHS_NM, float) * 1e-9)
    rows = db.build_mat_buf(freq_hz=grid).reshape(-1, 12)
    lam = np.linspace(400, 700, 61)
    studio = _studio_material_reflectance(rows, dm.C_M_S / (lam * 1e-9))
    error = np.abs(studio - dm.reflectance(key, lam))
    assert np.all(error <= dm.reflectance_tolerance(key, lam)), (lam[error.argmax()], error.max())


def test_surface_spectrum_requires_bands():
    load_default_library()
    doc = read_material_document("vantablack").with_field(("spectral_bands",), [])
    with pytest.raises(ValueError, match="surface_spectrum"):
        native_payload(doc)


def test_histogram_bands_resolve_to_the_bin_values():
    """SpectralHistogram.to_spectral_bands: the summed band list resolves to each bin's value
    at its centre (one Gaussian per bin, amplitudes solved), not 1.25x a flat histogram."""
    from spectral_material import SpectralHistogram, nm_to_hz
    edges = np.array([nm_to_hz(nm) for nm in (780, 700, 620, 560, 500, 450, 400, 380)])
    values = np.array([0.78, 0.84, 0.88, 0.86, 0.90, 0.94, 0.91])
    for v in (np.full(7, 0.5), values):
        bands = SpectralHistogram.from_array(edges, v).to_spectral_bands()
        centres = 0.5 * (edges[:-1] + edges[1:])
        db = MaterialDatabase(); db.register("histogram", {"name": "histogram", "spectral_bands": [
            dict(center_hz=b.center_hz, bandwidth_hz=b.bandwidth_hz, reflectance=b.reflectance)
            for b in bands]})
        rows = db.build_mat_buf(freq_hz=centres).reshape(-1, 12)[:len(centres)]
        assert np.allclose(rows[:, 2], v, atol=1e-6)
