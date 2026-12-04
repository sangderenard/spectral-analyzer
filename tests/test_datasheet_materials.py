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


@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.xfail(
    strict=True, reason="Studio surfaces carry a 3-coefficient sigmoid spectrum fitted to the "
                        "albedo; BFP1's 1.8 % blue rise at 400 nm is outside that family"))
    if k == "thorlabs_bfp1_flocked_paper" else k for k in dm.SURFACES])
def test_studio_surface_spectrum_is_the_data_sheet(key):
    from camera_designer.spectral_upsampling import reflectance_at
    compiled, _ = _rows(key)
    lam = np.linspace(400, 700, 31)
    error = np.abs(reflectance_at(compiled.payload["albedo_rgb"], lam) - dm.reflectance(key, lam))
    assert np.all(error <= dm.reflectance_tolerance(key, lam)), (lam[error.argmax()], error.max())
