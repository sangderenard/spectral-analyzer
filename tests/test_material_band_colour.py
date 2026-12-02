"""Forward material bands carry each material's own colour (2026-12-02, colour audit step 2).

Before: build_mat_buf's no-lobe branch wrote luminance(albedo) and luminance(emission) into
every band, so forward light lost surface colour and glowing materials emitted white.
"""
import numpy as np

from material_db import MaterialDatabase
from camera_designer.spectral_sensor_basis import studio_emission_weight
from camera_designer.spectral_upsampling import reflectance_at
from camera_designer.studio_spectral_reflector import authored_reflector_bands

BANDS_NM = np.array([450., 550., 650.])


def _bands(albedo, emission):
    db = MaterialDatabase()
    db.register('m', dict(name='m', domain='em_optical', albedo=albedo, roughness=1., metallic=0.,
                          transmission=0., ior=1.5, opacity=1., emission_rgb=emission,
                          emit_profile_idx=-1.))
    return db.build_mat_buf(freq_hz=299792458. / (BANDS_NM * 1e-9)).reshape(-1, 32, 12)[0, :3]


def test_red_surface_reflects_red_in_forward_bands():
    rows = _bands([1, 0, 0], [0, 0, 0])
    assert rows[2, 2] > .9 and rows[0, 2] < .05 and rows[1, 2] < .05
    assert np.allclose(rows[:, 2], reflectance_at([1, 0, 0], BANDS_NM), atol=1e-6)


def test_forward_and_authored_reflector_use_one_rule():
    row = np.zeros(16); row[:3] = (.9, .4, .1); row[6] = 1.5
    expected = [band['reflectance'] for band in authored_reflector_bands(row, BANDS_NM / 1000.)]
    assert np.allclose(_bands([.9, .4, .1], [0, 0, 0])[:, 2], expected, atol=1e-6)


def test_cyan_glow_emits_no_red_and_matches_the_camera_lines():
    rows = _bands([.02, .02, .02], [0, 30, 30])
    assert rows[2, 5] < 1e-3
    assert np.allclose(rows[:, 5], [studio_emission_weight([0, 30, 30], nm) for nm in BANDS_NM], rtol=1e-6)


def test_neutral_surface_stays_neutral():
    assert np.allclose(_bands([.8, .8, .8], [0, 0, 0])[:, 2], .8, atol=1e-6)
