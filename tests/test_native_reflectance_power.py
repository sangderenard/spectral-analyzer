"""MatBuf slot 2 is POWER reflectance in the native tracer too (2026-12-04).

A dielectric (k = 0) floor reflects one ray onto an absorbing ceiling. Band b's reflected
amplitude over its incident amplitude is sqrt(R_b) times a factor every band shares (the
geometry), so the band ratios are sqrt(R) ratios; before this the amplitude was R itself and
the reflected power R^2. A conductor (k > 0.1) keeps its Fresnel amplitude |r_F|.

A refracting (transmissive) boundary reflects by the Fresnel law of its two media alone: slot 2
does not apply there, as in Studio's studio_smooth_dielectric (owner's call, 2026-12-04; the
library glasses carry their Fresnel R in slot 2, which counted Fresnel twice).
"""
import time

import numpy as np
import pytest

LAM = np.array([450e-9, 550e-9, 650e-9])
FREQ = 299792458.0 / LAM
R = np.array([0.25, 0.04, 0.81])


def _quad(z, up):
    a, b, c, d = [-10, -10, z], [10, -10, z], [10, 10, z], [-10, 10, z]
    return [[a, b, c], [a, c, d]] if up else [[a, c, b], [a, d, c]]


def _reflected_over_incident(k, r=R, transmittance=0.0):
    kernels = pytest.importorskip("_spectral_kernels")
    from material_db import MAX_SPECTRAL_BANDS
    rec = np.zeros((2 * MAX_SPECTRAL_BANDS, 12), np.float32)
    for m, (rr, kk, tt) in enumerate(((r, k, transmittance), (np.zeros(3), 0.0, 0.0))):
        o = m * MAX_SPECTRAL_BANDS
        rec[o:o + 3, 0] = FREQ; rec[o:o + 3, 1] = 0.1 * FREQ; rec[o:o + 3, 2] = rr
        rec[o:o + 3, 3] = tt; rec[o:o + 3, 7] = 1.5; rec[o:o + 3, 8] = kk
    verts = np.array(_quad(0.0, True) + _quad(2.0, False), float)
    normals = np.array([[0, 0, 1.0]] * 2 + [[0, 0, -1.0]] * 2)
    tracer = kernels.RayTracer(4, verts, normals, np.array([0, 0, 1, 1], np.int32), rec, 2, FREQ,
                               299792458.0, np.zeros(3))
    tracer.submit_rays(np.array([[0.1, 0.2, 1.0]]), np.array([[0, 0, -1.0]]),
                       np.ones((1, 3), np.complex128), max_bounces=3, min_amplitude=1e-9, max_children=4)
    while tracer.in_flight_count():
        time.sleep(0.005)
    records = tracer.drain_records(1000)
    amp = np.asarray(records["amp_re"]) + 1j * np.asarray(records["amp_im"])
    bounce = np.asarray(records["bounce"])
    return np.abs(amp[bounce == 1][0]) / np.abs(amp[bounce == 0][0])


def test_dielectric_band_reflectance_is_power():
    ratio = _reflected_over_incident(0.0)
    assert ratio / ratio[0] == pytest.approx(np.sqrt(R) / np.sqrt(R[0]), rel=1e-5)


def test_conductor_keeps_its_fresnel_amplitude():
    ratio = _reflected_over_incident(1.0)
    dielectric = _reflected_over_incident(0.0)
    geometry = dielectric[0] / np.sqrt(R[0])
    n = 1.5 + 1.0j
    assert ratio == pytest.approx(np.full(3, abs((1 - n) / (1 + n)) * geometry), rel=1e-5)


def test_glass_boundary_reflects_by_fresnel_alone():
    fresnel = ((1.5 - 1.0) / (1.5 + 1.0)) ** 2           # normal incidence, air to n = 1.5
    reference = _reflected_over_incident(0.0, np.full(3, fresnel))   # opaque, slot 2 = R_F
    for slot2 in (np.full(3, fresnel), R):
        glass = _reflected_over_incident(0.0, slot2, transmittance=0.9)
        assert glass == pytest.approx(reference, rel=1e-5)
