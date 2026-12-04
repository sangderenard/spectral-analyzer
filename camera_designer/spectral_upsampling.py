"""One RGB-to-spectrum rule for every authored colour (colour audit 2026-12-02, step 5).

Jakob & Hanika 2019, "A Low-Dimensional Function Space for Efficient Spectral Upsampling":
a reflectance is the sigmoid of a quadratic in wavelength,

    r(λ) = S(c0 t² + c1 t + c2),   S(x) = ½ + x / (2√(1+x²)),   t = (λ − 555 nm) / 100 nm,

which is smooth and bounded in [0, 1]. The three coefficients are solved so the spectrum,
lit by CIE D65 and seen by the CIE 1931 2° observer (both from the hashed CIE tables in
configs/colorimetry), reproduces the authored linear sRGB colour. So any authored albedo,
filter or tint is ONE spectrum, used by every consumer at any wavelength.

Neutral colours (r = g = b) are exactly constant spectra. Fully saturated corners of the sRGB
gamut are reachable only in the limit; the fit returns the closest bounded spectrum and
reports its round-trip error.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

import material_db as _md

D65_SHA256 = "e76f210bffff3d552ef7113025da5f325d5dfec200dd4b878b1a2f3a507032cb"
_D65_PATH = Path(_md.__file__).resolve().parent / "configs" / "colorimetry" / "CIE_std_illum_D65.csv"

# sRGB (IEC 61966-2-1) primaries, D65 white: same matrices as marble_color_profile.
_PRIMARY_XY = np.array([[.64, .33], [.30, .60], [.15, .06]])
_D65_XYZ = np.array([.3127 / .3290, 1.0, (1.0 - .3127 - .3290) / .3290])
_P = np.stack((_PRIMARY_XY[:, 0] / _PRIMARY_XY[:, 1], np.ones(3),
               (1 - _PRIMARY_XY.sum(axis=1)) / _PRIMARY_XY[:, 1]))
SRGB_TO_XYZ = _P * np.linalg.solve(_P, _D65_XYZ)


@lru_cache(maxsize=1)
def _basis():
    """(wavelengths 360-830 nm, D65-weighted CMF normalised so a perfect white has Y = 1)."""
    raw = _D65_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != D65_SHA256:
        raise RuntimeError("CIE D65 table does not match its recorded SHA-256")
    d65 = np.loadtxt(raw.decode("ascii").splitlines(), delimiter=",", dtype=np.float64)
    wavelengths, cmf = _md.cie_1931_2deg()
    weight = cmf * np.interp(wavelengths, d65[:, 0], d65[:, 1])[:, None]
    weight /= np.trapezoid(weight[:, 1], wavelengths)
    return wavelengths, weight


def _t(wavelength_nm):
    return (np.asarray(wavelength_nm, np.float64) - 555.0) / 100.0


def sigmoid_reflectance(coefficients, wavelength_nm):
    """Evaluate the reflectance spectrum at wavelength(s) in nm. Constant spectra are encoded
    as (nan, nan, value) so neutral colours stay exact."""
    c = np.asarray(coefficients, np.float64)
    if np.isnan(c[0]):
        return np.full(np.shape(wavelength_nm), float(c[2]))
    t = _t(wavelength_nm)
    x = c[0] * t * t + c[1] * t + c[2]
    return 0.5 + x / (2.0 * np.sqrt(1.0 + x * x))


def _xyz(coefficients):
    wavelengths, weight = _basis()
    r = sigmoid_reflectance(coefficients, wavelengths)
    return np.trapezoid(weight * r[:, None], wavelengths, axis=0)


def _lab(xyz):
    f = lambda v: np.where(v > (6 / 29) ** 3, np.cbrt(np.maximum(v, 0)), v / (3 * (6 / 29) ** 2) + 4 / 29)
    x = f(np.asarray(xyz) / _D65_XYZ)
    return np.array([116 * x[1] - 16, 500 * (x[0] - x[1]), 200 * (x[1] - x[2])])


@lru_cache(maxsize=65536)
def _fit_cached(r: float, g: float, b: float):
    rgb = np.array([r, g, b])
    if np.ptp(rgb) == 0.0:
        return (float("nan"), float("nan"), float(rgb[0])), 0.0
    target = _lab(SRGB_TO_XYZ @ rgb)
    # Start from a quadratic through the three channel values at 610/550/465 nm.
    level = np.clip(rgb, 1e-3, 1 - 1e-3)
    inv = (2 * level - 1) / (2 * np.sqrt(level * (1 - level)))     # S^-1
    A = np.stack([_t([610., 550., 465.]) ** 2, _t([610., 550., 465.]), np.ones(3)], 1)
    c = np.linalg.solve(A, inv)
    best, best_err = c.copy(), np.inf
    damping = 1e-3
    for _ in range(200):
        residual = _lab(_xyz(c)) - target
        err = float(np.linalg.norm(residual))
        if err < best_err:
            best, best_err = c.copy(), err
        if err < 1e-6:
            break
        J = np.stack([(_lab(_xyz(c + h)) - _lab(_xyz(c))) / 1e-6 for h in np.eye(3) * 1e-6], 1)
        step = np.linalg.solve(J.T @ J + damping * np.eye(3), J.T @ residual)
        trial = c - step
        if np.linalg.norm(_lab(_xyz(trial)) - target) < err:
            c, damping = trial, max(damping * .3, 1e-9)
        else:
            damping *= 10
    return (float(best[0]), float(best[1]), float(best[2])), best_err


def fit_reflectance(linear_srgb):
    """Coefficients of the bounded spectrum whose D65 colour is the given linear sRGB in [0,1].

    Returns (coefficients, round-trip ΔE*ab). Results are cached per colour (rounded to 1e-6).
    """
    rgb = np.clip(np.asarray(linear_srgb, np.float64)[:3], 0.0, 1.0)
    if not np.all(np.isfinite(rgb)):
        raise ValueError("colour must be finite")
    return _fit_cached(*(round(float(v), 6) for v in rgb))


# Shared GLSL: the per-material spectrum packed by MaterialDatabase.build_tensors into the
# PBR record's reserved vec4 ([12:15] coefficients, [15] mode: 1 sigmoid, 2 constant,
# 3 the material's own MatBuf band reflectance -- declared by `surface_spectrum:
# spectral_bands`, read at the ray frequency by studio_material_reflectance, the bracket rule
# STUDIO_BOUNDARY_GLSL defines for media).
# Installed by demo_pluck_gl after STUDIO_REFLECTOR_GLSL (which declares the StudioNativePbr
# buffer); STUDIO_DIFFUSE_GLSL forward-declares it. Mode 0 or a material outside the buffer falls
# back to the authored-RGB Gaussian rule.
SURFACE_SPECTRUM_GLSL = r'''
float studio_material_reflectance(int material,float frequency);  // studio_boundary_media
float studio_surface_spectrum(Tri t,float frequency){
    int m=int(floatBitsToUint(t.emissive.z))*16;
    if(m+15<studio_native_pbr.length()){
        float mode=studio_native_pbr[m+15];
        if(mode==3.0)return studio_material_reflectance(m/16,frequency);
        if(mode==2.0)return clamp(studio_native_pbr[m+14],0.0,1.0);
        if(mode==1.0){
            float x=(2.99792458e17/max(frequency,1.0)-555.0)/100.0;
            float z=studio_native_pbr[m+12]*x*x+studio_native_pbr[m+13]*x+studio_native_pbr[m+14];
            return 0.5+z/(2.0*sqrt(1.0+z*z));
        }
    }
    return studio_material_weight(t.albedo.rgb,frequency);
}
'''


XYZ_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ)


def cie_linear_srgb_observer():
    """(wavelength_nm[471], weights[471,3]): the CIE 1931 2° observer from the hashed table,
    expressed as linear-sRGB (D65) weights. The native sensor uses this for continuous samples
    (RayTracer.configure_sensor_observer) so it has the same colour authority as everything else.
    """
    wavelengths, cmf = _md.cie_1931_2deg()
    return np.ascontiguousarray(wavelengths, np.float64), np.ascontiguousarray(cmf @ XYZ_TO_SRGB.T, np.float64)


def configure_colorimetric_sensor(tracer):
    """Install the CIE observer on a native RayTracer (continuous-frequency samples)."""
    tracer.configure_sensor_observer(*cie_linear_srgb_observer())
    return tracer


def reflectance_at(linear_srgb, wavelength_nm):
    """The upsampled reflectance of an authored colour at wavelength(s) in nm."""
    coefficients, _ = fit_reflectance(linear_srgb)
    return sigmoid_reflectance(coefficients, wavelength_nm)
