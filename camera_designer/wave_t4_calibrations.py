"""Closed-form calibrations of the native T4 wave solver.

Every row drives the production kernels through the tracer's calibration entries
(``t4_angular_spectrum_step``, ``t4_apply_aperture_material``), the same code a wave
arena runs, and compares against a law that does not come from T4:

  rs_on_axis     circular aperture, on-axis intensity against the exact Rayleigh-Sommerfeld
                 closed form |e^{ikz} - z/R e^{ikR}|^2, R = sqrt(z^2 + a^2) (the Fresnel zones)
  talbot         cosine grating self-image at the exact (non-paraxial) Talbot distance
                 z_T = lambda / (1 - sqrt(1 - lambda^2 / d^2))
  gaussian       Gaussian beam: 1/e^2 radius w(z), on-axis intensity and Gouy phase
  double_slit    intensity-maximum positions against the exact Rayleigh-Sommerfeld field of
                 both slits (quadrature)
  airy           material circular aperture: dark ring and radial profile against the exact
                 Rayleigh-Sommerfeld field (quadrature)
  invariants     power (Parseval) and reversibility of a band-limited field; lane parity
                 (an 8-lane step equals eight 1-lane steps); pitch identity (a step does not
                 depend on what the same plan computed before)

T4 is deterministic, so a row's error bar is its discretization change (``refined``): the
value is measured at twice the (periodic) window and half the pitch of the base grid, and the
error bar is the larger change made by the last of those two refinements alone.

Each calibration also leaves what its picture needs in ``FIELDS[key]``, taken from its doubly
refined grid (``refined`` measures that grid last); ``picture`` draws one calibration and
``overview`` all of them.
"""
from __future__ import annotations

import dataclasses
import math
import time

import numpy as np

from .studio_transport_calibrations import _info, _row as _transport_row


def _sig(values):
    return [float(f"{v:.6g}") for v in np.atleast_1d(np.asarray(values, float))]


def _need(expected, tol, relative=True):
    """``need`` for ``refined``: the largest samples_factor of rows (value, error bar) gated at
    ``tol`` (relative to ``expected`` unless relative=False), by the rule of ``_row``."""
    bound = (tol * np.abs(np.asarray(expected, float)) if relative
             else np.full(np.shape(expected), float(tol)))
    return lambda value, change: float(np.max((np.asarray(change, float) / (bound / 3)) ** 2))


def _row(name, measured, expected, se, tol, relative=True, **extra):
    """The transport calibrations' row and verdict, its numbers kept to 6 significant figures (a T4
    residual of 1e-7 is a result, not 0)."""
    row = _transport_row(name, measured, expected, se, tol, relative=relative, **extra)
    row.update(measured=_sig(measured), expected=_sig(expected), se=_sig(se))
    return row

C_LIGHT = 299_792_458.0
FIELDS: dict = {}   # per calibration: the data its picture draws (doubly refined grid)
LEDGER: dict = {}   # per calibration: power in, transmitted, absorbed (reported, not gated)
STAMP: dict = {}    # build_stamp() of the run, drawn on the overview
_GRID: dict = {}    # the grids of the last ``refined`` call, stamped on its rows


def build_stamp():
    """Which binary and which sources produced a run (battery Part 3.6): the native module's path,
    sha256 and build time, and the sha256 of the T4 and pipeline sources beside this package."""
    import datetime
    import hashlib
    from pathlib import Path
    import _spectral_kernels as kernels
    def sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    module = Path(kernels.__file__)
    root = Path(__file__).resolve().parents[1]
    stamp = {"native_module": str(module), "native_sha256": sha(module),
             "native_built": datetime.datetime.fromtimestamp(module.stat().st_mtime).isoformat(timespec="seconds")}
    for name in ("csrc/kernels/wave_t4.cpp", "csrc/kernels/ray_tracer.cpp"):
        path = root / name
        if path.exists():
            stamp[f"{name}_sha256"] = sha(path)
            stamp[f"{name}_modified"] = datetime.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    stamp["sources_newer_than_binary"] = any(
        (root / name).exists() and (root / name).stat().st_mtime > module.stat().st_mtime
        for name in ("csrc/kernels/wave_t4.cpp", "csrc/kernels/ray_tracer.cpp", "csrc/include/wave_t4.h"))
    return stamp


def tracer(wavelengths_m):
    """A fresh native tracer (its own T4 calibration plan)."""
    import _spectral_kernels as kernels
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf
    lam = np.asarray(wavelengths_m, np.float64)
    freq = C_LIGHT / lam
    zero = np.zeros((1, len(lam)), np.float64)
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(zero, zero, zero, freq)
    tri = np.asarray([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0]], np.float64)
    return kernels.RayTracer(1, tri, np.asarray([[0.0, 0.0, 1.0]]), mat_idx, mat_buf, int(mat_count),
                             freq, C_LIGHT, np.zeros(len(lam), np.float64))


def grid(n, dx):
    """Coordinates with a sample exactly on the axis (index n // 2)."""
    c = (np.arange(n) - n // 2) * dx
    return np.meshgrid(c, c)


def _pixel(planes, y, x, band=0):
    """One complex sample of propagate(..., planes=True)'s (re, im), as complex128."""
    re, im = planes
    return complex(float(re[band, y, x]), float(im[band, y, x]))


def _power(re, im=None, block=1024):
    """sum(re^2 + im^2) of float32 planes, accumulated in float64 a row block at a time."""
    re = re.reshape(-1, re.shape[-1]); im = None if im is None else im.reshape(-1, im.shape[-1])
    total = 0.0
    for r0 in range(0, re.shape[0], block):
        a = re[r0:r0 + block].astype(np.float64); total += float(np.einsum("ij,ij->", a, a))
        if im is not None:
            b = im[r0:r0 + block].astype(np.float64); total += float(np.einsum("ij,ij->", b, b))
    return total


def area_mask(inside, n, dx, oversample=8):
    """Area fraction of each pixel inside a region (anti-aliased hard aperture), by the rule of
    the native aperture painter (wave_t4.cpp aperture_material_exact): a cell whose centre and
    four corners agree is taken whole; the rest are measured on an oversample x oversample
    lattice.  Only the cells an edge crosses pay for the lattice (2026-12-03: 13x faster than
    measuring every cell, the same mask to the bit for the disk and annulus at 4096^2).
    float32: every value is a multiple of 1/oversample^2, exact in float32, and T4's planes are
    float32 (2026-12-04: 1 GiB at 16384^2, not 2)."""
    sub = (np.arange(oversample) + 0.5) / oversample - 0.5
    sy, sx = np.meshgrid(sub * dx, sub * dx, indexing="ij")
    sy = sy.ravel(); sx = sx.ravel()
    out = np.empty((n, n), np.float32)
    c = (np.arange(n) - n // 2) * dx
    h = 0.5 * dx
    block = 256                                   # rows per block: temporaries stay block-sized
    cells = 16384                                 # edge cells per lattice batch
    for r0 in range(0, n, block):
        x, y = np.meshgrid(c, c[r0:r0 + block])
        centre = np.asarray(inside(x, y), bool)
        whole = np.ones_like(centre)
        for ox, oy in ((-h, -h), (h, -h), (-h, h), (h, h)):
            whole &= np.asarray(inside(x + ox, y + oy), bool) == centre
        part = centre.astype(np.float64)
        iy, ix = np.nonzero(~whole)
        for s in range(0, len(iy), cells):
            ey, ex = iy[s:s + cells], ix[s:s + cells]
            X = x[ey, ex][:, None] + sx[None, :]
            Y = y[ey, ex][:, None] + sy[None, :]
            part[ey, ex] = np.asarray(inside(X, Y), np.float64).sum(axis=1) / oversample ** 2
        out[r0:r0 + block] = part
    return out


def propagate(field, dx, dz, wavelengths_m, *, fresh=True, tr=None, planes=False):
    """One native T4 step of a (bands, h, w) complex field.  planes=True returns T4's own float32
    (re, im) planes instead of a complex128 copy: a measure that reads a few pixels does not pay
    a full-grid complex128 array (4 GiB at 16384^2), and the values it reads are the same."""
    # Memory: the kernel's planes are float32, so they are built straight from the input (no
    # complex128 copy of a real mask) and the result is filled in place (one array, no temporaries).
    field = np.asarray(field)
    if field.ndim == 2:
        field = field[None]
    bands, h, w = field.shape
    # T4 overwrites re/im in place: re is always a copy, never the caller's float32 mask.
    re = np.array(np.real(field), np.float32, order="C", copy=True)
    im = (np.ascontiguousarray(np.imag(field), np.float32) if np.iscomplexobj(field)
          else np.zeros((bands, h, w), np.float32))
    tr = tr if tr is not None else tracer(wavelengths_m)
    tr.t4_angular_spectrum_step(bands, w, h, float(dx), float(abs(dz)), 1 if dz >= 0 else -1,
                                np.asarray(wavelengths_m, np.float64), re, im)
    if planes:
        return re, im
    out = np.empty((bands, h, w), np.complex128)
    out.real = re; out.imag = im
    return out


def refined(measure, n, dx, need=None, max_value_n=16384):
    """(value, base value, error bar).  T4's window is periodic and sampled, so both are refined:
    base (n, dx); half the pitch (2n, dx/2); twice the window (2n, dx); both (4n, dx/2).  The
    value is the doubly refined one; the error bar is the larger change made by the last
    refinement along either axis.

    Progressive refinement (2026-12-03): with ``need(value, change)`` -> the largest
    ``samples_factor`` of the rows these values make for an error bar ``change``, a result that
    is not yet conclusive (need > 1) is refined again along the axis whose change costs more:
    half the pitch, or twice the window.  Two of the next four grids are ones already measured.
    It stops when conclusive, or when the next value grid would pass ``max_value_n`` (memory);
    ``_GRID['progression']`` records every value grid, its need and seconds, and the stop."""
    _GRID.clear()
    seen = {}
    def at(nn, h):
        key = (int(nn), float(h))
        if key not in seen:
            seen[key] = np.asarray(measure(nn, h), float)
        return seen[key]
    progression = []
    last = None
    while True:
        t0 = time.time()
        try:
            base = at(n, dx)
            pitch = at(2 * n, dx / 2)
            window = at(2 * n, dx)
            both = at(4 * n, dx / 2)
        except (RuntimeError, MemoryError) as exc:
            # A refinement the machine cannot hold (T4 raises when its FFT buffers or
            # transfer table cannot be allocated): keep the last conclusive-or-not level and
            # record why it stopped. The first level has nothing to fall back on.
            if last is None:
                raise
            progression[-1]["stop"] = f"next value grid {4 * int(n)} could not be allocated: {exc}"
            _GRID.update(last[3])
            _GRID["progression"] = progression
            return last[:3]
        # both - window: same window (2n dx), half the pitch -> the pitch's change.
        # both - pitch: same pitch (dx/2), twice the window -> the window's change.
        d_pitch = np.abs(both - window); d_window = np.abs(both - pitch)
        se = np.maximum(d_pitch, d_window)
        _GRID.update(base_n=int(n), base_dx_m=float(dx), value_n=4 * int(n), value_dx_m=float(dx) / 2,
                     value_window_m=2.0 * n * dx)
        if need is None:
            return both, base, se
        last = (both, base, se, dict(_GRID))
        factor = float(need(both, se))
        step = {"value_n": 4 * int(n), "value_dx_m": float(dx) / 2, "value_window_m": 2.0 * n * dx,
                "samples_factor": round(factor, 3), "seconds": round(time.time() - t0, 1)}
        progression.append(step)
        if factor <= 1.0:
            step["stop"] = "conclusive"
            break
        if 8 * n > max_value_n:
            step["stop"] = f"next value grid {8 * n} passes the {max_value_n} memory cap"
            break
        if float(need(both, d_pitch)) >= float(need(both, d_window)):
            n, dx = 2 * n, dx / 2          # pitch-limited: half the pitch, same window
        else:
            n = 2 * n                      # window-limited: twice the window, same pitch
    _GRID["progression"] = progression
    return both, base, se


def rs_quadrature(points, aperture, weights, z, lam, chunk=4096):
    """Exact Rayleigh-Sommerfeld (first kind) field of a unit-amplitude aperture, by direct
    quadrature, independent of T4:
        U(P) = (1 / 2 pi) sum_a w_a (z / r) (1 / r - i k) e^{i k r} / r,   r = |P - a|.
    points (m, 2) and aperture samples (q, 2) are transverse (x, y) at distance z."""
    k = 2 * math.pi / lam
    points = np.asarray(points, float); aperture = np.asarray(aperture, float); w = np.asarray(weights, float)
    out = np.zeros(len(points), np.complex128)
    step = max(1, (1 << 22) // max(1, len(aperture)))          # ~4M kernel evaluations per block
    for i in range(0, len(points), step):
        p = points[i:i + step]
        dx = p[:, None, 0] - aperture[None, :, 0]; dy = p[:, None, 1] - aperture[None, :, 1]
        r = np.sqrt(dx * dx + dy * dy + z * z)
        out[i:i + step] = ((z / r) * (1 / r - 1j * k) * np.exp(1j * k * r) / r * w).sum(1) / (2 * math.pi)
    return out


def peak(x, y, i):
    """Parabolic sub-sample extremum around index i."""
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    return x[i] + (x[1] - x[0]) * (0.5 * (a - c) / den if den != 0 else 0.0)


# --------------------------------------------------------------------------- calibrations

def rs_on_axis(lam=550e-9, a=8e-6, zs=(40e-6, 60e-6, 90e-6, 116.4e-6, 150e-6, 250e-6)):
    """Plane wave through a circular hole of radius a; on-axis intensity at z against the exact
    Rayleigh-Sommerfeld (first kind) closed form, which the angular spectrum represents exactly.
    The z list crosses Fresnel-zone maxima and minima (N_F = a^2 / (lambda z))."""
    k = 2 * math.pi / lam
    rows = []
    # Near field needs pitch, far field needs window: each z gets the grid its Fresnel number
    # needs (pitch 0.125 um / window 256 um for N_F >= 0.7; 0.25 um / 512 um beyond).
    near = [z for z in zs if a * a / (lam * z) >= 0.7]
    far = [z for z in zs if a * a / (lam * z) < 0.7]
    def measure_at(subset):
        def measure(n, dx):
            u0 = area_mask(lambda x, y: np.hypot(x, y) < a, n, dx)
            return [abs(_pixel(propagate(u0, dx, z, [lam], planes=True), n // 2, n // 2)) ** 2 for z in subset]
        return measure
    def exact_at(z):
        R = math.hypot(z, a)
        return 1 + (z / R) ** 2 - 2 * (z / R) * math.cos(k * (R - z))
    parts, grids = [], []
    for sub, n, dx in ((near, 2048, 0.125e-6), (far, 2048, 0.25e-6)):
        if sub:
            parts.append(refined(measure_at(sub), n, dx, need=_need([exact_at(z) for z in sub], .02)))
            grids += [dict(_GRID, wavelength_m=lam)] * len(sub)
    fine = np.concatenate([p[0] for p in parts]); se = np.concatenate([p[2] for p in parts])
    FIELDS["rs_on_axis"] = dict(lam=lam, a=a, z=np.asarray(near + far), measured=fine, se=se)
    for z, m, s, g in zip(near + far, fine, se, grids):
        R = math.hypot(z, a)
        exact = 1 + (z / R) ** 2 - 2 * (z / R) * math.cos(k * (R - z))
        rows.append(_row(f"on-axis intensity at z = {z * 1e6:.1f} um (N_F = {a * a / (lam * z):.2f}) "
                         "vs exact Rayleigh-Sommerfeld", m, exact, s, .02, grid=g))
    return rows


def talbot(lam=550e-9, period=4e-6, contrast=0.5):
    """Amplitude grating 1 + c cos(2 pi x / d): the field repeats exactly at the non-paraxial
    Talbot distance (the first harmonic's phase lags the zeroth by 2 pi there), and at half that
    distance it is the grating shifted by half a period."""
    zt = lam / (1 - math.sqrt(1 - (lam / period) ** 2))
    def measure(n, dx):
        x, _ = grid(n, dx)
        u0 = 1 + contrast * np.cos(2 * math.pi * x / period)
        full = propagate(u0, dx, zt, [lam])[0]
        half = propagate(u0, dx, zt / 2, [lam])[0]
        shifted = 1 + contrast * np.cos(2 * math.pi * (x - period / 2) / period)
        # Compare up to the common plane-wave phase e^{ikz}.
        f = full * np.exp(-1j * np.angle(full.mean()))
        h = half * np.exp(-1j * np.angle(half.mean()))
        return [np.abs(f - u0).max() / np.abs(u0).max(), np.abs(h - shifted).max() / np.abs(shifted).max()]
    # A window holding whole periods: n dx = 64 d.
    n = 256; dx = 64 * period / n
    fine, coarse, se = refined(measure, n, dx)
    FIELDS["talbot"] = dict(lam=lam, period=period, contrast=contrast, zt=zt, n=n, dx=dx, error=fine)
    return [
        _row(f"self-image at the exact Talbot distance {zt * 1e6:.2f} um: max |U - U0| / |U0|", fine[0], 0.0, se[0],
             1e-4, relative=False, grid=dict(_GRID, wavelength_m=lam)),
        _row("half-Talbot image = grating shifted half a period: max |U - U0'| / |U0'|", fine[1], 0.0, se[1],
             1e-4, relative=False, grid=dict(_GRID, wavelength_m=lam)),
    ]


def gaussian(lam=550e-9, w0=6e-6, zs_over_zr=(0.5, 1.0, 2.0)):
    """TEM00 waist w0 at z = 0: w(z) = w0 sqrt(1 + (z/zR)^2), on-axis intensity
    1 / (1 + (z/zR)^2), Gouy phase atan(z/zR) behind the plane wave.  Paraxial laws; the
    non-paraxial correction is of order (lambda / (pi w0))^2 = %.1e here."""
    zr = math.pi * w0 * w0 / lam; k = 2 * math.pi / lam
    rows = []
    def measure(n, dx):
        x, y = grid(n, dx)
        u0 = np.exp(-(x * x + y * y) / (w0 * w0))
        p0 = (np.abs(u0) ** 2).sum()
        out = []
        for q in zs_over_zr:
            z = q * zr; u = propagate(u0, dx, z, [lam])[0]; I = np.abs(u) ** 2
            w = 2 * math.sqrt(float((I * x * x).sum() / I.sum()))
            gouy = -(np.angle(u[n // 2, n // 2]) - k * z)
            gouy = (gouy + math.pi) % (2 * math.pi) - math.pi
            out += [w, I[n // 2, n // 2] / abs(u0[n // 2, n // 2]) ** 2, gouy, I.sum() / p0]
        return out
    fine, coarse, se = refined(measure, 256, 1e-6)
    FIELDS["gaussian"] = dict(lam=lam, w0=w0, q=np.asarray(zs_over_zr), w=fine[0::4], se=se[0::4])
    for i, q in enumerate(zs_over_zr):
        z = q * zr; f, s = fine[4 * i:4 * i + 4], se[4 * i:4 * i + 4]
        rows.append(_row(f"z = {q:g} zR: 1/e^2 radius w(z) (um)", 1e6 * f[0], 1e6 * w0 * math.sqrt(1 + q * q), 1e6 * s[0], .005,
                         grid=dict(_GRID, wavelength_m=lam)))
        rows.append(_row(f"z = {q:g} zR: on-axis intensity / waist", f[1], 1 / (1 + q * q), s[1], .005,
                         grid=dict(_GRID, wavelength_m=lam)))
        rows.append(_row(f"z = {q:g} zR: Gouy phase (rad)", f[2], math.atan(q), s[2], .005, relative=False,
                         grid=dict(_GRID, wavelength_m=lam)))
        rows.append(_row(f"z = {q:g} zR: power / waist power", f[3], 1.0, s[3], 1e-5, grid=dict(_GRID, wavelength_m=lam)))
    return rows


gaussian.__doc__ = gaussian.__doc__ % ((550e-9 / (math.pi * 6e-6)) ** 2)


def rs_quadrature_2d(xs, aperture_x, weights, z, lam, chunk=1 << 22):
    """Exact 2D Rayleigh-Sommerfeld (first kind) field of slits infinite along y, by quadrature:
        U(x) = (i k z / 2) sum_a w_a H1(k rho) / rho,   rho = sqrt((x - a)^2 + z^2)
    (the y-integral of the 3D kernel, done exactly).  Independent of T4."""
    from scipy.special import hankel1
    k = 2 * math.pi / lam
    xs = np.asarray(xs, float); ax = np.asarray(aperture_x, float); w = np.asarray(weights, float)
    out = np.zeros(len(xs), np.complex128)
    step = max(1, chunk // max(1, len(ax)))
    for i in range(0, len(xs), step):
        rho = np.sqrt((xs[i:i + step, None] - ax[None, :]) ** 2 + z * z)
        out[i:i + step] = (1j * k * z / 2) * (hankel1(1, k * rho) / rho * w).sum(1)
    return out


def double_slit(lam=550e-9, width=1.5e-6, sep=8e-6, z=400e-6, orders=(0, 1, 2, 3)):
    """Two slits (width, centre separation sep) infinite along y, so T4's periodic window is
    exact along y: positions of the intensity maxima on x at z against the same maxima of the
    exact 2D Rayleigh-Sommerfeld field (Hankel kernel, quadrature over both slits; the
    envelope's pull on each fringe and all non-paraxial terms included).  The two-source
    path-difference positions are reported (INFO)."""
    from scipy.optimize import brentq
    period = lam * z / sep
    def path(m):
        f = lambda x: math.hypot(z, x + sep / 2) - math.hypot(z, x - sep / 2) - m * lam
        return 0.0 if m == 0 else brentq(f, 0.0, 0.9 * z)
    def maxima(x, I):
        out = []
        for m in orders:
            idx = np.flatnonzero(np.abs(x - path(m)) < 0.3 * period); out.append(peak(x, I, idx[np.argmax(I[idx])]))
        return out
    xs = np.concatenate([np.arange(path(m) - 0.3 * period, path(m) + 0.3 * period, 0.05e-6) for m in orders])
    q = int(math.ceil(width / (lam / 40)))
    ax = (np.arange(q) + 0.5) / q * width - width / 2
    samples = np.concatenate([ax - sep / 2, ax + sep / 2])
    ref = rs_quadrature_2d(xs, samples, np.full(len(samples), width / q), z, lam)
    expected = maxima(xs, np.abs(ref) ** 2)
    rows_y = 4                                   # the field is uniform along y
    def measure(n, dx):
        c = (np.arange(n) - n // 2) * dx
        sub = (np.arange(8) + 0.5) / 8 - 0.5
        line = np.mean([(np.abs(np.abs(c + s * dx) - sep / 2) < width / 2) for s in sub], 0)
        u = propagate(np.repeat(line[None], rows_y, 0), dx, z, [lam])[0, 0]
        near = np.abs(c) <= 110e-6
        FIELDS["double_slit"] = dict(lam=lam, width=width, sep=sep, z=z, x=c[near], I=np.abs(u[near]) ** 2)
        return maxima(c, np.abs(u) ** 2)
    # Window 8 mm: the slit pair's periodic images (wide-angle light from 1.5 um slits) are then
    # below the error bar (scan 0.5 -> 131 mm, 2026-12-03); dx = lambda / 2.2 carries every angle.
    fine, base, se = refined(measure, 32768, 0.25e-6)
    FIELDS["double_slit"].update(maxima=fine, expected=np.asarray(expected))
    rows = []
    for m, f, e, s in zip(orders, fine, expected, se):
        rows.append(_row(f"intensity maximum m = {m} at z = {z * 1e6:.0f} um (um) vs exact 2D Rayleigh-Sommerfeld",
                         1e6 * f, 1e6 * e, 1e6 * s, 1e6 * 0.01 * period, relative=False, grid=dict(_GRID, wavelength_m=lam)))
        rows.append(_info(_row(f"intensity maximum m = {m} (um) vs two-point-source path difference",
                               1e6 * f, 1e6 * path(m), 1e6 * s, 1e6 * 0.01 * period, relative=False)))
    return rows


def airy(lam=550e-9, radius=4e-6, z=200e-6, mount=30e-6):
    """The production material aperture (LivePhysicalAperture: SF-free n = 1.5 + 5i, 1 um thick)
    and propagation: the first dark ring and the radial profile of a circular pupil, against
    the exact Rayleigh-Sommerfeld field of an ideal thin opaque screen (quadrature; N_F = %.2f,
    so Fraunhofer's 1.22 lambda z / D is reported, INFO)."""
    from camera_software.physical_aperture import LivePhysicalAperture
    aperture = LivePhysicalAperture.circular_hole(
        "wave.calibration.airy", opening_radius_m=radius, assembly_radius_m=mount, thickness_m=1e-6,
        material_n_real=1.5, material_n_imag=5.0)
    rr = np.arange(0.0, 20e-6, 0.05e-6)
    nr, nt = 200, 720
    ar = (np.arange(nr) + 0.5) / nr * radius; at = (np.arange(nt) + 0.5) / nt * 2 * math.pi
    AR, AT = np.meshgrid(ar, at)
    samples = np.column_stack([(AR * np.cos(AT)).ravel(), (AR * np.sin(AT)).ravel()])
    weights = (AR * (radius / nr) * (2 * math.pi / nt)).ravel()
    ref = np.abs(rs_quadrature(np.column_stack([rr, np.zeros_like(rr)]), samples, weights, z, lam)) ** 2
    def dark(r, prof):
        sel = np.flatnonzero((r > 10e-6) & (r < 19e-6)); return peak(r, -prof, sel[np.argmax(-prof[sel])])
    expected = [dark(rr, ref), *(ref[np.searchsorted(rr, q)] / ref[0] for q in (3e-6, 6e-6, 9e-6))]
    def measure(n, dx):
        # Memory (2026-12-04): float32 planes stepped in place, the plate built in row blocks,
        # and the half-pixel shift a single-precision in-place FFT with separable phases --
        # about 5 GiB at 16384^2 where full-grid float64/complex128 temporaries passed 20 GB.
        c = (np.arange(n) - n // 2) * dx
        re = np.empty((1, n, n), np.float32)
        for r0 in range(0, n, 1024):
            # Light only inside the plate (a margin keeps every lit pixel on the plate for either
            # centring convention): the hole in an otherwise opaque infinite screen.
            re[0, r0:r0 + 1024] = np.hypot(c[None, :], c[r0:r0 + 1024, None]) < mount - 4e-6
        im = np.zeros_like(re)
        p_in = _power(re)
        tr = tracer([lam])
        tr.t4_apply_aperture_material(1, n, n, dx, aperture.thickness_m, 1, np.asarray([lam]),
                                      aperture.wave_payload(), re, im)
        p_mat = _power(re, im)
        tr.t4_angular_spectrum_step(1, n, n, float(dx), float(abs(z)), 1 if z >= 0 else -1,
                                    np.asarray([lam], np.float64), re, im)
        p_out = _power(re, im)
        LEDGER["airy"] = {"in": 1.0, "transmitted_by_material": p_mat / p_in, "absorbed_by_material": 1 - p_mat / p_in,
                          "after_propagation": p_out / p_in, "hole_area_fraction": radius ** 2 / (mount - 4e-6) ** 2}
        u = np.empty((n, n), np.complex64); u.real = re[0]; u.imag = im[0]
        del re, im
        # Native centres the plate at (n - 1) / 2; move that centre onto index n // 2 by an exact
        # (band-limited, periodic) half-pixel shift before reading the radial profile.
        import scipy.fft as sfft
        shift = np.exp(-1j * math.pi * np.fft.fftfreq(n)).astype(np.complex64)
        u = sfft.fft2(u, overwrite_x=True, workers=8)
        u *= shift[None, :]; u *= shift[:, None]
        u = sfft.ifft2(u, overwrite_x=True, workers=8)
        row = np.abs(u[n // 2, n // 2:]).astype(np.float64) ** 2; xr = np.arange(len(row)) * dx
        h = int(round(28e-6 / dx))
        FIELDS["airy"] = dict(image=np.abs(u[n // 2 - h:n // 2 + h, n // 2 - h:n // 2 + h]).astype(np.float64) ** 2 / row[0],
                              half_width=h * dx, r=xr[xr < 22e-6], profile=row[xr < 22e-6] / row[0])
        return [dark(xr, row), *(np.interp(q, xr, row) / row[0] for q in (3e-6, 6e-6, 9e-6))]
    # Window 0.5 -> 1 mm (scan 0.26 -> 2 mm, 2026-12-03); the material edge is a pixel-centre
    # occupancy, so the pitch refinement carries its first-order staircase.
    airy_need = lambda v, ch: max(_need([1e6 * expected[0]], .01)(1e6 * v[:1], 1e6 * ch[:1]),
                                  _need(expected[1:], .02)(v[1:], ch[1:]))
    fine, base, se = refined(measure, 2048, 0.25e-6, need=airy_need)
    FIELDS["airy"].update(lam=lam, radius=radius, z=z, r_exact=rr, exact=ref / ref[0], dark=fine[0],
                          dark_exact=expected[0])
    rows = [_row("first dark ring radius (um) vs exact Rayleigh-Sommerfeld", 1e6 * fine[0], 1e6 * expected[0],
                 1e6 * se[0], .01, grid=dict(_GRID, wavelength_m=lam))]
    for q, f, e, s in zip((3, 6, 9), fine[1:], expected[1:], se[1:]):
        rows.append(_row(f"intensity at r = {q} um / centre vs exact Rayleigh-Sommerfeld", f, e, s, .02, grid=dict(_GRID, wavelength_m=lam)))
    rows.append(_info(_row("first dark ring radius (um) vs Fraunhofer 1.22 lambda z / D", 1e6 * fine[0],
                           1e6 * 1.22 * lam * z / (2 * radius), 1e6 * se[0], .03)))
    return rows


def invariants(n=256, dx=0.5e-6):
    """Exact identities of a lossless exact propagator on a band-limited field, as one-sided rows
    gated at about 10x their measured floor (float32 lanes, 2026-12-03: power 6.8e-8, round trip
    4.3e-7; float32 quantization of U0 alone is 3.3e-8).  Lane composition and plan reuse are
    bitwise (limit 0): the 8-lane step composes exactly over one-lane steps, and a plan gives the
    same bits whatever pitch it computed before, so later bit-exact comparisons are meaningful.
    CONTROLS (must FAIL): the production absorbing border applied between the forward and the
    backward step breaks both power and reversibility."""
    rng = np.random.default_rng(7)
    lam8 = np.linspace(400e-9, 700e-9, 8)
    # Band-limited random field: spectrum inside half the smallest wavenumber.
    kx = 2 * math.pi * np.fft.fftfreq(n, dx); KX, KY = np.meshgrid(kx, kx)
    keep = np.hypot(KX, KY) < 0.5 * 2 * math.pi / lam8.max()
    spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * keep
    u0 = np.fft.ifft2(spec); u0 /= np.abs(u0).max()
    p0 = (np.abs(u0) ** 2).sum()
    u1 = propagate(u0, dx, 50e-6, [550e-9])[0]
    back = propagate(u1, dx, -50e-6, [550e-9])[0]
    rows = [
        _upper("|power after 50 um / before - 1| (band-limited field)", abs((np.abs(u1) ** 2).sum() / p0 - 1), 1e-6),
        _upper("forward then backward 50 um: max |U - U0| / max |U0|", np.abs(back - u0).max(), 5e-6),
    ]
    stack = np.repeat(u0[None], 8, 0)
    lanes = propagate(stack, dx, 50e-6, lam8)
    single = np.stack([propagate(u0, dx, 50e-6, [l])[0] for l in lam8])
    rows.append(_upper("8-lane step vs eight 1-lane steps: max |difference| (bitwise)", np.abs(lanes - single).max(), 0.0))
    # Plan determinism: one plan, two pitches, the same distance and wavelength.
    x, y = grid(128, 0.5e-6)
    hole = (np.hypot(x, y) < 4e-6).astype(float)
    fresh = propagate(hole, 0.5e-6, 100e-6, [550e-9])[0]
    shared = tracer([550e-9])
    propagate(hole, 0.25e-6, 100e-6, [550e-9], tr=shared)
    reused = propagate(hole, 0.5e-6, 100e-6, [550e-9], tr=shared)[0]
    rows.append(_upper("same plan after a different pitch vs a fresh plan: max |difference| (bitwise)",
                       np.abs(reused - fresh).max() / np.abs(fresh).max(), 0.0))
    # Controls: the production absorber (12 cells, strength 8) between forward and backward.
    re = np.ascontiguousarray(u1.real, np.float32); im = np.ascontiguousarray(u1.imag, np.float32)
    tracer([550e-9]).t4_apply_absorbing_border(1, n, n, 12, 8.0, 1.0, re, im)
    absorbed = re.astype(np.float64) + 1j * im.astype(np.float64)
    rows.append(_control("absorber applied after the forward step: power",
                         _upper("power", abs((np.abs(absorbed) ** 2).sum() / p0 - 1), 1e-6)))
    rows.append(_control("absorber applied between forward and backward: round trip",
                         _upper("round trip", np.abs(propagate(absorbed, dx, -50e-6, [550e-9])[0] - u0).max(), 5e-6)))
    return rows


def iris_scene_tracer(iris, lam, axis=(0.0, 0.0, 1.0), blade_z=0.0, obstacle="analytic"):
    """The calibration scene: the iris's own solid (``LivePhysicalAperture.triangle_mesh`` in
    the arena frame, its centre at z = ``blade_z``, a material row carrying the blade's complex
    index) and an absorbing far plane at z = 1 m.  The solid is always there: light that misses
    the wave patches meets the real blades.  ``obstacle`` chooses what the patches use: the
    analytic pattern (no payload tail), or the scene's mesh, a painted SOLD trailer naming the
    iris triangles (one solid), which replaces the pattern in every arena that declares it.
    Returns the tracer and that tail."""
    import _spectral_kernels as kernels
    from camera_software.optical_transport_graph import wave_solid_trailer
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf
    if obstacle not in ("analytic", "mesh"):
        raise ValueError("obstacle is 'analytic' or 'mesh'")
    freq = np.array([C_LIGHT / lam])
    verts = np.asarray([[-1, -1, 1.0, 1, -1, 1.0, 0, 1, 1.0]], np.float64)   # absorbing far plane
    normals = np.asarray([[0, 0, -1.0]])
    mesh_v, mesh_n = iris.triangle_mesh(axis=axis, center_m=np.asarray(axis, float) * blade_z)
    tail = wave_solid_trailer([(1, len(mesh_v))], painted=True) if obstacle == "mesh" else ()
    verts = np.vstack([verts, mesh_v]); normals = np.vstack([normals, mesh_n])
    ior_re = np.r_[1.0, np.full(len(mesh_v), iris.material_n_real)][:, None]
    ior_im = np.r_[0.0, np.full(len(mesh_v), iris.material_n_imag)][:, None]
    zero = np.zeros((len(verts), 1))
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(
        zero, zero, zero, freq, ior_real_bands=ior_re, ior_imag_bands=ior_im)
    tr = kernels.RayTracer(len(verts), verts, normals, mat_idx, mat_buf, int(mat_count), freq, C_LIGHT,
                           np.zeros(1))
    return tr, tail


def paint_iris_contexts(tr, iris, axis, blade_z, reception, solid_tail, *, patch, join, join_id,
                        edge_aligned=False):
    """Paint an iris's wave contexts into a native tracer: the iris centred on the origin of its
    frame (``LivePhysicalAperture.frame(axis)``), its blades at ``blade_z`` along ``axis``; a
    patch of radius ``patch`` along every blade edge (``iris_edge_wave_regions``, slices 1 um,
    four of them) and, with ``join``, the join's opening (``iris_opening_wave_region``).  Every
    payload carries the iris pattern, the ``reception`` contract, ``solid_tail`` (the iris solid,
    or nothing for the analytic pattern) and the join (``join_id``, reach twice the opening's
    corner radius).  Returns (edge regions, the opening region or None).  painted_iris and the
    Studio route (``studio_wave_route``) paint through this one function."""
    from camera_software.optical_transport_graph import (WaveJoinContract, iris_edge_wave_regions,
                                                         iris_opening_wave_region)
    from camera_software.physical_aperture import LivePhysicalAperture
    regions = iris_edge_wave_regions(iris.key, iris, (0.0, 0.0, 0.0), axis, patch_radius_m=patch,
                                     longitudinal_step_m=1e-6, longitudinal_steps=4,
                                     edge_aligned=edge_aligned)
    ex, _ey, _ez = LivePhysicalAperture.frame(axis)
    corner = iris.opening_x_m   # opening_radius_m is the polygon's corner radius
    join_contract = WaveJoinContract(join_id=join_id, reach_m=2.0 * corner, frame_x=tuple(float(v) for v in ex),
                                     center_m=(0.0, 0.0, blade_z)) if join else None
    join_tail = join_contract.trailer() if join else ()
    for _key, region in regions:
        # With edge_aligned, each patch's transverse x axis runs along its blade edge
        # (payload version 3), so every edge lies on the march grid.
        payload = np.ascontiguousarray([*iris.wave_payload(axis, center_m=(0.0, 0.0, blade_z),
                                                           frame_x=region.get("aperture_frame_x")),
                                        *reception.trailer(), *solid_tail, *join_tail], np.float64)
        tr.add_scale_context(pos=np.asarray(region["center_m"]), radius=region["radius_m"], scale_type=1,
                             dt_m=region["longitudinal_step_m"], n_substeps=region["longitudinal_steps"],
                             n_real=1.0, n_imag=0.0, context_kind=1, payload=payload)
    opening = None
    if join:
        # The join's opening: the rays through the open iris away from the edge patches,
        # held for the join and dimmed with the patches' straight light.
        _okey, opening = iris_opening_wave_region(iris.key, iris, (0.0, 0.0, 0.0), axis,
                                                  longitudinal_step_m=1e-6, longitudinal_steps=4)
        payload = np.ascontiguousarray([*iris.wave_payload(axis, center_m=(0.0, 0.0, blade_z),
                                                           frame_x=opening["aperture_frame_x"]),
                                        *reception.trailer(), *solid_tail,
                                        *dataclasses.replace(join_contract, opening=True).trailer()], np.float64)
        tr.add_scale_context(pos=np.asarray(opening["center_m"]), radius=opening["radius_m"], scale_type=1,
                             dt_m=opening["longitudinal_step_m"], n_substeps=opening["longitudinal_steps"],
                             n_real=1.0, n_imag=0.0, context_kind=1, payload=payload)
    return regions, opening


# painted_iris drains its run while the rays are in flight: pieces of DRAIN_PIECE records, and
# the queues it drains bounded at CALLER_QUEUE_BOUND records (about 100 MB of output records).
DRAIN_PIECE = 1 << 16
CALLER_QUEUE_BOUND = 1 << 18


def painted_iris(lam=550e-9, blades=(6, 5), radius=0.3e-3, patch=25e-6, dx=0.5e-6, beam_radius_m=None,
                 ray_pitch_m=1.5e-6, seed=1, rotation_deg=0.0, exit_rays_per_contribution=512.0, max_exit_rays=524288, declared_tube=True,
                 edge_aligned=False, obstacle="analytic", blade_planes="several", join=True, label=""):
    """The handoff, rays in -> waves through -> rays out, on an iris painted only along its
    blade edges (``iris_edge_wave_regions``), in the real scene: the iris solid is there
    (``iris_scene_tracer``) and one collimated laser beam lights the whole iris.  The beam is a
    disk of radius ``beam_radius_m`` (default: the opening's corners plus two patch radii, so its
    rim falls on the blades), sampled by one ray per ``ray_pitch_m`` square cell (jittered);
    each ray declares its cell as its tube, so the beam is a uniform plane wave.  Rays through
    the opening away from the edges pass straight; rays on the blades meet the solid; rays
    through an edge patch are solved as a wave.  The far field is graded against the Fourier
    pattern of the whole iris under that same uniform light.  (Until 2026-12-04 this
    calibration lit only +-4 um strips across each edge, in pieces 60%% of a patch long, and
    graded them against the whole iris's pattern: a different experiment.)  All rays are
    submitted together, so each patch receives every ray of the beam that crosses it in one
    epoch.  The rays of one laser mode (one declared coherence identity) crossing a patch
    are received coherently
    (``WaveReceptionContract``, coherence classes): the rays through a patch are one field, solved
    once, and leave as the geometric continuations of the rays that entered the opening plus rays
    drawn from the edge-diffracted field's angular spectrum (``exit_rays_per_contribution`` per
    arriving ray, each carrying its share of the diffracted power, at most ``max_exit_rays`` per patch;
    the defaults, about 19 million drawn rays per iris, put the contrast row's error bar under a
    third of its 5%% tolerance in every form, so the row decides; at 4096 per patch it read
    INCONCLUSIVE with the mean already on the Fourier value, and at 262144 per patch, about 9.5
    million, its error bar sat on the third (0.00013 to 0.00018 against 0.000168), so the verdict
    turned on the bootstrap's draws).  ``declared_tube=False``
    drops the declared tube (the field is then estimated from the sample density).
    ``join`` (default): the patches of the iris are one join (``WaveJoinContract``): each patch
    deposits its neighbours' rays near its window, and the iris leaves as one field, the
    patches' exit fields on one plane with the plain rays' field filling the opening between
    them (reach twice the opening's corner radius, so every open point is filled before the
    reach's taper begins), its diffracted rays drawn from that plane's far field outside the
    straight light's forward cone.  The join's opening (``iris_opening_wave_region``) holds the
    rays through the open iris away from the patches, so every straight ray, the patches' and
    the opening's, gives up the one share of the light the diffracted rays carry.
    ``join=False``: every patch leaves on its own and the opening's rays pass plainly (each
    patch's window border then diffracts as an edge, and its Keller split removes the edge's
    tail).
    A straight
    edge diffracts perpendicular to itself, so the exit directions (the far field) carry a spike
    along each edge normal, both senses: N spikes for an even blade count, 2N for an odd one;
    geometric optics alone gives none.  Rows: the spike count, and each spike's power-weighted
    azimuth against its edge normal (error bar: a bootstrap over the edge patches when they leave
    on their own, since the rays through one patch share one wave solve; over the rays when they
    are joined, since every ray is then an independent draw from the one joined far field).
    ``obstacle="mesh"``: each patch's obstacle is the iris solid in the scene (its triangles'
    chords and silhouette, ``iris_scene_tracer``) in place of the analytic pattern; for this
    extruded iris the two are expected to agree.
    ``blade_planes``: where the march's slice planes cut the blade (slices 1 um, the arena's
    planes at -1, 0, +1 um).  ``"several"``: a 2 um blade centred on the plane at 0, cut at
    three planes.  ``"one"``: a 0.2 um blade centred in the slice (0, 1) um, a thin screen
    inside one slice.  Both are supported forms, and each must pass
    (``painted_iris_every_form``).  ``label`` prefixes every row and ledger key.
    The pitch carries angles to asin(lambda / 2 dx) = %.0f deg; the spikes are read within 150 mrad."""
    import time
    from camera_software.optical_transport_graph import (
        WaveJoinContract, WaveReceptionContract, WaveReceptionPolicy, iris_edge_wave_regions,
        iris_opening_wave_region)
    from camera_software.complex_optical_operators import (
        ComplexOperatorStateBlock, ComplexOpticalOperator, ComplexSourceMode, TransverseBasis,
        install_source_mode_block)
    from camera_software.physical_aperture import LivePhysicalAperture
    axis = (0.0, 0.0, 1.0)
    thickness, blade_z = {"several": (2e-6, 0.0), "one": (0.2e-6, 0.5e-6)}[blade_planes]
    prefix = f"{label} " if label else ""
    rows, field = [], {"lam": lam, "blades": {}}
    for n in blades:
        iris = LivePhysicalAperture.iris(f"wave.calibration.iris{n}", blade_count=n, opening_radius_m=radius,
                                         assembly_radius_m=radius + 0.2e-3, thickness_m=thickness,
                                         rotation_rad=math.radians(rotation_deg))
        tr, solid_tail = iris_scene_tracer(iris, lam, axis, blade_z, obstacle)
        # Capacity above any patch's share of the beam: an epoch closes at the quiescent
        # frontier, after the whole beam has arrived, never part-way through a patch.
        reception = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES,
                                          exit_rays_per_contribution=exit_rays_per_contribution,
                                          max_exit_rays=int(max_exit_rays), capacity=1 << 16)
        ex, ey, _ez = LivePhysicalAperture.frame(axis)
        regions, _opening = paint_iris_contexts(tr, iris, axis, blade_z, reception, solid_tail, patch=patch,
                                                join=join, join_id=n, edge_aligned=edge_aligned)
        # The queues this calibration drains are bounded (CALLER_QUEUE_BOUND records): a stage
        # writing to a full one waits until the loop below has drained it.  The beam is one laser
        # mode (one coherence class), so a close never seeds more than one class into an arena:
        # each arena's lane budget is that one lane, not the default 32 allocated whole per arena.
        tr.ensure_pipeline(max_children=1, min_amplitude=1e-14, seed=seed, capture_wave_exit_states=True,
                           wave_grid_dx_m=dx, caller_queue_bound=CALLER_QUEUE_BOUND, wave_cohort_lanes=1)
        rng = np.random.default_rng(seed)
        # The beam: a disk over the whole iris, one ray per pitch-square cell, jittered in it.
        beam = float(beam_radius_m) if beam_radius_m is not None else radius + 2 * patch
        pitch = float(ray_pitch_m)
        cells = np.arange(-beam, beam, pitch) + 0.5 * pitch
        gx, gy = np.meshgrid(cells, cells, indexing="ij")
        local = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-.5 * pitch, .5 * pitch, (gx.size, 2))
        local = local[np.hypot(local[:, 0], local[:, 1]) <= beam]
        origins = local[:, :1] * ex + local[:, 1:] * ey + np.array((0.0, 0.0, -3e-5))
        # One laser mode: every ray's tag bound to one Jones mode and coherence identity. The
        # source declares its ray bundle's tube: each ray stands for its cell, and a collimated
        # plane wave has no solid angle (RayBundleContract tube).
        tags = np.arange(1, len(origins) + 1, dtype=np.uint64)
        tube_area = pitch * pitch
        modes = ComplexOperatorStateBlock()
        modes.add_basis(TransverseBasis.from_direction(axis))
        modes.add_operator(ComplexOpticalOperator())
        modes.add_source_mode(ComplexSourceMode(jones=np.asarray([1.0, 0.0]), power_weight=1.0,
                                                coherence_id=1, basis_id=0,
                                                tube_area_m2=tube_area if declared_tube else 0.0))
        install_source_mode_block(tr, tags, modes, mode_indices=np.zeros(len(tags), np.uint32))
        t0 = time.time()
        tr.submit_rays(origins, np.tile([0.0, 0.0, 1.0], (len(origins), 1)),
                       np.ones((len(origins), 1), np.complex128), tags=tags, max_bounces=3, min_amplitude=1e-14)
        # The run's output is consumed while its rays are in flight, in pieces: the exit states,
        # each piece reduced at once to the columns read here (direction, position, power: 24 of
        # their 160 bytes), and the output records (the rays' segments, which this calibration
        # does not read; nothing in the pipeline reads them either).  Both queues are bounded,
        # and a wave arena's exit writes its diffracted rays into T1 through a bounded queue, so
        # the ten million diffracted rays pass through in pieces and never sit whole in memory.
        # Each exit's patch: the region centre nearest its exit position (patches are 2 radii apart).
        centres = np.asarray([np.asarray(region["center_m"])[:2] for _key, region in regions])
        d_parts, pid_parts, power_parts = [], [], []

        def take_exit_states():
            chunk = np.asarray(tr.drain_wave_exit_states(DRAIN_PIECE))
            if not len(chunk):
                return 0
            rec = chunk.reshape(-1, 160).view(np.float32).reshape(-1, 40)
            d_parts.append(rec[:, 12:15].copy())
            power_parts.append(np.sum(rec[:, 30:34].astype(np.float64) ** 2, axis=1))
            at = rec[:, 8:10].astype(np.float64)
            # One running minimum per ray (not a rays x patches table).
            near = np.zeros(len(at), np.int32); nearest = np.full(len(at), np.inf)
            for c, centre in enumerate(centres):
                d2 = (at[:, 0] - centre[0]) ** 2 + (at[:, 1] - centre[1]) ** 2
                closer = d2 < nearest
                near[closer] = c; nearest[closer] = d2[closer]
            pid_parts.append(near)
            return len(at)

        while True:
            busy = tr.in_flight_count()
            got = take_exit_states() + len(tr.drain_records_raw(DRAIN_PIECE))
            if not busy and not got:
                break
            if not got:
                time.sleep(.005)
        reception_ledger = {}
        for stats in tr.wave_arena_stats():
            for key, value in stats["reception"].items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    reception_ledger[key] = (max(reception_ledger.get(key, 0), value) if key.endswith("_max_m")
                                             else reception_ledger.get(key, 0) + value)
                elif isinstance(value, tuple):     # world-frame vectors (transverse momentum)
                    reception_ledger[key] = [a + float(b) for a, b in
                                             zip(reception_ledger.get(key, [0.0] * len(value)), value)]
        d = np.concatenate(d_parts) if d_parts else np.zeros((0, 3), np.float32)
        patch_of = np.concatenate(pid_parts) if pid_parts else np.zeros(0, np.int32)
        power = np.concatenate(power_parts) if power_parts else np.zeros(0)
        exit_records = int(len(power)); del d_parts, pid_parts, power_parts
        ff = iris_far_field(iris, lam, d, power, patch_of=patch_of, n_patches=len(regions), join=join,
                            seed=seed)
        del d
        offsets, ses, peak_offsets, peak_ses = ff["offsets"], ff["ses"], ff["peak_offsets"], ff["peak_ses"]
        peaks, hist, image, normals, env, w = ff["peaks"], ff["hist"], ff["image"], ff["normals"], ff["env"], ff["w"]
        field["blades"][n] = dict(image=image, image_lim=0.15, hist=hist, normals=normals,
                                  seconds=time.time() - t0)
        LEDGER.setdefault("painted_iris", {})[f"{prefix}{n} blades"] = {
            "rays_in": int(len(origins)), "exit_records": exit_records, "exit_power": float(power.sum()),
            "exit_power_per_ray": float(power.sum() / max(len(origins), 1)), "diffracted_power": float(w.sum()),
            "rotation_deg": float(rotation_deg), "dx_m": float(dx), "beam_radius_m": beam, "ray_pitch_m": pitch, "edge_aligned": bool(edge_aligned), "obstacle": str(obstacle),
            "blade_planes": str(blade_planes), "blade_thickness_m": float(thickness), "blade_z_m": float(blade_z),
            "join": bool(join),
            "exit_rays_per_contribution": float(exit_rays_per_contribution), "max_exit_rays": int(max_exit_rays), "declared_tube": bool(declared_tube), "reception": reception_ledger,
            "normals_deg": [float(e) for e in normals], "spike_offsets_deg": [float(o) for o in offsets],
            "spike_offset_se_deg": [float(v) for v in ses],
            "spike_peak_offsets_deg": [float(v) for v in peak_offsets],
            "spike_peak_offset_se_deg": [float(v) for v in peak_ses],
            "peak_azimuths_deg": [float(5 * i + 2.5) for i in peaks],
            "peak_spacings_deg": [float(v) for v in np.diff([5 * i + 2.5 for i in peaks] + [5 * peaks[0] + 362.5])]
            if peaks else []}
        share = float(w.sum() / max(power.sum(), 1e-300))
        rows.append(_row(f"{prefix}{n} blades: far-field spikes (count)", len(peaks), len(normals), float("nan"), 0,
                         relative=False, rays=len(origins), patches=len(regions)))
        rows.append(_row(f"{prefix}{n} blades: spike azimuth - edge normal (deg), each spike", offsets, np.zeros(len(normals)),
                         ses, 2.0, relative=False))
        rows.append(_info(_row(f"{prefix}{n} blades: spike azimuth by density peak - edge normal (deg), each spike",
                               peak_offsets, np.zeros(len(normals)), peak_ses, 2.0, relative=False)))
        rows.append(_info(_row(f"{prefix}{n} blades: edge-diffracted share of exit power", share, share, float("nan"), 1)))
        field["blades"][n]["envelope"] = env
        rows.append(_row(f"{prefix}{n} blades: spike envelope exponent (power per unit angle ~ theta^p) vs full-aperture Fourier",
                         env["p_w2"], env["p_fourier"], env["p_w2_se"], .05))
        rows.append(_row(f"{prefix}{n} blades: between-spike / on-spike power, 20-100 mrad, vs full-aperture Fourier",
                         env["contrast_w2"], env["contrast_fourier"], env["contrast_w2_se"], .05))
    FIELDS["painted_iris"] = field
    return rows


PAINTED_IRIS_FORMS = tuple(
    (planes, obstacle, aligned)
    for planes in ("several", "one") for obstacle in ("analytic", "mesh") for aligned in (False, True))


def painted_iris_every_form(forms=PAINTED_IRIS_FORMS, **kwargs):
    """painted_iris in every supported form (owner, 2026-12-04: a calibration with several
    supported forms passes in each, or declares each form's own error bound and passes within
    it).  The forms: where the slice planes cut the blade (several, one), the obstacle (the
    analytic pattern, the scene's mesh) and the patch frame (default, along the edge).  Every
    form is held to the same bounds; none has a bound of its own yet.  The pictures show the
    first form."""
    rows, first_field = [], None
    for planes, obstacle, aligned in forms:
        label = f"[{planes} plane{'s' if planes == 'several' else ''}, {obstacle}, " \
                f"{'edge' if aligned else 'default'} frame]"
        rows += painted_iris(blade_planes=planes, obstacle=obstacle, edge_aligned=aligned, label=label, **kwargs)
        first_field = first_field or FIELDS["painted_iris"]
    FIELDS["painted_iris"] = first_field
    return rows


def iris_far_field(iris, lam, d, power, *, patch_of=None, n_patches=0, join=True, seed=1):
    """The iris's far field from its exit rays: ``d`` the exit directions in the iris frame (axis
    +z, transverse axes ``LivePhysicalAperture.frame((0, 0, 1))``), ``power`` each ray's power.
    Returns the spike offsets against the edge normals (power-weighted azimuth and density peak,
    with bootstrap error bars: over the rays when joined, over the ``n_patches`` patches,
    ``patch_of`` each ray's, when not), the spike count's histogram, the 201 x 201 far-field
    image, and the envelope against the full-aperture Fourier pattern (``_iris_envelope``).
    painted_iris and the Studio route (``studio_painted_iris``) read their far fields through
    this one function."""
    from camera_software.physical_aperture import LivePhysicalAperture
    ex, ey, _ez = LivePhysicalAperture.frame((0.0, 0.0, 1.0))
    d = np.asarray(d)
    n = int(iris.element_count)
    if patch_of is None:
        patch_of = np.zeros(len(power), np.int32)
    slope = np.column_stack([d @ ex, d @ ey]) / np.maximum(d[:, 2:3], 1e-9)
    r = np.hypot(slope[:, 0], slope[:, 1])
    diff = (r > 2e-3) & (r < 0.15)
    del r
    phi = np.degrees(np.arctan2(slope[diff, 1], slope[diff, 0])) % 360; w = power[diff]
    normals = sorted({round((360 / n * (k + .5) + math.degrees(iris.rotation_rad) + s180) % 360, 6)
                      for k in range(n) for s180 in (0, 180)})
    half = min(10.0, 90.0 / len(normals))
    # Spike offsets, and their error bar from a bootstrap over patches: rays crossing one patch
    # share one wave solve, so they are not independent samples (a bootstrap over rays, or the
    # weighted spread over the effective ray count, understates the error bar).
    pid = patch_of[diff]
    spokes = []
    for e in normals:
        delta = (phi - e + 180) % 360 - 180; sel = np.abs(delta) < half
        spokes.append((sel, delta[sel]))
    def offsets_of(weight):
        out = []
        for sel, delta in spokes:
            ww = weight[sel]
            out.append(float((ww * delta).sum() / ww.sum()) if ww.sum() > 0 else float("nan"))
        return np.asarray(out)
    # A direct locator beside the centroid: the maximum of the power-weighted azimuth density
    # (Gaussian kernel 0.5 deg, scanned every 0.02 deg).  If it sits on the normal while the
    # centroid leans, the lean is in the measurement (an asymmetric tail); if both lean, the
    # exit directions themselves are turned.
    # The density is the scan-grid histogram of the azimuths (each ray on its nearest 0.02 deg
    # scan point, an error of at most 0.01 deg against the 0.5 deg kernel) convolved with the
    # kernel, so its cost does not grow as rays x scan points.
    scan = np.arange(-half, half + 1e-9, 0.02)
    kernel = np.exp(-0.5 * ((np.arange(-(len(scan) - 1), len(scan)) * 0.02) / 0.5) ** 2)
    wedge = []
    for e in normals:
        delta = (phi - e + 180) % 360 - 180; sel = np.abs(delta) < half
        wedge.append((sel, np.clip(np.rint((delta[sel] + half) / 0.02).astype(np.int64), 0, len(scan) - 1)))
    def peaks_of(weight):
        out = []
        for sel, slot in wedge:
            hist = np.bincount(slot, weights=weight[sel], minlength=len(scan))
            dens = np.convolve(hist, kernel, "full")[len(scan) - 1:2 * len(scan) - 1]
            out.append(float(scan[np.argmax(dens)]) if dens.max() > 0 else float("nan"))
        return np.asarray(out)
    offsets, peak_offsets = offsets_of(w), peaks_of(w)
    boot_rng = np.random.default_rng(seed + 1000)
    draws, peak_draws = [], []
    for _ in range(200):
        if join:
            counts = np.bincount(boot_rng.integers(0, len(w), len(w)), minlength=len(w))
            draws.append(offsets_of(w * counts)); peak_draws.append(peaks_of(w * counts))
            continue
        counts = np.bincount(boot_rng.integers(0, n_patches, n_patches), minlength=n_patches)
        draws.append(offsets_of(w * counts[pid])); peak_draws.append(peaks_of(w * counts[pid]))
    ses = np.nanstd(np.asarray(draws), axis=0, ddof=1)
    peak_ses = np.nanstd(np.asarray(peak_draws), axis=0, ddof=1)
    offsets, ses = [float(o) for o in offsets], [float(v) for v in ses]
    hist, _ = np.histogram(phi, bins=72, range=(0, 360), weights=w)
    smooth = np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(3) / 3, "same")[2:-2]
    peaks = [i for i in range(72) if smooth[i] > .35 * smooth.max()
             and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[(i + 1) % 72]]
    # The picture's far field as its 201 x 201 histogram, not the rays (ten million of them).
    image, _, _ = np.histogram2d(slope[diff, 0], slope[diff, 1], bins=201,
                                 range=[[-0.15, 0.15], [-0.15, 0.15]], weights=w)
    # Envelope (battery T1): power per unit polar angle along the spikes, and between them,
    # against the Fraunhofer pattern of the whole iris (numpy FFT of the area-sampled opening,
    # independent of T4 and of the edge model).  Edge diffraction falls as theta^-2.
    env = _iris_envelope(iris, lam, phi, w, np.hypot(slope[diff, 0], slope[diff, 1]), normals, half)
    return dict(offsets=offsets, ses=ses, peak_offsets=[float(v) for v in peak_offsets],
                peak_ses=[float(v) for v in peak_ses], peaks=peaks, hist=hist, image=image,
                normals=normals, env=env, w=w, phi=phi, half=half)


def _iris_envelope(iris, lam, phi_deg, w, theta, normals, half_deg, n=4096, dx=0.5e-6, seed=3):
    """W2 exit power against the Fraunhofer pattern of the full iris: the log-log slope of power
    per unit polar angle inside the spike wedges (10-120 mrad), and the power between the spikes
    relative to on them (20-100 mrad).  Error bars of the W2 values: bootstrap over the rays."""
    R = iris.assembly_radius_m
    mask = area_mask(lambda X, Y: np.asarray(iris.open_mask(X, Y)) & (np.hypot(X, Y) < R), n, dx, oversample=4)
    # The opening is real, so the half plane of rfft2 holds every value of its power spectrum
    # once (|F(-k)|^2 = |F(k)|^2).  Only the block inside 0.15 rad is read; each of its points
    # off the kx = 0 and Nyquist columns also stands for its mirror (-kx, -ky), at the same
    # angle theta and azimuth + 180 deg, added explicitly: the same points as the full plane.
    F = np.fft.rfft2(mask.astype(np.float64))
    del mask
    fy = np.fft.fftfreq(n, dx); fx = np.fft.rfftfreq(n, dx)
    rows = np.nonzero(np.abs(lam * fy) < 0.15)[0]; cols = np.nonzero(lam * fx < 0.15)[0]
    F = np.abs(F[np.ix_(rows, cols)]) ** 2
    FY, FX = np.meshgrid(fy[rows], fx[cols], indexing="ij")
    th_f = lam * np.hypot(FX, FY); ph_f = np.degrees(np.arctan2(FY, FX)) % 360
    keep = th_f < 0.15
    mirror = keep & (FX > 0) & (FX < fx[-1])
    del FX, FY
    th_k = np.concatenate([th_f[keep], th_f[mirror]])
    ph_k = np.concatenate([ph_f[keep], (ph_f[mirror] + 180.0) % 360])
    F_k = np.concatenate([F[keep], F[mirror]])
    del F, th_f, ph_f, keep, mirror
    normals = np.asarray(normals, float); between = (normals + 180.0 / len(normals)) % 360
    def in_wedge(ph, centres):
        d = (ph[..., None] - centres + 180) % 360 - 180
        return np.any(np.abs(d) < half_deg, axis=-1)
    edges = np.geomspace(10e-3, 120e-3, 13); mid = np.sqrt(edges[1:] * edges[:-1]); width = np.diff(edges)
    def slope_of(th, ph, ww):
        on = in_wedge(ph, normals)
        hist, _ = np.histogram(th[on], bins=edges, weights=ww[on]); dens = hist / width
        ok = dens > 0
        return float(np.polyfit(np.log(mid[ok]), np.log(dens[ok]), 1)[0]) if ok.sum() >= 4 else float("nan")
    def contrast_of(th, ph, ww):
        band = (th > 20e-3) & (th < 100e-3)
        on = ww[band & in_wedge(ph, normals)].sum(); off = ww[band & in_wedge(ph, between)].sum()
        return float(off / on) if on > 0 else float("nan")
    p_f = slope_of(th_k, ph_k, F_k); c_f = contrast_of(th_k, ph_k, F_k)
    th_r = np.asarray(theta); ph_r = np.asarray(phi_deg); w_r = np.asarray(w)
    p_w = slope_of(th_r, ph_r, w_r); c_w = contrast_of(th_r, ph_r, w_r)
    # The bootstrap draws rays with replacement as multinomial counts on each ray's weight, each
    # ray's wedge and bins found once (the same resampling as indexing the rays, without copying
    # them per draw).
    on_r = in_wedge(ph_r, normals); band_r = (th_r > 20e-3) & (th_r < 100e-3)
    on_band = band_r & on_r; off_band = band_r & in_wedge(ph_r, between)
    slope_bin = np.digitize(th_r, edges) - 1
    slope_sel = on_r & (slope_bin >= 0) & (slope_bin < len(mid))
    def slope_counts(ww):
        dens = np.bincount(slope_bin[slope_sel], weights=ww[slope_sel], minlength=len(mid))[:len(mid)] / width
        ok = dens > 0
        return float(np.polyfit(np.log(mid[ok]), np.log(dens[ok]), 1)[0]) if ok.sum() >= 4 else float("nan")
    rng = np.random.default_rng(seed); ps, cs = [], []
    for _ in range(64):
        ww = w_r * np.bincount(rng.integers(0, len(w_r), len(w_r)), minlength=len(w_r))
        on = ww[on_band].sum()
        ps.append(slope_counts(ww)); cs.append(float(ww[off_band].sum() / on) if on > 0 else float("nan"))
    return {"p_fourier": p_f, "p_w2": p_w, "p_w2_se": float(np.nanstd(ps)),
            "contrast_fourier": c_f, "contrast_w2": c_w, "contrast_w2_se": float(np.nanstd(cs))}


painted_iris.__doc__ = painted_iris.__doc__ % math.degrees(math.asin(550e-9 / (2 * 0.5e-6)))


# --------------------------------------------------------------------------- battery v2 (2026-12-03)
# Invariants, controls and light-table tool tests from the light-table calibration battery.  Every
# row carries its grid; a CONTROL row deliberately breaks one input and passes only when the
# comparison it guards then FAILS (the battery's measured detection floor).

def _upper(name, measured, limit, **extra):
    """A one-sided row: measured must not exceed limit.  No error bar, so PASS-TOL or FAIL."""
    m = np.atleast_1d(np.asarray(measured, float))
    ok = bool(np.all(m <= limit))
    return {"name": name, "measured": _sig(m), "expected": [float(limit)], "se": [float("nan")],
            "tolerance": 0.0, "passed": ok, "verdict": "PASS-TOL" if ok else "FAIL", "samples_factor": None,
            "one_sided": "measured <= expected", **extra}


def _control(name, broken):
    """A sensitivity control: ``broken`` is a row computed with one input deliberately broken; the
    control passes only when that row FAILS."""
    caught = broken["verdict"] == "FAIL"
    return {**broken, "name": f"CONTROL {name} (broken row {broken['verdict']})", "passed": caught,
            "verdict": "PASS" if caught else "FAIL", "control": True}


def propagate_line(line, dx, dz, wavelengths_m, *, tr=None):
    """One T4 step of a field uniform along y (4 rows; T4's window is exact along y): (bands, n)."""
    line = np.asarray(line, np.complex128)
    lines = line if line.ndim == 2 else np.repeat(line[None], len(wavelengths_m), 0)
    return propagate(np.repeat(lines[:, None, :], 4, 1), dx, dz, wavelengths_m, tr=tr)[:, 0]


def boundary(lam=550e-9, angles_deg=(30.0, 45.0, 60.0), n=256, dx=0.25e-6, w0=3e-6, dz=1e-6):
    """Open boundary (battery U3): a Gaussian beam tilted by an angle marches, one arena step at a
    time, out through the side of the window, with the declared boundary applied after each step
    exactly as a wave arena applies it (``t4_apply_boundary``, wave_t4::BoundaryKind).  In an open
    world the beam is gone; in T4's periodic window whatever the boundary leaves re-enters from the
    other side.  The remaining power is the reflection.

    Gated: ``padded-absorbing``, the contract default since 2026-12-04, a graded black coating in
    physical units (extinction kappa_max u^2, Beer-Lambert per metre) 20 wavelengths deep, sized
    to remove 60 dB of a 60 deg beam in one crossing; gate -60 dB (owner, 2026-12-04: 20 dB
    under the best real beam trap, Thorlabs BT610 at 9e-5).  CONTROL: ``periodic`` (no boundary)
    must read worse than -20 dB.  INFO: the legacy unitless sponge (exp(-8 u^4 / steps), the old
    production border, -1.6 dB), and a SCHOTT NG1 wall of the same depth with its data-sheet
    n and kappa (Beer-Lambert alpha 111 /cm: a real filter glass needs ~1.25 mm for 60 dB); its
    Fresnel reflectance, which T4 cannot march backwards, is written to the ledger."""
    import datasheet_materials as sheets
    k = 2 * math.pi / lam
    x, y = grid(n, dx)
    lam_nm = lam * 1e9
    wall_n = float(sheets.refractive_index("schott_ng1", lam_nm))
    wall_k = float(sheets.extinction("schott_ng1", lam_nm))
    thickness = 20 * lam
    kinds = (("padded-absorbing", 2), ("numerical-sponge", 1), ("material-wall NG1", 3), ("periodic", 0))
    rows = []
    for label, kind in kinds:
        for theta in angles_deg:
            kx = round(k * math.sin(math.radians(theta)) * n * dx / (2 * math.pi)) * 2 * math.pi / (n * dx)
            u = (np.exp(-(x * x + y * y) / w0 ** 2) * np.exp(1j * kx * x)).astype(np.complex128)
            p0 = float((np.abs(u) ** 2).sum())
            travel = (n * dx / 2 + 3 * w0) / math.tan(math.asin(kx / k))
            steps = int(math.ceil(1.5 * travel / dz))
            tr = tracer([lam]); absorbed = 0.0; info = {}
            for _ in range(steps):
                u = propagate(u, dx, dz, [lam], tr=tr)[0]
                re = np.ascontiguousarray(u.real, np.float32)[None].copy()
                im = np.ascontiguousarray(u.imag, np.float32)[None].copy()
                info = tr.t4_apply_boundary(
                    1, n, n, kind, dx, dz, np.asarray([lam]), re, im,
                    thickness_m=thickness, min_cells=12, attenuation_db=60.0,
                    design_angle_rad=math.pi / 3, profile_power=2,
                    wall_n_real=[wall_n], wall_n_imag=[wall_k],
                    absorber_cells=int(math.ceil(thickness / dx - 1e-9)) if kind == 3 else 12,
                    absorber_strength=8.0, step_fraction=1.0 / steps)
                absorbed += info["absorbed_power"] / p0
                u = re[0].astype(np.float64) + 1j * im[0].astype(np.float64)
            left = float((np.abs(u) ** 2).sum()) / p0
            db = 10 * math.log10(max(left, 1e-30))
            g = {"n": n, "dx_m": dx, "window_m": n * dx, "wavelength_m": lam, "steps": steps, "dz_m": dz,
                 "boundary": label, "boundary_cells": info.get("absorber_cells")}
            entry = {"in": 1.0, "left_in_window": left, "removed_by_boundary": absorbed,
                     "cells": info.get("absorber_cells")}
            if kind == 2:
                entry["extinction_max"] = info["extinction_max"][0]
            if kind == 3:
                entry.update(wall_n=wall_n, wall_kappa=wall_k,
                             fresnel_normal_reflectance_not_simulated=info["wall_normal_reflectance"][0])
            LEDGER.setdefault("boundary", {}).setdefault(label, {})[f"{theta:g} deg"] = entry
            row = _upper(f"{label}: beam at {theta:g} deg through the side, power left in the window (dB)",
                         db, -60.0 if kind != 0 else -20.0, grid=g)
            if kind == 2:
                rows.append(row)
            elif kind == 0:
                rows.append(_control(f"no boundary (periodic) at {theta:g} deg must read worse than -20 dB", row))
            else:
                rows.append(_info(row))
    return rows


def evanescent(lam=550e-9, ratio=0.8, zs=(50e-9, 100e-9, 200e-9), contrast=0.5):
    """Evanescent orders (battery U6): a cosine grating with period d = 0.8 lambda has no propagating
    first order; its amplitude must decay as exp(-kappa z), kappa = sqrt((2 pi / d)^2 - k^2), and
    nothing of it may reach the far field."""
    d = ratio * lam; k = 2 * math.pi / lam
    kappa = math.sqrt((2 * math.pi / d) ** 2 - k * k)
    def measure(n, dx):
        x = (np.arange(n) - n // 2) * dx
        u0 = 1 + contrast * np.cos(2 * math.pi * x / d)
        b = int(round(n * dx / d))
        out = []
        for z in zs:
            u = propagate_line(u0, dx, z, [lam])[0]
            out.append(-math.log(2 * abs(np.fft.fft(u)[b]) / n / contrast) / z)
        far = propagate_line(u0, dx, 20 * lam, [lam])[0]
        spec = np.abs(np.fft.fft(far)) ** 2
        out.append(spec[b] / spec.sum())
        return out
    fine, base, se = refined(measure, 256, d / 8)
    grid = dict(_GRID, wavelength_m=lam)
    rows = [_row(f"decay constant at z = {z * 1e9:.0f} nm (1/um) vs sqrt((2pi/d)^2 - k^2)", 1e-6 * f, 1e-6 * kappa,
                 1e-6 * s, .01, grid=grid) for z, f, s in zip(zs, fine[:-1], se[:-1])]
    rows.append(_upper("first-order power at z = 20 lambda / total (no evanescent leak)", fine[-1], 1e-10, grid=grid))
    # CONTROL: the same leak gate on a propagating grating (d = 1.2 lambda) must FAIL, so a reported
    # zero above is the gate seeing nothing, not a gate that cannot see.
    dp = 1.2 * lam; n = 256; dxp = dp / 8
    x = (np.arange(n) - n // 2) * dxp
    far = propagate_line(1 + contrast * np.cos(2 * math.pi * x / dp), dxp, 20 * lam, [lam])[0]
    spec = np.abs(np.fft.fft(far)) ** 2
    rows.append(_control("propagating grating d = 1.2 lambda through the leak gate",
                         _upper("propagating", spec[int(round(n * dxp / dp))] / spec.sum(), 1e-10)))
    return rows


def oblique(lam=550e-9, angles_deg=(0.0, 30.0, 45.0, 60.0), z=100e-6, n=256, dx=0.25e-6, step=1e-6):
    """Oblique plane waves and grid dispersion (battery W7, Part 3.7): a plane wave on a grid
    frequency kx must advance its phase by exactly z sqrt(k^2 - kx^2) over z; any effective
    wavelength different from lambda shows here.  The angles are the REALIZED ones: kx is the grid
    frequency nearest the requested angle (30 -> 29.90 deg, 45 -> 44.80, 60 -> 60.22), and the
    law is evaluated at that kx.

    Gated: one production step of z, at about 10x the measured float32 floor (2026-12-03: phase
    <= 4.0e-7 rad over 100 um, ~180 waves; amplitude <= 2.9e-7).  A wrapped end-to-end phase
    difference could alias a large error into (-pi, pi], so the same propagation is also marched
    in ``step`` increments and the increments' errors (each far below pi) are summed UNWRAPPED; that
    total must stay below 0.1 rad (it carries one float32 re-quantization per step, ~1e-5 over
    100 steps), which proves the single-step reading is not an alias.  CONTROLS: the paraxial law
    k - kx^2 / 2k in place of the exact one, at every oblique angle, measured unwrapped, must FAIL
    (2026-12-03: 10, 48 and 145 rad over 100 um).  Convention, so the control is a baseline: the
    paraxial law is the Fresnel transfer function in SPATIAL FREQUENCY, so with s = kx / k = sin(theta)
    the control's phase error is exactly k z (1 - s^2 / 2 - sqrt(1 - s^2)), leading term k z s^4 / 8
    (10.12, 48.18, 144.71 rad at the realized angles).  It is not the expansion in the angle,
    k z (cos(theta) - 1 + theta^2 / 2) ~ k z theta^4 / 24 (3.5, 17.8, 58.1 rad), which is the
    paraxial phase of a tilted ray's path length; the two differ by 2.6-2.9x at these angles."""
    k = 2 * math.pi / lam
    x = (np.arange(n) - n // 2) * dx
    steps = int(round(z / step))
    rows, controls = [], []
    for theta in angles_deg:
        kx = round(k * math.sin(math.radians(theta)) * n * dx / (2 * math.pi)) * 2 * math.pi / (n * dx)
        kz = math.sqrt(k * k - kx * kx); kz_paraxial = k - kx * kx / (2 * k)
        u0 = np.exp(1j * kx * x)
        tr = tracer([lam])
        one = propagate_line(u0, dx, z, [lam], tr=tr)[0]
        single = float(np.max(np.abs(np.angle(one * np.conj(u0) * np.exp(-1j * kz * z)))))
        amp = float(np.max(np.abs(np.abs(one) - 1)))
        u = u0; err = np.zeros(n); err_paraxial = np.zeros(n)
        for _ in range(steps):
            nxt = propagate_line(u, dx, step, [lam], tr=tr)[0]
            ratio = nxt * np.conj(u) / np.maximum(np.abs(u) ** 2, 1e-300)
            err += np.angle(ratio * np.exp(-1j * kz * step))
            err_paraxial += np.angle(ratio * np.exp(-1j * kz_paraxial * step))
            u = nxt
        real = math.degrees(math.asin(kx / k))
        g = {"n": n, "dx_m": dx, "window_m": n * dx, "wavelength_m": lam, "kx_per_m": kx,
             "requested_deg": theta, "realized_deg": real, "step_m": step}
        rows.append(_upper(f"{real:.2f} deg (realized; {theta:g} requested): phase error, one step of {z * 1e6:g} um (rad)",
                           single, 5e-6, grid=g))
        rows.append(_upper(f"{real:.2f} deg (realized): amplitude change, one step", amp, 3e-6, grid=g))
        rows.append(_upper(f"{real:.2f} deg (realized): alias guard, unwrapped error over {steps} x {step * 1e6:g} um (rad)",
                           float(np.max(np.abs(err))), 0.1, grid=g))
        if theta:
            controls.append(_control(f"paraxial phase law at {real:.2f} deg (unwrapped)",
                                     _upper("paraxial", float(np.max(np.abs(err_paraxial))), 5e-6, grid=g)))
    return rows + controls


def symmetry(lam=550e-9, z=100e-6, n=1024, dx=0.25e-6):
    """Symmetry (battery U5): a circular hole and an annulus centred on a grid sample must propagate
    to fields with the same mirror and 90-degree symmetry, to float32 precision (the kernel's
    planes are float32; the battery's 1e-9 is below that floor)."""
    x, y = grid(n, dx)
    rows = []
    for label, inside in (("circular hole r = 8 um", lambda X, Y: np.hypot(X, Y) < 8e-6),
                          ("annulus 4-8 um", lambda X, Y: (np.hypot(X, Y) < 8e-6) & (np.hypot(X, Y) >= 4e-6))):
        I = np.abs(propagate(area_mask(inside, n, dx), dx, z, [lam])[0]) ** 2
        mirror = np.roll(I[:, ::-1], 1, axis=1)          # x -> -x about index n // 2
        g = {"n": n, "dx_m": dx, "window_m": n * dx, "wavelength_m": lam}
        rows.append(_upper(f"{label}: max |I(x) - I(-x)| / I_peak", np.abs(I - mirror).max() / I.max(), 3e-6, grid=g))
        rows.append(_upper(f"{label}: max |I(x, y) - I(y, x)| / I_peak", np.abs(I - I.T).max() / I.max(), 3e-6, grid=g))
    # CONTROL: the hole moved a tenth of a pixel along x breaks the mirror symmetry; it must FAIL.
    I = np.abs(propagate(area_mask(lambda X, Y: np.hypot(X - .1 * dx, Y) < 8e-6, n, dx), dx, z, [lam])[0]) ** 2
    rows.append(_control("hole off centre by dx / 10: mirror symmetry",
                         _upper("off centre", np.abs(I - np.roll(I[:, ::-1], 1, axis=1)).max() / I.max(), 3e-6, grid=g)))
    return rows


def z_sweep(lam=550e-9, a=8e-6, n=2048, dx=0.25e-6, count=100, z_max=1e-3):
    """z continuity (battery U7): the hole of ``rs_on_axis`` swept from 1 um to 1 mm in 100
    log-spaced steps.  T4 is one exact transfer function at every z (no regime switch); any
    switch would appear as a jump in the residual against the exact on-axis closed form.

    The residual's smooth part is the sampled rim: it falls 4x when the pitch halves (2026-12-03: -0.23 at 15 um with 0.25 um, -0.06 with 0.125 um).  So the sweep
    runs at pitch h and h/2 on one window, and the gated residual is the Richardson-corrected one
    r* = r(h/2) - (r(h) - r(h/2)) / (2^p - 1), p the observed order; a regime switch is not a
    pitch effect and survives the correction.  Gated where the outermost Fresnel zone at the rim,
    lambda z / (2a), spans at least 4 pixels of the finer grid (image standard section 3).

    The reference is not the limit in the near field: the angular spectrum and the first
    Rayleigh-Sommerfeld integral are one operator for one aperture field, so T4 and the closed form
    share the boundary condition (the incident field in the opening, zero on the screen) at every z.
    Whether a real screen obeys that condition a radius away is a question for the light table's
    physics, not for this solver-against-reference row.  The near-field residual is the sampled rim:
    its observed order is 2 at every z where it stands above the window floor (recorded per z in
    the ledger; 2026-12-03: 1.84-2.19 from 15 to 40 um), and the corrected residual stays small down
    to 1 um.  Order 2, not 1: the hole is AREA-WEIGHTED (``area_mask``, each rim pixel its open
    fraction), not a binary staircase, so the edge is represented to second order in the pitch.  A
    binary rasterized rim would show O(h).  The residual at the smallest z is the floor of a
    second-order representation, not a defect waiting for a sub-cell fix (that fix is the area
    weighting, already here).  A test can leave out distances where the rim zone spans under 4
    pixels; a render cannot, so a render at those distances carries this residual.

    Fresnel minima (a phase test from the zeros of the same function): the on-axis minima of the
    closed form, near z_n = (a^2 - n^2 lambda^2) / (2 n lambda), against T4's minima found by a
    parabola through five z within +-1 % of each, at pitch h/2 (error bar: the change from pitch h);
    1 %."""
    k = 2 * math.pi / lam
    zs = np.geomspace(1e-6, z_max, count)
    R = np.hypot(zs, a); exact = 1 + (zs / R) ** 2 - 2 * (zs / R) * np.cos(k * (R - zs))
    holes = {(n, dx): area_mask(lambda X, Y: np.hypot(X, Y) < a, n, dx),
             (2 * n, dx / 2): area_mask(lambda X, Y: np.hypot(X, Y) < a, 2 * n, dx / 2)}
    def on_axis(m, h, z_list):
        tr = tracer([lam])
        return np.array([abs(propagate(holes[(m, h)], h, z, [lam], tr=tr)[0, m // 2, m // 2]) ** 2 for z in z_list])
    def sweep(m, h):
        return on_axis(m, h, zs)
    coarse = sweep(n, dx) - exact
    fine_t4 = sweep(2 * n, dx / 2)
    fine = fine_t4 - exact
    z_resolved = 8.0 * a * (dx / 2) / lam
    far = zs >= z_resolved
    change = coarse - fine
    # Observed order where the pitch error stands above the window's floor (|r(h/2)| > 0.01).
    ok = far & (np.abs(fine) > 0.01)
    orders = np.log2(np.abs(coarse[ok]) / np.abs(fine[ok]))
    p = float(np.median(orders)) if orders.size else 2.0
    corrected = fine - change / (2.0 ** max(p, 0.5) - 1.0)
    LEDGER["z_sweep"] = {"order_by_z": {f"{z * 1e6:.3g} um": float(o) for z, o in zip(zs[ok], orders)}}
    # Fresnel minima of the closed form, then T4's minima by a parabola through five z.
    def closed(zz):
        RR = np.hypot(zz, a); return 1 + (zz / RR) ** 2 - 2 * (zz / RR) * np.cos(k * (RR - zz))
    minima_exact, minima = [], {}
    for order in range(1, 20):
        z0 = (a * a - order * order * lam * lam) / (2 * order * lam)
        if z0 < z_resolved:
            break
        zz = np.linspace(.97 * z0, 1.03 * z0, 6001); minima_exact.append(float(zz[np.argmin(closed(zz))]))
    def t4_minimum(m, h, zm):
        zz = zm * np.linspace(.99, 1.01, 5)
        c2, c1, _ = np.polyfit(zz - zm, on_axis(m, h, zz), 2)
        return zm - c1 / (2 * c2)
    for key in ((n, dx), (2 * n, dx / 2)):
        minima[key] = np.array([t4_minimum(*key, zm) for zm in minima_exact])
    zmin, zmin_se = minima[(2 * n, dx / 2)], np.abs(minima[(2 * n, dx / 2)] - minima[(n, dx)])
    FIELDS["z_sweep"] = dict(z=zs, t4=fine_t4, exact=exact, a=a, lam=lam, corrected=corrected, z_resolved=z_resolved)
    g = {"n": [n, 2 * n], "dx_m": [dx, dx / 2], "window_m": n * dx, "wavelength_m": lam}
    zr = f"z >= {z_resolved * 1e6:.0f} um"
    return [
        _row(f"Fresnel on-axis minima n = 1..{len(minima_exact)} (um), {zr}, vs the closed form's minima",
             1e6 * zmin, 1e6 * np.asarray(minima_exact), 1e6 * zmin_se, .01, grid=g),
        _upper(f"largest step of the pitch-corrected residual between neighbouring z (I/I0), {zr}",
               np.abs(np.diff(corrected[far])).max(), 0.02, grid=g),
        _info(_row(f"observed pitch order of the residual, {zr} (median)", p, p, float("nan"), 1, grid=g)),
        _info(_row(f"largest |pitch-corrected residual| (I/I0), {zr}", np.abs(corrected[far]).max(), 0.0,
                   float("nan"), .08, relative=False, grid=g)),
        _info(_row(f"largest |T4 - exact| at pitch h/2 (I/I0), {zr}", np.abs(fine[far]).max(), 0.0, float("nan"),
                   .08, relative=False, grid=g)),
        _info(_row(f"largest |T4 - exact| at pitch h/2 (I/I0), z < {z_resolved * 1e6:.0f} um (rim zone under 4 pixels)",
                   np.abs(fine[~far]).max(), 0.0, float("nan"), .08, relative=False, grid=g)),
    ]


def point_phase(lam=550e-9, a=2e-6, z=50e-6, zones=3):
    """Impulse response and phase (battery U8): a small hole (a = 2 um, N_F = %.2f) is a point-like
    source; the complex field across the first three Fresnel zones (r <= sqrt(3 lambda z)) against
    the exact Rayleigh-Sommerfeld field (quadrature), phase and amplitude relative to the axis."""
    r_max = math.sqrt(zones * lam * z)
    rs = np.arange(0.0, r_max + 1e-12, 0.5e-6)
    nr, nt = 80, 360
    ar = (np.arange(nr) + 0.5) / nr * a; at = (np.arange(nt) + 0.5) / nt * 2 * math.pi
    AR, AT = np.meshgrid(ar, at)
    samples = np.column_stack([(AR * np.cos(AT)).ravel(), (AR * np.sin(AT)).ravel()])
    weights = (AR * (a / nr) * (2 * math.pi / nt)).ravel()
    ref = rs_quadrature(np.column_stack([rs, np.zeros_like(rs)]), samples, weights, z, lam)
    ref = ref / ref[0]
    def measure(n, dx):
        re, im = propagate(area_mask(lambda X, Y: np.hypot(X, Y) < a, n, dx), dx, z, [lam], planes=True)
        idx = np.round(rs / dx).astype(int)
        row = re[0, n // 2].astype(np.float64) + 1j * im[0, n // 2].astype(np.float64)
        ratio = row[n // 2 + idx] / row[n // 2]
        return np.concatenate([ratio.real, ratio.imag])
    # The hole spreads widely (N_F = 0.15): a 128 um window moves the field 0.5 %, 512 um
    # converges (512 -> 1024 um changes it 2e-4); 0.25 um pitch is within 3e-4 of 0.125 um.
    m = len(rs)
    def phase_need(v, ch):
        ratio = v[:m] + 1j * v[m:]; s = np.hypot(ch[:m], ch[m:])
        return max(float(np.max((s / np.abs(ratio) / (1e-3 / 3)) ** 2)),
                   float(np.max((s / (.01 * np.abs(ref) / 3)) ** 2)))
    fine, base, se = refined(measure, 2048, 0.25e-6, need=phase_need)
    g = dict(_GRID, wavelength_m=lam)
    ratio = fine[:m] + 1j * fine[m:]
    phase = np.angle(ratio * np.conj(ref)); se_phase = np.hypot(se[:m], se[m:]) / np.abs(ratio)
    FIELDS["point_phase"] = dict(r=rs, t4=ratio, exact=ref)
    return [
        _row(f"phase relative to the axis, r <= {r_max * 1e6:.1f} um (rad) vs exact Rayleigh-Sommerfeld", phase,
             np.zeros(m), se_phase, 1e-3, relative=False, grid=g),
        _row("amplitude relative to the axis vs exact Rayleigh-Sommerfeld", np.abs(ratio), np.abs(ref),
             np.hypot(se[:m], se[m:]), .01, grid=g),
    ]


point_phase.__doc__ = point_phase.__doc__ % ((2e-6) ** 2 / (550e-9 * 50e-6))


def convergence_order(lam=550e-9, a=8e-6, z=116.4e-6, window=256e-6, pitches=(0.25e-6, 0.125e-6, 0.0625e-6)):
    """Convergence order (battery U4): the on-axis intensity of ``rs_on_axis`` at its first
    maximum (N_F = 1) at pitch h, h/2, h/4 on one window.  The fitted orders are reported; the
    Richardson-extrapolated value (error bar: its change from the finest grid) is gated against
    the exact closed form."""
    k = 2 * math.pi / lam; R = math.hypot(z, a)
    exact = 1 + (z / R) ** 2 - 2 * (z / R) * math.cos(k * (R - z))
    vals = []
    for h in pitches:
        n = int(round(window / h))
        vals.append(abs(propagate(area_mask(lambda X, Y: np.hypot(X, Y) < a, n, h), h, z, [lam])[0, n // 2, n // 2]) ** 2)
    err = np.abs(np.asarray(vals) - exact)
    # Observed order from the three grids alone (no exact value): the window's periodic images
    # are common to all three grids, so they cancel in the differences.  Against the exact value
    # the order flattens at that window floor (2026-12-03: 0.37, 0.02 at a 256 um window).
    diffs = np.abs(np.diff(vals))
    p = float(np.log2(diffs[0] / max(diffs[1], 1e-30)))
    extrapolated = vals[-1] + (vals[-1] - vals[-2]) / (2 ** max(p, 0.5) - 1)
    g = {"window_m": window, "pitches_m": list(pitches), "wavelength_m": lam}
    LEDGER["convergence_order"] = {"values": vals, "errors": err.tolist(), "observed_order": p}
    return [
        _info(_row("observed pitch order log2(|v(h) - v(h/2)| / |v(h/2) - v(h/4)|)", p, p, float("nan"), 1, grid=g)),
        _info(_row("window floor |v(h/4) - exact| (pitch converged; periodic images remain)", err[-1], 0.0,
                   float("nan"), .02, relative=False, grid=g)),
        _row("Richardson-extrapolated on-axis intensity vs exact Rayleigh-Sommerfeld", extrapolated, exact,
             abs(extrapolated - vals[-1]), .02, grid=g),
    ]


def knife_edge(lam=550e-9, z=200e-6):
    """Knife edge (battery T2): a straight edge (infinite along y) at x = 0, lit side x > 0.  The
    open side ends 250-450 um away in a cos^2 taper (smooth, so it sends no light back to the
    edge).  Against the exact 2D Rayleigh-Sommerfeld field of that aperture (Hankel quadrature):
    intensity at the geometric shadow boundary (1 %), first maximum position and value (3 %).
    Fresnel's paraxial 0.25 I0 and 1.37 I0 at v = 1.217 are reported (INFO)."""
    s = math.sqrt(lam * z / 2)
    def transmission(x):
        t = ((x >= 0) & (x <= 450e-6)).astype(float)
        taper = (x > 250e-6) & (x <= 450e-6)
        t[taper] = np.cos(0.5 * math.pi * (x[taper] - 250e-6) / 200e-6) ** 2
        return t
    q = int(math.ceil(450e-6 / (lam / 40)))
    ax = (np.arange(q) + 0.5) / q * 450e-6
    xs = np.arange(-20e-6, 40e-6, 0.05e-6)
    ref = np.abs(rs_quadrature_2d(xs, ax, transmission(ax) * 450e-6 / q, z, lam)) ** 2
    def first_max(x, I):
        sel = np.flatnonzero((x > 0) & (x < 2.2 * s)); i = sel[np.argmax(I[sel])]
        xm = peak(x, I, i); return xm, float(np.interp(xm, x, I))
    exp_max = first_max(xs, ref)
    expected = [float(np.interp(0.0, xs, ref)), *exp_max]
    def measure(n, dx):
        c = (np.arange(n) - n // 2) * dx
        sub = (np.arange(8) + 0.5) / 8 - 0.5
        line = np.mean([transmission(c + t * dx) for t in sub], 0)
        I = np.abs(propagate_line(line, dx, z, [lam])[0]) ** 2
        near = np.abs(c) < 60e-6
        FIELDS["knife_edge"] = dict(x=c[near], I=I[near], x_ref=xs, ref=ref, s=s)
        return [float(I[n // 2]), *first_max(c, I)]
    fine, base, se = refined(measure, 4096, 0.25e-6)
    g = dict(_GRID, wavelength_m=lam)
    um = 1e6
    return [
        _row("intensity at the geometric shadow boundary / I0 vs exact Rayleigh-Sommerfeld", fine[0], expected[0], se[0],
             .01, grid=g),
        _row("first maximum position (um) vs exact Rayleigh-Sommerfeld", um * fine[1], um * expected[1], um * se[1], .03,
             grid=g),
        _row("first maximum / I0 vs exact Rayleigh-Sommerfeld", fine[2], expected[2], se[2], .03, grid=g),
        _info(_row("shadow boundary / I0 vs Fresnel 0.25", fine[0], 0.25, se[0], .01)),
        _info(_row("first maximum position (um) vs Fresnel v = 1.217", um * fine[1], um * 1.217 * s, um * se[1], .03)),
        _info(_row("first maximum / I0 vs Fresnel 1.370", fine[2], 1.370, se[2], .03)),
    ]


def poisson_spot(lam=550e-9, a=8e-6, zs=(40e-6, 116.4e-6, 250e-6)):
    """Opaque disk, Poisson spot (battery T4): behind a disk of radius a in a plane wave the exact
    Rayleigh-Sommerfeld (first kind) on-axis intensity is z^2 / (z^2 + a^2) (Babinet with the
    hole's closed form), never dark.  CONTROL (inverted mask): the hole's T4 field against the
    disk's law must FAIL."""
    # Grids as rs_on_axis (the complementary hole): the near field is pitch-limited (z = 40 um
    # moves 2 % from 0.25 to 0.125 um), the far field window-limited (z = 250 um moves 1.7 %
    # from a 256 to a 512 um window); 2026-12-03 scan.
    near = [z for z in zs if a * a / (lam * z) >= 0.7]
    far = [z for z in zs if a * a / (lam * z) < 0.7]
    def measure_at(subset):
        def measure(n, dx):
            disk = 1.0 - area_mask(lambda X, Y: np.hypot(X, Y) < a, n, dx)
            tr = tracer([lam])
            return [abs(_pixel(propagate(disk, dx, z, [lam], tr=tr, planes=True), n // 2, n // 2)) ** 2 for z in subset]
        return measure
    rows = []
    fines = []
    for sub, n, dx in ((near, 2048, 0.125e-6), (far, 2048, 0.25e-6)):
        if not sub:
            continue
        # 2026-12-04: at 16384 the float64 disk mask, T4's full double transfer table, four
        # full-field FFT transpose scratches and the pool buffer exhausted the 31 GB machine; the
        # mask is float32 and T4 holds a quarter table and no idle scratch (7.4 GiB per step).
        fine, base, se = refined(measure_at(sub), n, dx, need=_need([z * z / (z * z + a * a) for z in sub], .01))
        g = dict(_GRID, wavelength_m=lam)
        fines += list(fine)
        rows += [_row(f"on-axis intensity behind the disk at z = {z * 1e6:g} um vs z^2 / (z^2 + a^2)", f,
                      z * z / (z * z + a * a), s, .01, grid=g) for z, f, s in zip(sub, fine, se)]
    zs = near + far
    exact = [z * z / (z * z + a * a) for z in zs]
    fine = np.asarray(fines)
    n, dx = 1024, 0.25e-6
    hole = area_mask(lambda X, Y: np.hypot(X, Y) < a, n, dx)
    I_hole = [abs(propagate(hole, dx, z, [lam])[0, n // 2, n // 2]) ** 2 for z in zs]
    rows.append(_control("inverted mask: hole field vs the disk's law",
                         _row("hole vs disk law", I_hole, exact, np.zeros(len(zs)), .01)))
    FIELDS["poisson_spot"] = dict(z=np.asarray(zs), t4=fine, exact=np.asarray(exact), a=a)
    return rows


def phase_grating(lam=550e-9, period=4e-6, depth=1.0):
    """Sinusoidal phase grating (battery T8): U0 = exp(i phi0 cos(2 pi x / d)).  Exactly
    U(z) = sum_m i^m J_m(phi0) e^{i 2 pi m x / d} e^{i kz_m z}, kz_m = sqrt(k^2 - (2 pi m / d)^2)
    (imaginary for evanescent orders): the complex field, phase included, at z_T/4, z_T/2 and z_T.
    CONTROL (phase discarded): the T4 field of |U0| against the exact phase-grating field must FAIL."""
    from scipy.special import jv
    k = 2 * math.pi / lam
    zt = lam / (1 - math.sqrt(1 - (lam / period) ** 2))
    zs = (zt / 4, zt / 2, zt)
    def exact(x, z):
        out = np.zeros_like(x, np.complex128)
        for m in range(-24, 25):
            kz = np.sqrt(complex(k * k - (2 * math.pi * m / period) ** 2))
            out += (1j ** m) * jv(m, depth) * np.exp(1j * 2 * math.pi * m * x / period) * np.exp(1j * kz * z)
        return out
    def measure(n, dx):
        x = (np.arange(n) - n // 2) * dx
        u0 = np.exp(1j * depth * np.cos(2 * math.pi * x / period))
        return [np.abs(propagate_line(u0, dx, z, [lam])[0] - exact(x, z)).max() for z in zs]
    fine, base, se = refined(measure, 256, period / 16)
    g = dict(_GRID, wavelength_m=lam)
    rows = [_row(f"complex field at {label}: max |U - U_exact|", f, 0.0, s, 1e-4, relative=False, grid=g)
            for label, f, s in zip(("z_T/4", "z_T/2", "z_T"), fine, se)]
    n, dx = 256, period / 16; x = (np.arange(n) - n // 2) * dx
    flat = propagate_line(np.ones(n), dx, zt / 4, [lam])[0]
    rows.append(_control("phase discarded: |U0| propagated vs the phase grating's exact field",
                         _row("phase discarded", np.abs(flat - exact(x, zt / 4)).max(), 0.0, 0.0, 1e-4, relative=False)))
    I = np.stack([np.abs(propagate_line(np.exp(1j * depth * np.cos(2 * math.pi * x / period)), dx, z, [lam])[0]) ** 2
                  for z in np.linspace(1e-9, zt, 120)])
    FIELDS["phase_grating"] = dict(x=x, carpet=I, zt=zt, period=period)
    return rows


def wavelengths(lams_nm=(405, 450, 500, 550, 600, 633, 650, 780), a=8e-6, z=100e-6):
    """Wavelength scaling (battery W1): the hole of ``rs_on_axis`` at eight wavelengths, one lane
    each, against the exact closed form at that wavelength (N_F runs %.2f to %.2f).  CONTROL
    (wavelength hardcoded): every lane against the 550 nm law must FAIL.  Lane parity (an 8-lane
    step equals eight 1-lane steps) is ``invariants``."""
    rows, measured = [], []
    for nm in lams_nm:
        lam = nm * 1e-9; k = 2 * math.pi / lam; R = math.hypot(z, a)
        exact = 1 + (z / R) ** 2 - 2 * (z / R) * math.cos(k * (R - z))
        def measure(n, dx, lam=lam):
            return [abs(_pixel(propagate(area_mask(lambda X, Y: np.hypot(X, Y) < a, n, dx), dx, z, [lam], planes=True),
                               n // 2, n // 2)) ** 2]
        fine, base, se = refined(measure, 1024, 0.125e-6, need=_need([exact], .02))
        measured.append(float(fine[0]))
        rows.append(_row(f"{nm} nm: on-axis intensity at z = {z * 1e6:g} um vs exact Rayleigh-Sommerfeld", fine[0], exact,
                         se[0], .02, grid=dict(_GRID, wavelength_m=lam)))
    k5 = 2 * math.pi / 550e-9; R = math.hypot(z, a)
    at550 = 1 + (z / R) ** 2 - 2 * (z / R) * math.cos(k5 * (R - z))
    others = [m for nm, m in zip(lams_nm, measured) if nm != 550]
    rows.append(_control("wavelength hardcoded: every lane against the 550 nm law",
                         _row("all lanes vs 550 nm", others, np.full(len(others), at550), np.zeros(len(others)), .02)))
    return rows


wavelengths.__doc__ = wavelengths.__doc__ % ((8e-6) ** 2 / (405e-9 * 100e-6), (8e-6) ** 2 / (780e-9 * 100e-6))


CALIBRATIONS = {
    "rs_on_axis": rs_on_axis,
    "talbot": talbot,
    "gaussian": gaussian,
    "double_slit": double_slit,
    "airy": airy,
    "invariants": invariants,
    "painted_iris": painted_iris_every_form,
    # battery v2 (2026-12-03)
    "boundary": boundary,
    "evanescent": evanescent,
    "oblique": oblique,
    "symmetry": symmetry,
    "z_sweep": z_sweep,
    "point_phase": point_phase,
    "convergence_order": convergence_order,
    "knife_edge": knife_edge,
    "poisson_spot": poisson_spot,
    "phase_grating": phase_grating,
    "wavelengths": wavelengths,
}


# --------------------------------------------------------------------------- pictures

SURFACE, TEXT, TEXT2, GRIDLINE = "#191919", "#efefef", "#9c9c9c", "#333333"
T4_COLOUR, EXACT_COLOUR = "#338ced", "#e76624"
VERDICT_COLOUR = {"PASS": "#3fb950", "PASS-TOL": "#3fb950", "INCONCLUSIVE": "#d29922", "FAIL": "#f85149",
                  "INFO": TEXT2}


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRIDLINE,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 2,
                         "axes.grid": True, "grid.color": GRIDLINE, "grid.linewidth": .5})
    return plt


def _field_map():
    from matplotlib.colors import LinearSegmentedColormap
    # One hue, surface -> 550 nm green, for intensity.
    return LinearSegmentedColormap.from_list("t4", [SURFACE, "#0b4a1c", "#1fae4a", "#bff5c8"])


def _line_field(line, dx, zs, lam):
    """x-z intensity of a field uniform along y (4 rows), one T4 step per z."""
    rows = np.repeat(np.asarray(line, complex)[None], 4, 0)
    return np.stack([np.abs(propagate(rows, dx, z, [lam])[0, 0]) ** 2 if z > 0 else np.abs(line) ** 2 for z in zs])


def _image(ax, data, extent, title, xl, yl):
    ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=_field_map(), interpolation="bilinear")
    ax.set_title(title, loc="left"); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(False)


def _draw_rs_on_axis(top, bottom):
    f = FIELDS["rs_on_axis"]; lam, a = f["lam"], f["a"]; um = 1e6
    n, dx = 1024, 0.25e-6
    hole = area_mask(lambda x, y: np.hypot(x, y) < a, n, dx)
    zs = np.linspace(0, 1.05 * f["z"].max(), 80)
    tr = tracer([lam])
    xz = np.stack([np.abs(propagate(hole, dx, z, [lam], tr=tr)[0, n // 2]) ** 2 if z > 0 else hole[n // 2] for z in zs])
    sel = np.abs((np.arange(n) - n // 2) * dx) <= 3 * a
    _image(top, np.sqrt(xz[:, sel].T), [0, zs[-1] * um, -3 * a * um, 3 * a * um],
           f"Circular hole r = {a * um:g} µm: field behind it (display grid)", "z (µm)", "x (µm)")
    zc = np.linspace(0.6 * f["z"].min(), 1.05 * f["z"].max(), 600); R = np.hypot(zc, a); k = 2 * math.pi / lam
    bottom.plot(zc * um, 1 + (zc / R) ** 2 - 2 * (zc / R) * np.cos(k * (R - zc)), color=EXACT_COLOUR,
                label="exact Rayleigh-Sommerfeld")
    bottom.errorbar(f["z"] * um, f["measured"], yerr=3 * f["se"], fmt="o", color=T4_COLOUR, ms=5, label="T4 (rows)")
    bottom.set_title("On-axis intensity: the Fresnel zones", loc="left")
    bottom.set_xlabel("z (µm)"); bottom.set_ylabel("I / I0"); bottom.legend(frameon=False, labelcolor=TEXT)


def _draw_talbot(top, bottom):
    f = FIELDS["talbot"]; lam, period, zt = f["lam"], f["period"], f["zt"]; um = 1e6
    n, dx = f["n"], f["dx"]; x = (np.arange(n) - n // 2) * dx
    grating = 1 + f["contrast"] * np.cos(2 * math.pi * x / period)
    zs = np.linspace(0, zt, 160)
    carpet = _line_field(grating, dx, zs, lam)
    sel = np.abs(x) <= 2 * period
    _image(top, carpet[:, sel].T, [0, zt * um, x[sel][0] * um, x[sel][-1] * um], "Talbot carpet", "z (µm)", "x (µm)")
    for frac, label in ((.5, "z_T/2: shifted"), (1, "z_T: self-image")):
        top.axvline(frac * zt * um, color=EXACT_COLOUR, lw=1, ls="--")
        top.text(frac * zt * um, x[sel][-1] * um * 1.02, label, color=EXACT_COLOUR, fontsize=8, ha="center", va="bottom")
    nf, dxf = 1024, period / 16; xf = (np.arange(nf) - nf // 2) * dxf; self_f = np.abs(xf) <= 2 * period
    fine_grating = 1 + f["contrast"] * np.cos(2 * math.pi * xf / period)
    for z, label, shift, offset in ((zt / 2, "z_T/2", period / 2, 2.5), (zt, "z_T", 0.0, 0.0)):
        u = _line_field(fine_grating, dxf, [z], lam)[0]
        bottom.plot(xf[self_f] * um, u[self_f] + offset, lw=2.5, color=T4_COLOUR, alpha=.8,
                    label="T4" if offset == 0 else None)
        bottom.plot(xf[self_f] * um, (1 + f["contrast"] * np.cos(2 * math.pi * (xf[self_f] - shift) / period)) ** 2
                    + offset, ls="--", lw=1.2, color=EXACT_COLOUR, label="exact (shifted) grating" if offset == 0 else None)
        bottom.text(xf[self_f][0] * um, offset + 2.35, f"at {label}", color=TEXT2, fontsize=8)
    bottom.set_title(f"Self-images (dashed: exact); max error {max(f['error']):.1e}", loc="left")
    bottom.set_xlabel("x (µm)"); bottom.set_ylabel("I (z_T/2 raised by 2.5)")
    bottom.legend(frameon=False, labelcolor=TEXT, loc="center right")


def _draw_gaussian(top, bottom):
    f = FIELDS["gaussian"]; lam, w0 = f["lam"], f["w0"]; zr = math.pi * w0 * w0 / lam; um = 1e6
    n, dx = 256, 1e-6; x, y = grid(n, dx)
    u0 = np.exp(-(x * x + y * y) / w0 ** 2)
    zs = np.linspace(0, 2 * zr, 90); tr = tracer([lam])
    beam = np.stack([np.abs(propagate(u0, dx, z, [lam], tr=tr)[0, n // 2]) ** 2 if z > 0 else np.abs(u0[n // 2]) ** 2
                     for z in zs])
    _image(top, np.sqrt(beam.T), [0, 2, -n // 2 * dx * um, n // 2 * dx * um], f"Gaussian beam, w0 = {w0 * um:g} µm",
           "z / z_R", "x (µm)")
    top.set_ylim(-5 * w0 * um, 5 * w0 * um)
    zz = np.linspace(0, 2, 100)
    for s in (1, -1):
        top.plot(zz, s * w0 * np.sqrt(1 + zz ** 2) * um, color=EXACT_COLOUR, lw=1.2, ls="--")
    bottom.plot(zz, w0 * np.sqrt(1 + zz ** 2) * um, color=EXACT_COLOUR, label="exact w(z)")
    bottom.errorbar(f["q"], f["w"] * um, yerr=3 * f["se"] * um, fmt="o", color=T4_COLOUR, ms=5,
                    label="T4 second moment (rows)")
    bottom.set_title("Beam radius", loc="left"); bottom.set_xlabel("z / z_R"); bottom.set_ylabel("w (µm)")
    bottom.legend(frameon=False, labelcolor=TEXT)


def _draw_double_slit(top, bottom):
    f = FIELDS["double_slit"]; lam, width, sep, z = f["lam"], f["width"], f["sep"], f["z"]; um = 1e6
    n, dx = 32768, 0.25e-6; c = (np.arange(n) - n // 2) * dx
    sub = (np.arange(8) + .5) / 8 - .5
    line = np.mean([(np.abs(np.abs(c + s * dx) - sep / 2) < width / 2) for s in sub], 0)
    zs = np.linspace(0, z, 140)
    fan = _line_field(line, dx, zs, lam)
    crop = np.abs(c) <= 110e-6
    _image(top, np.sqrt(fan[:, crop].T), [0, z * um, -110, 110], f"Double slit, {sep * um:g} µm apart (display grid)",
           "z (µm)", "x (µm)")
    xs = np.arange(-110e-6, 110e-6, 0.25e-6)
    q = int(math.ceil(width / (lam / 40))); ax_ = (np.arange(q) + .5) / q * width - width / 2
    ref = np.abs(rs_quadrature_2d(xs, np.concatenate([ax_ - sep / 2, ax_ + sep / 2]), np.full(2 * q, width / q), z,
                                  lam)) ** 2
    bottom.plot(xs * um, ref / ref.max(), color=EXACT_COLOUR, label="exact 2D Rayleigh-Sommerfeld")
    bottom.plot(f["x"] * um, f["I"] / f["I"].max(), color=T4_COLOUR, lw=1.2, ls=(0, (4, 2)), label="T4 (refined grid)")
    for m in f["maxima"]:
        bottom.axvline(m * um, color=T4_COLOUR, lw=.6, alpha=.5)
    bottom.set_title(f"Fringes at z = {z * um:g} µm", loc="left"); bottom.set_xlabel("x (µm)")
    bottom.set_ylabel("I / Imax"); bottom.legend(frameon=False, labelcolor=TEXT, loc="upper right")


def _draw_airy(top, bottom):
    f = FIELDS["airy"]; um = 1e6; hw = f["half_width"] * um
    top.imshow(np.log10(np.maximum(f["image"], 1e-4)), origin="lower", extent=[-hw, hw, -hw, hw], cmap=_field_map(),
               interpolation="bilinear")
    top.set_title(f"Airy pattern, material aperture r = {f['radius'] * um:g} µm", loc="left")
    top.set_xlabel("x (µm)"); top.set_ylabel("y (µm)"); top.grid(False)
    th = np.linspace(0, 2 * math.pi, 200)
    top.plot(f["dark_exact"] * um * np.cos(th), f["dark_exact"] * um * np.sin(th), color=EXACT_COLOUR, lw=1, ls="--")
    top.text(0, -.86 * hw, "dashed: exact first dark ring", color=EXACT_COLOUR, fontsize=8, ha="center")
    bottom.semilogy(f["r_exact"] * um, f["exact"], color=EXACT_COLOUR, label="exact Rayleigh-Sommerfeld")
    bottom.semilogy(f["r"] * um, f["profile"], color=T4_COLOUR, lw=1.2, ls=(0, (4, 2)), label="T4 + material aperture")
    bottom.set_ylim(1e-4, 1.5)
    bottom.set_title(f"Radial profile; dark ring {f['dark'] * um:.3f} vs {f['dark_exact'] * um:.3f} µm", loc="left")
    bottom.set_xlabel("r (µm)"); bottom.set_ylabel("I / I(0)"); bottom.legend(frameon=False, labelcolor=TEXT, loc="lower left")


def _draw_rows(ax, rows, title):
    """Every row as a table line: name, measured, expected, verdict (coloured)."""
    ax.axis("off"); ax.set_title(title, loc="left")
    def short(v):
        v = np.atleast_1d(np.asarray(v, float))
        text = ", ".join(f"{x:.4g}" for x in v[:4])
        return text + (f", ... ({len(v)})" if len(v) > 4 else "")
    for i, row in enumerate(rows):
        yy = 1 - (i + 0.5) / max(len(rows), 1)
        ax.text(0.0, yy, row["name"][:86], fontsize=7.5, color=TEXT2 if row.get("control") is None else TEXT,
                va="center", transform=ax.transAxes)
        ax.text(0.66, yy, short(row["measured"]), fontsize=7.5, va="center", transform=ax.transAxes)
        ax.text(0.83, yy, short(row["expected"]), fontsize=7.5, color=EXACT_COLOUR, va="center", transform=ax.transAxes)
        ax.text(1.0, yy, row["verdict"], fontsize=8, fontweight="bold", ha="right", va="center",
                color=VERDICT_COLOUR.get(row["verdict"], TEXT2), transform=ax.transAxes)

def _draw_bounds(ax, rows, title):
    """One-sided rows (``_upper``) on a log axis of the measured value: the shaded side of each
    limit is failure, and the margin to the limit is printed in decades (negative = inside).  A
    CONTROL row must land in the shaded side.  Bitwise rows (limit 0) are drawn at the 1e-16
    floor and pass only at exactly zero."""
    floor = 1e-16
    names = [row["name"] for row in rows]
    vals = [max(float(np.max(np.atleast_1d(row["measured"]))), 0.0) for row in rows]
    lims = [float(np.atleast_1d(row["expected"])[0]) for row in rows]
    hi = max([v for v in vals + lims if v > 0] + [1e-6]) * 30
    ax.set_xscale("log"); ax.set_xlim(floor / 3, hi)
    ax.set_ylim(-.6, len(rows) - .4); ax.invert_yaxis()
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([n[:70] for n in names], fontsize=8)
    for i, (row, v, lim) in enumerate(zip(rows, vals, lims)):
        edge = max(lim, floor)
        ax.axhspan(i - .42, i + .42, xmin=0, xmax=1, color=SURFACE, zorder=0)
        ax.fill_betweenx([i - .42, i + .42], edge, hi, color=VERDICT_COLOUR["FAIL"], alpha=.18, lw=0, zorder=1)
        ax.plot([edge, edge], [i - .42, i + .42], color=EXACT_COLOUR, lw=1.2, zorder=2)
        shown = max(v, floor)
        control = bool(row.get("control"))
        ax.barh(i, shown - floor / 3, left=floor / 3, height=.5, zorder=3,
                color=TEXT2 if control else VERDICT_COLOUR.get(row["verdict"], TEXT2),
                hatch="///" if control else None, edgecolor=SURFACE)
        if lim == 0.0:
            label = "bitwise 0" if v == 0.0 else f"{v:.2g}, not bitwise"
        else:
            label = f"{v:.2g}   margin {math.log10(shown / edge):+.1f} dec"
        if control:
            label += "   (control: caught)" if row["verdict"] == "PASS" else "   (control: NOT caught)"
        ax.text(1.01, i, f"{row['verdict']:<9s} {label}", fontsize=8, ha="left", va="center", zorder=4,
                color=VERDICT_COLOUR.get(row["verdict"], TEXT2), fontweight="bold",
                transform=ax.get_yaxis_transform())
    ax.set_xlabel("measured (log): orange line = limit, shaded = fails; hatched = control, broken on purpose, must land shaded")
    ax.set_title(title, loc="left")


def _draw_painted_iris(tops, bottoms):
    from scipy.ndimage import gaussian_filter
    lim = 0.15
    for top, bottom, (n, f) in zip(tops, bottoms, sorted(FIELDS["painted_iris"]["blades"].items(), reverse=True)):
        lim = f["image_lim"]
        H = gaussian_filter(f["image"], 1.2)
        top.imshow(np.log10(H.T / max(H.max(), 1e-300) + 1e-5), origin="lower",
                   extent=[-lim * 1e3, lim * 1e3, -lim * 1e3, lim * 1e3], cmap=_field_map(), vmin=-5, vmax=0,
                   interpolation="nearest")
        top.set_title(f"{n} blades: edge-diffracted far field (log power)", loc="left")
        top.set_xlabel("direction x (mrad, aperture frame)"); top.set_ylabel("direction y (mrad)"); top.grid(False)
        for phi in f["normals"]:
            t = math.radians(phi)
            top.plot([.86 * lim * 1e3 * math.cos(t), lim * 1e3 * math.cos(t)],
                     [.86 * lim * 1e3 * math.sin(t), lim * 1e3 * math.sin(t)], color=EXACT_COLOUR, lw=2)
        top.text(0, -.93 * lim * 1e3, f"orange ticks: the {len(f['normals'])} edge normals", color=EXACT_COLOUR,
                 ha="center", fontsize=8)
        hist = np.asarray(f["hist"]); bins = np.arange(len(hist)) * 360 / len(hist) + 180 / len(hist)
        bottom.bar(bins, hist / max(hist.max(), 1e-300), width=360 / len(hist) * .8, color=T4_COLOUR)
        for phi in f["normals"]:
            bottom.axvline(phi, color=EXACT_COLOUR, lw=1, ls="--")
        bottom.set_xlim(0, 360); bottom.set_xticks(range(0, 361, 60))
        bottom.set_title("Diffracted power by azimuth (dashed: edge normals)", loc="left")
        bottom.set_xlabel("azimuth (deg)"); bottom.set_ylabel("power / max")


def _draw_knife_edge(top, bottom):
    f = FIELDS["knife_edge"]; um = 1e6
    x, I = f["x"] * um, f["I"]
    top.fill_between([-60, 0], [0, 0], [1, 1], color=GRIDLINE)
    top.plot(x, I, color=T4_COLOUR, lw=1.5)
    top.set_xlim(-60, 60); top.set_title("Knife edge: blade x < 0, lit x > 0", loc="left")
    top.set_xlabel("x (µm)"); top.set_ylabel("I / I0")
    bottom.plot(f["x_ref"] * um, f["ref"], color=EXACT_COLOUR, label="exact 2D Rayleigh-Sommerfeld")
    sel = (x >= f["x_ref"][0] * um) & (x <= f["x_ref"][-1] * um)
    bottom.plot(x[sel], I[sel], color=T4_COLOUR, lw=1.2, ls=(0, (4, 2)), label="T4 (refined grid)")
    bottom.axhline(.25, color=TEXT2, lw=.8, ls=":"); bottom.axvline(0, color=TEXT2, lw=.8, ls=":")
    bottom.set_title("Edge fringes: 0.25 I0 at the shadow line", loc="left"); bottom.set_xlabel("x (µm)")
    bottom.set_ylabel("I / I0"); bottom.legend(frameon=False, labelcolor=TEXT, loc="lower right")


def _draw_poisson_spot(top, bottom):
    f = FIELDS["poisson_spot"]; a = f["a"]; um = 1e6; lam = 550e-9
    n, dx = 1024, 0.25e-6
    disk = 1.0 - area_mask(lambda X, Y: np.hypot(X, Y) < a, n, dx)
    zs = np.linspace(1e-6, 1.05 * f["z"].max(), 80); tr = tracer([lam])
    xz = np.stack([np.abs(propagate(disk, dx, z, [lam], tr=tr)[0, n // 2]) ** 2 for z in zs])
    sel = np.abs((np.arange(n) - n // 2) * dx) <= 3 * a
    _image(top, np.sqrt(xz[:, sel].T), [0, zs[-1] * um, -3 * a * um, 3 * a * um],
           f"Opaque disk r = {a * um:g} µm: the bright Poisson spot on axis", "z (µm)", "x (µm)")
    zc = np.linspace(1e-6, 1.05 * f["z"].max(), 300)
    bottom.plot(zc * um, zc ** 2 / (zc ** 2 + a ** 2), color=EXACT_COLOUR, label="exact z² / (z² + a²)")
    bottom.plot(f["z"] * um, f["t4"], "o", color=T4_COLOUR, ms=6, label="T4 (rows)")
    bottom.set_title("On-axis intensity behind the disk", loc="left"); bottom.set_xlabel("z (µm)")
    bottom.set_ylabel("I / I0"); bottom.legend(frameon=False, labelcolor=TEXT, loc="lower right")


def _draw_phase_grating(top, bottom):
    f = FIELDS["phase_grating"]; um = 1e6; x = f["x"]; sel = np.abs(x) <= 2 * f["period"]
    _image(top, f["carpet"][:, sel].T, [0, f["zt"] * um, x[sel][0] * um, x[sel][-1] * um],
           "Phase grating carpet: a pure phase object becomes intensity", "z (µm)", "x (µm)")
    for frac in (.25, .5, 1):
        top.axvline(frac * f["zt"] * um, color=EXACT_COLOUR, lw=1, ls="--")
    i = int(round(.25 * (len(f["carpet"]) - 1)))
    bottom.plot(x[sel] * um, f["carpet"][0, sel], color=TEXT2, lw=1, label="z = 0 (uniform)")
    bottom.plot(x[sel] * um, f["carpet"][i, sel], color=T4_COLOUR, label="T4 near z_T/4")
    bottom.set_title("Intensity appears from phase alone", loc="left"); bottom.set_xlabel("x (µm)")
    bottom.set_ylabel("I"); bottom.legend(frameon=False, labelcolor=TEXT)


def _draw_z_sweep(top, bottom):
    f = FIELDS["z_sweep"]; um = 1e6
    top.semilogx(f["z"] * um, f["exact"], color=EXACT_COLOUR, label="exact Rayleigh-Sommerfeld")
    top.semilogx(f["z"] * um, f["t4"], ".", color=T4_COLOUR, ms=4, label="T4")
    top.set_title(f"On-axis intensity, hole r = {f['a'] * um:g} µm, 1 µm to {f['z'].max() * 1e3:g} mm", loc="left")
    top.set_xlabel("z (µm)"); top.set_ylabel("I / I0"); top.legend(frameon=False, labelcolor=TEXT)
    bottom.semilogx(f["z"] * um, f["t4"] - f["exact"], color=T4_COLOUR, alpha=.45, label="T4 - exact, pitch h/2")
    bottom.semilogx(f["z"] * um, f["corrected"], color=T4_COLOUR, label="pitch-corrected (Richardson)")
    bottom.axvline(f["z_resolved"] * um, color=TEXT, lw=.6, ls=":")
    bottom.legend(frameon=False, labelcolor=TEXT)
    bottom.set_title("Residual: smooth across z (no regime switch); gated right of the dotted line", loc="left")
    bottom.set_xlabel("z (µm)"); bottom.set_ylabel("ΔI / I0")


def _draw_point_phase(top, bottom):
    f = FIELDS["point_phase"]; um = 1e6
    top.plot(f["r"] * um, np.unwrap(np.angle(f["exact"])), color=EXACT_COLOUR, label="exact Rayleigh-Sommerfeld")
    top.plot(f["r"] * um, np.unwrap(np.angle(f["t4"])), "o", color=T4_COLOUR, ms=4, label="T4")
    top.set_title("Wavefront curvature: phase relative to the axis", loc="left"); top.set_xlabel("r (µm)")
    top.set_ylabel("phase (rad)"); top.legend(frameon=False, labelcolor=TEXT)
    bottom.plot(f["r"] * um, np.angle(f["t4"] * np.conj(f["exact"])) * 1e3, "o-", color=T4_COLOUR, ms=4)
    bottom.axhspan(-1, 1, color=EXACT_COLOUR, alpha=.15)
    bottom.set_title("Phase residual (mrad); band: ±1 mrad tolerance", loc="left"); bottom.set_xlabel("r (µm)")
    bottom.set_ylabel("mrad")


DRAW = {"rs_on_axis": _draw_rs_on_axis, "talbot": _draw_talbot, "gaussian": _draw_gaussian,
        "double_slit": _draw_double_slit, "airy": _draw_airy, "knife_edge": _draw_knife_edge,
        "poisson_spot": _draw_poisson_spot, "phase_grating": _draw_phase_grating, "z_sweep": _draw_z_sweep,
        "point_phase": _draw_point_phase}


def _verdict_line(rows):
    counts = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    return "   ".join(f"{v} {counts[v]}" for v in ("PASS", "PASS-TOL", "INCONCLUSIVE", "FAIL", "INFO") if v in counts)


def picture(key, rows, path):
    """One calibration: what T4 computed (top) and T4 against the exact law (bottom), or, for
    the identities, every row's error against its tolerance.  Draws ``FIELDS[key]``, so run the
    calibration first."""
    plt = _pyplot()
    if key == "painted_iris":
        cols = len(FIELDS[key]["blades"])
        fig, axes = plt.subplots(2, cols, figsize=(6.2 * cols, 11), gridspec_kw=dict(height_ratios=[1.25, 1]),
                                 squeeze=False)
        fig.subplots_adjust(left=.07, right=.97, top=.88, bottom=.06, hspace=.3, wspace=.25)
        _draw_painted_iris(axes[0], axes[1])
        fig.text(.02, .975, "Painted iris: rays in, waves through T4, rays out", fontsize=14, fontweight="bold",
                 va="top")
        fig.text(.02, .935, _verdict_line(rows) + "      Only the blade edges are wave regions; each exit is the "
                 "geometric ray or an edge-diffracted ray (W2).", fontsize=10, color=TEXT2, va="top")
        fig.savefig(path, dpi=120, facecolor=SURFACE)
        plt.close(fig)
        return
    if key in DRAW:
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 9), gridspec_kw=dict(height_ratios=[1.1, 1]))
        fig.subplots_adjust(left=.11, right=.96, top=.88, bottom=.07, hspace=.35)
        DRAW[key](top, bottom)
    elif all(row.get("one_sided") for row in rows):
        fig, ax = plt.subplots(figsize=(15, 1.6 + .42 * len(rows)))
        fig.subplots_adjust(left=.3, right=.7, top=1 - 1.1 / (1.6 + .42 * len(rows)), bottom=.5 / (1.6 + .42 * len(rows)) + .08)
        _draw_bounds(ax, rows, "Bounds: each row against its limit")
    else:
        fig, ax = plt.subplots(figsize=(13, 1.4 + .32 * len(rows)))
        fig.subplots_adjust(left=.02, right=.98, top=1 - 1.0 / (1.4 + .32 * len(rows)), bottom=.04)
        _draw_rows(ax, rows, "Rows: measured (white) against expected (orange)")
    fig.text(.02, .975, f"T4 calibration: {key}", fontsize=14, fontweight="bold", va="top")
    fig.text(.02, .935 if key in DRAW else .8, _verdict_line(rows), fontsize=10, color=TEXT2, va="top")
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)


def undecided(rows_by_key):
    """Every row that is not a clean PASS or INFO, as words: PASS-TOL (within the tolerance with
    no error bar), INCONCLUSIVE (could not decide) and FAIL, each with its worst residual
    |measured - expected| (or the measured value of a one-sided bound), limit and error bar.
    These are the rows most likely to hide a defect, so they are named, not counted."""
    lines = []
    for key, rows in rows_by_key.items():
        for row in rows:
            if row["verdict"] not in ("PASS-TOL", "INCONCLUSIVE", "FAIL") or row.get("control"):
                continue
            m = np.atleast_1d(np.asarray(row["measured"], float))
            e = np.atleast_1d(np.asarray(row["expected"], float))
            se = np.atleast_1d(np.asarray(row["se"], float))
            if row.get("one_sided"):
                what = f"measured {np.max(m):.3g} <= {e[0]:.3g}"
            else:
                d = np.abs(m - e) if m.shape == e.shape else np.abs(m - e[0])
                i = int(np.argmax(d))
                tol = row["tolerance"]
                what = (f"|m - e| {d[i]:.3g} (m {m[i]:.6g}, e {e[min(i, len(e) - 1)]:.6g}), tol {tol:g}"
                        + ("" if not np.isfinite(se).any() else f", se {np.nanmax(se):.3g}")
                        + ("" if not row.get("samples_factor") else f", samples factor {row['samples_factor']:g}"))
            lines.append(f"{row['verdict']:<12s} {key}: {row['name']}: {what}")
    return lines


def overview(rows_by_key, path):
    """All drawn calibrations side by side: fields (top), T4 against exact laws (bottom)."""
    keys = [k for k in ("talbot", "gaussian", "rs_on_axis", "double_slit", "airy") if k in rows_by_key and k in FIELDS]
    if not keys:
        return
    plt = _pyplot()
    fig = plt.figure(figsize=(4.4 * len(keys), 9.2))
    gs = fig.add_gridspec(2, len(keys), height_ratios=[1.15, 1], hspace=.42, wspace=.3, left=.05, right=.985,
                          top=.86, bottom=.07)
    for col, key in enumerate(keys):
        DRAW[key](fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col]))
    rows = [row for rs in rows_by_key.values() for row in rs]
    fig.text(.05, .955, "Native T4 wave solver against exact optics", fontsize=17, fontweight="bold")
    fig.text(.05, .918, "Exact angular spectrum (csrc/kernels/wave_t4.cpp).  Top: fields T4 computed.  "
             "Bottom: T4 (blue) against laws that do not come from T4 (orange).", fontsize=10, color=TEXT2)
    fig.text(.985, .955, _verdict_line(rows), fontsize=10, ha="right", color=TEXT2)
    if STAMP:
        fig.text(.985, .918, f"native {STAMP['native_sha256'][:12]}, built {STAMP['native_built']}"
                 + ("  (SOURCES NEWER THAN BINARY)" if STAMP["sources_newer_than_binary"] else ""),
                 fontsize=9, ha="right", color=TEXT2)
    named = undecided(rows_by_key)
    if named:
        fig.text(.05, .012, "Not a clean PASS:  " + "   |   ".join(named[:6]) + ("   ..." if len(named) > 6 else ""),
                 fontsize=7, color=TEXT2, wrap=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
