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
"""
from __future__ import annotations

import math

import numpy as np

from .studio_transport_calibrations import _info, _row

C_LIGHT = 299_792_458.0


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


def area_mask(inside, n, dx, oversample=8):
    """Area fraction of each pixel inside a region (anti-aliased hard aperture)."""
    sub = (np.arange(oversample) + 0.5) / oversample - 0.5
    acc = np.zeros((n, n), np.float64)
    x, y = grid(n, dx)
    for sy in sub:
        for sx in sub:
            acc += inside(x + sx * dx, y + sy * dx)
    return acc / oversample ** 2


def propagate(field, dx, dz, wavelengths_m, *, fresh=True, tr=None):
    """One native T4 step of a (bands, h, w) complex field."""
    field = np.asarray(field, np.complex128)
    if field.ndim == 2:
        field = field[None]
    bands, h, w = field.shape
    re = np.ascontiguousarray(field.real, np.float32); im = np.ascontiguousarray(field.imag, np.float32)
    tr = tr if tr is not None else tracer(wavelengths_m)
    tr.t4_angular_spectrum_step(bands, w, h, float(dx), float(abs(dz)), 1 if dz >= 0 else -1,
                                np.asarray(wavelengths_m, np.float64), re, im)
    return re.astype(np.float64) + 1j * im.astype(np.float64)


def refined(measure, n, dx):
    """(value, base value, error bar).  T4's window is periodic and sampled, so both are refined:
    base (n, dx); half the pitch (2n, dx/2); twice the window (2n, dx); both (4n, dx/2).  The
    value is the doubly refined one; the error bar is the larger change made by the last
    refinement along either axis."""
    base = np.asarray(measure(n, dx), float)
    pitch = np.asarray(measure(2 * n, dx / 2), float)
    window = np.asarray(measure(2 * n, dx), float)
    both = np.asarray(measure(4 * n, dx / 2), float)
    return both, base, np.maximum(np.abs(both - pitch), np.abs(both - window))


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
            return [abs(propagate(u0, dx, z, [lam])[0, n // 2, n // 2]) ** 2 for z in subset]
        return measure
    parts = [refined(measure_at(sub), n, dx)
             for sub, n, dx in ((near, 2048, 0.125e-6), (far, 2048, 0.25e-6)) if sub]
    fine = np.concatenate([p[0] for p in parts]); se = np.concatenate([p[2] for p in parts])
    for z, m, s in zip(near + far, fine, se):
        R = math.hypot(z, a)
        exact = 1 + (z / R) ** 2 - 2 * (z / R) * math.cos(k * (R - z))
        rows.append(_row(f"on-axis intensity at z = {z * 1e6:.1f} um (N_F = {a * a / (lam * z):.2f}) "
                         "vs exact Rayleigh-Sommerfeld", m, exact, s, .02, grid_refinement=True))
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
    return [
        _row(f"self-image at the exact Talbot distance {zt * 1e6:.2f} um: max |U - U0| / |U0|", fine[0], 0.0, se[0],
             1e-4, relative=False, grid_refinement=True),
        _row("half-Talbot image = grating shifted half a period: max |U - U0'| / |U0'|", fine[1], 0.0, se[1],
             1e-4, relative=False, grid_refinement=True),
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
    for i, q in enumerate(zs_over_zr):
        z = q * zr; f, s = fine[4 * i:4 * i + 4], se[4 * i:4 * i + 4]
        rows.append(_row(f"z = {q:g} zR: 1/e^2 radius w(z) (um)", 1e6 * f[0], 1e6 * w0 * math.sqrt(1 + q * q), 1e6 * s[0], .005,
                         grid_refinement=True))
        rows.append(_row(f"z = {q:g} zR: on-axis intensity / waist", f[1], 1 / (1 + q * q), s[1], .005,
                         grid_refinement=True))
        rows.append(_row(f"z = {q:g} zR: Gouy phase (rad)", f[2], math.atan(q), s[2], .005, relative=False,
                         grid_refinement=True))
        rows.append(_row(f"z = {q:g} zR: power / waist power", f[3], 1.0, s[3], 1e-5, grid_refinement=True))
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
        return maxima(c, np.abs(u) ** 2)
    # Window 8 mm: the slit pair's periodic images (wide-angle light from 1.5 um slits) are then
    # below the error bar (scan 0.5 -> 131 mm, 2026-12-03); dx = lambda / 2.2 carries every angle.
    fine, base, se = refined(measure, 32768, 0.25e-6)
    rows = []
    for m, f, e, s in zip(orders, fine, expected, se):
        rows.append(_row(f"intensity maximum m = {m} at z = {z * 1e6:.0f} um (um) vs exact 2D Rayleigh-Sommerfeld",
                         1e6 * f, 1e6 * e, 1e6 * s, 1e6 * 0.01 * period, relative=False, grid_refinement=True))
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
        x, y = grid(n, dx); r = np.hypot(x, y)
        # Light only inside the plate (a margin keeps every lit pixel on the plate for either
        # centring convention): the hole in an otherwise opaque infinite screen.
        re = (r < mount - 4e-6).astype(np.float32)[None].copy(); im = np.zeros_like(re)
        tr = tracer([lam])
        tr.t4_apply_aperture_material(1, n, n, dx, aperture.thickness_m, 1, np.asarray([lam]),
                                      aperture.wave_payload(), re, im)
        u = propagate(re + 1j * im, dx, z, [lam], tr=tr)[0]
        # Native centres the plate at (n - 1) / 2; move that centre onto index n // 2 by an exact
        # (band-limited, periodic) half-pixel shift before reading the radial profile.
        k = np.fft.fftfreq(n); KX, KY = np.meshgrid(k, k)
        u = np.fft.ifft2(np.fft.fft2(u) * np.exp(-1j * math.pi * (KX + KY)))
        row = np.abs(u[n // 2, n // 2:]) ** 2; xr = np.arange(len(row)) * dx
        return [dark(xr, row), *(np.interp(q, xr, row) / row[0] for q in (3e-6, 6e-6, 9e-6))]
    # Window 0.5 -> 1 mm (scan 0.26 -> 2 mm, 2026-12-03); the material edge is a pixel-centre
    # occupancy, so the pitch refinement carries its first-order staircase.
    fine, base, se = refined(measure, 2048, 0.25e-6)
    rows = [_row("first dark ring radius (um) vs exact Rayleigh-Sommerfeld", 1e6 * fine[0], 1e6 * expected[0],
                 1e6 * se[0], .01, grid_refinement=True)]
    for q, f, e, s in zip((3, 6, 9), fine[1:], expected[1:], se[1:]):
        rows.append(_row(f"intensity at r = {q} um / centre vs exact Rayleigh-Sommerfeld", f, e, s, .02, grid_refinement=True))
    rows.append(_info(_row("first dark ring radius (um) vs Fraunhofer 1.22 lambda z / D", 1e6 * fine[0],
                           1e6 * 1.22 * lam * z / (2 * radius), 1e6 * se[0], .03)))
    return rows


def invariants(n=256, dx=0.5e-6):
    """Exact identities of a lossless exact propagator on a band-limited field."""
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
        _row("power after 50 um / before (band-limited field)", (np.abs(u1) ** 2).sum() / p0, 1.0, float("nan"), 1e-5),
        _row("forward then backward 50 um: max |U - U0| / max |U0|", np.abs(back - u0).max(), 0.0, float("nan"),
             1e-4, relative=False),
    ]
    stack = np.repeat(u0[None], 8, 0)
    lanes = propagate(stack, dx, 50e-6, lam8)
    single = np.stack([propagate(u0, dx, 50e-6, [l])[0] for l in lam8])
    rows.append(_row("8-lane step vs eight 1-lane steps: max |difference|", np.abs(lanes - single).max(), 0.0,
                     float("nan"), 1e-6, relative=False))
    # Pitch identity: one plan, two pitches, the same distance and wavelength.
    x, y = grid(128, 0.5e-6)
    hole = (np.hypot(x, y) < 4e-6).astype(float)
    fresh = propagate(hole, 0.5e-6, 100e-6, [550e-9])[0]
    shared = tracer([550e-9])
    propagate(hole, 0.25e-6, 100e-6, [550e-9], tr=shared)
    reused = propagate(hole, 0.5e-6, 100e-6, [550e-9], tr=shared)[0]
    rows.append(_row("same plan after a different pitch vs a fresh plan: max |difference| / max |U|",
                     np.abs(reused - fresh).max() / np.abs(fresh).max(), 0.0, float("nan"), 1e-6, relative=False))
    return rows


CALIBRATIONS = {
    "rs_on_axis": rs_on_axis,
    "talbot": talbot,
    "gaussian": gaussian,
    "double_slit": double_slit,
    "airy": airy,
    "invariants": invariants,
}
