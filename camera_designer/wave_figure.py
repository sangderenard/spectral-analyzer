"""The wave-phase figure of a light bake: each T4 window's saved wave seen from above, and what its screen receives.

Colour in the wave is its phase, brightness its strength. Everything comes from fields/<window>.npz: the wave is
marched exactly (angular spectrum), the screen is the Rayleigh-Sommerfeld integral (wave_film).
"""
from __future__ import annotations

import json

import numpy as np

GRID = 2048             # samples across the marched plane
SEEN = 1024             # of them, the middle ones, that cannot have received light from round the grid's edge


def march(record, wave, reach_m, steps):
    """(steps, SEEN) complex: one wave at the window's middle height, across it, evenly from 0 to reach_m. The carrier
    exp(i k z) is taken out. Light steep enough to come back round the grid's edge into the seen part is dropped."""
    field = record.field[wave]
    field = field[int(np.argmax((np.abs(field) ** 2).sum((1, 2))))]
    n, pitch = field.shape[0], record.pitch_m
    at = (GRID - n) // 2
    plane = np.zeros((GRID, GRID), complex)
    plane[at:at + n, at:at + n] = field
    q, k = 2 * np.pi * np.fft.fftfreq(GRID, pitch), 2 * np.pi / float(record.wavelength_m[wave])
    if np.abs(q).max() * np.sqrt(2.) >= k:
        raise ValueError(f"{record.window}: its {pitch * 1e6:.2f} um pitch carries evanescent light")
    spectrum = np.fft.fft2(plane) * np.exp(1j * q * (GRID // 2) * pitch)[:, None]
    slower = np.sqrt(k * k - q[None] ** 2 - q[:, None] ** 2) - k
    room, place = (GRID - SEEN // 2 - n // 2) * pitch, np.arange(GRID)
    onward = np.exp(1j * slower * reach_m / (steps - 1))
    out = []
    for z in np.linspace(0., reach_m, steps):
        kept = np.flatnonzero(np.abs(q) < k * room / np.hypot(room, z))
        if len(kept) < len(q):
            # what is dropped stays dropped, so the plane shrinks with it
            box = np.ix_(kept, kept)
            q, spectrum, onward, place = q[kept], spectrum[box], onward[box], place[kept]
        across = np.zeros(GRID, complex)
        across[place] = spectrum.sum(0) / GRID
        out.append(np.fft.ifft(across)[(GRID - SEEN) // 2:(GRID + SEEN) // 2])
        spectrum *= onward
    return np.array(out)


def screen_distance(bake, record):
    """Metres from a window along its axis to the first surface of the bench beyond it."""
    fixture = json.loads((bake.folder / "job/config.json").read_text(encoding="utf-8"))["fixtures"]
    a, b, c = np.moveaxis(np.asarray(fixture["vertices"], np.float64).reshape(-1, 3, 3), 1, 0)
    edge, other, axis = b - a, c - a, np.asarray(record.axis, np.float64)
    p = np.cross(axis, other)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = 1. / (edge * p).sum(1)
        away = record.center_m - a
        u, turned = (away * p).sum(1) * scale, np.cross(away, edge)
        v, z = turned @ axis * scale, (other * turned).sum(1) * scale
        hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (z > 1e-3)
    if not hit.any():
        raise ValueError(f"Nothing stands beyond the window {record.window}")
    return float(z[hit].min())


def wave_figure(bake, *, reach_m=.03, screen_m=.024):
    """A PIL image: one row a window, its wave over `reach_m` and the `screen_m` wide pattern on its screen."""
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib.colors import hsv_to_rgb
    from scipy.ndimage import zoom
    from camera_designer.beam_diagram import lane_colours
    from camera_designer.light_bake_picture import srgb
    from camera_designer.wave_film import screen_exposure

    records = sorted(bake.wave_fields(), key=lambda r: -float(r.center_m[1]))
    if not records:
        raise ValueError("This bake has no saved wave: its bench has no phase slide, or save_wave_fields() is due")
    font = lambda size: ImageFont.load_default(size)    # noqa: E731
    ink, dim, wide, tall, step = (232, 236, 242), (150, 158, 170), 1900, 440, .25e-3
    x = np.arange(-round(screen_m / step / 2), round(screen_m / step / 2) + 1) * step
    y = np.arange(-5, 6) * step      # a band of the screen at the window's own height
    rows = []
    for record in records:
        wave = int(np.argmax((np.abs(record.field) ** 2).sum((1, 2, 3))))
        beam = march(record, wave, reach_m, 240)
        far = screen_distance(bake, record)
        points = (record.center_m + far * record.axis + x[None, :, None] * record.side + y[:, None, None] * record.up)
        rows.append((record, wave, beam, far, screen_exposure(record, points).sum(0)))
    brightest = max(light.max() for *_, light in rows)
    image = Image.new("RGB", (2560, 170 + 560 * len(rows)), (9, 10, 13))
    pen = ImageDraw.Draw(image)
    pen.text((60, 34), "The wave behind each window, seen from above", font=font(44), fill=ink)
    pen.text((60, 96), "Colour is the phase of the wave, brightness its strength, scaled at each distance. "
             "Simulated. The window is at the left.", font=font(26), fill=dim)
    for i, (record, wave, beam, far, light) in enumerate(rows):
        top = 200 + 560 * i
        half = 190
        part = beam[:, SEEN // 2 - half:SEEN // 2 + half].T
        part = part / np.abs(part).max(0, keepdims=True)
        size = (tall / part.shape[0], wide / part.shape[1])
        # interpolate the complex wave, not its colours
        part = sum(unit * zoom(piece, size, order=1, grid_mode=True, mode="nearest")
                   for unit, piece in ((1., part.real), (1j, part.imag)))
        colour = hsv_to_rgb(np.stack([(np.angle(part) / (2 * np.pi) + .55) % 1., np.full(part.shape, .7),
                                      np.clip(np.abs(part), 0, 1) ** .8], -1))
        image.paste(Image.fromarray((colour * 255).astype(np.uint8)), (60, top))
        nm = float(record.wavelength_m[wave]) * 1e9
        pen.text((60, top - 44), f"{record.window}, {nm:.0f} nm", font=font(30), fill=ink)
        pen.text((60, top + tall + 8), "0 mm", font=font(22), fill=dim)
        pen.text((60 + wide - 90, top + tall + 8), f"{reach_m * 1e3:.0f} mm", font=font(22), fill=dim)
        band = zoom(light, (tall / light.shape[0], 420 / light.shape[1]), order=3, grid_mode=True, mode="nearest")
        band = np.clip(band / brightest, 0., 1.) ** .7
        lit = srgb(band[..., None] * lane_colours([nm * 1e-3])[0] * .95)
        image.paste(Image.fromarray((lit * 255).astype(np.uint8)), (2060, top))
        pen.text((2060, top - 44), f"On the screen, {far * 100:.0f} cm away", font=font(30), fill=ink)
        pen.text((2060, top + tall + 8), f"{screen_m * 1e3:.0f} mm wide", font=font(22), fill=dim)
    return image
