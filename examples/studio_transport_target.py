"""Readable 80 mm target-plane ink for optical transport comparisons."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def target(label: str = "MARBLE") -> np.ndarray:
    image = Image.new("RGB", (1024, 1024), "#eee9dc")
    draw = ImageDraw.Draw(image)
    for mm in range(-40, 41, 5):
        pixel = round((mm / 40 + 1) * 512)
        color = "#abb3ba" if mm % 10 == 0 else "#d4d8d8"
        draw.line((pixel, 0, pixel, 1024), fill=color, width=2 if mm % 10 == 0 else 1)
        draw.line((0, pixel, 1024, pixel), fill=color, width=2 if mm % 10 == 0 else 1)
    for radius in (5, 10, 20, 30):
        p = radius / 40 * 512
        draw.ellipse((512-p, 512-p, 512+p, 512+p), outline="#7f909c", width=3)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 150)
    except OSError:
        font = ImageFont.load_default()
    draw.text((512, 512), label, anchor="mm", font=font, fill="#182f49",
              stroke_width=1, stroke_fill="#182f49")
    draw.line((512, 0, 512, 1024), fill="#b26838", width=4)
    draw.line((0, 512, 1024, 512), fill="#b26838", width=4)
    return np.asarray(image)


def sample(chart: np.ndarray, xy: np.ndarray) -> np.ndarray:
    # A physical 80 mm wide target plane whose coordinate origin is its centre.
    u = (xy[:, 0] / .04 + 1) * .5 * (chart.shape[1] - 1)
    v = (1 - xy[:, 1] / .04) * .5 * (chart.shape[0] - 1)
    result = np.full((len(xy), 3), 28, np.uint8)
    valid = (np.isfinite(u) & np.isfinite(v) & (u >= 0) &
             (u < chart.shape[1]-1) & (v >= 0) & (v < chart.shape[0]-1))
    if np.any(valid):
        x0, y0 = np.floor(u[valid]).astype(int), np.floor(v[valid]).astype(int)
        fx, fy = (u[valid]-x0)[:, None], (v[valid]-y0)[:, None]
        a = chart[y0, x0].astype(float)*(1-fx) + chart[y0, x0+1].astype(float)*fx
        b = chart[y0+1, x0].astype(float)*(1-fx) + chart[y0+1, x0+1].astype(float)*fx
        result[valid] = np.clip(a*(1-fy)+b*fy, 0, 255).astype(np.uint8)
    return result
