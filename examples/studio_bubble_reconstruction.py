"""Compare native bubbly-marble rays with a held-out point-model reconstruction.

The model trains on a separate, coarser native scan of the same Studio bubble
layout. The direct image reads the fine native run; the reconstructed image
queries BoundaryPointKernel at those held-out entrances. Both sample one
identical calibration target behind the marble at 550 nm. Unsupported model
sites are displayed in violet, never silently filled with direct glass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camera_designer.studio_boundary_point_lookup import (
    build_boundary_point_record, load_boundary_point_record)
from examples.studio_bubble_distortion import (
    C, EYE_Z_M, RECEIVER_Z_M, WAVELENGTH_NM, entrance_grid, scan,
    strongest_forward, studio_bubbles)


def angle_training(side: int) -> tuple[np.ndarray, np.ndarray]:
    base, _ = entrance_grid(side)
    angles = np.array([[x, y, 1.] for x in (-.08, 0., .08)
                       for y in (-.08, 0., .08)], np.float64)
    angles /= np.linalg.norm(angles, axis=1, keepdims=True)
    return np.repeat(base, len(angles), axis=0), np.tile(angles, (len(base), 1))


def projected_model(kernel, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    frequency = C / (WAVELENGTH_NM * 1e-9)
    destination = np.full((len(origins), 2), np.nan)
    power = np.zeros(len(origins))
    branches = 0
    for start in range(0, len(origins), 1024):
        batch = origins[start:start + 1024]
        result = kernel.map_camera_rays(
            batch, np.repeat([[0., 0., 1.]], len(batch), axis=0),
            np.full(len(batch), frequency))
        branches += int(result["offsets"][-1])
        for i in range(len(batch)):
            first, last = result["offsets"][i:i + 2]
            for edge in range(first, last):
                point = result["exit_point_local_m"][edge]
                direction = result["exit_direction_local"][edge]
                if point[2] <= 0 or direction[2] <= .01:
                    continue
                t = (RECEIVER_Z_M - point[2]) / direction[2]
                if t <= 0:
                    continue
                weight = abs(result["complex_transfer"][edge] *
                             result["sample_weight"][edge]) ** 2
                if weight > power[start + i]:
                    destination[start + i] = point[:2] + t * direction[:2]
                    power[start + i] = weight
    return destination, power, branches


def target() -> np.ndarray:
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
    draw.text((512, 512), "MARBLE", anchor="mm", font=font, fill="#182f49",
              stroke_width=1, stroke_fill="#182f49")
    draw.line((512, 0, 512, 1024), fill="#b26838", width=4)
    draw.line((0, 512, 1024, 512), fill="#b26838", width=4)
    return np.asarray(image)


def sample(chart: np.ndarray, xy: np.ndarray) -> np.ndarray:
    # A physical 80 mm wide target plane at RECEIVER_Z_M.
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


def render(image: Path, origins: np.ndarray, indices: np.ndarray, side: int,
           exact: np.ndarray, predicted: np.ndarray) -> dict:
    chart = target()
    # The plane outside the marble is viewed without refraction; the shell
    # silhouette itself is defined by exactly the native entrance grid.
    y, x = np.mgrid[:side, :side]
    plain_xy = np.column_stack((.01*(2*(x.ravel()+.5)/side-1),
                                .01*(2*(y.ravel()+.5)/side-1)))
    outside = sample(chart, plain_xy).reshape(side, side, 3)
    native_image = outside.copy()
    model_image = outside.copy()
    exact_pixels = sample(chart, exact)
    model_pixels = sample(chart, predicted)
    native_image.reshape(-1, 3)[indices] = exact_pixels
    model_image.reshape(-1, 3)[indices] = model_pixels
    unsupported = ~np.isfinite(predicted).all(axis=1)
    model_image.reshape(-1, 3)[indices[unsupported]] = [165, 65, 195]
    both = np.isfinite(exact).all(axis=1) & ~unsupported
    error = np.full(side*side, np.nan)
    error[indices[both]] = np.linalg.norm(predicted[both]-exact[both], axis=1)*1000
    error = error.reshape(side, side)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), layout="constrained")
    for ax, pixels, title in ((axes[0], native_image, "Original: native bubbly marble"),
                              (axes[1], model_image, "Rebuilt: recorded point transform")):
        ax.imshow(pixels, origin="upper")
        ax.set(title=title, xlabel="Ray entrance across marble", ylabel="")
        ax.set_xticks([]); ax.set_yticks([])
    axes[2].set_facecolor("#232b36")
    artist = axes[2].imshow(np.ma.masked_invalid(error), origin="upper",
                            cmap="magma", vmin=0, vmax=40, interpolation="nearest")
    axes[2].set(title="Exit position error at target plane", xlabel="Same rays, held-out scan")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    fig.colorbar(artist, ax=axes[2], label="mm (clipped at 40)", shrink=.75, extend="max")
    fig.suptitle("550 nm native glass + Studio air cavities · same camera and 80 mm calibration target\n"
                 "The model trains on a separate coarse scan. Violet = no supported transform.", fontsize=12)
    image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image, dpi=170)
    plt.close(fig)
    errors = error[np.isfinite(error)]
    return {"image": str(image), "exact_forward_roots": int(np.isfinite(exact).all(axis=1).sum()),
            "model_supported_roots": int((~unsupported).sum()),
            "paired_roots": int(both.sum()),
            "median_target_error_mm": float(np.median(errors)),
            "p90_target_error_mm": float(np.percentile(errors, 90))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio_bubble_module", type=Path)
    parser.add_argument("native_run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--train-side", type=int, default=32)
    parser.add_argument("--test-side", type=int, default=128)
    parser.add_argument("--bubble-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    bubbles = studio_bubbles(args.studio_bubble_module, args.bubble_count, args.seed)
    training_origins, training_directions = angle_training(args.train_side)
    train_run = scan(args.out / "training", training_origins, bubbles,
                     directions=training_directions, max_bounces=16)
    record = build_boundary_point_record(
        [train_run], point_width_m=.0008, direction_width_rad=.08,
        relative_frequency_width=.01, neighbors=32, support_radius=2.5)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "point-model.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    kernel = load_boundary_point_record(record, [train_run])
    origins, indices = entrance_grid(args.test_side)
    exact, _, exact_edges = strongest_forward(args.native_run, len(origins))
    predicted, _, model_edges = projected_model(kernel, origins)
    result = render(args.image, origins, indices, args.test_side, exact, predicted)
    result.update({"train_run": str(train_run), "native_run": str(args.native_run),
                   "training_roots": len(training_origins), "held_out_roots": len(origins),
                   "exact_edges": exact_edges, "model_projected_edges": model_edges,
                   "wavelength_nm": WAVELENGTH_NM,
                   "fit_probe": record["differential_probe"]})
    (args.out / "reconstruction-receipt.json").write_text(json.dumps(result, indent=2),
                                                             encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
