"""Learn a bounded display-plane stand-in from archived native bubbly-marble rays.

The nine recorded incident directions are real native T5 runs, not synthesized
views. The center direction has an independent fine native run for evaluation.
The animation steps through the recorded directions; it does not claim a live
Studio shader or full multi-exit coherent transport.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from examples.studio_bubble_distortion import (
    GLASS_RADIUS_M, entrance_grid, strongest_forward)
from examples.studio_bubble_reconstruction import angle_training
from examples.studio_lens_angle_network import train_network, network_predict
from examples.studio_transport_target import sample, target


def run_in(folder):
    manifests = glob.glob(str(folder / "**" / "manifest.json"), recursive=True)
    if len(manifests) != 1:
        raise ValueError(f"Expected one native run in {folder}; got {len(manifests)}")
    return Path(manifests[0]).parent


def features(origins, directions):
    return np.column_stack((origins[:, :2] / GLASS_RADIUS_M,
                            directions[:, :2] / .08)).astype(np.float32)


def encode(xy):
    return (5 * np.arcsinh(xy / .02)).astype(np.float32)


def decode(encoded):
    return .02 * np.sinh(np.clip(encoded / 5, -5., 5.))


def ray_image(xy, indices, side, chart):
    y, x = np.mgrid[:side, :side]
    base = np.column_stack((.01 * (2 * (x.ravel() + .5) / side - 1),
                            .01 * (2 * (y.ravel() + .5) / side - 1)))
    pixels = sample(chart, base)
    good = np.isfinite(xy).all(axis=1)
    pixels[indices[good]] = sample(chart, xy[good])
    pixels[indices[~good]] = [126, 46, 146]
    return Image.fromarray(pixels.reshape(side, side, 3), "RGB")


def panel(exact, model, exact_indices, model_indices, exact_side, model_side,
          label, chart):
    width = 384
    left = ray_image(exact, exact_indices, exact_side, chart).resize(
        (width, width), Image.Resampling.NEAREST)
    right = ray_image(model, model_indices, model_side, chart).resize(
        (width, width), Image.Resampling.NEAREST)
    image = Image.new("RGB", (width * 2 + 14, width + 52), "#f1eee6")
    image.paste(left, (0, 52)); image.paste(right, (width + 14, 52))
    draw = ImageDraw.Draw(image)
    draw.text((9, 8), label, fill="#192b42")
    draw.text((9, 29), "Native bubbly marble", fill="#192b42")
    draw.text((width + 23, 29), "Small neural stand-in", fill="#192b42")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("animation", type=Path)
    parser.add_argument("--train-seconds", type=float, default=8.)
    args = parser.parse_args()
    beginning = time.perf_counter()
    coarse_run = run_in(args.archive_root / "bubble-recon-128" / "training")
    fine_run = run_in(args.archive_root / "bubble-distortion-128" / "bubbly")
    train_origins, train_directions = angle_training(32)
    train_xy, _, train_edges = strongest_forward(coarse_run, len(train_origins))
    test_origins, fine_indices = entrance_grid(128)
    exact_xy, _, fine_edges = strongest_forward(fine_run, len(test_origins))
    train_x, test_x = features(train_origins, train_directions), features(
        test_origins, np.repeat([[0., 0., 1.]], len(test_origins), axis=0))
    fit = np.isfinite(train_xy).all(axis=1)
    network, learning = train_network(train_x[fit], encode(train_xy[fit]),
                                      args.train_seconds, 7)
    model_encoded, query_seconds = network_predict(network, test_x)
    model_xy = decode(model_encoded)
    valid = np.isfinite(exact_xy).all(axis=1)
    inside = valid & np.all(np.abs(exact_xy) < .04, axis=1)
    delta_mm = np.linalg.norm((model_xy[inside] - exact_xy[inside]) * 1000, axis=1)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "bubble-network.pt"
    torch.save({"state_dict": network.cpu().state_dict(),
                "architecture": [4, 192, 192, 192, 2],
                "input": "marble entrance XY / 10mm; incident direction XY / .08",
                "output": "5 * asinh(target-plane XY / 20mm)",
                "network_output_scale": 5., "wavelength_nm": 550.}, checkpoint)
    chart = target("MARBLE")
    args.image.parent.mkdir(parents=True, exist_ok=True)
    still = panel(exact_xy, model_xy, fine_indices, fine_indices, 128, 128,
                  "Held-out center view, independent 128 x 128 native scan", chart)
    still.save(args.image)
    base, coarse_indices = entrance_grid(32)
    directions = [(-.08, -.08), (0., -.08), (.08, -.08),
                  (.08, 0.), (.08, .08), (0., .08),
                  (-.08, .08), (-.08, 0.), (0., 0.)]
    model_origins, model_indices = entrance_grid(97)
    frames = []
    # Training archive order: each entrance point, then all nine directions.
    coarse = train_xy.reshape(len(base), 9, 2)
    for dx, dy in directions:
        ix = [-.08, 0., .08].index(dx) * 3 + [-.08, 0., .08].index(dy)
        direction = np.array([dx, dy, 1.])
        direction /= np.linalg.norm(direction)
        query = features(model_origins, np.tile(direction, (len(model_origins), 1)))
        prediction, _ = network_predict(network, query)
        frames.append(panel(coarse[:, ix], decode(prediction), coarse_indices,
                            model_indices, 32, 97,
                            f"Recorded incident direction ({dx:+.2f}, {dy:+.2f}, +1)", chart))
    frames += frames[-2:0:-1]
    args.animation.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.animation, save_all=True, append_images=frames[1:],
                   duration=280, loop=0, optimize=True)
    result = {"schema": "native-bubbly-marble-neural-probe-v1",
              "source": "archived native T5 air-cavity marble, 32 Studio bubbles, 550 nm",
              "training_run": str(coarse_run), "heldout_run": str(fine_run),
              "training_roots": len(train_origins), "training_forward": int(fit.sum()),
              "training_native_edges": train_edges,
              "heldout_roots": len(test_origins), "heldout_forward": int(valid.sum()),
              "heldout_native_edges": fine_edges,
              "heldout_on_chart": int(inside.sum()),
              "on_chart_error_mm": {"mean": float(delta_mm.mean()),
                                    "median": float(np.median(delta_mm)),
                                    "p90": float(np.percentile(delta_mm, 90))},
              "model": {**learning, "checkpoint_bytes": checkpoint.stat().st_size,
                        "query_seconds": query_seconds},
              "image": str(args.image), "animation": str(args.animation),
              "animation_frames": len(frames),
              "total_seconds": time.perf_counter() - beginning,
              "limits": ["strongest forward branch only", "fixed target plane",
                         "single wavelength", "animation steps recorded incident directions",
                         "no live Studio Phong integration"]}
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
