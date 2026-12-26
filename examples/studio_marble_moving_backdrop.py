"""Animate a new card sliding behind a fixed native-ray marble and exit network.

The native archive and learned exits are fixed for every frame. Only the card
translation changes, and both render paths sample that same moving card at
their respective exit-ray intersections with its plane. This is a direct
temporal reprojection check, not a video texture trained into the network.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from examples.studio_bubble_distortion import entrance_grid
from examples.studio_bubble_exit_network import features, run_in
from examples.studio_marble_unseen_scenes import decode, dominant_exits
from examples.studio_marble_view_bake import surface_light
from examples.studio_lens_angle_network import network_predict
from examples.studio_transport_target import sample


def font(size):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)
    except OSError:
        return ImageFont.load_default()


def moving_card():
    """An 80 mm marked plane, distinct from every earlier calibration chart."""
    side = 1024
    image = Image.new("RGB", (side, side), "#1d3550")
    draw = ImageDraw.Draw(image)
    colors = ("#e6a352", "#87d0c0", "#c96569", "#b8a5d9", "#f1cf74")
    for i in range(-1, 18):
        x0 = i * 96
        draw.rectangle((x0, 0, x0 + 58, side), fill=colors[i % len(colors)])
        draw.line((x0, 0, x0, side), fill="#f6f3df", width=6)
        draw.text((x0 + 28, side // 2), str(i % 10), anchor="mm",
                  font=font(70), fill="#172b41")
    draw.line((0, 190, side, 190), fill="#f9f8f0", width=18)
    draw.line((0, 850, side, 850), fill="#f9f8f0", width=18)
    return np.asarray(image)


def slide_sample(card, point, direction, shift_m):
    plane_z = .065
    t = (plane_z - point[:, 2]) / direction[:, 2]
    xy = point[:, :2] + t[:, None] * direction[:, :2]
    xy[:, 0] -= shift_m
    return sample(card, xy).astype(np.float64)


def marble_frame(card, origins, indices, point, direction, side, shift_m):
    row, col = np.mgrid[:side, :side]
    view_xy = np.column_stack((.01 * (2 * (col.ravel() + .5) / side - 1),
                               .01 * (2 * (row.ravel() + .5) / side - 1)))
    eye = np.column_stack((view_xy, np.full(len(view_xy), -.03)))
    forward = np.tile([0., 0., 1.], (len(eye), 1))
    canvas = slide_sample(card, eye, forward, shift_m)
    valid = np.isfinite(point).all(axis=1) & np.isfinite(direction).all(axis=1)
    transmitted = np.zeros((len(origins), 3))
    transmitted[valid] = slide_sample(card, point[valid], direction[valid], shift_m)
    fresnel, reflection = surface_light(origins)
    glass = (1 - fresnel[:, None]) * transmitted + fresnel[:, None] * reflection
    glass[~valid] = reflection[~valid]
    canvas[indices] = np.clip(glass, 0, 255)
    return Image.fromarray(np.clip(canvas.reshape(side, side, 3), 0, 255).astype(np.uint8), "RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("animation", type=Path)
    parser.add_argument("--frames", type=int, default=48)
    args = parser.parse_args()
    start = time.perf_counter()
    run = run_in(args.archive_root / "bubble-distortion-128" / "bubbly")
    origins, indices = entrance_grid(128)
    exact_point, exact_direction, _, edges = dominant_exits(run, len(origins))
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    network = torch.nn.Sequential(
        torch.nn.Linear(4, 192), torch.nn.SiLU(),
        torch.nn.Linear(192, 192), torch.nn.SiLU(),
        torch.nn.Linear(192, 192), torch.nn.SiLU(),
        torch.nn.Linear(192, 6))
    network.load_state_dict(saved["state_dict"])
    query = features(origins, np.tile([0., 0., 1.], (len(origins), 1)))
    prediction, _ = network_predict(network, query)
    learned_point, learned_direction = decode(prediction)
    card = moving_card()
    size, gap, header = 512, 14, 64
    frames = []
    for shift in np.linspace(-.023, .023, args.frames):
        exact = marble_frame(card, origins, indices, exact_point, exact_direction,
                             128, float(shift))
        learned = marble_frame(card, origins, indices, learned_point, learned_direction,
                               128, float(shift))
        picture = Image.new("RGB", (2 * size + gap, size + header), "#e8e8e2")
        picture.paste(exact.resize((size, size), Image.Resampling.NEAREST), (0, header))
        picture.paste(learned.resize((size, size), Image.Resampling.NEAREST),
                      (size + gap, header))
        draw = ImageDraw.Draw(picture)
        draw.text((10, 7), "Native rays", fill="#173047", font=font(22))
        draw.text((size + gap + 10, 7), "Network exits", fill="#173047", font=font(22))
        draw.text((10, 35), f"Fixed marble  |  new marked card moving right  |  {shift * 1000:+.1f} mm",
                  fill="#26445b", font=font(17))
        frames.append(picture)
    args.animation.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.animation, save_all=True, append_images=frames[1:],
                   duration=55, loop=0, optimize=True)
    still = args.animation.with_suffix(".png")
    frames[len(frames) // 2].save(still)
    receipt = {"schema": "marble-moving-unseen-backdrop-v1",
               "native_run": str(run), "native_edges": edges,
               "network_checkpoint": str(args.checkpoint),
               "card": "new marked 80 mm plane at z=65 mm",
               "card_shift_mm": [-23., 23.], "frames": len(frames),
               "animation": str(args.animation), "still": str(still),
               "seconds_to_bake": time.perf_counter() - start,
               "limits": ["one fixed 550 nm camera view", "one strongest forward exit",
                          "analytic front reflection", "network misses bubble details"]}
    args.animation.with_suffix(".json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
