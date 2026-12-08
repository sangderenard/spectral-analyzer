"""Bake a readable marble view from archived native bubble transport.

Each disk pixel starts as a native entrance ray. Its strongest forward exit
selects a point on a colored studio card 40 mm behind the sphere. A comparison
uses the saved neural prediction for the same entrance rays. The outer surface
uses the sphere normal and Schlick Fresnel against two front-side softboxes.
That surface reflection is analytic display lighting, not a native reflected
branch. The output is one view-dependent image, not a complete 3D material.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from examples.studio_bubble_distortion import entrance_grid, strongest_forward
from examples.studio_bubble_exit_network import decode, features, run_in
from examples.studio_lens_angle_network import network_predict
from examples.studio_transport_target import sample


def font(size):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)
    except OSError:
        return ImageFont.load_default()


def studio_card():
    """Physical 80 mm square card behind the marble, authored as scene ink."""
    size = 1400
    image = Image.new("RGB", (size, size))
    pixels = np.asarray(image).copy()
    y, x = np.mgrid[:size, :size]
    pixels[..., 0] = np.clip(22 + 24 * x / size + 7 * y / size, 0, 255)
    pixels[..., 1] = np.clip(42 + 40 * x / size + 13 * y / size, 0, 255)
    pixels[..., 2] = np.clip(65 + 38 * x / size, 0, 255)
    image = Image.fromarray(pixels, "RGB")
    draw = ImageDraw.Draw(image)
    # A colorful, detailed studio card makes angular refraction plainly visible.
    draw.rounded_rectangle((60, 50, 1340, 1350), 80, outline="#b7ced5", width=10)
    for x in (260, 450, 640, 830, 1020, 1210):
        draw.rectangle((x, 0, x + 32, size), fill="#f1a85d")
        draw.rectangle((x + 45, 0, x + 60, size), fill="#76d6c5")
    draw.ellipse((420, 330, 1050, 960), fill="#203c55", outline="#ffffff", width=18)
    draw.ellipse((540, 450, 930, 840), fill="#e2915a", outline="#ffe6b9", width=13)
    draw.text((700, 680), "LENS", anchor="mm", font=font(125), fill="#172d43")
    draw.text((700, 1040), "GLASS  •  AIR", anchor="mm", font=font(88),
              fill="#e6f3f0", stroke_width=2, stroke_fill="#1d5261")
    for y in (170, 1130):
        draw.line((0, y, size, y), fill="#f5f8f5", width=15)
    return np.asarray(image)


def surface_light(origins):
    """Fresnel and two geometric softbox reflections on the 10 mm sphere."""
    xy = origins[:, :2] / .01
    rr = np.sum(xy * xy, axis=1)
    nz = -np.sqrt(np.maximum(1 - rr, 0))
    normal = np.column_stack((xy, nz))
    cosi = np.maximum(-nz, 0)
    fresnel = .04 + .96 * (1 - cosi) ** 5
    incident = np.array([0., 0., 1.])
    reflected = incident - 2 * np.sum(normal * incident, axis=1)[:, None] * normal
    result = np.zeros((len(origins), 3), np.float64)
    for position, color, spread in (
        ([-.55, .52, -.66], [220., 245., 255.], .24),
        ([.63, -.28, -.72], [255., 186., 125.], .17)):
        direction = np.asarray(position)
        direction /= np.linalg.norm(direction)
        angle = np.sum(reflected * direction, axis=1)
        spot = np.exp(-((1 - angle) / spread) ** 2)
        result += spot[:, None] * np.asarray(color)
    result += np.column_stack((10 + 35 * (1 - cosi),
                               18 + 42 * (1 - cosi),
                               29 + 53 * (1 - cosi)))
    return fresnel, result


def marble_pixels(scene, origins, indices, xy, side):
    y, x = np.mgrid[:side, :side]
    backdrop_xy = np.column_stack((.01 * (2 * (x.ravel() + .5) / side - 1),
                                   .01 * (2 * (y.ravel() + .5) / side - 1)))
    output = sample(scene, backdrop_xy).astype(np.float64)
    valid = np.isfinite(xy).all(axis=1)
    transmitted = np.full((len(xy), 3), 0., np.float64)
    transmitted[valid] = sample(scene, xy[valid])
    fresnel, reflection = surface_light(origins)
    shell = (1 - fresnel[:, None]) * transmitted + fresnel[:, None] * reflection
    shell[~valid] = reflection[~valid]
    output[indices] = np.clip(shell, 0, 255)
    return Image.fromarray(output.reshape(side, side, 3).astype(np.uint8), "RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = run_in(args.archive_root / "bubble-distortion-128" / "bubbly")
    origins, indices = entrance_grid(128)
    native_xy, _, edges = strongest_forward(run, len(origins))
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    network = torch.nn.Sequential(
        torch.nn.Linear(4, 192), torch.nn.SiLU(),
        torch.nn.Linear(192, 192), torch.nn.SiLU(),
        torch.nn.Linear(192, 192), torch.nn.SiLU(),
        torch.nn.Linear(192, 2))
    network.load_state_dict(saved["state_dict"])
    query = features(origins, np.repeat([[0., 0., 1.]], len(origins), axis=0))
    estimated, _ = network_predict(network, query)
    model_xy = decode(estimated)
    scene = studio_card()
    native = marble_pixels(scene, origins, indices, native_xy, 128)
    learned = marble_pixels(scene, origins, indices, model_xy, 128)
    args.output.mkdir(parents=True, exist_ok=True)
    native_path = args.output / "native-marble-view.png"
    model_path = args.output / "network-marble-view.png"
    card_path = args.output / "studio-card.png"
    native.resize((768, 768), Image.Resampling.NEAREST).save(native_path)
    learned.resize((768, 768), Image.Resampling.NEAREST).save(model_path)
    Image.fromarray(scene, "RGB").save(card_path)
    comparison = Image.new("RGB", (1552, 820), "#efeee9")
    comparison.paste(native.resize((768, 768), Image.Resampling.NEAREST), (0, 52))
    comparison.paste(learned.resize((768, 768), Image.Resampling.NEAREST), (784, 52))
    draw = ImageDraw.Draw(comparison)
    draw.text((15, 15), "Native bubbly-marble transport", fill="#182d43", font=font(25))
    draw.text((799, 15), "Neural stand-in, same card and lighting", fill="#182d43", font=font(25))
    compare_path = args.output / "marble-comparison.png"
    comparison.save(compare_path)
    receipt = {"schema": "studio-native-bubble-marble-view-bake-v1",
               "native_run": str(run), "native_edges": edges,
               "entrance_grid": "128 x 128", "wavelength_nm": 550.,
               "card_plane_m_behind_center": .04,
               "native_forward_roots": int(np.isfinite(native_xy).all(axis=1).sum()),
               "native_image": str(native_path), "network_image": str(model_path),
               "comparison": str(compare_path), "card": str(card_path),
               "surface": "analytic sphere-normal Fresnel + two softbox reflections",
               "limits": ["one fixed view", "strongest forward native branch",
                          "RGB card sampled through 550 nm geometry",
                          "reflection display model is not a traced branch",
                          "network does not yet reproduce fine bubble detail"]}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
