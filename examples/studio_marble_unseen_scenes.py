"""Train on native marble exits, then render previously unseen 3D scenes.

The neural model sees only entrance ray coordinates and native exit point and
direction. Neither scene color nor the foreground sphere is in its training
data. Exact and predicted exits enter the identical scene intersection code.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from camera_designer.studio_transport_archive import native_boundary_point_edges
from examples.studio_bubble_distortion import entrance_grid
from examples.studio_bubble_reconstruction import angle_training
from examples.studio_bubble_exit_network import features, run_in
from examples.studio_lens_angle_network import network_predict, train_network
from examples.studio_marble_view_bake import surface_light
from examples.studio_transport_target import sample, target


def dominant_exits(run, count):
    point = np.full((count, 3), np.nan)
    direction = np.full((count, 3), np.nan)
    power = np.zeros(count)
    edges = 0
    for edge in native_boundary_point_edges(run):
        edges += 1
        root = int(edge["source_root"])
        p = edge["exit_point_local_m"]
        d = edge["exit_direction_local"]
        if root >= count or p[2] <= 0 or d[2] <= .01:
            continue
        if abs(edge["entrance_amplitude"]) == 0:
            continue
        candidate = abs(edge["exit_amplitude"] / edge["entrance_amplitude"]) ** 2
        if candidate > power[root]:
            point[root], direction[root], power[root] = p, d, candidate
    return point, direction, power, edges


def encode(point, direction):
    return np.column_stack((point * 1000., direction * 10.)).astype(np.float32)


def decode(output):
    point = output[:, :3].astype(np.float64) / 1000.
    direction = output[:, 3:].astype(np.float64) / 10.
    direction[:, 2] = np.maximum(direction[:, 2], .01)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return point, direction


def render_scene(point, direction, scene):
    """Intersect transmitted rays with a wall and an optional foreground orb."""
    wall_z = .06 if scene == "A" else .10
    wall_t = (wall_z - point[:, 2]) / direction[:, 2]
    wall_xy = point[:, :2] + wall_t[:, None] * direction[:, :2]
    wall = sample(target("ROOM A" if scene == "A" else "ROOM B"), wall_xy).astype(float)
    if scene == "A":
        return wall
    center = np.array([-.004, .003, .044])
    radius = .011
    offset = point - center
    b = np.sum(offset * direction, axis=1)
    c = np.sum(offset * offset, axis=1) - radius ** 2
    discriminant = b * b - c
    hit_t = -b - np.sqrt(np.maximum(discriminant, 0.))
    hit = (discriminant >= 0.) & (hit_t > 0.) & (hit_t < wall_t)
    if np.any(hit):
        normal = (point[hit] + hit_t[hit, None] * direction[hit] - center) / radius
        light = np.array([-.4, .55, -.73])
        light /= np.linalg.norm(light)
        diffuse = np.maximum(0., normal @ light)
        wall[hit] = np.column_stack((165. + 80. * diffuse,
                                     43. + 72. * diffuse,
                                     47. + 70. * diffuse))
    return wall


def make_view(origins, indices, point, direction, side, scene):
    y, x = np.mgrid[:side, :side]
    base_xy = np.column_stack((.01 * (2 * (x.ravel() + .5) / side - 1),
                               .01 * (2 * (y.ravel() + .5) / side - 1)))
    outside_p = np.column_stack((base_xy, np.full(len(base_xy), -.03)))
    outside_d = np.tile([0., 0., 1.], (len(base_xy), 1))
    pixels = render_scene(outside_p, outside_d, scene)
    valid = np.isfinite(point).all(axis=1) & np.isfinite(direction).all(axis=1)
    light = np.zeros((len(origins), 3))
    light[valid] = render_scene(point[valid], direction[valid], scene)
    fresnel, reflection = surface_light(origins)
    glass = (1 - fresnel[:, None]) * light + fresnel[:, None] * reflection
    glass[~valid] = reflection[~valid]
    pixels[indices] = np.clip(glass, 0, 255)
    return Image.fromarray(np.clip(pixels.reshape(side, side, 3), 0, 255).astype(np.uint8), "RGB")


def font(size):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("animation", type=Path)
    parser.add_argument("--train-seconds", type=float, default=8.)
    args = parser.parse_args()
    start = time.perf_counter()
    training = run_in(args.archive_root / "bubble-recon-128" / "training")
    heldout = run_in(args.archive_root / "bubble-distortion-128" / "bubbly")
    origins, directions = angle_training(32)
    train_point, train_direction, _, train_edges = dominant_exits(training, len(origins))
    fine_origins, fine_indices = entrance_grid(128)
    exact_point, exact_direction, _, test_edges = dominant_exits(heldout, len(fine_origins))
    x = features(origins, directions)
    y = encode(train_point, train_direction)
    fit = np.isfinite(y).all(axis=1)
    network, learning = train_network(x[fit], y[fit], args.train_seconds, 7)
    query = features(fine_origins, np.tile([0., 0., 1.], (len(fine_origins), 1)))
    predicted, query_s = network_predict(network, query)
    model_point, model_direction = decode(predicted)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "marble-exit-network.pt"
    torch.save({"state_dict": network.cpu().state_dict(),
                "architecture": [4, 192, 192, 192, 6],
                "input": "entrance XY / 10 mm, incident XY / .08",
                "output": "exit XYZ in mm, direction XYZ x10",
                "network_output_scale": 5., "wavelength_nm": 550.}, checkpoint)
    panel_size, border, header = 512, 20, 70
    sheet = Image.new("RGB", (panel_size * 2 + border, panel_size * 2 + header + border),
                      "#eeeae2")
    draw = ImageDraw.Draw(sheet)
    for row, scene in enumerate(("A", "B")):
        exact = make_view(fine_origins, fine_indices, exact_point, exact_direction, 128, scene)
        model = make_view(fine_origins, fine_indices, model_point, model_direction, 128, scene)
        for col, picture in enumerate((exact, model)):
            sheet.paste(picture.resize((panel_size, panel_size), Image.Resampling.NEAREST),
                        (col * (panel_size + border), header + row * (panel_size + border)))
        title = "Scene A: new wall at 60 mm" if row == 0 else "Scene B: new red orb at 44 mm, wall at 100 mm"
        draw.text((10, header + row * (panel_size + border) - 23), title,
                  fill="#16334b", font=font(17))
    draw.text((10, 8), "Native exact exits", fill="#16334b", font=font(22))
    draw.text((panel_size + border + 10, 8), "Network exits, same scene", fill="#16334b", font=font(22))
    args.image.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.image)
    # Move an orthographic view through the trained incident-angle range.
    frames = []
    side = 97
    moving_origins, moving_indices = entrance_grid(side)
    for angle in np.linspace(-.075, .075, 13):
        d = np.array([angle, .03 * np.sin(angle * 20), 1.])
        d /= np.linalg.norm(d)
        moving_query = features(moving_origins, np.tile(d, (len(moving_origins), 1)))
        estimate, _ = network_predict(network, moving_query)
        p, v = decode(estimate)
        picture = make_view(moving_origins, moving_indices, p, v, side, "B")
        frame = picture.resize((582, 582), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(frame)
        draw.text((15, 15), f"Unseen 3D scene, view angle {np.rad2deg(angle):+.1f} deg",
                  fill="#f6f7ef", stroke_width=2, stroke_fill="#192f45", font=font(19))
        frames.append(frame)
    frames += frames[-2:0:-1]
    args.animation.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.animation, save_all=True, append_images=frames[1:],
                   duration=110, loop=0, optimize=True)
    good = np.isfinite(exact_point).all(axis=1)
    p_error = np.linalg.norm((model_point[good] - exact_point[good]) * 1000, axis=1)
    angle_error = np.rad2deg(np.arccos(np.clip(
        np.sum(model_direction[good] * exact_direction[good], axis=1), -1, 1)))
    result = {"schema": "native-marble-unseen-3d-scenes-v1",
              "training": "native 550 nm exit points and directions only; no scene data",
              "train_run": str(training), "heldout_run": str(heldout),
              "train_roots": len(origins), "train_forward": int(fit.sum()),
              "heldout_roots": len(fine_origins), "heldout_forward": int(good.sum()),
              "native_edges": {"train": train_edges, "heldout": test_edges},
              "exit_point_error_mm": {"median": float(np.median(p_error)),
                                      "p90": float(np.percentile(p_error, 90))},
              "exit_angle_error_deg": {"median": float(np.median(angle_error)),
                                       "p90": float(np.percentile(angle_error, 90))},
              "network": {**learning, "checkpoint_bytes": checkpoint.stat().st_size,
                          "query_seconds": query_s},
              "image": str(args.image), "animation": str(args.animation),
              "animation_frames": len(frames),
              "elapsed_seconds": time.perf_counter() - start,
              "limits": ["one dominant transmitted branch", "single wavelength",
                         "analytic front-surface reflections", "bubble details still unresolved",
                         "offline, not Studio Phong"]}
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
