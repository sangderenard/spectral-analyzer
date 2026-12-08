"""Test a small neural stand-in for the placed Studio lens's transmitted exit ray.

The network receives a fixed ray's entrance position and the lens yaw/pitch.
It predicts exit position, direction, and optical path, from which arbitrary
downstream target planes can be rendered. The exact source is CompoundLens,
lowered from the MachineSim light-table optic. This is an offline transport
test, not a live Studio Phong shader or a multi-branch wave solution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import torch

from examples.studio_lens_angle_network import (
    ANGLE_LIMIT_DEG, studio_lens, trace_pose_state, train_network,
    network_predict, tree_predict)
from examples.studio_transport_target import sample, target


def fine_chart():
    """An 80 mm physical target with millimetre marks for visible distortion."""
    chart = Image.fromarray(target("LENS"), "RGB")
    ink = ImageDraw.Draw(chart)
    for mm in range(-39, 40):
        pixel = round((mm / 40. + 1.) * 512.)
        if mm % 5:
            color = "#c5d0ce" if mm % 2 else "#a4c0b9"
            ink.line((pixel, 0, pixel, 1024), fill=color, width=1)
            ink.line((0, pixel, 1024, pixel), fill=color, width=1)
    for y in range(-38, 39, 4):
        for x in range(-38, 39, 4):
            px, py = round((x / 40. + 1.) * 512.), round((1. - y / 40.) * 512.)
            ink.ellipse((px-3, py-3, px+3, py+3), fill="#315f79")
    return np.asarray(chart)


def scan(lens, side, angles):
    features, outputs = [], []
    for yaw in angles:
        for pitch in angles:
            x, point, direction, opl = trace_pose_state(lens, side, yaw, pitch)
            features.append(x)
            outputs.append(encode(point, direction, opl))
    return np.concatenate(features), np.concatenate(outputs)


def encode(point, direction, opl):
    return np.column_stack((point * 1000., direction[:, 1:] * 100.,
                            (opl - .04) * 1000.)).astype(np.float32)


def decode(output):
    point = output[:, :3].astype(np.float64) / 1000.
    yz = output[:, 3:5].astype(np.float64) / 100.
    forward = np.sqrt(np.maximum(1. - np.sum(yz * yz, axis=1), 1e-9))
    direction = np.column_stack((forward, yz))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    opl = output[:, 5].astype(np.float64) / 1000. + .04
    return point, direction, opl


def project(output, plane_x):
    point, direction, _ = decode(output)
    distance = (plane_x - point[:, 0]) / direction[:, 0]
    return point[:, 1:] + distance[:, None] * direction[:, 1:]


def error(exact, estimated, scale=1.):
    e = np.linalg.norm((estimated - exact) * scale, axis=1)
    return {"mean": float(e.mean()), "p90": float(np.percentile(e, 90)),
            "p99": float(np.percentile(e, 99))}


def measure(exact, estimated):
    ep, ed, eo = decode(exact)
    pp, pd, po = decode(estimated)
    angles = np.rad2deg(np.arccos(np.clip(np.sum(ed * pd, axis=1), -1., 1.)))
    return {"exit_point_mm": error(ep, pp, 1000.),
            "exit_direction_deg": {"mean": float(angles.mean()),
                                   "p90": float(np.percentile(angles, 90))},
            "optical_path_um": error(eo[:, None], po[:, None], 1e6),
            "near_plane_30mm": error(project(exact, .03), project(estimated, .03), 1000.),
            "far_plane_80mm": error(project(exact, .08), project(estimated, .08), 1000.)}


def make_frame(lens, network, side, yaw, pitch, chart):
    x, point, direction, opl = trace_pose_state(lens, side, yaw, pitch)
    exact = encode(point, direction, opl)
    valid = np.isfinite(exact).all(axis=1)
    predicted = np.full_like(exact, np.nan)
    predicted[valid], _ = network_predict(network, x[valid])
    panels = []
    for plane_x in (.03, .08):
        for state in (exact, predicted):
            pixels = np.full((len(x), 3), [37, 41, 52], np.uint8)
            pixels[valid] = sample(chart, project(state[valid], plane_x))
            panels.append(Image.fromarray(pixels.reshape(side, side, 3), "RGB")
                          .resize((side * 3, side * 3), Image.Resampling.NEAREST))
    gap, header = 12, 55
    frame = Image.new("RGB", (side * 6 + gap, side * 6 + gap + header), "#f3f0e8")
    for i, panel in enumerate(panels):
        frame.paste(panel, ((i % 2) * (side * 3 + gap),
                            header + (i // 2) * (side * 3 + gap)))
    draw = ImageDraw.Draw(frame)
    draw.text((8, 5), f"Exact trace       Network stand-in | yaw {yaw:+.1f}, pitch {pitch:+.1f} deg",
              fill="#1d3049")
    draw.text((8, 23), "Near target, 30 mm downstream", fill="#1d3049")
    draw.text((8, header + side * 3 + gap - 17), "Far target, 80 mm downstream",
              fill="#1d3049")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--animation", type=Path)
    parser.add_argument("--train-seconds", type=float, default=8.)
    args = parser.parse_args()
    beginning = time.perf_counter()
    placed = studio_lens(args.workspace)
    lens = placed.lens
    training_angles = [-6., -3., 0., 3., 6.]
    heldout_angles = [-4.5, -1.5, 1.5, 4.5]
    x_train, y_train = scan(lens, 17, training_angles)
    x_test, y_test = scan(lens, 33, heldout_angles)
    fit = np.isfinite(y_train).all(axis=1)
    check = np.isfinite(y_test).all(axis=1)
    x_train, y_train = x_train[fit], y_train[fit]
    x_test, y_test = x_test[check], y_test[check]
    rng = np.random.default_rng(7)
    order = rng.permutation(len(x_train))
    cut = max(1, len(order) // 10)
    validation, fitting = order[:cut], order[cut:]
    local_tree = cKDTree(x_train[fitting])
    choices = {}
    for k in (1, 4, 8, 16, 32):
        p = tree_predict(local_tree, y_train[fitting], x_train[validation], k)
        choices[k] = measure(y_train[validation], p)["far_plane_80mm"]["mean"]
    neighbors = min(choices, key=choices.get)
    tree = cKDTree(x_train)
    kd_prediction = tree_predict(tree, y_train, x_test, neighbors)
    network, learning = train_network(x_train, y_train, args.train_seconds, 7)
    mlp_prediction, query_seconds = network_predict(network, x_test)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "exit-network.pt"
    torch.save({"state_dict": network.cpu().state_dict(),
                "architecture": [4, 192, 192, 192, 6],
                "encoding": "exit_xyz_mm, exit_direction_yz_x100, opl_minus_40mm_mm",
                "network_output_scale": 5., "wavelength_um": .5875618}, checkpoint)
    chart = fine_chart()
    still = make_frame(lens, network, 97, 1.5, -4.5, chart)
    args.image.parent.mkdir(parents=True, exist_ok=True)
    still.save(args.image)
    frames = 0
    if args.animation:
        sequence = []
        for yaw in np.linspace(-5.5, 5.5, 13):
            pitch = 1.5 * np.sin(np.deg2rad(yaw * 18.))
            sequence.append(make_frame(lens, network, 65, yaw, pitch, chart))
        sequence += sequence[-2:0:-1]
        args.animation.parent.mkdir(parents=True, exist_ok=True)
        sequence[0].save(args.animation, save_all=True,
                         append_images=sequence[1:], duration=120, loop=0,
                         optimize=True)
        frames = len(sequence)
    payload_bytes = tree.data.nbytes + tree.indices.nbytes + y_train.nbytes
    result = {"schema": "studio-lens-transmitted-exit-network-v1",
              "source": "MachineSim mounted plano-convex-f100 lowered to exact CompoundLens",
              "wavelength_um": .5875618,
              "inputs": "entrance YZ and lens yaw/pitch",
              "outputs": "transmitted exit XYZ, direction, optical path",
              "train_pose_angles_deg": training_angles,
              "heldout_pose_angles_deg": heldout_angles,
              "training_rays": int(len(fit)), "training_passed": int(fit.sum()),
              "heldout_rays": int(len(check)), "heldout_passed": int(check.sum()),
              "kd_tree": {"neighbors": neighbors, "validation_far_plane_by_k_mm": choices,
                          "numeric_payload_bytes": int(payload_bytes),
                          **measure(y_test, kd_prediction)},
              "network": {**learning, "checkpoint_bytes": checkpoint.stat().st_size,
                          "query_seconds": query_seconds,
                          **measure(y_test, mlp_prediction)},
              "image": str(args.image),
              "animation": str(args.animation) if args.animation else None,
              "animation_frames": frames,
              "total_seconds": time.perf_counter() - beginning,
              "limitations": ["one transmitted branch", "single wavelength",
                              "no Fresnel amplitude or phase", "offline target probe, not Studio Phong"]}
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
