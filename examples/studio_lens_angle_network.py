"""Compare a small neural distortion map with a similarly sized k-d tree.

The source is the real MachineSim plano-convex f100 optic lowered through
PlacedStudioLens to its exact CompoundLens. A rigidly rotated lens receives
fixed parallel rays. Both learners see the same traced training rays and must
predict the target-plane displacement at held-out rotation angles. This is a
forward transmitted appearance diagnostic, not the full complex multi-exit
transport function or a live Phong shader.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import torch

from camera_designer.compound_optics import TerminationReason
from camera_designer.studio_optical_elements import placed_plano_convex_lenses
from examples.studio_transport_target import sample, target


ANGLE_LIMIT_DEG = 6.
APERTURE_GRID_M = .009
SCREEN_X_M = .05
SOURCE_X_M = -.04


def studio_lens(workspace: Path):
    sys.path[:0] = [str(workspace), str(workspace / "engine_toy")]
    from engine_toy import light_table_parts as parts, studio_parts as studio

    key = "optical-housing/plano-convex-f100"
    machine = parts.optical_housing(lens=parts.plano_convex(.100))
    entry = studio.studio_part(key, machine)
    frame = {"origin_m": [0., 0., 0.],
             "rotation": [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]}
    declarations = [{"part": "lens-1", "catalogue": key,
                     "body": body["identity"], "kind": kind,
                     "frame": frame, "declaration": body[kind]}
                    for body in entry["bodies"]
                    for kind in ("optic", "context_spheres") if kind in body]
    placed, = placed_plano_convex_lenses(declarations, (.5875618,))
    return placed


def rotation(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    around_z = np.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]])
    around_y = np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]])
    return around_z @ around_y


def trace_pose_state(lens, side: int, yaw_deg: float, pitch_deg: float):
    axis = np.linspace(-APERTURE_GRID_M, APERTURE_GRID_M, side)
    y, z = np.meshgrid(axis, axis)
    yz = np.column_stack((y.ravel(), z.ravel()))
    yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
    transform = rotation(yaw, pitch)
    origin_world = np.column_stack((np.full(len(yz), SOURCE_X_M), yz))
    origin_local = origin_world @ transform
    direction_local = np.array([1., 0., 0.]) @ transform
    exit_points = np.full((len(yz), 3), np.nan)
    exit_directions = np.full((len(yz), 3), np.nan)
    optical_paths = np.full(len(yz), np.nan)
    for i, origin in enumerate(origin_local):
        ray = lens.trace(origin, direction_local)
        if ray.reason is not TerminationReason.PASSED:
            continue
        exit_world = ray.origin @ transform.T
        out_world = ray.direction @ transform.T
        if out_world[0] <= 0:
            continue
        exit_points[i] = exit_world
        exit_directions[i] = out_world
        optical_paths[i] = ray.opl
    feature = np.column_stack((yz[:, 0] / APERTURE_GRID_M,
                               yz[:, 1] / APERTURE_GRID_M,
                               np.full(len(yz), yaw_deg / ANGLE_LIMIT_DEG),
                               np.full(len(yz), pitch_deg / ANGLE_LIMIT_DEG)))
    return feature.astype(np.float32), exit_points, exit_directions, optical_paths


def trace_pose(lens, side: int, yaw_deg: float, pitch_deg: float):
    feature, point, direction, _ = trace_pose_state(lens, side, yaw_deg, pitch_deg)
    distance = (SCREEN_X_M - point[:, 0]) / direction[:, 0]
    projected = point[:, 1:] + distance[:, None] * direction[:, 1:]
    yz = feature[:, :2] * APERTURE_GRID_M
    displacement_mm = (projected - yz) * 1000
    return feature, displacement_mm.astype(np.float32), projected


def scan(lens, side: int, angles: list[float]):
    features, displacement = [], []
    start = time.perf_counter()
    for yaw in angles:
        for pitch in angles:
            x, y, _ = trace_pose(lens, side, yaw, pitch)
            features.append(x); displacement.append(y)
    return np.concatenate(features), np.concatenate(displacement), time.perf_counter() - start


def tree_predict(tree: cKDTree, values: np.ndarray, x: np.ndarray, k: int):
    distance, indices = tree.query(x, k=k)
    distance = np.asarray(distance).reshape(len(x), k)
    indices = np.asarray(indices).reshape(len(x), k)
    exact = distance[:, 0] < 1e-12
    weight = 1. / np.maximum(distance, 1e-5) ** 2
    weight[exact] = 0
    weight[exact, 0] = 1
    weight /= weight.sum(axis=1, keepdims=True)
    return np.sum(values[indices] * weight[:, :, None], axis=1)


def train_network(x: np.ndarray, y: np.ndarray, seconds: float, seed: int):
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    cut = max(1, int(len(x) * .1))
    validation, training = order[:cut], order[cut:]
    inputs = torch.from_numpy(x).to(device)
    outputs = torch.from_numpy(y / 5.).to(device)
    network = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 192), torch.nn.SiLU(),
                                  torch.nn.Linear(192, 192), torch.nn.SiLU(),
                                  torch.nn.Linear(192, 192), torch.nn.SiLU(),
                                  torch.nn.Linear(192, y.shape[1])).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=.003)
    best_loss, best_state, best_epoch = float("inf"), None, 0
    start = time.perf_counter()
    epochs = 0
    while epochs < 500:
        network.train()
        optimizer.zero_grad(set_to_none=True)
        estimate = network(inputs[training])
        loss = torch.mean((estimate - outputs[training]) ** 2)
        loss.backward(); optimizer.step()
        epochs += 1
        if epochs % 10 == 0:
            network.eval()
            with torch.no_grad():
                check = torch.mean(torch.abs(network(inputs[validation]) -
                                             outputs[validation])).item()
            if check < best_loss:
                best_loss, best_epoch = check, epochs
                best_state = copy.deepcopy(network.state_dict())
            if time.perf_counter() - start >= seconds:
                break
    network.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return network, {"device": str(device), "epochs": epochs,
                     "best_epoch": best_epoch,
                     "validation_mae_mm": best_loss * 5.,
                     "train_seconds": time.perf_counter() - start,
                     "parameter_count": sum(p.numel() for p in network.parameters()),
                     "parameter_bytes": sum(p.numel() * p.element_size()
                                            for p in network.parameters())}


def network_predict(network, x: np.ndarray) -> tuple[np.ndarray, float]:
    device = next(network.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        prediction = network(torch.from_numpy(x).to(device)).cpu().numpy() * 5.
    if device.type == "cuda":
        torch.cuda.synchronize()
    return prediction, time.perf_counter() - start


def errors(exact: np.ndarray, predicted: np.ndarray) -> dict:
    distance = np.linalg.norm(exact - predicted, axis=1)
    return {"mae_mm": float(np.mean(distance)),
            "median_mm": float(np.median(distance)),
            "p90_mm": float(np.percentile(distance, 90)),
            "p99_mm": float(np.percentile(distance, 99))}


def render(path: Path, lens, tree, values, k, network, side: int):
    x, exact, projected = trace_pose(lens, side, 1.5, -4.5)
    valid = np.isfinite(exact).all(axis=1)
    tree_result = tree_predict(tree, values, x[valid], k)
    neural_result, _ = network_predict(network, x[valid])
    yz = x[:, :2] * APERTURE_GRID_M
    chart = target("LENS")
    background = sample(chart, yz)
    panels = []
    for predicted in (exact[valid], tree_result, neural_result):
        points = background.copy()
        target_yz = yz[valid] + predicted / 1000
        points[valid] = sample(chart, target_yz)
        points[~valid] = [40, 44, 52]
        panels.append(points.reshape(side, side, 3))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), layout="constrained")
    for ax, pixels, title in zip(axes, panels,
            ("Exact placed Studio lens", "k-d tree", "Small neural network")):
        ax.imshow(pixels, origin="upper")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Held-out lens pose: yaw +1.5°, pitch −4.5° · exact transmitted rays\n"
                 "Target colors are diagnostic ink; vignette mask comes from the exact trace.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return {"image_pose_deg": [1.5, -4.5],
            "image_side": side, "image_passed_rays": int(valid.sum())}


def animate(path: Path, lens, network, side: int = 97) -> dict:
    chart = target("LENS")
    pose = [(float(yaw), float(1.5 * np.sin(np.deg2rad(yaw * 18))))
            for yaw in np.linspace(-5.5, 5.5, 13)]
    frames = []
    for yaw, pitch in pose:
        x, exact, _ = trace_pose(lens, side, yaw, pitch)
        valid = np.isfinite(exact).all(axis=1)
        estimated, _ = network_predict(network, x[valid])
        yz = x[:, :2] * APERTURE_GRID_M
        panels = []
        for displacement in (exact[valid], estimated):
            pixels = sample(chart, yz)
            pixels[valid] = sample(chart, yz[valid] + displacement / 1000)
            pixels[~valid] = [40, 44, 52]
            panels.append(Image.fromarray(pixels.reshape(side, side, 3), "RGB")
                          .resize((side * 3, side * 3), Image.Resampling.NEAREST))
        frame = Image.new("RGB", (side * 6 + 16, side * 3 + 40), "#f4f0e7")
        frame.paste(panels[0], (0, 40)); frame.paste(panels[1], (side * 3 + 16, 40))
        draw = ImageDraw.Draw(frame)
        draw.text((8, 12), f"Exact lens  |  Network   yaw {yaw:+.1f} deg, pitch {pitch:+.1f} deg",
                  fill="#162e49")
        frames.append(frame)
    sequence = frames + frames[-2:0:-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    sequence[0].save(path, save_all=True, append_images=sequence[1:], duration=100,
                     loop=0, optimize=True)
    return {"animation": str(path), "animation_frames": len(sequence),
            "animation_side": side,
            "animation_note": "exact CompoundLens vignette mask supplied to both panels"}


def main() -> None:
    whole_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--train-seconds", type=float, default=15.)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--animation", type=Path)
    args = parser.parse_args()
    if not 1 <= args.train_seconds <= 60:
        parser.error("train-seconds must be 1..60")
    lens = studio_lens(args.workspace)
    train_angles = [-6., -3., 0., 3., 6.]
    test_angles = [-4.5, -1.5, 1.5, 4.5]
    train_x, train_y, train_trace_s = scan(lens.lens, 17, train_angles)
    test_x, test_y, test_trace_s = scan(lens.lens, 33, test_angles)
    train_valid = np.isfinite(train_y).all(axis=1)
    test_valid = np.isfinite(test_y).all(axis=1)
    train_x, train_y = train_x[train_valid], train_y[train_valid]
    test_x, test_y = test_x[test_valid], test_y[test_valid]
    tree = cKDTree(train_x)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(train_x))
    validation, fitting = order[:max(1, len(order) // 10)], order[max(1, len(order) // 10):]
    tree_fit = cKDTree(train_x[fitting])
    choices = {}
    for k in (1, 4, 8, 16, 32):
        guess = tree_predict(tree_fit, train_y[fitting], train_x[validation], k)
        choices[k] = errors(train_y[validation], guess)["mae_mm"]
    best_k = min(choices, key=choices.get)
    start = time.perf_counter()
    tree_y = tree_predict(tree, train_y, test_x, best_k)
    tree_query_s = time.perf_counter() - start
    network, learning = train_network(train_x, train_y, args.train_seconds, args.seed)
    neural_y, neural_query_s = network_predict(network, test_x)
    outside_x, outside_y, _ = scan(lens.lens, 33, [-7.5, 7.5])
    outside_valid = np.isfinite(outside_y).all(axis=1)
    outside_x, outside_y = outside_x[outside_valid], outside_y[outside_valid]
    outside_tree = tree_predict(tree, train_y, outside_x, best_k)
    outside_neural, _ = network_predict(network, outside_x)
    baseline_y = np.zeros_like(test_y)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = args.output / "lens-angle-network.pt"
    torch.save({"state_dict": network.cpu().state_dict(),
                "architecture": [4, 192, 192, 192, 2],
                "target_scale_mm": 5., "seed": args.seed}, weights)
    tree_payload_bytes = tree.data.nbytes + tree.indices.nbytes + train_y.nbytes
    picture = render(args.image, lens.lens, tree, train_y, best_k, network, 97)
    motion = animate(args.animation, lens.lens, network) if args.animation else {}
    by_pose = []
    for yaw in test_angles:
        for pitch in test_angles:
            selected = ((np.abs(test_x[:, 2] - yaw / ANGLE_LIMIT_DEG) < 1e-6) &
                        (np.abs(test_x[:, 3] - pitch / ANGLE_LIMIT_DEG) < 1e-6))
            by_pose.append({"yaw_deg": yaw, "pitch_deg": pitch,
                            "kd_tree_mae_mm": errors(test_y[selected], tree_y[selected])["mae_mm"],
                            "neural_mae_mm": errors(test_y[selected], neural_y[selected])["mae_mm"]})
    result = {"schema": "studio-lens-rotation-network-comparison-v1",
              "source": "MachineSim optical-housing/plano-convex-f100 lowered to PlacedStudioLens/CompoundLens",
              "wavelength_um": .5875618,
              "train_angles_deg": train_angles, "heldout_angles_deg": test_angles,
              "train_grid_side": 17, "heldout_grid_side": 33,
              "training_rays": int(len(train_valid)), "training_passed": int(train_valid.sum()),
              "heldout_rays": int(len(test_valid)), "heldout_passed": int(test_valid.sum()),
              "trace_seconds": {"train": train_trace_s, "heldout": test_trace_s},
              "models": {"straight": errors(test_y, baseline_y),
                         "kd_tree": {**errors(test_y, tree_y), "neighbors": best_k,
                                     "validation_mae_by_k_mm": choices,
                                     "query_seconds": tree_query_s,
                                     "numeric_payload_bytes": tree_payload_bytes},
                         "neural": {**errors(test_y, neural_y), **learning,
                                    "query_seconds": neural_query_s,
                                    "checkpoint_bytes": weights.stat().st_size}},
              "heldout_pose_errors": by_pose,
              "outside_training_range": {
                  "angles_deg": [-7.5, 7.5], "passed_rays": int(outside_valid.sum()),
                  "kd_tree": errors(outside_y, outside_tree),
                  "neural": errors(outside_y, outside_neural)},
              "total_run_seconds": time.perf_counter() - whole_start,
              "image": str(args.image), **picture, **motion}
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
