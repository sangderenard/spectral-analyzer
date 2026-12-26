"""Held-out native test of clear-sphere baseline and a nearest residual trial.

Both training scenes use identical submitted roots. The fine test scenes use a
different entrance grid. Each original native run retains every linked exit;
the strongest forward branch is selected here only for one readable image
diagnostic. The nearest correction is deliberately a measured baseline to
beat, not a calibrated transport model or a Phong integration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from examples.studio_bubble_distortion import entrance_grid, strongest_forward
from examples.studio_bubble_reconstruction import angle_training, sample, target


def root_rows(run: Path) -> np.ndarray:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    chunks = [item for item in manifest["chunks"] if item["file"].startswith("roots-")]
    with_rows = []
    for item in chunks:
        with np.load(run / item["file"], allow_pickle=False) as saved:
            with_rows.append(saved["source_rec12"].copy())
    return np.concatenate(with_rows)


def scan_runs(path: Path) -> list[Path]:
    if path.is_dir():
        return [path]
    receipt = json.loads(path.read_text(encoding="utf-8"))
    runs = receipt.get("bubble_runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("test bubble receipt has no ordered native runs")
    return [Path(run) for run in runs]


def strongest_across(runs: list[Path], count: int) -> tuple[np.ndarray, int]:
    pieces = [strongest_forward(run, json.loads((run / "manifest.json").read_text(
        encoding="utf-8"))["counts"]["roots"]) for run in runs]
    destination = np.concatenate([piece[0] for piece in pieces])
    if len(destination) != count:
        raise ValueError("native scan batches do not cover the full entrance grid")
    return destination, sum(piece[2] for piece in pieces)


def bubble_contacted_roots(run: Path, root_count: int) -> np.ndarray:
    """Use the native transition log to mark any branch touching a cavity."""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    layout = manifest["transition_layout"]
    contacted = np.zeros(root_count, bool)
    for item in manifest["chunks"]:
        if not item["file"].startswith("transitions-"):
            continue
        with np.load(run / item["file"], allow_pickle=False) as saved:
            raw = saved["raw"]
            tags = raw[:, layout["tag"]:layout["tag"] + 8].copy().view("<u8").ravel()
            triangles = raw[:, layout["triangle_id"]:layout["triangle_id"] + 4].copy().view("<i4").ravel()
            touched = tags[triangles > 0]
            if np.any(touched >= root_count):
                raise ValueError("native bubble transition references an unknown source root")
            contacted[touched.astype(np.int64)] = True
    return contacted


def features(origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
    return np.column_stack((origins[:, :2] / .0008,
                            directions[:, :2] / .08))


def metrics(actual: np.ndarray, baseline: np.ndarray,
            nearest: np.ndarray, used: np.ndarray) -> dict:
    paired = np.isfinite(actual).all(axis=1) & np.isfinite(baseline).all(axis=1)
    changed = np.linalg.norm(actual[paired] - baseline[paired], axis=1) > .0001
    base_error = np.linalg.norm(actual[paired] - baseline[paired], axis=1) * 1000
    near_error = np.linalg.norm(actual[paired] - nearest[paired], axis=1) * 1000
    chart = target()
    native_pixels = sample(chart, actual[paired]).astype(np.float64)
    baseline_pixels = sample(chart, baseline[paired]).astype(np.float64)
    nearest_pixels = sample(chart, nearest[paired]).astype(np.float64)
    selected = used[paired]
    return {"paired_forward_roots": int(paired.sum()),
            "changed_over_0_1mm": int(changed.sum()),
            "nearest_corrections": int(selected.sum()),
            "changed_rays_corrected": int((selected & changed).sum()),
            "unchanged_rays_falsely_corrected": int((selected & ~changed).sum()),
            "baseline_changed_median_mm": float(np.median(base_error[changed])),
            "nearest_changed_median_mm": float(np.median(near_error[changed])),
            "baseline_changed_p90_mm": float(np.percentile(base_error[changed], 90)),
            "nearest_changed_p90_mm": float(np.percentile(near_error[changed], 90)),
            "baseline_mean_error_clipped_40mm": float(np.mean(np.minimum(base_error, 40))),
            "nearest_mean_error_clipped_40mm": float(np.mean(np.minimum(near_error, 40))),
            "baseline_target_rgb_mae_8bit": float(np.mean(np.abs(native_pixels - baseline_pixels))),
            "nearest_target_rgb_mae_8bit": float(np.mean(np.abs(native_pixels - nearest_pixels)))}


def image_panel(xy: np.ndarray, indices: np.ndarray, side: int,
                background: np.ndarray) -> np.ndarray:
    result = background.copy()
    result.reshape(-1, 3)[indices] = sample(target(), xy)
    return result


def draw(path: Path, indices: np.ndarray, side: int, actual: np.ndarray,
         baseline: np.ndarray, nearest: np.ndarray) -> None:
    y, x = np.mgrid[:side, :side]
    outside = np.column_stack((.01 * (2 * (x.ravel() + .5) / side - 1),
                               .01 * (2 * (y.ravel() + .5) / side - 1)))
    background = sample(target(), outside).reshape(side, side, 3)
    panels = [image_panel(xy, indices, side, background)
              for xy in (actual, baseline, nearest)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained")
    for ax, pixels, title in zip(axes, panels,
            ("Native bubbly sphere", "Native clear sphere baseline",
             "Clear sphere + nearest recorded residual")):
        ax.imshow(pixels)
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Held-out 550 nm native rays through an 80 mm calibration target\n"
                 "Only strongest forward branches are pictured; target ink colors are diagnostic.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train_clear", "train_bubble", "test_clear", "test_bubble", "out", "image"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--train-side", type=int, default=32)
    parser.add_argument("--test-side", type=int, default=128)
    args = parser.parse_args()
    if not 16 <= args.train_side <= 512 or not 16 <= args.test_side <= 512:
        parser.error("scan sides must be 16..512")
    train_origins, train_directions = angle_training(args.train_side)
    test_origins, test_indices = entrance_grid(args.test_side)
    bubble_test_runs = scan_runs(args.test_bubble)
    for clear, bubble_runs, origins in ((args.train_clear, [args.train_bubble], train_origins),
                                        (args.test_clear, bubble_test_runs, test_origins)):
        a = root_rows(clear)
        b = np.concatenate([root_rows(run) for run in bubble_runs])
        if len(a) != len(origins) or not np.array_equal(a, b):
            raise ValueError("native clear and bubbly runs do not share exact submitted roots")
    clear_train, _, clear_train_edges = strongest_forward(args.train_clear, len(train_origins))
    bubble_train, _, bubble_train_edges = strongest_forward(args.train_bubble, len(train_origins))
    clear_test, _, clear_test_edges = strongest_forward(args.test_clear, len(test_origins))
    bubble_test, bubble_test_edges = strongest_across(bubble_test_runs, len(test_origins))
    train_valid = np.isfinite(clear_train).all(axis=1) & np.isfinite(bubble_train).all(axis=1)
    train_residual = (bubble_train - clear_train)[train_valid]
    changed = np.linalg.norm(train_residual, axis=1) > .0001
    contacted = bubble_contacted_roots(args.train_bubble, len(train_origins))
    tree = cKDTree(features(train_origins[train_valid], train_directions[train_valid]))
    test_directions = np.repeat([[0., 0., 1.]], len(test_origins), axis=0)
    distance, nearest_index = tree.query(features(test_origins, test_directions),
                                         k=1, distance_upper_bound=2.5)
    supported = np.isfinite(distance) & (nearest_index < len(train_residual))
    safe_index = np.minimum(nearest_index, len(train_residual) - 1)
    use = supported & changed[safe_index]
    nearest = clear_test.copy()
    nearest[use] += train_residual[safe_index[use]]
    result = {"schema": "native-sphere-residual-heldout-trial-v1",
              "training_roots": len(train_origins),
              "training_side": args.train_side,
              "training_paired_forward": int(train_valid.sum()),
              "training_changed_over_0_1mm": int(changed.sum()),
              "native_any_branch_cavity_contact": {
                  "roots": int(contacted.sum()),
                  "changed_forward_roots_contacted": int((contacted[train_valid] & changed).sum()),
                  "unchanged_forward_roots_contacted": int((contacted[train_valid] & ~changed).sum())},
              "heldout_roots": len(test_origins),
              "heldout_side": args.test_side,
              "native_exit_edges": {"train_clear": clear_train_edges,
                                    "train_bubble": bubble_train_edges,
                                    "test_clear": clear_test_edges,
                                    "test_bubble": bubble_test_edges},
              "rays": metrics(bubble_test, clear_test, nearest, use),
              "method": "known native clear sphere + nearest measured strongest-forward residual",
              "image": str(args.image)}
    draw(args.image, test_indices, args.test_side, bubble_test, clear_test, nearest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
