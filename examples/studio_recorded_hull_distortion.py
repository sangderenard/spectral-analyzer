"""Plot a physical-coordinate distortion chart from the recorded hull volume."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(volume: Path, image: Path) -> dict:
    receipt = json.loads((volume / "receipt.json").read_text(encoding="utf-8"))
    if receipt.get("schema") != "studio-recorded-hull-volume-proof-v1":
        raise ValueError("expected the native recorded-hull volume receipt")
    side, views, layers = (receipt[k] for k in ("side", "views", "branch_layers"))
    shape = (views * layers, side, side, 4)
    points = np.fromfile(volume / receipt["point_texture"], np.float32).reshape(shape)
    directions = np.fromfile(volume / receipt["direction_texture"], np.float32).reshape(shape)
    center = views // 2
    p = points[center * layers:(center + 1) * layers]
    d = directions[center * layers:(center + 1) * layers]
    transmitted = (p[..., 3] > .5) & (d[..., 2] > .01) & (d[..., 3] > 0)
    choice = np.argmax(np.where(transmitted, d[..., 3], -1), axis=0)
    selected_p = np.take_along_axis(p, choice[None, :, :, None], axis=0)[0]
    selected_d = np.take_along_axis(d, choice[None, :, :, None], axis=0)[0]
    radius = receipt["radius_m"]
    y, x = np.mgrid[:side, :side]
    x = radius * (2 * (x + .5) / side - 1)
    y = radius * (2 * (y + .5) / side - 1)
    z = -np.sqrt(np.maximum(radius * radius - x*x - y*y, 0))
    entrance = np.stack((x, y, z), axis=-1)
    eye = np.array([0., 0., receipt["camera_z_m"]])
    straight = entrance - eye
    straight /= np.linalg.norm(straight, axis=-1, keepdims=True)
    receiver_z = .04
    with np.errstate(divide="ignore", invalid="ignore"):
        measured_xy = selected_p[..., :2] + (
            (receiver_z - selected_p[..., 2]) / selected_d[..., 2]
        )[..., None] * selected_d[..., :2]
    direct_xy = entrance[..., :2] + (
        (receiver_z - entrance[..., 2]) / straight[..., 2]
    )[..., None] * straight[..., :2]
    displacement = (measured_xy - direct_xy) * 1000
    valid = transmitted.any(axis=0) & np.isfinite(displacement).all(axis=-1)
    dx = np.ma.array(displacement[..., 0], mask=~valid)
    dy = np.ma.array(displacement[..., 1], mask=~valid)
    magnitude = np.ma.array(np.linalg.norm(displacement, axis=-1), mask=~valid)
    extent = (-radius*1000, radius*1000, -radius*1000, radius*1000)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    span = float(np.max(np.abs(displacement[valid])))
    for ax, data, title, cmap, limits in (
        (axes[0], dx, "Horizontal displacement", "coolwarm", (-span, span)),
        (axes[1], dy, "Vertical displacement", "coolwarm", (-span, span)),
        (axes[2], magnitude, "Displacement magnitude", "magma", (0, float(magnitude.max()))),
    ):
        ax.set_facecolor("#242b35")
        artist = ax.imshow(data, origin="lower", extent=extent, cmap=cmap,
                           vmin=limits[0], vmax=limits[1], interpolation="nearest")
        ax.add_patch(plt.Circle((0, 0), radius*1000, fill=False,
                                edgecolor="white", linewidth=.8))
        ax.set(title=title, xlabel="Entrance x on shell (mm)",
               ylabel="Entrance y on shell (mm)")
        ax.set_aspect("equal")
        fig.colorbar(artist, ax=ax, label="mm", shrink=.72)
    title = (f"Native recorded clear-sphere transport · {receipt['wavelength_nm']:g} nm · "
             f"{int(valid.sum())}/{side*side} supported transmitted entrance sites\n"
             "Receiver plane z = +40 mm; displacement relative to the same ray in air. "
             "Grey = unrecorded.")
    fig.suptitle(title, fontsize=12)
    image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image, dpi=170)
    plt.close(fig)
    return {"image": str(image), "supported_transmitted_sites": int(valid.sum()),
            "median_displacement_mm": float(np.median(magnitude.compressed())),
            "max_displacement_mm": float(magnitude.max())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print(json.dumps(draw(args.volume, args.image), indent=2))
