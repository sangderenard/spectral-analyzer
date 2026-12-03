"""Render the closed-form transport calibrations and report each as soon as it finishes.

usage: python tests/studio_transport_calibration_check.py [--calibrations furnace,reciprocity,...]
           [--engine studio-glsl] [--seeds 1,2] [--out DIR]

Calibrations (camera_software/calibration_modes.py, routine "transport-orders"): mirror, glass,
furnace, reciprocity, superposition, prism, prism_bk7, prism_line, newton, convergence.  Every scene is a transport-parity work
order (camera_designer.studio_transport_parity); products are cached in --out by order hash.
Each calibration prints one line per measurement and writes <out>/<calibration>.png and .json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from camera_designer import studio_parity_scenes as scenes
from camera_designer import studio_transport_calibrations as cal
from camera_designer import studio_transport_parity as tp

ORDER = ("furnace", "reciprocity", "superposition", "mirror", "glass", "prism", "prism_bk7", "prism_line", "newton", "convergence")


def render(names, engine, seeds, out, spp=None):
    packets, images = {}, {}
    for name in names:
        cfg, payload, geometry = scenes.build(name, **({} if spp is None else {"samples_per_output_pixel": spp}))
        packets[name] = scene = tp.scene_packet(cfg, payload, geometry)
        products = []
        for order in tp.split(scene, engine, [1] if engine == "studio-glsl" else seeds):
            path = out / f"{tp.order_sha256(order)}.json"
            if not path.exists():
                path.write_text(json.dumps(tp.run_order(order)))
            products.append(json.loads(path.read_text()))
        images[name] = tp.read_product(tp.merge(products))["image"]
    return packets, images


def report(key, rows, out):
    for row in rows:
        mark = {True: "PASS", False: "FAIL", None: "INFO"}[row["passed"]]
        print(f"[{key}] {mark} {row['name']}: measured {row['measured']} expected {row['expected']} "
              f"se {row['se']}", flush=True)
    (out / f"{key}.json").write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrations", default=",".join(ORDER))
    ap.add_argument("--engine", default="studio-glsl")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--out", default="exposures/transport_calibrations")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    for key in a.calibrations.split(","):
        try:
            if key == "convergence":
                by, pk = {}, {}
                for spp in cal.CONVERGENCE_SPP:
                    pk[spp], by[spp] = render(("mirror", "virtual", "direct"), a.engine, seeds, out, spp)
                rows = cal.check_convergence(by, pk, a.engine)
                cal.picture([by[s]["mirror"] for s in sorted(by)], out / f"{key}.png")
            else:
                names, check = cal.CALIBRATIONS[key]
                packets, images = render(names, a.engine, seeds, out)
                if key == "glass":
                    ref = out / "glass_reference.npz"
                    if not ref.exists():
                        np.savez(ref, *cal.glass_sphere_reference())
                    with np.load(ref) as z:
                        rows = check(images, packets, a.engine, reference=(z["arr_0"], z["arr_1"], z["arr_2"]))
                else:
                    rows = check(images, packets, a.engine)
                cal.picture([images[n] for n in names], out / f"{key}.png")
            report(key, rows, out)
        except tp.UnsupportedOrder as reason:
            print(f"[{key}] UNSUPPORTED on {a.engine}: {reason}", flush=True)


if __name__ == "__main__":
    main()
