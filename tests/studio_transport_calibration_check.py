"""Render the closed-form transport calibrations and report each as soon as it finishes.

usage: python tests/studio_transport_calibration_check.py [--calibrations furnace,reciprocity,...]
           [--engine studio-glsl] [--seeds 1,2] [--out DIR] [--tier preview|check|reference]

Calibrations (camera_software/calibration_modes.py, routine "transport-orders"): mirror, glass,
furnace, reciprocity, superposition, prism, prism_bk7, prism_line, newton, newton_vector, painted_iris, convergence.  Every scene is a transport-parity work
order (camera_designer.studio_transport_parity); products are cached in --out by order hash.
Each calibration prints one line per measurement (verdict PASS / PASS-TOL / INCONCLUSIVE / FAIL /
INFO), the scenes' render seconds, and writes <out>/<calibration>.png and .json.  What makes an
image good enough is STUDIO_CALIBRATION_IMAGE_STANDARD.md (repository root).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from camera_designer import studio_parity_scenes as scenes
from camera_designer import studio_transport_calibrations as cal
from camera_designer import studio_transport_parity as tp

ORDER = ("furnace", "reciprocity", "superposition", "mirror", "glass", "prism", "prism_bk7", "prism_line", "newton", "newton_vector", "painted_iris", "convergence")


# Detail tiers (STUDIO_CALIBRATION_IMAGE_STANDARD.md): samples per pixel as a multiple of the
# scene's authored count.
TIERS = {"preview": 1 / 16, "check": 1, "reference": 4}


def render(names, engine, seeds, out, spp=None, tier="check", budget=None):
    packets, images = {}, {}
    for name in names:
        if spp is None and TIERS[tier] != 1:
            authored = scenes.build(name)[0]["samples_per_output_pixel"]
            cfg, payload, geometry = scenes.build(name, samples_per_output_pixel=max(1, round(authored * TIERS[tier])))
        else:
            cfg, payload, geometry = scenes.build(name, **({} if spp is None else {"samples_per_output_pixel": spp}))
        packets[name] = scene = tp.scene_packet(cfg, payload, geometry)
        products = []
        for order in tp.split(scene, engine, [1] if engine == "studio-glsl" else seeds, budget=budget):
            path = out / f"{tp.order_sha256(order)}.json"
            if not path.exists():
                path.write_text(json.dumps(tp.run_order(order)))
            products.append(json.loads(path.read_text()))
        merged = tp.read_product(tp.merge(products))
        images[name] = merged["image"]
        if "vector" in merged:
            VECTOR[name] = merged["vector"]
        if "wave_route" in merged["meta"]:
            ROUTE[name] = merged["meta"]["wave_route"]
        SECONDS[name] = float(merged["meta"]["seconds"])
    return packets, images


VECTOR = {}    # vector back events per scene (camera_software.sensor_back.VectorBack)
SECONDS = {}   # render seconds per scene (cached products keep their original render time)
ROUTE = {}     # Studio -> T4 route ledger per scene (camera_designer.studio_wave_route)


def report(key, rows, out, names=(), tier="check"):
    for row in rows:
        mark = row.get("verdict") or {True: "PASS", False: "FAIL", None: "INFO"}[row["passed"]]
        if tier == "preview":
            mark = f"preview {mark.lower()}"   # a preview image is never good enough for a verdict
        more = f" (needs x{row['samples_factor']:.1f} samples)" if mark == "INCONCLUSIVE" and row.get("samples_factor") else ""
        print(f"[{key}] {mark} {row['name']}: measured {row['measured']} expected {row['expected']} "
              f"se {row['se']}{more}", flush=True)
    seconds = {n: SECONDS[n] for n in names if n in SECONDS}
    if seconds:
        print(f"[{key}] render seconds: " + ", ".join(f"{n} {t:.0f}" for n, t in seconds.items()), flush=True)
    name = f"{key}.json" if tier == "check" else f"{key}.{tier}.json"
    (out / name).write_text(json.dumps({"tier": tier, "rows": rows, "render_seconds": seconds}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrations", default=",".join(ORDER))
    ap.add_argument("--engine", default="studio-glsl")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--out", default="exposures/transport_calibrations")
    ap.add_argument("--tier", choices=tuple(TIERS), default="check",
                    help="STUDIO_CALIBRATION_IMAGE_STANDARD.md: preview (wiring, verdicts not "
                         "recorded), check (the scenes' authored samples), reference (4x check)")
    ap.add_argument("--gpu-rows", type=int, help="studio-glsl: rows in every GPU dispatch, set by hand")
    a = ap.parse_args()
    budget = {} if a.gpu_rows is None else {"gpu_rows_per_dispatch": a.gpu_rows}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    for key in a.calibrations.split(","):
        try:
            if key == "convergence":
                by, pk = {}, {}
                for spp in cal.CONVERGENCE_SPP:
                    pk[spp], by[spp] = render(("mirror", "virtual", "direct"), a.engine, seeds, out, spp, budget=budget)
                rows = cal.check_convergence(by, pk, a.engine)
                cal.picture([by[s]["mirror"] for s in sorted(by)], out / f"{key}.png")
                names = ()
            else:
                names, check = cal.CALIBRATIONS[key]
                packets, images = render(names, a.engine, seeds, out, tier=a.tier, budget=budget)
                if key == "glass":
                    ref = out / "glass_reference.npz"
                    if not ref.exists():
                        np.savez(ref, *cal.glass_sphere_reference())
                    with np.load(ref) as z:
                        rows = check(images, packets, a.engine, reference=(z["arr_0"], z["arr_1"], z["arr_2"]))
                elif key == "newton_vector":
                    rows = check(images, packets, a.engine, vector=VECTOR)
                elif key == "painted_iris":
                    rows = check(images, packets, a.engine, vector=VECTOR, route=ROUTE)
                else:
                    rows = check(images, packets, a.engine)
                cal.picture([images[n] for n in names], out / f"{key}.png")
            report(key, rows, out, names, a.tier)
        except tp.UnsupportedOrder as reason:
            print(f"[{key}] UNSUPPORTED on {a.engine}: {reason}", flush=True)


if __name__ == "__main__":
    main()
