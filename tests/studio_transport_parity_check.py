"""Run transport parity orders locally and report each engine against its own law.

usage: python tests/studio_transport_parity_check.py [--engines studio-glsl,native-gpu-vcm,...]
           [--seeds 1,2,3,4] [--out DIR]

Builds the closed-form scenes (camera_designer.studio_parity_scenes), issues one
order per (scene, engine, seed), runs them in a plain loop (a Nodus work-stealing
pool takes the same orders and calls run_order as its build_scene), merges
sibling seeds and prints the mirror check.  Products are kept in --out by their
order hash, so a rerun skips finished orders.
"""
import argparse
import json
from pathlib import Path

from camera_designer import studio_parity_scenes as scenes
from camera_designer import studio_transport_parity as tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="studio-glsl,native-gpu-vcm,native-gpu")
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--out", default="exposures/transport_parity")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    packets = {name: tp.scene_packet(*scenes.build(name)) for name in ("mirror", "virtual", "direct")}
    seeds = [int(s) for s in a.seeds.split(",")]
    for engine in a.engines.split(","):
        merged = {}
        for name, scene in packets.items():
            try:
                orders = tp.split(scene, engine, [1] if engine == "studio-glsl" else seeds)
            except tp.UnsupportedOrder as reason:
                print(f"{engine:15s} {name:8s} UNSUPPORTED: {reason}")
                break
            products = []
            for order in orders:
                path = out / f"{tp.order_sha256(order)}.json"
                if not path.exists():
                    path.write_text(json.dumps(tp.run_order(order)))
                products.append(json.loads(path.read_text()))
                meta = tp.read_product(products[-1])["meta"]
                print(f"{engine:15s} {name:8s} seed {order['seed']} {meta['seconds']:7.1f} s")
            merged[name] = tp.merge(products)
        else:
            for row in tp.mirror_check(merged, packets, engine):
                print(f"{engine:15s} floor x {row['zone'][0]:+.2f}..{row['zone'][1]:+.2f} px {row['pixels']:5d} "
                      f"reflected/image-lamp {[round(x, 4) for x in row['measured']]} "
                      f"own law {[round(x, 4) for x in row['expected']]}")


if __name__ == "__main__":
    main()
