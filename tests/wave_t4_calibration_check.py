"""Run the closed-form calibrations of the native T4 wave solver and report each row.

usage: python tests/wave_t4_calibration_check.py [--calibrations rs_on_axis,talbot,...] [--out DIR]

Calibrations: camera_designer/wave_t4_calibrations.py.  Verdicts follow
STUDIO_CALIBRATION_IMAGE_STANDARD.md; T4 is deterministic, so a row's error bar is its
grid-refinement difference (same window, half the pitch).
"""
import argparse
import json
import time
from pathlib import Path

from camera_designer import wave_t4_calibrations as wave


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrations", default=",".join(wave.CALIBRATIONS))
    ap.add_argument("--out", default="exposures/wave_t4_calibrations")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for key in a.calibrations.split(","):
        t0 = time.time()
        rows = wave.CALIBRATIONS[key]()
        seconds = time.time() - t0
        for row in rows:
            print(f"[{key}] {row['verdict']} {row['name']}: measured {row['measured']} expected {row['expected']} "
                  f"se {row['se']}", flush=True)
        print(f"[{key}] seconds: {seconds:.1f}", flush=True)
        (out / f"{key}.json").write_text(json.dumps({"rows": rows, "seconds": seconds}, indent=1))


if __name__ == "__main__":
    main()
