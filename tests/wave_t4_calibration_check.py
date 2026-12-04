"""Run the closed-form calibrations of the native T4 wave solver and report each row.

usage: python tests/wave_t4_calibration_check.py [--calibrations rs_on_axis,talbot,...] [--out DIR]

Writes <out>/<calibration>.json and .png (T4's field and T4 against the exact law, from the
calibration's own refined grid) and <out>/overview.png (every drawn calibration).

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
    stamp = wave.build_stamp(); wave.STAMP.update(stamp)
    print(f"[build] native {stamp['native_sha256'][:12]} built {stamp['native_built']}"
          + (" -- SOURCES NEWER THAN BINARY" if stamp["sources_newer_than_binary"] else ""), flush=True)
    done = {}
    for key in a.calibrations.split(","):
        t0 = time.time()
        rows = wave.CALIBRATIONS[key]()
        seconds = time.time() - t0
        for row in rows:
            print(f"[{key}] {row['verdict']} {row['name']}: measured {row['measured']} expected {row['expected']} "
                  f"se {row['se']}", flush=True)
        print(f"[{key}] seconds: {seconds:.1f}", flush=True)
        ledger = wave.LEDGER.get(key)
        if ledger:
            print(f"[{key}] ledger: {json.dumps(ledger, default=float)}", flush=True)
        (out / f"{key}.json").write_text(json.dumps({"rows": rows, "seconds": seconds, "build": stamp,
                                                     "ledger": ledger}, indent=1, default=float))
        wave.picture(key, rows, out / f"{key}.png")
        done[key] = rows
    wave.overview(done, out / "overview.png")
    named = wave.undecided(done)
    print(f"[summary] {len(named)} rows are not a clean PASS (PASS-TOL, INCONCLUSIVE, FAIL):", flush=True)
    for line in named:
        print(f"[summary]   {line}", flush=True)
    (out / "undecided.txt").write_text("".join(f"{line}\n" for line in named), encoding="utf-8")


if __name__ == "__main__":
    main()
