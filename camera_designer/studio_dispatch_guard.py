"""Strips of the Studio camera pass sized to a measured GPU time, under the TDR watchdog.

Windows resets the GPU when one submission runs past ~2 s (TDR); the driver then ends the
process (0xC0000409) and nothing is caught.  A camera dispatch covers ``rows_per_frame`` rows
of every path in them, and a path's cost depends on the scene and the launch (a bare sensor's
rays all start at its surface), so a fixed strip is not safe.

The guard starts a shot at one row, finishes and times every dispatch, and sizes the next strip
toward ``BUDGET_S``, at most doubling per strip and never above the accumulator's own
``rows_per_frame`` (its ceiling).  A strip that takes ``REFUSE_S`` refuses the shot with the measured
cost and its rows: a single path then costs a large part of the watchdog (the GPU runs a strip's
paths at once, so a strip is as slow as its slowest path) and no smaller strip can help.
After a strip over budget the next is one row, and strips are sized by the slowest strip seen (per row).
What no strip size can prevent is the first strip that reaches a sudden expensive region: it
runs at the height it already had.  A path's own cost is bounded in the shader, not here.

Tiled results do not depend on strip height (SensorAccumulator: seeds are per pixel and sample),
so the strip is pure scheduling.

``rows`` sets the level by hand: every strip has that height, none is resized and none refuses the shot. Keeping it
under the watchdog is then the caller's choice.
"""
from __future__ import annotations

import time

BUDGET_S = 0.25
REFUSE_S = 0.5


def manual_rows(rows):
    if type(rows) is not int or not 1 <= rows <= 64:
        raise ValueError("gpu_rows_per_dispatch must be an integer from 1 to 64")
    return rows


class DispatchGuard:
    def __init__(self, accumulator, budget_s: float = BUDGET_S, refuse_s: float = REFUSE_S, finish=None,
                 rows: int | None = None):
        if not 0.0 < budget_s < refuse_s < 2.0:
            raise ValueError("dispatch guard needs 0 < budget < refusal < the 2 s watchdog")
        self.rows = None if rows is None else manual_rows(rows)
        self.ceiling = self.rows or max(1, int(accumulator._rows_per_frame))
        self.budget_s, self.refuse_s = float(budget_s), float(refuse_s)
        self.dispatches = 0
        self.slowest_s_per_row = 0.0
        accumulator._rows_per_frame = self.rows or 1
        if finish is None:
            from OpenGL.GL import glFinish as finish
        self._finish = finish

    def tick(self, accumulator) -> float:
        """One strip at the current height; returns its GPU wall time and sizes the next."""
        row = int(accumulator._row_off)
        rows = min(int(accumulator._rows_per_frame), accumulator._h - row)
        self._finish()
        t0 = time.perf_counter()
        accumulator.tick(strips=1)
        self._finish()
        took = time.perf_counter() - t0
        self.dispatches += 1
        per_row = took / max(1, rows)
        self.slowest_s_per_row = max(self.slowest_s_per_row, per_row)
        if self.rows is None and took >= self.refuse_s:
            raise RuntimeError(
                f"camera dispatch of rows {row}..{row + rows - 1} ({accumulator._w} pixels each) took "
                f"{took:.2f} s ({took / max(1, rows * accumulator._w) * 1e3:.2f} ms per pixel-sample); "
                f"refused before the 2 s GPU watchdog")
        if self.dispatches <= 4 or took > self.budget_s:
            print(f"  [dispatch guard] rows {row}..{row + rows - 1} x {accumulator._w}: {took * 1e3:.1f} ms",
                  flush=True)
        if self.rows is not None:
            return took
        # Over budget: the slow part lies ahead and its cost is unknown, so one row next.  Else
        # sized by the slowest strip seen (per row), at most doubling.
        accumulator._rows_per_frame = 1 if took > self.budget_s else max(1, min(
            self.ceiling, 2 * rows, int(self.budget_s / max(self.slowest_s_per_row, 1e-6))))
        return took

    def report(self) -> dict:
        return {"version": 1, "level": "automatic" if self.rows is None else "manual", "budget_s": self.budget_s, "refuse_s": self.refuse_s,
                "ceiling_rows": self.ceiling, "dispatches": self.dispatches,
                "slowest_s_per_row": self.slowest_s_per_row}
