"""A timed exposure streamed as repeated loops over its shutter interval (owner, 2026-12-04).

One loop integrates the whole interval once: every slice's state at its own sampled time, its
photons, its sweeps weighted by its share of the interval (radiance x seconds).  Each loop is an
independent Monte Carlo realization of the exposure: new time samples inside the strata (the
caller's frames), new sensor and photon seeds.  The published exposure is the mean of the loops,
so it keeps the units of one exposure while its noise falls as 1/sqrt(loops); a miss adds
nothing and costs only its ray.

The loops also measure their own convergence.  Loop k's image is the sensor sum after k loops
minus the sum after k-1; its per-band totals and per-cell values give the standard error of the
mean.  A declared ``relative_error`` stops the stream once every band with light has a total
within it.  A streamed exposure must also declare ``max_wall_seconds``: the stream never chases
the error past that wall time (it stops after the loop that crosses it), and ``max_loops`` bounds
it either way.  Each loop's wall seconds are kept by part (scene preparation, emission, sensor
sweeps), so the cost of managing time slices is measured beside the cost of sampling.
"""
from __future__ import annotations

import math
import time

import numpy as np

VERSION = 1


def settings(config, *, streamed: bool):
    """``exposure_convergence`` of a job: {"relative_error": r in (0, 1) or None,
    "max_wall_seconds": s > 0 (required when streamed)} -> ExposureLoops keywords."""
    value = config.get("exposure_convergence") or {}
    relative_error = value.get("relative_error")
    if relative_error is not None and not 0.0 < float(relative_error) < 1.0:
        raise ValueError("exposure convergence relative_error must lie in (0, 1)")
    wall = value.get("max_wall_seconds")
    if wall is None and streamed:
        raise ValueError("a streamed exposure declares exposure_convergence.max_wall_seconds")
    if wall is not None and not 0.0 < float(wall) < math.inf:
        raise ValueError("exposure convergence max_wall_seconds must be positive and finite")
    return {"relative_error": None if relative_error is None else float(relative_error),
            "max_wall_seconds": None if wall is None else float(wall)}


def frame_loops(config):
    """The job's loops: ``exposure_state_loops`` (lists of frames), or one loop of
    ``exposure_state_frames``; None for an untimed job."""
    loops = config.get("exposure_state_loops")
    frames = config.get("exposure_state_frames")
    if loops is not None and frames is not None:
        raise ValueError("a timed exposure declares exposure_state_frames or exposure_state_loops, not both")
    if loops is None:
        return None if frames is None else [frames]
    if not isinstance(loops, list) or not loops or not all(isinstance(item, list) and item for item in loops):
        raise ValueError("exposure_state_loops is a nonempty list of nonempty frame lists")
    return loops


class ExposureLoops:
    def __init__(self, max_loops: int, relative_error: float | None = None,
                 max_wall_seconds: float | None = None, clock=time.monotonic):
        if int(max_loops) < 1:
            raise ValueError("a streamed exposure has at least one loop")
        self.max_loops = int(max_loops)
        self.relative_error = relative_error
        self.max_wall_seconds = max_wall_seconds
        self._clock = clock
        self._start = clock()
        self._loop_start = self._start
        self.loop_seconds = []
        self.loop_parts = []
        self.loops = 0
        self._previous = None
        self._cell_s2 = None
        self._totals = []

    def add(self, raw_sum: np.ndarray, parts: dict | None = None) -> None:
        """Record a completed loop from the sensor's running sum (h, w, bands) and its wall
        seconds by part."""
        now = self._clock()
        self.loop_seconds.append(now - self._loop_start)
        self.loop_parts.append(dict(parts or {}))
        self._loop_start = now
        raw_sum = np.asarray(raw_sum, np.float64)
        image = raw_sum if self._previous is None else raw_sum - self._previous
        self._previous = raw_sum.copy()
        self._cell_s2 = image * image if self._cell_s2 is None else self._cell_s2 + image * image
        self._totals.append(image.reshape(-1, image.shape[-1]).sum(axis=0))
        self.loops += 1

    @property
    def scale(self) -> float:
        """Sum of loops -> mean loop (one exposure's units)."""
        return 1.0 / max(1, self.loops)

    def band_relative_errors(self):
        """Standard error of the mean over the loops, relative to it, per band (None below 2 loops
        or for a dark band)."""
        if self.loops < 2:
            return [None] * (len(self._totals[0]) if self._totals else 0)
        totals = np.asarray(self._totals)
        mean = totals.mean(axis=0)
        error = totals.std(axis=0, ddof=1) / math.sqrt(self.loops)
        return [float(e / m) if m > 0 else None for e, m in zip(error, mean)]

    def cell_relative_errors(self):
        """Per cell and band, the same relative standard error (NaN where dark), from the sum
        held by the sensor and the loops' squares held here."""
        if self.loops < 2:
            return None
        k = self.loops
        mean = self._previous / k
        variance = np.maximum(self._cell_s2 / k - mean * mean, 0.0) * k / (k - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(mean > 0, np.sqrt(variance / k) / mean, np.nan)

    def converged(self) -> bool:
        if self.relative_error is None or self.loops < 2:
            return False
        lit = [e for e in self.band_relative_errors() if e is not None]
        return bool(lit) and max(lit) <= self.relative_error

    @property
    def wall_seconds(self) -> float:
        return self._clock() - self._start

    @property
    def stop_reason(self) -> str | None:
        if self.converged():
            return "converged"
        if self.loops >= self.max_loops:
            return "max_loops"
        if self.max_wall_seconds is not None and self.loops and self.wall_seconds >= self.max_wall_seconds:
            return "max_wall_seconds"
        return None

    @property
    def finished(self) -> bool:
        return self.stop_reason is not None

    def report(self) -> dict:
        cells = self.cell_relative_errors()
        cell_quantiles = None
        if cells is not None:
            lit = cells[np.isfinite(cells)]
            if lit.size:
                cell_quantiles = {str(q): float(np.quantile(lit, q)) for q in (0.5, 0.9, 0.99)}
        parts = {}
        for loop in self.loop_parts:
            for key, value in loop.items():
                parts[key] = parts.get(key, 0.0) + float(value)
        total = sum(self.loop_seconds)
        return {"version": VERSION, "loops": self.loops, "max_loops": self.max_loops,
                "relative_error_target": self.relative_error, "converged": self.converged(),
                "max_wall_seconds": self.max_wall_seconds, "stop_reason": self.stop_reason,
                "wall_seconds": total, "seconds_per_loop": total / self.loops if self.loops else None,
                "seconds_by_part": parts,
                "part_shares": {key: value / total for key, value in parts.items()} if total > 0 else None,
                "band_relative_errors": self.band_relative_errors(),
                "cell_relative_error_quantiles": cell_quantiles,
                "normalization": "mean over loops of the seconds-weighted exposure"}
