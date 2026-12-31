"""The camera pass's strips under the GPU watchdog (camera_designer.studio_dispatch_guard)."""
import pytest

from camera_designer import studio_dispatch_guard as dg


class _Accumulator:
    """Rows of a known cost (seconds per row); tick advances like SensorAccumulator."""

    def __init__(self, cost, w=384, rows_per_frame=16, clock=None):
        self._w, self._h, self._row_off, self._rows_per_frame = w, len(cost), 0, rows_per_frame
        self.cost, self.clock, self.strips = cost, clock, []

    def tick(self, strips=1):
        rows = min(self._rows_per_frame, self._h - self._row_off)
        self.strips.append((self._row_off, rows))
        self.clock[0] += sum(self.cost[self._row_off:self._row_off + rows])
        self._row_off = (self._row_off + rows) % self._h


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(dg.time, "perf_counter", lambda: now[0])
    return now


def test_strips_start_at_one_row_double_and_stop_at_the_ceiling(clock):
    acc = _Accumulator([0.002] * 100, clock=clock)
    guard = dg.DispatchGuard(acc, finish=lambda: None)
    while acc._row_off or not acc.strips:
        guard.tick(acc)
    assert [r for _, r in acc.strips][:6] == [1, 2, 4, 8, 16, 16]
    assert sum(r for _, r in acc.strips) == 100


def test_an_over_budget_strip_is_followed_by_one_row_and_a_slow_row_is_refused(clock):
    acc = _Accumulator([0.002] * 31 + [0.03] * 16 + [0.6] * 3, clock=clock)
    guard = dg.DispatchGuard(acc, finish=lambda: None)
    with pytest.raises(RuntimeError, match=r"rows 47\.\.47 "):
        for _ in range(100):
            guard.tick(acc)
    assert acc.strips == [(0, 1), (1, 2), (3, 4), (7, 8), (15, 16), (31, 16), (47, 1)]
    assert guard.slowest_s_per_row == pytest.approx(0.6)


def test_strips_are_sized_by_the_slowest_strip_seen(clock):
    acc = _Accumulator([0.002] * 31 + [0.02] * 16 + [0.002] * 60, clock=clock)
    guard = dg.DispatchGuard(acc, finish=lambda: None)
    for _ in range(11):
        guard.tick(acc)
    # rows 31..46 run at 20 ms a row (over budget): one row, then doubling up to 0.25 / 0.02 = 12
    assert acc.strips[5:] == [(31, 16), (47, 1), (48, 2), (50, 4), (54, 8), (62, 12)]


def test_budget_must_sit_under_the_watchdog():
    for budget, refuse in ((0.0, 0.5), (0.5, 0.25), (0.25, 2.0)):
        with pytest.raises(ValueError):
            dg.DispatchGuard(_Accumulator([0.0], clock=[0.0]), budget, refuse, finish=lambda: None)


def test_a_manual_level_is_neither_resized_nor_refused(clock):
    acc = _Accumulator([0.002] * 12 + [0.6] * 6, clock=clock)
    guard = dg.DispatchGuard(acc, finish=lambda: None, rows=3)
    for _ in range(6):
        guard.tick(acc)
    assert acc.strips == [(0, 3), (3, 3), (6, 3), (9, 3), (12, 3), (15, 3)]
    assert guard.report()["level"] == "manual"
    with pytest.raises(ValueError, match="gpu_rows_per_dispatch"):
        dg.DispatchGuard(_Accumulator([0.0], clock=[0.0]), finish=lambda: None, rows=0)
