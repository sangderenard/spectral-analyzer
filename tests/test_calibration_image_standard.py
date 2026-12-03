"""STUDIO_CALIBRATION_IMAGE_STANDARD.md: verdicts, samples factor and the convergence slope row."""
import numpy as np

from camera_designer.studio_transport_calibrations import _row, _info


def test_good_enough_rule():
    assert _row("r", 1.01, 1.0, .005, .02)["verdict"] == "PASS"            # se <= 0.02/3
    noisy = _row("r", 1.01, 1.0, .01, .02)                                  # se > 0.02/3
    assert noisy["verdict"] == "INCONCLUSIVE" and noisy["passed"] is None
    assert np.isclose(noisy["samples_factor"], (.01 / (.02 / 3)) ** 2, rtol=1e-3)
    # Within 3 se but outside the tolerance used to pass; a noisy image cannot pass now.
    assert _row("r", 1.05, 1.0, .02, .02)["verdict"] == "INCONCLUSIVE"
    assert _row("r", 1.10, 1.0, .02, .02)["verdict"] == "FAIL"
    tol_only = _row("x", .101, .1, float("nan"), .003, relative=False)
    assert tol_only["verdict"] == "PASS-TOL" and tol_only["passed"] is True and tol_only["samples_factor"] is None
    assert _row("x", .11, .1, float("nan"), .003, relative=False)["verdict"] == "FAIL"
    info = _info(_row("x", .11, .1, float("nan"), .003, relative=False))
    assert info["verdict"] == "INFO" and info["passed"] is None


def test_per_band_rule_takes_the_worst_band():
    row = _row("r", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [.001, .001, .01], .02)
    assert row["verdict"] == "INCONCLUSIVE"
    assert np.isclose(row["samples_factor"], (.01 / (.02 / 3)) ** 2, rtol=1e-3)
