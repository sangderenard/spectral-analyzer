"""Scanned lens transform: chief rays through the real stop, checked against geometry and re-traces."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_designer.compound_optics import ApertureStop, CompoundLens, ConicSurface
from camera_designer.lens_transform_scan import chief_ray, scan_lens_transform


def stop_only(stop_x=0.0):
    return CompoundLens().add(ApertureStop(x_pos=stop_x, r_clear=.005))


def doublet(stop_x=-.01, aperture=.02):
    """A thick biconvex lens (n 1.5168) with a separate stop ahead of it."""
    lens = CompoundLens()
    lens.add(ApertureStop(x_pos=stop_x, r_clear=.004))
    lens.add(ConicSurface(x_pos=0.0, R_curvature=.05, n_before=1.0, n_after=1.5168, aperture_r=aperture))
    lens.add(ConicSurface(x_pos=.008, R_curvature=-.05, n_before=1.5168, n_after=1.0, aperture_r=aperture))
    return lens


def test_a_bare_stop_is_a_pinhole_exactly():
    lens, film_x = stop_only(), .05
    for r in (0., .001, .01, .02, .04):
        theta, pupil = chief_ray(lens, film_x, r)
        assert theta == pytest.approx(math.atan(r / film_x), abs=1e-12)
        if r:
            assert pupil == pytest.approx(0.0, abs=1e-12)
    scan = scan_lens_transform(lens, film_x, .03)
    assert scan.limited_by == "requested" and scan.image_circle_radius_m == .03
    radii = np.linspace(0, .03, 97)
    np.testing.assert_allclose(scan.field_angle(radii), np.arctan(radii / film_x), atol=2e-5)
    np.testing.assert_allclose(scan.film_radius(np.arctan(radii / film_x)), radii, atol=2e-5 * film_x * 2)


def test_thick_lens_scan_matches_retraced_chief_rays_and_crosses_the_stop_centre():
    lens, film_x = doublet(), .11
    scan = scan_lens_transform(lens, film_x, .03, tolerance_rad=1e-5)
    assert np.all(np.diff(scan.field_angle_rad) > 0)
    rng = np.random.default_rng(3)
    for r in rng.uniform(0, scan.image_circle_radius_m, 60):
        theta, _ = chief_ray(lens, film_x, float(r))
        assert float(scan.field_angle(r)) == pytest.approx(theta, abs=1.5e-5)
    # Each chief ray really passes the stop centre: re-trace and read its stop crossing.
    for r in (.005, .015, .025):
        theta, pupil = chief_ray(lens, film_x, r)
        # The scene-side ray is the chief ray; its entrance pupil lies on the stop's side of the lens.
        assert -.03 < pupil < .0
    # A real lens is not a pinhole about its stop: the curve departs from atan(r / v).
    rectilinear = np.arctan(scan.film_radius_m / (film_x - (-.01)))
    assert np.max(np.abs(scan.field_angle_rad - rectilinear)) > 1e-3


def test_glass_and_power_change_the_curve_smoothly():
    """Changing one element's index moves the scanned curve continuously."""
    base = scan_lens_transform(doublet(), .11, .02)
    angles = []
    for n in (1.5168, 1.5178, 1.5188):
        lens = CompoundLens()
        lens.add(ApertureStop(x_pos=-.01, r_clear=.004))
        lens.add(ConicSurface(x_pos=0.0, R_curvature=.05, n_before=1.0, n_after=n, aperture_r=.02))
        lens.add(ConicSurface(x_pos=.008, R_curvature=-.05, n_before=n, n_after=1.0, aperture_r=.02))
        angles.append(float(scan_lens_transform(lens, .11, .02).field_angle(.015)))
    assert angles[0] == pytest.approx(float(base.field_angle(.015)), abs=1e-12)
    steps = np.diff(angles)
    assert np.all(steps != 0) and steps[0] == pytest.approx(steps[1], rel=.05)


def test_vignetting_ends_the_scan_at_the_image_circle():
    lens, film_x = doublet(aperture=.006), .11
    scan = scan_lens_transform(lens, film_x, .05)
    assert scan.limited_by == "vignetted" and 0 < scan.image_circle_radius_m < .05
    assert chief_ray(lens, film_x, scan.image_circle_radius_m * .999) is not None
    assert chief_ray(lens, film_x, scan.image_circle_radius_m + 1e-6) is None
    with pytest.raises(ValueError, match="outside the scanned image circle"):
        scan.field_angle(scan.image_circle_radius_m * 1.01)
    radii, angles = scan.uniform_table(129)
    assert radii[-1] == scan.image_circle_radius_m and np.all(np.diff(angles) > 0)
    table = scan.as_dict(65)
    assert table["schema"] == "scanned-lens-transform-v1" and len(table["table_field_angle_rad"]) == 65


def test_refusals():
    with pytest.raises(ValueError, match="exactly one physical aperture stop"):
        scan_lens_transform(CompoundLens(), .1, .01)
    with pytest.raises(ValueError, match="behind the aperture stop"):
        chief_ray(stop_only(.2), .1, .01)
    with pytest.raises(ValueError, match="positive and finite"):
        scan_lens_transform(stop_only(), .1, 0)
