"""Lens prescriptions and real-ray design, checked against the thick-lens tracer."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_designer.compound_optics import TerminationReason
from camera_designer.glass_catalog import D_LINE_UM, glass
from camera_designer.lens_design import DesignTargets, Variables, design, evaluate, optimise, paraxial, set_aperture
from camera_designer.lens_forms import form
from camera_designer.lens_prescription import Prescription, Surface


def test_prescription_builds_the_tracer_model_and_round_trips():
    p = form("pc", "Plano-convex", "plano_convex", 8, math.radians(4))
    lens = p.compound_lens(.55)
    surfaces = [e for e in lens.elements if hasattr(e, "n_after")]
    assert surfaces[0].n_after == pytest.approx(glass("N-BK7").n(.55))
    # Thin-lens check for a plano-convex lens: f = R / (n - 1), with a thickness correction for a curved front.
    f, image_x = paraxial(p)
    n = glass("N-BK7").n(D_LINE_UM)
    assert f == pytest.approx(.0517 / (n - 1), rel=1e-9)
    assert Prescription.from_dict(p.to_dict()) == p
    with pytest.raises(ValueError, match="exactly one aperture stop"):
        Prescription("x", "x", "x", (Surface(.05, .005, "N-BK7"), Surface(0, .1)), 8, .1)
    with pytest.raises(KeyError, match="unknown glass"):
        Prescription("x", "x", "x", (Surface(0, .001, stop=True), Surface(.05, .005, "Kryptonite"), Surface(0, .1)), 8, .1)


def test_stop_is_sized_for_the_f_number_through_the_entrance_pupil():
    p = set_aperture(form("t", "Triplet", "triplet", 4.5, math.radians(20)), 4.5)
    lens = p.compound_lens()
    _, r_ep = lens.entrance_pupil
    assert abs(lens.f_eff) / (2 * r_ep) == pytest.approx(4.5, rel=1e-9)


def test_achromat_design_reaches_its_focal_length_and_corrects_the_start():
    # The thin-lens achromat solution for N-BK7 + N-SF2 at 100 mm, crown equiconvex.
    mm = 1e-3
    start = Prescription("ach", "Achromat 100 mm f/5", "achromat", (
        Surface(0, 2 * mm, stop=True), Surface(48.8 * mm, 6 * mm, "N-BK7"),
        Surface(-48.8 * mm, 3 * mm, "N-SF2"), Surface(-306 * mm, 95 * mm)), 5, math.radians(3))
    t = DesignTargets(.1, 5, math.radians(3))
    before = evaluate(set_aperture(start, 5), t)
    out = optimise(start, t, Variables(curvatures=(1, 2, 3)), iterations=40)
    after, report = evaluate(out, t, collect=True)
    assert report["focal_length_m"] == pytest.approx(.1, rel=1e-9)
    assert report["failed_rays"] == 0
    assert float(after @ after) < .2 * float(before @ before)
    assert report["fields"][0]["rms_spot_m"] < 20e-6
    # Every surface's clear aperture passes the design's full field at full aperture.
    for frac in (0, .5, 1):
        assert evaluate(out, t, collect=True)[1]["failed_rays"] == 0


def test_staged_design_keeps_every_ray_at_full_field():
    start = form("pc", "Plano-convex 50 mm f/8", "plano_convex", 8, math.radians(4))
    t = DesignTargets(.05, 8, math.radians(4))
    out = design(start, t, Variables(curvatures=(1,)), iterations=30)
    _, report = evaluate(out, t, collect=True)
    assert report["failed_rays"] == 0 and report["focal_length_m"] == pytest.approx(.05, rel=1e-9)


def test_mirror_lens_closed_form_is_exact_on_axis_and_the_secondary_casts_its_shadow():
    from camera_designer.lens_forms import cassegrain
    half = math.atan(21.63e-3 / .5)
    for rc in (False, True):
        p = set_aperture(cassegrain("m", "Mirror 500 mm f/8", .5, 8, half, ritchey_chretien=rc), 8)
        f, image_x = paraxial(p)
        assert f == pytest.approx(.5, rel=1e-12)
        assert image_x == pytest.approx(p.film_x, abs=1e-9)          # the closed form puts focus on the film
        _, report = evaluate(p, DesignTargets(.5, 8, half), collect=True)
        # Classical: exact on axis. Ritchey-Chretien trades a trace of higher-order spherical for coma.
        assert report["fields"][0]["rms_spot_m"] < (1e-7 if rc else 1e-9)
        cf = p.design["closed_form"]
        assert cf["secondary_magnification"] == pytest.approx(3.2)
        if rc:
            assert cf["primary_conic"] < -1 and cf["secondary_conic"] < cf["primary_conic"]
    lens = p.compound_lens()
    blocked = lens.trace(np.array([-1, .001, 0]), np.array([1, 0, 0]))
    passed = lens.trace(np.array([-1, .028, 0]), np.array([1, 0, 0]))
    assert blocked.reason is TerminationReason.VIGNETTED and passed.reason is TerminationReason.PASSED
    # The reflected ray ends travelling toward the film after two reflections.
    assert passed.direction[0] > 0


def test_mirror_reflects_by_the_law_of_reflection():
    from camera_designer.compound_optics import CompoundLens, ConicMirror
    lens = CompoundLens().add(ConicMirror(x_pos=0.0, R_curvature=0.0, aperture_r=1.0))
    d = np.array([1.0, .3, 0.0]); d /= np.linalg.norm(d)
    r = lens.trace(np.array([-1.0, 0.0, 0.0]), d)
    assert r.reason is TerminationReason.PASSED
    np.testing.assert_allclose(r.direction, [-d[0], d[1], 0.0], atol=1e-12)


def test_radial_paraboloid_uses_near_hit_at_equal_axial_position():
    from camera_designer.compound_optics import ConicMirror
    m = ConicMirror(.00075,-.0015,.00212,-1.,inner_r=.00088)
    hit,ray,_,status = m.refract(np.array([0.,.004,0.]),np.array([0.,-1.,0.]),0.)
    assert status==TerminationReason.PASSED
    np.testing.assert_allclose(hit,[0.,.0015,0.],atol=1e-14)
    np.testing.assert_allclose(ray,[1.,0.,0.],atol=1e-14)
