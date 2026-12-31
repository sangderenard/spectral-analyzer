"""The phase slit slide: closed solids that make a true half-wave step, and lasers whose colours light it evenly."""
import numpy as np
import pytest

from camera_designer.studio_wave_slides import PlacedWaveSlide, slide_solids

SLIDE = {"form": "phase-slit-slide", "center_m": [0., .1, 0.], "axis": [0., 0., 1.], "clear_m": .012,
         "slit_width_m": 25e-6, "slit_height_m": .24e-3, "slit_spacing_m": 100e-6, "foil_thickness_m": 12e-6,
         "foil_material": "blackened_steel", "film_thickness_m": .467e-6, "film_glass": "N-BK7",
         "design_wavelength_m": 488e-9, "wave_window_m": .14e-3,
         "pairs": [{"name": "plain", "offset_y_m": 1e-3, "film_on": None},
                   {"name": "half-wave", "offset_y_m": -1e-3, "film_on": "+x"}]}


def test_the_foil_is_whole_except_for_its_four_slits():
    boxes = [(tri.min((0, 1)), tri.max((0, 1)), kind) for _, kind, _, tri in slide_solids(SLIDE)]
    for i, (low, high, _) in enumerate(boxes):
        for low2, high2, _ in boxes[i + 1:]:
            assert (np.minimum(high, high2) - np.maximum(low, low2)).min() < 1e-12
    metal = sum(np.prod(high - low) for low, high, kind in boxes if kind == "metal")
    assert metal == pytest.approx((.012 ** 2 - 4 * 25e-6 * .24e-3) * 12e-6, rel=1e-9)
    film, = [(low, high) for low, high, kind in boxes if kind == "film"]
    np.testing.assert_allclose(film[1] - film[0], [25e-6, .24e-3, .467e-6], rtol=1e-6)
    assert film[0][0] > 0. and film[1][1] < .1


def test_each_pair_has_a_window_that_holds_its_slits():
    turn = np.array([[0., 0, 1], [0, 1, 0], [-1, 0, 0]])
    slide = PlacedWaveSlide("slide", SLIDE, turn, np.array([1., 2, 3]))
    windows = dict(slide.windows())
    np.testing.assert_allclose(windows["plain"], [1., 2.101, 3.])
    np.testing.assert_allclose(windows["half-wave"], [1., 2.099, 3.])
    for name, _, where, tri in slide.solids():
        if name.startswith(("strip", "film")):
            reach = np.abs(tri.reshape(-1, 3) - windows[where[0]])
            assert reach.max() < SLIDE["wave_window_m"]


def test_every_colour_leaves_the_whole_face_of_its_emitter():
    from camera_designer.studio_native_emitters import native_emissive_sources
    from tests.test_studio_native_emitters import fixture
    rows = native_emissive_sources(fixture(), [.45, .55, .65], ray_budget=6000, seed=5, triangle_seeds=True)
    plain = native_emissive_sources(fixture(), [.45, .55, .65], ray_budget=6000, seed=5)
    for triangle, size in ((1, 1.), (2, 3.)):
        its = rows[rows[:, 7] == triangle]
        for band in np.unique(its[:, 8]):
            one = its[its[:, 8] == band]
            np.testing.assert_allclose(one[:, 1:3].mean(0), size / 3., atol=4 * size * .2357 / np.sqrt(len(one)))
            assert one[:, 10].sum() == pytest.approx(
                plain[(plain[:, 7] == triangle) & (plain[:, 8] == band), 10].sum(), rel=1e-6)


def test_a_ruling_is_whole_periods_of_bars_in_a_closed_mask():
    optic = {"form": "ruled-grating", "center_m": [0., .03, 0.], "axis": [0., 0., 1.], "clear_m": .025,
             "ruled_m": .24e-3, "pitch_m": 1e-3 / 300, "slit_width_m": .5e-3 / 300, "foil_thickness_m": .2e-6,
             "foil_material": "chrome_mirror", "wave_window_m": .14e-3}
    slide = PlacedWaveSlide("grating", optic, np.eye(3), np.zeros(3))
    (mask, _, _, _), (bars, _, _, tri) = slide.solids()
    assert (mask, bars) == ("mask", "bars")
    boxes = tri.reshape(-1, 36, 3)
    middles = .5 * (boxes.min(1) + boxes.max(1))[:, 0]
    assert len(middles) % 2 == 0            # a gap stands in the middle
    np.testing.assert_allclose(np.diff(middles), 1e-3 / 300, rtol=1e-9)
    np.testing.assert_allclose(np.ptp(boxes[..., 0], axis=1), .5e-3 / 300, rtol=1e-9)
    (name, center), = slide.windows()
    assert name == "ruling" and np.allclose(center, [0., .03, 0.])
    # every solid is closed and wound outward: its signed volume is its boxes' own
    for _, _, _, t in slide.solids():
        volume = np.einsum("ij,ij->i", t[:, 0] - center, np.cross(t[:, 1] - center, t[:, 2] - center)).sum() / 6.
        spans = np.ptp(t.reshape(-1, 36, 3), axis=1)
        assert volume == pytest.approx(np.prod(spans, axis=1).sum(), rel=1e-6)


def test_a_window_too_coarse_for_its_ruling_is_refused():
    from camera_designer.studio_wave_slides import wave_grid_m
    ruled = {"form": "ruled-grating", "pitch_m": 1e-3 / 300, "wave_grid_m": 1e-3 / 2400, "wave_window_m": 127.5e-3 / 2400}
    place = lambda **change: (PlacedWaveSlide("g", {**ruled, **change}, np.eye(3), np.zeros(3)),)  # noqa: E731
    assert wave_grid_m(()) == wave_grid_m((PlacedWaveSlide("s", SLIDE, np.eye(3), np.zeros(3)),)) == 2e-6
    assert wave_grid_m(place()) == 1e-3 / 2400
    with pytest.raises(ValueError, match="native window has 256"):
        wave_grid_m(place(wave_window_m=.14e-3))
    with pytest.raises(ValueError, match="do not resolve"):
        wave_grid_m(place(wave_grid_m=2e-6))


def test_a_turned_slide_is_drawn_where_it_is_traced():
    from camera_designer.light_bake_export import optic_bodies
    turn = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])        # its axis along +x, its slits upright
    at = np.array([.4, .2, -.1])
    placed = PlacedWaveSlide("slide", SLIDE, turn, at)
    composed = {**SLIDE, "axis": turn[:, 2].tolist(), "center_m": placed.world(SLIDE["center_m"]).tolist()}
    for (name, _, _, traced), (drawn_name, _, points, faces) in zip(placed.solids(), optic_bodies(composed), strict=True):
        assert name == drawn_name
        np.testing.assert_allclose(points[faces], traced, atol=1e-12)
    with pytest.raises(ValueError, match="upright"):
        optic_bodies({**SLIDE, "axis": [0., 1., 0.]})
