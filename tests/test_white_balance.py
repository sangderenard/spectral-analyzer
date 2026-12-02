"""As-shot white balance (colour audit 2026-12-02, step 9)."""
import numpy as np
import pytest

from camera_designer import marble_color_profile as mcp
from camera_designer.marble_preview_worker import scene_white_lines, WHITE_BALANCE_MODES
from camera_designer.studio_named_emitters import named_emitter, transport_band_power


def _lamp(key="led_cool_white", gain=1.0, filt=None):
    d, _ = named_emitter(key)
    return {"material": 0, "profile": key, "revision": d["revision"], "gain": gain, "filter": filt}


def test_reference_profile_is_unchanged_without_a_white():
    a, _ = mcp.sensor_to_linear_srgb(np.ones((1, 1, 3)))
    b, meta = mcp.sensor_to_linear_srgb(np.ones((1, 1, 3)), None, None)
    assert np.array_equal(a, b) and meta["white_balance"] is None
    assert meta["reference_white"].startswith("equal-power")


def test_the_scene_lamp_renders_neutral_as_shot():
    lines = np.asarray(transport_band_power(named_emitter("led_cool_white")[0], [.65, .55, .45], None), float)
    sensor = mcp.response_matrix() @ lines
    out, meta = mcp.sensor_to_linear_srgb(sensor[None, None, :].astype(float), None, lines)
    v = out[0, 0]
    assert np.allclose(v / v.max(), 1.0, atol=1e-6)
    assert meta["reference_white"].startswith("as shot") and len(meta["white_balance"]["xy"]) == 2
    ref, _ = mcp.sensor_to_linear_srgb(sensor[None, None, :].astype(float))
    assert not np.allclose(ref[0, 0] / ref[0, 0].max(), 1.0, atol=1e-2), "the reference white tints this lamp"


def test_undefined_white_falls_back_to_reference():
    for white in ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [np.nan, 1.0, 1.0]):
        _, meta = mcp.sensor_to_linear_srgb(np.ones((1, 1, 3)), None, white)
        assert isinstance(meta["white_balance"], str) and "reference white used" in meta["white_balance"]


def test_scene_white_is_the_bare_lamps_weighted_by_gain_and_ignores_gels():
    bare = np.asarray(transport_band_power(named_emitter("led_cool_white")[0], [.65, .55, .45], None), float)
    fixtures = {"emitter_profiles": {"version": 1, "records": [_lamp(gain=2.0, filt=[0, 1, 1]), _lamp(gain=0.0)]}}
    assert np.allclose(scene_white_lines(fixtures), 2.0 * bare)
    assert scene_white_lines({"emitter_profiles": {"version": 1, "records": [_lamp(gain=0.0)]}}) is None
    assert scene_white_lines({}) is None
    assert WHITE_BALANCE_MODES == ("as_shot", "reference")
