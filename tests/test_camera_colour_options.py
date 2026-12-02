"""Camera colour options live on the camera manifest (colour audit 2026-12-02, step 7)."""
import copy

import pytest

from camera_software.camera_manifest import default_camera_manifest, resolve_camera_manifest
import scene_orders


def _camera(**spectral_and_colour):
    manifest = {}
    if "lane_semantics" in spectral_and_colour:
        manifest["spectral"] = {"lane_semantics": spectral_and_colour["lane_semantics"]}
    if "sensor_response" in spectral_and_colour:
        manifest["colour"] = {"sensor_response": spectral_and_colour["sensor_response"]}
    return {"manifest": manifest}


def test_defaults_are_fixed_lanes_and_the_cie_observer():
    data = resolve_camera_manifest().mapping()
    assert data["spectral"]["lane_semantics"] == "fixed_spectral"
    assert data["colour"]["sensor_response"] == "cie_1931_2deg_observer"


def test_colour_options_do_not_move_optical_or_grid_compatibility():
    base = resolve_camera_manifest().mapping()["identity"]["compatibility"]
    film = resolve_camera_manifest(_camera(sensor_response="film_gaussians")).mapping()["identity"]
    assert film["compatibility"] == base
    assert film["manifest_hash"] != resolve_camera_manifest().mapping()["identity"]["manifest_hash"]


def test_unknown_options_are_rejected():
    with pytest.raises(ValueError, match="lane_semantics"):
        resolve_camera_manifest(_camera(lane_semantics="rgb"))
    with pytest.raises(ValueError, match="sensor_response"):
        resolve_camera_manifest(_camera(sensor_response="guess"))


def test_continuous_manifest_derives_the_order_transport():
    assert scene_orders.manifest_transport(_camera()) is None
    transport = scene_orders.manifest_transport(_camera(lane_semantics="continuous_spectral_lut"))
    assert transport["domain"] == "continuous_spectral_lut"
    lanes = transport["lane_table"]["lanes"]
    assert len(lanes) == default_camera_manifest()["spectral"]["active_band_count"]
    lut = transport["lane_table"]["lookup_tables"][0]
    nm = sorted(299792458.0 / f * 1e9 for f in lut["frequency_knots_hz"])
    assert nm == pytest.approx([380.0, 780.0])
    # An order without authored transport takes the camera's; authored transport still wins.
    order = {"jobs": [{"camera": _camera(lane_semantics="continuous_spectral_lut")}]}
    assert scene_orders._transport(order)["domain"] == "continuous_spectral_lut"
    authored = copy.deepcopy(order); authored["transport"] = {"domain": "fixed_spectral", "frequencies_hz": [5e14]}
    assert scene_orders._transport(authored)["domain"] == "fixed_spectral"


def test_jobs_that_disagree_on_transport_are_refused():
    # Review c073edc5: transport is order-wide; --scene-job must not pick up another job's lanes.
    order = {"jobs": [{"id": "a", "camera": _camera()},
                      {"id": "b", "camera": _camera(lane_semantics="continuous_spectral_lut")}]}
    with pytest.raises(ValueError, match="different camera transports"):
        scene_orders._transport(order)
    agreeing = {"jobs": [{"id": "a", "camera": _camera(lane_semantics="continuous_spectral_lut")},
                         {"id": "b", "camera": _camera(lane_semantics="continuous_spectral_lut")}]}
    assert scene_orders._transport(agreeing)["domain"] == "continuous_spectral_lut"


def test_render_facing_readers_use_the_camera_transport():
    # Review ccc69853: pin the paths exposure_render_demo uses, on a valid order with no
    # top-level transport, not just _transport.
    import json
    order = json.load(open("configs/scene_orders/glyph_a_red_gloss.json", encoding="utf-8"))
    assert "transport" not in order
    order["jobs"][0]["camera"] = _camera(lane_semantics="continuous_spectral_lut")
    assert scene_orders.order_transport_rgb_weights(order) is None   # native per-ray sensor weighting
    lanes = default_camera_manifest()["spectral"]["active_band_count"]
    assert len(scene_orders.order_transport_frequencies(order)) == lanes
    lut = scene_orders.order_transport_lut_config(order)
    assert lut is not None and len(lut["lane_lut_index"]) == lanes
    with pytest.raises(ValueError, match=r"jobs\[1\] must be an object"):
        scene_orders._transport({"jobs": [order["jobs"][0], "not a job"]})
