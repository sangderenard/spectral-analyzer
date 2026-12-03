import json

import numpy as np
import pytest

from camera_designer import studio_parity_scenes as scenes
from camera_designer import studio_transport_parity as tp


def _packet(name):
    return tp.scene_packet(*scenes.build(name))


def test_scene_packets_are_content_addressed_and_round_trip():
    a, b = _packet("mirror"), _packet("mirror")
    assert a["sha256"] == b["sha256"] and a["sha256"] != _packet("virtual")["sha256"]
    payload = tp.scene_payload(json.loads(json.dumps(a)))
    assert payload["vertices"].shape[1:] == (3, 3) and len(payload["material_ids"]) == len(payload["vertices"])
    order = tp.make_order(a, "native-gpu-vcm", seed=3)
    assert tp.order_sha256(order) == tp.order_sha256(json.loads(json.dumps(order)))
    assert tp.order_sha256(order) != tp.order_sha256(tp.make_order(a, "native-gpu-vcm", seed=4))


def test_engines_declare_what_they_cannot_render():
    exact, mirror = _packet("glass_exact"), _packet("mirror")
    with pytest.raises(tp.UnsupportedOrder, match="exact-sphere"):
        tp.make_order(exact, "native-gpu")
    assert tp.make_order(exact, "native-cpu")["engine"] == "native-cpu"
    with pytest.raises(tp.UnsupportedOrder, match="seed is fixed"):
        tp.split(mirror, "studio-glsl", [1, 2])
    lens = json.loads(json.dumps(mirror)); lens["config"]["camera"]["optical_mode"] = "compound-four-group"
    with pytest.raises(tp.UnsupportedOrder, match="no native camera"):
        tp.make_order(lens, "native-cpu")
    assert len(tp.split(mirror, "native-gpu", [1, 2, 3])) == 3


def _product(scene, engine, seed, image):
    meta = {"scene": scene["sha256"], "engine": engine, "budget": tp.DEFAULT_BUDGET[engine],
            "seeds": [seed], "seconds": 1.0}
    return tp.descriptor(tp._npz_bytes(image=image, weight=np.float64(1.0), meta=np.array(json.dumps(meta))))


def test_sibling_products_merge_as_a_weighted_mean_and_strangers_do_not():
    scene = _packet("direct")
    p = [_product(scene, "native-gpu", s, np.full((2, 2, 3), float(s))) for s in (1, 2, 3)]
    merged = tp.read_product(tp.merge([tp.merge(p[:2]), p[2]]))
    assert merged["weight"] == 3 and np.allclose(merged["image"], 2.0) and merged["meta"]["seeds"] == [1, 2, 3]
    with pytest.raises(ValueError, match="sibling"):
        tp.merge([p[0], p[0]])
    with pytest.raises(ValueError, match="sibling"):
        tp.merge([p[0], _product(scene, "native-gpu-vcm", 2, np.zeros((2, 2, 3)))])


def test_each_engine_mirror_law_comes_from_its_own_lowered_material():
    mirror = _packet("mirror")
    cos_i = np.array([1.0, 0.5])
    studio = tp.mirror_expectation(mirror, "studio-glsl")(cos_i)
    native = tp.mirror_expectation(mirror, "native-gpu")(cos_i)
    assert np.allclose(studio, 0.85)                        # Studio shade row mat_in.x
    assert np.allclose(native[0], tp.conductor_reflectance(1.5, 3.0, 1.0))   # MatBuf conductor n+ik
    assert abs(tp.conductor_reflectance(1.5, 3.0, 1.0) - ((.5 ** 2 + 9) / (2.5 ** 2 + 9))) < 1e-12


def test_floor_zones_follow_the_studio_pinhole():
    mirror = _packet("mirror")
    zones, cos_i = tp.mirror_floor_zones(mirror, (64, 64, 3))
    assert all(z.sum() > 50 for z in zones) and not (zones[0] & zones[1]).any()
    assert np.all((cos_i > 0) & (cos_i <= 1))
