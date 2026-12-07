"""A placed Studio table emitter drives an archived native worker scan."""
import json
import numpy as np
import pytest

pytest.importorskip("_spectral_kernels")

from camera_designer.studio_beam_preview_worker import render


def test_worker_archives_real_table_emitter_scan(tmp_path):
    # Subject triangles remain saved-mesh local coordinates; the fixture is
    # already in metre coordinates, as in the admitted Studio photo packet.
    vertices = np.array([[[0., -.4, 0.], [.4, 0., 0.], [0., .4, 0.]]], np.float32)
    subject = np.zeros((1, 16), np.float32)
    subject[0, :3] = .8
    subject[0, 3] = .5
    subject[0, 6] = 1.5
    subject[0, 7] = 1.
    fixture_vertices = [[-.01, -.01, .12], [.01, -.01, .12], [0., .01, .12]]
    fixture_pbr = [.8, .8, .8, .5, 0., 0., 1.5, 1.,
                   1., 1., 1., 0., 0., 0., 0., 0.]
    config = {
        "object_digest": "a" * 64, "object_center_m": [0., 0., .18],
        "object_rotation": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        "gimbal_pose": {"mountId": "subject-post", "yawDegrees": 0.},
        "scale_m": .025, "transport": "fixed:3", "sphere_coverage": "mesh",
        "max_bounces": 3, "emitter_sampling": {"ray_budget": 128, "seed": 7},
        "camera_visible": False,
        "fixtures": {
            "vertices": np.asarray(fixture_vertices).reshape(-1).tolist(),
            "material_ids": [0], "pbr": fixture_pbr,
            "optics_receiver_candidates": [],
            "table_light_material_ids": [0],
        },
    }
    payload = tmp_path / "scene.npz"
    np.savez(payload, vertices=vertices, material_ids=np.array([0], np.int32), pbr=subject)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    result = render(payload, config_path, tmp_path / "archive")
    assert result["archive_counts"]["roots"] > 0
    assert result["archive_counts"]["records"] > 0
    folder = tmp_path / "archive" / ("a" * 64) / "runs" / result["archive_run"]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["receipt"]["source"]["root_count"] == result["roots"]
    assert "table-light:1" in manifest["receipt"]["source"]["groups"].values()
