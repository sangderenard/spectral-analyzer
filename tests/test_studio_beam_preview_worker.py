"""Native Studio beam worker accepts the canonical Studio photo scene packet."""
import json
import struct
import numpy as np
import scene_orders

from camera_designer.obj_loader import load_obj
from camera_software.render_assets import RenderAssetCatalog, ink_order_for_request, plan_ink_atlas_bake
from camera_software.studio_atlas_rest import _obj_text, _packet, _studio_points, build_studio_atlas_upload
from camera_designer.studio_beam_preview_worker import render


def test_beam_worker_uses_admitted_fixture_triangle_identity(tmp_path):
    request = plan_ink_atlas_bake(('A',), RenderAssetCatalog()).next_request
    job = scene_orders.resolved_jobs(ink_order_for_request(request))[0]
    glyph = _studio_points(scene_orders._glyph_triangles(job, job['planes'][0]))
    vertices, _, _, _ = load_obj(_obj_text((glyph - [0, 0, .18]) / .1), None)
    asset = {'digest': 'a' * 64, 'geometry': {'vertices': vertices.reshape(-1).tolist()}}
    packed = _packet(asset)
    upload = build_studio_atlas_upload(request, asset, shutter_seconds=.2, substeps=2)
    config_size = struct.unpack_from('<I', upload, 4)[0]
    config = json.loads(upload[16:16 + config_size])
    config['fixtures']['optics_receiver_candidates'] = [
        {'material': 1, 'receiver': 'laser:test', 'frame_gain': True}]
    payload = tmp_path / 'scene.npz'
    np.savez(payload, vertices=packed['positions'].reshape(-1, 3, 3),
             material_ids=packed['id'],
             pbr=np.asarray(config['object_snapshot']['materials']['tables']['pbr']['data'],
                            np.float32).reshape(-1, 16))
    configuration = tmp_path / 'config.json'
    configuration.write_text(json.dumps(config), encoding='utf-8')
    result = render(payload, configuration)
    assert result['laser_triangles'] > 0
    assert result['roots'] > 0
    assert result['records'] > 0
    assert result['segments']
    assert {row['laser_id'] for row in result['segments']} == {'test'}
