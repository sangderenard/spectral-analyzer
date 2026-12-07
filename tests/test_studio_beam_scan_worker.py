"""A placed Studio table emitter drives an archived native worker scan."""
import json
import numpy as np
import pytest

pytest.importorskip("_spectral_kernels")

from camera_designer.studio_beam_preview_worker import render
from camera_designer.studio_transport_archive import native_boundary_graph_rows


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
    assert result["archive_counts"]["crossings"] > 0
    folder = tmp_path / "archive" / ("a" * 64) / "runs" / result["archive_run"]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["receipt"]["source"]["root_count"] == result["roots"]
    assert "table-light:1" in manifest["receipt"]["source"]["groups"].values()
    boundary = manifest['receipt']['boundary']
    assert boundary['kind'] == 'passive-sphere-observer-v1'
    assert boundary['measurement'] == 'native-t1-complex-v1'
    assert manifest['boundary_sample_layout']['version'] == 1
    crossing_chunks = [chunk for chunk in manifest['chunks'] if chunk['file'].startswith('crossings-')]
    crossings = np.concatenate([np.load(folder / chunk['file'])['point_m']
                                for chunk in crossing_chunks])
    with np.load(folder / crossing_chunks[0]['file']) as first_crossings:
        assert first_crossings['amp_re'].dtype == np.float64
        assert first_crossings['frequency_hz'].shape[1] == 32
        assert np.all((first_crossings['n_bands'] >= 1) &
                      (first_crossings['n_bands'] <= 32))
        assert np.all(first_crossings['path_id'] > 0)
    assert len(crossings) == result['archive_counts']['crossings']
    assert np.allclose(np.linalg.norm(crossings - boundary['center_m'], axis=1),
                       boundary['radius_m'], atol=1e-6)
    transform = manifest['transform']
    rows = [json.loads(line) for line in (folder / transform['file']).read_text().splitlines()]
    assert len(rows) == transform['rows'] > 0
    assert any(row['edges'] for row in rows)
    assert all(row['entrance_points'] or row['exit_points'] for row in rows)
    assert all(all(0 <= entrance < len(row['entrance_points'])
                   and 0 <= exit_ < len(row['exit_points'])
                   for entrance, exit_ in row['edges']) for row in rows)
    assert all(all(len(point) == 3 for point in row['entrance_points'] + row['exit_points'])
               for row in rows)
    assert sum(len(row['exit_points']) for row in rows) == transform['exit_points']
    measured = list(native_boundary_graph_rows(folder))
    assert len(measured) == len(rows)
    assert sum(len(row['entrance']['point_local_m']) for row in measured) == transform['entrance_points']
    assert sum(len(row['exit']['point_local_m']) for row in measured) == transform['exit_points']
    assert sum(len(row['edges']) for row in measured) == transform['edges']
    assert all(np.isfinite(row['entrance']['amplitude']).all() and
               np.isfinite(row['exit']['amplitude']).all() for row in measured)
    assert all(np.all((row[side]['n_bands'] >= 1) & (row[side]['n_bands'] <= 32))
               for row in measured for side in ('entrance', 'exit'))
    scan_nm = [405., 450., 488., 532., 550., 594., 632.8, 650.]
    assert manifest["receipt"]["spectrum"]["wavelengths_um"] == pytest.approx([nm / 1000 for nm in scan_nm])
    root_chunks = [chunk for chunk in manifest["chunks"] if chunk["file"].startswith("roots-")]
    roots = np.concatenate([np.load(folder / chunk["file"])["source_rec12"]
                            for chunk in root_chunks])
    root_pdf = np.concatenate([np.load(folder / chunk["file"])["frequency_pdf_hz"]
                               for chunk in root_chunks])
    grid = 299792458. / (np.array(scan_nm) * 1e-9)
    assert manifest['receipt']['spectrum']['mode'] == 'mixed-continuous:8'
    assert np.all(root_pdf == 0.)  # this authored table light has no sampled SPD
    assert np.all(np.min(abs(roots[:, 8, None] - grid), axis=1) / roots[:, 8] < 2e-6)

    from camera_designer.studio_named_emitters import named_emitter
    config['fixtures']['optics_receiver_candidates'] = [{'material': 0, 'receiver': 'laser:p1'}]
    config['fixtures']['table_light_material_ids'] = []
    for key, band in [('laser_405nm_violet', 0), ('laser_450nm_blue', 1),
                      ('laser_488nm_cyan', 2), ('laser_532nm_green', 3),
                      ('laser_594nm_amber', 5), ('laser_633nm_HeNe', 6),
                      ('laser_650nm_red', 7)]:
        profile = named_emitter(key)[0]
        config['fixtures']['emitter_profiles'] = {'version': 1, 'records': [{
            'material': 0, 'profile': profile['key'], 'revision': profile['revision'],
            'gain': 1., 'filter': None}]}
        config_path.write_text(json.dumps(config))
        archive_root = tmp_path / f'laser-archive-{band}'
        laser = render(payload, config_path, archive_root)
        folder = archive_root / ('a' * 64) / 'runs' / laser['archive_run']
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['receipt']['source']['profiles']['p1'] == {
            'profile': key, 'revision': profile['revision']}
        root_files = [folder / chunk['file'] for chunk in manifest['chunks']
                      if chunk['file'].startswith('roots-')]
        roots = np.concatenate([np.load(path)['source_rec12'] for path in root_files])
        pdf = np.concatenate([np.load(path)['frequency_pdf_hz'] for path in root_files])
        nm = 299792458. / roots[:, 8].astype(float) * 1e9
        assert np.all(pdf > 0.) and np.isfinite(pdf).all(), key
        assert abs(nm.mean() - scan_nm[band]) < 1. and np.all(abs(nm - scan_nm[band]) < 10.), key
