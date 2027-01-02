"""Actual native Studio T5 beam records drive the preview selection."""
import json
import numpy as np
import pytest

pytest.importorskip('_spectral_kernels')

from tests.test_studio_native_emitters import fixture
from camera_designer.studio_native_emitters import native_emissive_sources
from camera_designer.studio_t5_scene import trace_native_studio_beams


@pytest.mark.parametrize('bounce_limit', (3, 96))
def test_native_beam_preview_keeps_traced_segments_and_bounded_top_k(bounce_limit):
    base = fixture((0., 5., 0.))
    bounds = [[-.1, -.1, -.1], [4., 4., 4.]]
    scene = (*base, None, None,
             (np.asarray(bounds[0], np.float32),
              np.asarray(bounds[1], np.float32)), None)
    roots = native_emissive_sources(scene, [.45, .55, .65],
                                    ray_budget=120, seed=7)
    laser_roots = roots[roots[:, 7] == 1]
    assert len(laser_roots) > 0
    result = trace_native_studio_beams(
        scene, [.45, .55, .65], None, laser_roots,
        bounds_m=bounds, max_bounces=bounce_limit, top_k_per_bounce=4,
        seed=7, timeout_s=15.)
    assert result['roots'] == len(laser_roots)
    assert result['records'] > 0
    assert 0 < len(result['segments']) <= 4 * bounce_limit
    assert any(segment['kind'] == 'strike' and segment['hit_triangle'] == 1
               for segment in result['segments']), 'native paths hit the intervening triangle'
    for segment in result['segments']:
        assert segment['kind'] in ('strike', 'miss')
        assert 0 <= segment['bounce'] < bounce_limit
        assert segment['strength'] > 0
        assert np.all(np.asarray(segment['end_m']) <= bounds[1])
        assert np.all(np.asarray(segment['end_m']) >= bounds[0])
        assert np.linalg.norm(np.asarray(segment['end_m']) -
                              np.asarray(segment['start_m'])) > 0


def test_native_top_k_preserves_each_placed_laser_when_one_is_brighter():
    base = fixture((0., 5., 0.))
    bounds = [[-.1, -.1, -.1], [4., 4., 4.]]
    scene = (*base, None, None,
             (np.asarray(bounds[0], np.float32),
              np.asarray(bounds[1], np.float32)), None)
    roots = native_emissive_sources(scene, [.45, .55, .65], ray_budget=120, seed=11)
    result = trace_native_studio_beams(
        scene, [.45, .55, .65], None, roots,
        bounds_m=bounds, max_bounces=1, top_k_per_bounce=1,
        source_groups={0: 'green', 1: 'violet'}, seed=11, timeout_s=15.)
    assert {segment['source_triangle'] for segment in result['segments']} == {0, 1}
    assert len(result['segments']) == 2
    assert result['selection'] == 'native T5 amplitude top-k per laser per bounce'


def test_native_beam_scan_archives_every_record_without_changing_visible_selection(tmp_path):
    base = fixture((0., 5., 0.))
    bounds = [[-.1, -.1, -.1], [4., 4., 4.]]
    scene = (*base, None, None,
             (np.asarray(bounds[0], np.float32), np.asarray(bounds[1], np.float32)), None)
    roots = native_emissive_sources(scene, [.45, .55, .65], ray_budget=120, seed=7)
    receipt = {'object_digest': 'a' * 64, 'scene_digest': 'b' * 64,
               'source': {'groups': {'0': 'table-light:1'}},
               'gimbal_pose': {'jointYaw': 12},
               'spectrum': {'mode': 'fixed:3', 'wavelengths_um': [.45, .55, .65]},
               'transport': {'kernel': 'native-t5', 'max_bounces': 3}}
    result = trace_native_studio_beams(
        scene, [.45, .55, .65], None, roots, bounds_m=bounds,
        max_bounces=3, top_k_per_bounce=2, source_groups={0: 'table-light:1', 1: 'table-light:1'},
        seed=7, timeout_s=15., archive_output_root=tmp_path, archive_receipt=receipt)
    manifest = json.loads((tmp_path / ('a' * 64) / 'runs' / result['archive_run'] / 'manifest.json').read_text())
    assert manifest['counts']['records'] == result['records'] > len(result['segments'])
    assert manifest['counts']['roots'] == result['roots'] == len(roots)
    assert manifest['receipt'] == receipt
    assert len(result['segments']) <= 6
