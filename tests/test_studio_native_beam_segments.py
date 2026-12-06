"""Actual native Studio T5 beam records drive the preview selection."""
import numpy as np
import pytest

pytest.importorskip('_spectral_kernels')

from tests.test_studio_native_emitters import fixture
from camera_designer.studio_native_emitters import native_emissive_sources
from camera_designer.studio_t5_scene import trace_native_studio_beams


def test_native_beam_preview_keeps_traced_segments_and_bounded_top_k():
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
        bounds_m=bounds, max_bounces=3, top_k_per_bounce=4,
        seed=7, timeout_s=15.)
    assert result['roots'] == len(laser_roots)
    assert result['records'] > 0
    assert 0 < len(result['segments']) <= 12
    assert any(segment['kind'] == 'strike' and segment['hit_triangle'] == 1
               for segment in result['segments']), 'native paths hit the intervening triangle'
    for segment in result['segments']:
        assert segment['kind'] in ('strike', 'miss')
        assert 0 <= segment['bounce'] < 3
        assert segment['strength'] > 0
        assert np.all(np.asarray(segment['end_m']) <= bounds[1])
        assert np.all(np.asarray(segment['end_m']) >= bounds[0])
        assert np.linalg.norm(np.asarray(segment['end_m']) -
                              np.asarray(segment['start_m'])) > 0
