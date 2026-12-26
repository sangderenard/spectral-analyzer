import numpy as np
import pytest

from camera_designer.studio_static_light import (StaticLightScenes, basis_frames, term_label,
                                                 varying_emitter_gains)

EMISSION, RADIANCE = 5, 12


def _interval(laser, fill=0.5, pbr=1.0, **extra):
    return {'t0': 0.0, 't1': 1.0, 'pbr': [[pbr, 0.0]],
            'emitter_profiles': {'version': 1, 'records': [
                {'material': 0, 'profile': 'laser', 'revision': 1, 'gain': laser, 'filter': None},
                {'material': 1, 'profile': 'fill', 'revision': 1, 'gain': fill, 'filter': None}]}, **extra}


def test_only_the_gains_that_change_are_varying():
    assert varying_emitter_gains([_interval(0.0), _interval(0.99), _interval(0.998)]) == [0]
    assert varying_emitter_gains([_interval(0.5), _interval(0.5)]) == []
    assert varying_emitter_gains([_interval(0.0), _interval(0.9, pbr=2.0)]) is None
    assert varying_emitter_gains([_interval(0.0), _interval(0.9, vertices=[])]) is None
    other = _interval(0.9)
    other['emitter_profiles']['records'][1]['filter'] = [1.0, 0.5, 0.5]
    assert varying_emitter_gains([_interval(0.0), other]) is None


def _scene(gains):
    """The scene builder's behaviour (scene_builder, measured 2026-12-05): an emitter at gain > 0
    has flag 1, its emission colour, radiance and band emission x gain, and a material id
    re-registered per gain; at gain 0 it is an ordinary surface (flag 0, albedo 0.04)."""
    triangle_material = np.array([0, 1, 1])
    ids = np.array([2 if gains[0] > 0 else 0, 1, 1], np.uint32)       # laser id moves with its state
    shade = np.zeros((3, 16), np.float32)
    materials = np.zeros((3, 32, 12), np.float32)
    materials[:, :, 0] = np.arange(32)
    power = {0: np.arange(1, 33, dtype=np.float64), 1: 2.0 * np.ones(32)}
    for row, material in enumerate(triangle_material):
        on = gains[material] > 0
        shade[row, 8:11] = [0.0, 1.0, 0.0] if on else [0.04, 0.04, 0.04]
        shade[row, 11] = float(on)
        shade[row, RADIANCE] = np.float32(5.118704 * gains[material]) if on else 0.0
        materials[ids[row], :, EMISSION] = np.float32(power[material] * gains[material])
    shade[:, 14] = ids.view(np.float32)
    triangles = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    return (np.zeros((3, 16), np.float32), shade, materials.reshape(-1, 12), triangles,
            None, None, None, np.zeros((0, 12), np.float32))


def _scenes():
    calls = []

    def prepare(camera, profiles):
        gains = {record['material']: record['gain'] for record in profiles['records']}
        calls.append(gains)
        return _scene(gains), 'spheres'
    return StaticLightScenes([0], prepare), calls


def _emission(scene):
    return scene[1][:, RADIANCE], scene[2].reshape(-1, 32, 12)[:, :, EMISSION]


def test_a_slice_rewrites_only_the_varying_light():
    from camera_designer.studio_native_emitters import timed_light_buffers
    scenes, calls = _scenes()
    camera = {}
    baseline = _scene({0: 1.01, 1: 1.02})
    for laser in (0.0, 0.9907062748153256, 0.9977, 0.0):
        scene, spheres = scenes.scene(camera, _interval(laser)['emitter_profiles']['records'])
        direct = _scene({0: laser, 1: 0.5})
        # as installed: read against the prepared baseline identities
        got, want = timed_light_buffers(baseline, scene), timed_light_buffers(baseline, direct)
        assert spheres == 'spheres' and np.allclose(got[0], want[0], rtol=1e-6, atol=0)
        assert np.allclose(got[1], want[1], rtol=1e-6, atol=0)
        assert np.array_equal(got[0][:, 8:12], want[0][:, 8:12])         # surface states exact
    # pattern off: one prepare; pattern on: unit and doubled
    assert calls == [{0: 0.0, 1: 0.5}, {0: 1.0, 1: 0.5}, {0: 2.0, 1: 0.5}]
    assert scenes.report()['scenes_prepared'] == 3


def test_a_gain_that_changes_another_shading_column_is_refused():
    def prepare(camera, profiles):
        gains = {record['material']: record['gain'] for record in profiles['records']}
        scene = list(_scene(gains))
        scene[1] = scene[1].copy()
        scene[1][:, 0] = gains[0]
        return tuple(scene), None
    with pytest.raises(ValueError, match='not gain-only'):
        StaticLightScenes([0], prepare).scene({}, _interval(0.5)['emitter_profiles']['records'])


def test_a_loop_becomes_its_basis_terms_by_on_pattern():
    gains = (5.0, 0.0, 0.5, 1.0)
    intervals = [dict(_interval(gain), t0=0.1 * i, t1=0.1 * (i + 1), sensor_integrating=i > 0)
                 for i, gain in enumerate(gains)]
    terms = basis_frames(intervals, [0], lambda item: 3 if item['t0'] > 0.25 else 1, lambda pattern: True)
    # the slice before the shutter (gain 5) integrates nothing; off and on slices are separate patterns
    assert [term_label(term) for term in terms] == ['constant|on:', 'constant|on:0', 'emitter:0|on:0']
    assert np.allclose([term['basis_weight_s'] for term in terms], [0.1, 0.2, 0.15])
    assert all(np.isclose(b['t0'], a['t1']) for a, b in zip(terms, terms[1:]))
    assert {term['basis_sweeps'] for term in terms} == {3}
    # a pattern whose constant light is dark is not traced
    terms = basis_frames(intervals, [0], lambda item: 1, lambda pattern: pattern == ())
    assert [term_label(term) for term in terms] == ['constant|on:', 'emitter:0|on:0']


def test_the_basis_terms_sum_to_the_slice_scene():
    scenes, _ = _scenes()
    records = _interval(0.7)['emitter_profiles']['records']
    constant = _emission(scenes.term_scene({}, records, (0,), None)[0])
    laser = _emission(scenes.term_scene({}, records, (0,), 0)[0])
    whole = _emission(scenes.scene({}, records)[0])
    for c, l, w in zip(constant, laser, whole):
        assert np.allclose(c + 0.7 * l, w, rtol=1e-6, atol=0)
    # the laser face is an emitter at zero radiance in the constant term, exactly
    assert constant[0][0] == 0.0 and np.all(constant[1][2] == 0.0)
    assert scenes.constant_light({}, records, (0,)) and scenes.constant_light({}, records, ())
