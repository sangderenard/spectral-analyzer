"""The light state of a timed exposure as its unchanging scene plus sparse deltas (owner, 2026-12-05).

Every frame of a timed exposure, in every loop, is declared before the stream starts.  When those
frames share their geometry (no frame carries ``vertices``), their pbr rows and their named emitter
records except for the gains, a slice's scene differs from slice to slice only in the light of the
emitters whose gain varies.

What the scene builder does with a named emitter's gain (measured on the light table,
2026-12-05):
- gain > 0: the face is an emitter (scene_builder: shade[:, 11] = 1, shade[:, 8:11] its emission
  colour) and two columns scale exactly with the gain: shade[:, 12], the peak emission radiance,
  and MatBuf column 5, the band emission (studio_named_emitters.named_source_material: transport
  band power x gain).  The material id (shade[:, 14]) is re-registered per gain; the existing
  slice validator timed_light_buffers maps it back to the prepared identity.
- gain = 0: the face is not an emitter at all (flag 0, its authored albedo in 8:11).

So the light state is linear in the gains of the emitters that are on, and the set of emitters
that are on (a slice's on-pattern) selects the surface states.  For each on-pattern the scene is
prepared once with the pattern's emitters at unit gain (the others at zero), and once more per
emitter of the pattern at gain two; each is read through timed_light_buffers and must differ from
the unit scene only in the two emission columns.  Their difference is that emitter's unit light
(exact: doubling is exact in floating point), and the unit scene minus every unit light is the
pattern's constant light (the pattern's emitters at zero radiance, exactly).  A slice's scene is
constant + sum_m gain_m x unit_m; prepare_photo_geometry is not called for it.
"""
from __future__ import annotations

import json

import numpy as np

MAT_EMISSION_COLUMN = 5      # MatBuf: band emission, carried from a slice by timed_light_buffers
SHADE_RADIANCE_COLUMN = 12   # shade: peak emission radiance (scene_builder)
BASIS = 'emitter-gains-v1'


def varying_emitter_gains(intervals):
    """The sorted materials whose named emitter gain is the only declared change across a timed
    exposure's intervals ([] when nothing changes), or None when anything else changes: fixture
    vertices, pbr rows, or a record's profile, revision, filter or presence."""
    intervals = list(intervals)
    if not intervals or any('vertices' in item for item in intervals):
        return None

    def fixed(item):
        records = sorted((dict(record, gain=None) for record in item['emitter_profiles']['records']),
                         key=lambda record: record['material'])
        return json.dumps([np.asarray(item['pbr']).tolist(), records], sort_keys=True)
    first = fixed(intervals[0])
    if any(fixed(item) != first for item in intervals[1:]):
        return None
    gains = {}
    for item in intervals:
        for record in item['emitter_profiles']['records']:
            gains.setdefault(int(record['material']), set()).add(float(record['gain']))
    return sorted(material for material, values in gains.items() if len(values) > 1)


def basis_declared(config):
    """``exposure_basis``: None (time-sampled slices) or "emitter-gains-v1" (a gain-only
    exposure traced as its per-emitter basis; refused when anything but gains changes)."""
    value = config.get('exposure_basis')
    if value not in (None, BASIS):
        raise ValueError(f'exposure_basis must be None or {BASIS!r}')
    return value == BASIS


def _gains(records):
    return {int(record['material']): float(record['gain']) for record in records}


class StaticLightScenes:
    """Slice scenes of a gain-only timed exposure.  ``prepare(lane_camera, emitter_profiles)``
    prepares the lane's scene for those emitter records: (scene, spheres)."""

    def __init__(self, materials, prepare):
        self.materials = tuple(int(material) for material in materials)
        self._prepare = prepare
        self._patterns = {}
        self.prepared = 0
        self.slices = 0

    def pattern(self, records):
        """The varying emitters that are on (gain > 0) in these records."""
        gains = _gains(records)
        return tuple(material for material in self.materials if gains[material] > 0.0)

    @staticmethod
    def _profiles(records, gains):
        return {'version': 1, 'records': [dict(record, gain=gains.get(int(record['material']), record['gain']))
                                          for record in records]}

    def _basis(self, lane_camera, records, pattern):
        key = (id(lane_camera), pattern)
        if key not in self._patterns:
            from camera_designer.studio_native_emitters import timed_light_buffers
            unit_gains = {material: (1.0 if material in pattern else 0.0) for material in self.materials}
            unit, spheres = self._prepare(lane_camera, self._profiles(records, unit_gains))
            self.prepared += 1
            shade = np.asarray(unit[1], np.float32)
            mat = np.asarray(unit[2], np.float32).reshape(-1, 32, 12)
            lights = {}
            for material in pattern:
                doubled, _ = self._prepare(lane_camera, self._profiles(records, {**unit_gains, material: 2.0}))
                self.prepared += 1
                doubled_shade, doubled_mat, _ = timed_light_buffers(unit, doubled)
                other = np.ones(shade.shape[1], bool)
                other[SHADE_RADIANCE_COLUMN] = False
                if not np.array_equal(doubled_shade[:, other], shade[:, other]):
                    raise ValueError('a varying emitter gain changed a shading column other than its radiance; '
                                     'its light state is not gain-only')
                lights[material] = (
                    doubled_shade[:, SHADE_RADIANCE_COLUMN].astype(np.float64) - shade[:, SHADE_RADIANCE_COLUMN],
                    doubled_mat.reshape(-1, 32, 12)[:, :, MAT_EMISSION_COLUMN].astype(np.float64)
                    - mat[:, :, MAT_EMISSION_COLUMN])
            constant = (shade[:, SHADE_RADIANCE_COLUMN].astype(np.float64) - sum(r for r, _ in lights.values()),
                        mat[:, :, MAT_EMISSION_COLUMN].astype(np.float64) - sum(e for _, e in lights.values()))
            self._patterns[key] = (unit, spheres, constant, lights)
        return self._patterns[key]

    def _scene(self, unit, radiance, emission):
        shade = np.array(unit[1], np.float32, copy=True)
        shade[:, SHADE_RADIANCE_COLUMN] = radiance
        mat = np.array(unit[2], np.float32, copy=True).reshape(-1, 32, 12)
        mat[:, :, MAT_EMISSION_COLUMN] = emission
        self.slices += 1
        return (unit[0], shade, mat.reshape(-1, 12), *unit[3:])

    def scene(self, lane_camera, records):
        """The slice scene for these emitter records (gains read from them) and its spheres."""
        pattern = self.pattern(records)
        unit, spheres, (radiance, emission), lights = self._basis(lane_camera, records, pattern)
        gains = _gains(records)
        radiance, emission = radiance.copy(), emission.copy()
        for material, (unit_radiance, unit_emission) in lights.items():
            radiance += gains[material] * unit_radiance
            emission += gains[material] * unit_emission
        return self._scene(unit, radiance, emission), spheres

    def constant_light(self, lane_camera, records, pattern):
        """Whether anything emits in the pattern's constant light."""
        _, _, (radiance, emission), _ = self._basis(lane_camera, records, tuple(pattern))
        return bool(np.any(radiance > 0.0) or np.any(emission > 0.0))

    def term_scene(self, lane_camera, records, pattern, term):
        """A basis term's scene: term None is the pattern's constant light (its emitters at zero
        radiance); term m is emitter m alone at unit gain, every other emission zero, every
        surface in the pattern's state."""
        unit, spheres, constant, lights = self._basis(lane_camera, records, tuple(pattern))
        radiance, emission = constant if term is None else lights[int(term)]
        return self._scene(unit, radiance, emission), spheres

    def report(self):
        return {'varying_emitter_materials': list(self.materials), 'scenes_prepared': self.prepared,
                'patterns': sorted({pattern for _, pattern in self._patterns}),
                'slices': self.slices}


def basis_frames(intervals, materials, sweeps_of, constant_light):
    """One loop of a gain-only exposure as its linear basis (owner, 2026-12-05).

    The loop's sensor sum over its integrating slices, sum_s dt_s x image(slice s), is grouped by
    on-pattern P (which varying emitters have gain > 0, StaticLightScenes.pattern) and is exactly
    sum_P [ W_P x image(P constant) + sum_{m in P} W_Pm x image(P, m alone at unit gain) ], with
    W_P = sum_{s in P} dt_s and W_Pm = sum_{s in P} dt_s x g_m(s) (seconds; the time integral is
    exact for the declared slices, whatever their number).  Each term is one pseudo-slice laid end
    to end on a gain-seconds axis, so its duration is its weight and the existing slice machinery
    integrates it unchanged.  A term of zero weight is not traced; ``constant_light(pattern)``
    says whether a pattern's constant light emits at all.  ``sweeps_of(interval)`` is a slice's
    sweep count; every term sweeps the most of any slice."""
    integrating = [item for item in intervals if item.get('sensor_integrating', True)]
    if not integrating:
        raise ValueError('a timed exposure basis needs an integrating slice')
    records = integrating[0]['emitter_profiles']['records']
    groups = {}
    for item in integrating:
        gains = _gains(item['emitter_profiles']['records'])
        pattern = tuple(material for material in materials if gains[material] > 0.0)
        dt = float(item['t1']) - float(item['t0'])
        weights = groups.setdefault(pattern, {None: 0.0, **{material: 0.0 for material in pattern}})
        weights[None] += dt
        for material in pattern:
            weights[material] += dt * gains[material]
    sweeps = max(int(sweeps_of(item)) for item in integrating)
    frames, t = [], 0.0
    for pattern in sorted(groups):
        for term, weight in groups[pattern].items():
            if term is None and not constant_light(pattern):
                continue
            if not weight > 0.0:
                continue
            frames.append({'t0': t, 't1': t + weight, 'pbr': integrating[0]['pbr'],
                           'emitter_profiles': {'version': 1, 'records': [dict(record) for record in records]},
                           'basis_pattern': list(pattern), 'basis_term': term, 'basis_weight_s': weight,
                           'basis_sweeps': sweeps})
            t += weight
    if not frames:
        raise ValueError('every term of the timed exposure basis has zero weight')
    return frames


def term_label(frame):
    on = ','.join(str(material) for material in frame['basis_pattern'])
    return ('constant' if frame['basis_term'] is None else f"emitter:{frame['basis_term']}") + f'|on:{on}'
