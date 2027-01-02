"""Bounded native T5 beam history for Marble Studio's current Phong scene.

The caller supplies the same admitted photo mesh/config arrays; no browser-side
surface law or decorative collision is substituted for native transport.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
import numpy as np

from camera_designer.studio_photo_geometry import prepare_photo_geometry
from camera_designer.studio_t5_scene import MAX_BEAM_ROOTS, trace_native_studio_beams


def _optics(elements, wavelengths):
    """(lenses, prisms, aperture graph, wave slides) of the placed optics for these lanes."""
    if not elements:
        return (), (), None, ()
    aperture_graph = None
    from camera_designer.marble_preview_worker import _add_engine_toy_path
    _add_engine_toy_path()
    from camera_designer.studio_optical_elements import (
        placed_plano_convex_lenses, placed_equilateral_prisms,
        placed_circular_apertures, compile_aperture_rim_graph)
    lenses = placed_plano_convex_lenses(elements, wavelengths)
    prisms = placed_equilateral_prisms(elements, wavelengths)
    from camera_designer.studio_wave_slides import placed_wave_slides
    slides = placed_wave_slides(elements)
    if any(item['kind'] == 'apertures' for item in elements):
        from engine_toy.studio_parts import studio_part_catalog
        catalogue = {part['key']: part for part in studio_part_catalog(include_instruments=False)['parts']}
        apertures = placed_circular_apertures(elements, catalogue)
        aperture_graph = compile_aperture_rim_graph(
            apertures, lane_count=len(wavelengths),
            patch_radius_m=60e-6, longitudinal_steps=8)
    return lenses, prisms, aperture_graph, slides


def _prepare(payload: Path, config_path: Path, archive_root: Path | None):
    """The prepared beam job, or None when it has no placed source: scene, lanes, sources and optics."""
    config = json.loads(config_path.read_text(encoding='utf-8'))
    fixture = config.get('fixtures')
    candidates = (fixture or {}).get('optics_receiver_candidates', [])
    if not isinstance(candidates, list):
        raise ValueError('native beam preview needs identified laser emitters')
    laser_materials = {int(item['material']): str(item['receiver'])[6:]
                       for item in candidates if isinstance(item, dict)
                       and str(item.get('receiver', '')).startswith('laser:')}
    # A placed bench lamp is a source of its own; its segments keep the lamp: prefix.
    laser_materials.update({int(item['material']): str(item['receiver'])
                            for item in candidates if isinstance(item, dict)
                            and str(item.get('receiver', '')).startswith('lamp:')})
    if archive_root is not None:
        table_materials = fixture.get('table_light_material_ids') or []
        if not isinstance(table_materials, list) or len(table_materials) > 2:
            raise ValueError('native scan needs identified table lights')
        laser_materials.update({int(material): f'table-light:{index+1}'
                                for index, material in enumerate(table_materials)})
        if not config.get('gimbal_pose'):
            raise ValueError('native scan needs the current Machine gimbal pose')
    if not laser_materials:
        return None
    with np.load(payload, allow_pickle=False) as saved:
        vertices = np.asarray(saved['vertices'], np.float32)
        material_ids = np.asarray(saved['material_ids'], np.int32)
        pbr = np.asarray(saved['pbr'], np.float32)
        if 'fixture_vertices' in saved.files:
            # A packaged house keeps its millions of triangles beside the config, as the photo worker takes them.
            fixture.update(vertices=saved['fixture_vertices'], material_ids=saved['fixture_material_ids'])
    # A declared beam_bands plan puts one lane on every laser line in use and
    # spreads the broadband lanes over the lamps' own spectral power
    # (studio_named_emitters.source_band_plan). Without one, the archive keeps
    # its seven named lines plus a 550 nm probe and the live preview the camera
    # RGB grid.
    band_plan = config.get('beam_bands')
    plan_report = None
    if band_plan is not None:
        from camera_designer.studio_named_emitters import source_band_plan
        if not isinstance(band_plan, dict) or set(band_plan) != {'broadband_lanes'}:
            raise ValueError('beam_bands declares only broadband_lanes')
        records = (fixture.get('emitter_profiles') or {}).get('records', [])
        wavelengths, plan_report = source_band_plan(
            records, broadband_lanes=band_plan['broadband_lanes'])
    elif archive_root is not None:
        wavelengths = (.405, .450, .488, .532, .550, .594, .6328, .650)
    else:
        wavelengths = (.45, .55, .65)
    # A lens marked as a T2 region may keep its drawn triangles in the fixtures, for the
    # page to show. Light meets the region's exact faces, never the drawing.
    kept = np.arange(len(fixture['material_ids']))
    drawn = [row['declaration']['drawn'] for row in fixture.get('optical_elements') or ()
             if row['kind'] == 'optic' and 'drawn' in row['declaration']]
    traced = config
    if drawn:
        show = np.ones(len(kept), bool)
        for run in drawn:
            show[int(run['start']):int(run['start']) + int(run['count'])] = False
        kept = kept[show]
        # The solids that stay are named by their place in the mesh, which closes up behind the lenses.
        gone = np.concatenate(([0], np.cumsum(~show)))
        bodies = []
        for body in fixture.get('volume_bodies') or ():
            start, count = int(body['start']), int(body['count'])
            if start + count > len(show) or not show[start:start + count].all():
                raise ValueError(f"{body.get('part')}: a solid shares triangles with a T2 region or lies outside the mesh")
            bodies.append(dict(body, start=start - int(gone[start])))
        traced = dict(config, fixtures=dict(
            fixture, volume_bodies=bodies, vertices=np.asarray(fixture['vertices'], np.float32).reshape(-1, 9)[show].reshape(-1),
            material_ids=np.asarray(fixture['material_ids'], np.int32)[show]))
    retained = []
    scene, spheres, stats, _ = prepare_photo_geometry(
        traced, vertices, material_ids, pbr, prepare_sources=False,
        fixture_index_map_out=retained,
        wavelengths_override=(wavelengths if archive_root is not None or band_plan is not None
                              else None))
    retained = [int(kept[i]) for i in retained]
    original_ids = np.asarray(fixture['material_ids'], np.int32)
    fixture_faces = np.full(len(original_ids), -1, np.int64)
    fixture_faces[retained] = stats['fixture_triangle_offset'] + np.arange(len(retained))
    native_to_laser = {stats['fixture_triangle_offset'] + i:
                       laser_materials[int(original_ids[original])]
                       for i, original in enumerate(retained)
                       if int(original_ids[original]) in laser_materials}
    native_ids = np.asarray(list(native_to_laser), np.int32)
    if not len(native_ids):
        return None
    sampling = config.get('emitter_sampling') or {}
    launch_scene = (scene[0][native_ids], scene[1][native_ids],
                    scene[2], scene[3][native_ids])
    elements = fixture.get('optical_elements') or ()
    lenses, prisms, aperture_graph, slides = _optics(elements, wavelengths)
    from camera_designer.volume_march_native import placed_volume_bodies
    bodies = placed_volume_bodies(fixture, retained, stats['fixture_triangle_offset'], scene[3])
    from camera_designer.studio_volume_extinction import studio_t5_medium_from_config
    medium, _ = studio_t5_medium_from_config(config)
    from camera_designer.studio_wave_slides import coherent_feed
    low, high = scene[6]
    return dict(config=config, fixture=fixture, laser_materials=laser_materials, vertices=vertices, stats=stats,
                wavelengths=wavelengths, plan_report=plan_report, scene=scene, spheres=spheres,
                native_to_laser=native_to_laser, native_ids=native_ids, launch_scene=launch_scene,
                fixture_faces=fixture_faces,
                sampling=sampling, lenses=lenses, prisms=prisms, aperture_graph=aperture_graph, medium=medium,
                bodies=bodies, slides=slides, feed=(coherent_feed(slides, launch_scene, native_ids, native_to_laser, wavelengths)
                                     if slides else None),
                bounds=[np.asarray(low).tolist(), np.asarray(high).tolist()])


def _roots(job, seed, ray_budget, archive_root, triangle_seeds=False):
    """Emitter roots drawn from the placed sources' own profiles with this seed."""
    from camera_designer.studio_native_emitters import native_emissive_sources
    roots = native_emissive_sources(job['launch_scene'], job['wavelengths'], ray_budget=ray_budget, seed=seed,
                                    triangle_seeds=triangle_seeds)
    root_pdf_hz = None
    if archive_root is not None and len(roots):
        from camera_designer.studio_native_emitters import continuous_root_frequencies
        roots, root_pdf_hz = continuous_root_frequencies(
            roots, job['launch_scene'], job['wavelengths'], seed=seed, return_pdf=True)
    if len(roots):
        roots[:, 7] = job['native_ids'][roots[:, 7].astype(np.int32) - 1] + 1
    elif archive_root is not None:
        raise ValueError('No powered light-table emitters produced native scan roots')
    return roots, root_pdf_hz


def render(payload: Path, config_path: Path, archive_root: Path | None = None, *,
           segment_sink=None, timeout_s: float | None = None) -> dict:
    job = _prepare(payload, config_path, archive_root)
    if job is None:
        return {'segments': [], 'roots': 0, 'records': 0,
                'selection': 'native T5 amplitude top-k per bounce'}
    config, fixture, sampling = job['config'], job['fixture'], job['sampling']
    wavelengths, plan_report, scene, spheres = job['wavelengths'], job['plan_report'], job['scene'], job['spheres']
    vertices, stats, laser_materials = job['vertices'], job['stats'], job['laser_materials']
    native_to_laser, native_ids = job['native_to_laser'], job['native_ids']
    lenses, prisms, aperture_graph, medium = job['lenses'], job['prisms'], job['aperture_graph'], job['medium']
    roots, root_pdf_hz = _roots(job, int(sampling.get('seed', 42)), int(sampling.get('ray_budget', 2048)),
                                archive_root)
    receipt = None
    if archive_root is not None:
        from camera_designer.studio_boundary_observer import object_boundary
        boundary = object_boundary(vertices, scale_m=float(config.get('scale_m', .025)),
                                   center_m=config['object_center_m'],
                                   rotation=config.get('object_rotation'))
        boundary['non_object_triangle_start'] = int(stats['fixture_triangle_offset'])
        boundary['measurement'] = 'native-t1-complex-v1'
        if (config.get('sphere_coverage') == 'exact' and len(spheres) == 1
                and np.allclose(spheres[0, :3], config['object_center_m'], atol=1e-8)):
            boundary['exact_sphere_radius_m'] = float(spheres[0, 3])
        digest = hashlib.sha256()
        digest.update(payload.read_bytes())
        digest.update(config_path.read_bytes())
        declared = {int(item['material']): {'profile': item['profile'], 'revision': item['revision']}
                    for item in (fixture.get('emitter_profiles') or {}).get('records', [])}
        profiles = {identity: declared.get(material)
                    for material, identity in laser_materials.items()}
        receipt = {'object_digest': config['object_digest'], 'scene_digest': digest.hexdigest(),
                   'source': {'groups': {str(key): value for key, value in native_to_laser.items()},
                              'profiles': profiles, 'sampling': sampling, 'root_count': len(roots),
                              **({'pose': config['source_pose']} if 'source_pose' in config else {})},
                   'gimbal_pose': config['gimbal_pose'], 'boundary': boundary,
                   'spectrum': {'mode': f'mixed-continuous:{len(wavelengths)}', 'wavelengths_um': list(wavelengths),
                                **({'band_plan': plan_report} if plan_report else {}),
                                'resolved_roots': int(np.count_nonzero(root_pdf_hz)),
                                'fixed_line_roots': int(np.count_nonzero(root_pdf_hz == 0.)),
                                'density_measure': 'per-Hz; zero PDF marks a fixed line'},
                   'transport': {'kernel': 'native-t5', 'max_bounces': int(config.get('max_bounces', 8)),
                                 'max_children': 2, 'min_amplitude': 1e-12}}
    result = trace_native_studio_beams(
        scene, wavelengths, spheres, roots,
        bounds_m=job['bounds'],
        placed_lenses=lenses, placed_prisms=prisms,
        aperture_graph=aperture_graph, participating_medium=medium,
        wave_slides=job['slides'], volume_bodies=job['bodies'],
        max_bounces=int(config.get('max_bounces', 8)),
        top_k_per_bounce=32,
        source_groups=native_to_laser,
        seed=int((config.get('emitter_sampling') or {}).get('seed', 42)),
        timeout_s=timeout_s if timeout_s is not None else 60. if archive_root is not None else 20.,
        segment_sink=segment_sink,
        archive_output_root=archive_root, archive_receipt=receipt,
        root_pdf_hz=root_pdf_hz)
    if archive_root is None:
        for segment in result['segments']:
            segment['laser_id'] = native_to_laser[segment['source_triangle']]
    else:
        result['segments'] = []
    if job['slides']:
        result['untraced'] = 'light through the wave slides: a burst session carries it'
    result['wavelengths_um'] = list(wavelengths)
    if plan_report is not None:
        result['band_plan'] = plan_report
    result['scene_triangles'] = len(scene[3])
    result['laser_triangles'] = len(native_ids)
    return result


class BeamBursts:
    """One prepared beam job and its open native tracers, traced a burst at a time.

    The scene, its lanes, its sources and its optics are prepared once. Each burst draws fresh roots from the
    placed sources with its own seed and traces them on the kept tracer; `segment_sink` gets every clipped segment,
    a batch of arrays at a time (studio_t5_scene._visible_segments).
    Laser light on a wave slide's windows is one coherent field per window, so it goes to a tracer of its own that
    carries one colour. One burst in WAVES_EVERY traces it, at that many times its power.
    Close it to stop the tracers' pipelines.
    """

    WAVES_EVERY = 8

    def __init__(self, payload: Path, config_path: Path, *, gpu: bool = False):
        self._open(_prepare(payload, config_path, None), gpu)

    @classmethod
    def from_prepared(cls, job, *, gpu: bool = False):
        """Use a prepared scene snapshot supplied by a moving bench."""
        worker = cls.__new__(cls)
        worker._open(job, gpu)
        return worker

    def _open(self, job, gpu):
        from camera_designer.studio_t5_scene import create_native_t5_tracer
        self.job = job
        if self.job is None:
            raise ValueError('a beam burst session needs a placed source')
        if gpu and self.job['bodies']:
            raise ValueError('volume bodies are marched by the CPU stages: open this session with gpu=False')
        job = self.job
        self.gpu = gpu
        self.waves = {}
        self.mean_beta = {}     # what one drawn root of each source carries on average, in the last burst
        self.tracer = create_native_t5_tracer(job['scene'], job['wavelengths'], job['spheres'],
                                              placed_lenses=job['lenses'], placed_prisms=job['prisms'],
                                              aperture_graph=job['aperture_graph'], wave_slides=job['slides'],
                                              volume_bodies=job['bodies'])

    @property
    def wavelengths_um(self):
        return list(self.job['wavelengths'])

    def burst(self, seed: int, ray_budget: int, segment_sink, *, timeout_s: float = 60.) -> int:
        """Trace one burst; returns its root count."""
        job = self.job
        roots, _ = _roots(job, seed, ray_budget, None, triangle_seeds=True)
        drawn, feed = len(roots), job['feed']
        names = np.array([job['native_to_laser'][int(t) - 1] for t in roots[:, 7]])
        beta = roots[:, 10].astype(np.float64)
        power = {str(name): float(beta[names == name].sum()) for name in np.unique(names)}
        mean = self.mean_beta = {str(name): float(beta[names == name].mean()) for name in np.unique(names)}
        if feed is not None:
            roots = feed.outside(roots, job['native_to_laser'])
        common = dict(bounds_m=job['bounds'], participating_medium=job['medium'], wave_slides=job['slides'],
                      max_bounces=int(job['config'].get('max_bounces', 8)), top_k_per_bounce=1,
                      source_groups=job['native_to_laser'], source_mean_beta=mean, seed=seed, timeout_s=timeout_s,
                      gpu=self.gpu)
        for part, first in enumerate(range(0, len(roots), MAX_BEAM_ROOTS)):
            def apart(batch, offset=part << 32):
                # Each trace counts its rays from the start again.
                segment_sink({**batch, 'ray_tag': batch['ray_tag'].astype(np.int64) + offset})

            trace_native_studio_beams(
                job['scene'], job['wavelengths'], job['spheres'], roots[first:first + MAX_BEAM_ROOTS],
                placed_lenses=job['lenses'], placed_prisms=job['prisms'], aperture_graph=job['aperture_graph'],
                segment_sink=apart, tracer=self.tracer, **common)
        if feed is not None and seed % self.WAVES_EVERY == 0:
            grid, modes = feed.draw({name: value * self.WAVES_EVERY for name, value in power.items()}, seed)
            lane = int(np.argmin(np.abs(np.asarray(job['wavelengths']) - 299792458e6 / float(grid[0, 8]))))
            tracer, scene, wavelengths, (lenses, prisms, graph) = self._wave_tracer(lane)

            def widen(batch):
                # One colour back into the job's lanes, under tags the main tracer does not use.
                batch = dict(batch)
                for key in ('bands', 'phase_rad'):
                    wide = np.zeros((len(batch[key]), len(job['wavelengths'])))
                    wide[:, lane] = batch[key][:, 0]
                    batch[key] = wide
                batch['ray_tag'] = batch['ray_tag'].astype(np.int64) + (1 << 40)
                segment_sink(batch)

            trace_native_studio_beams(scene, wavelengths, job['spheres'], grid, placed_lenses=lenses,
                                      placed_prisms=prisms, aperture_graph=graph, segment_sink=widen, tracer=tracer,
                                      source_modes=(feed.block, modes), **common)
        return drawn

    def wave_fields(self):
        """[WaveFieldRecord]: the complex field leaving every lit wave window, each wave marched by itself. A wave's
        power is its share of what its source emits."""
        from camera_designer.studio_wave_slides import _across
        from camera_designer.wave_film import WaveFieldRecord
        job, feed, found = self.job, self.job['feed'], {}
        placed = [(slide, name, center) for slide in job['slides'] for name, center in slide.windows()]
        for window, source, frequency, rows, modes in () if feed is None else feed.every():
            lane = int(np.argmin(np.abs(np.asarray(job['wavelengths']) - 299792458e6 / frequency)))
            tracer, scene, wavelengths, (lenses, prisms, graph) = self._wave_tracer(lane)
            trace_native_studio_beams(
                scene, wavelengths, job['spheres'], rows, bounds_m=job['bounds'], placed_lenses=lenses,
                placed_prisms=prisms, aperture_graph=graph, participating_medium=job['medium'],
                wave_slides=job['slides'], max_bounces=2, top_k_per_bounce=1, source_groups=job['native_to_laser'],
                seed=0, tracer=tracer, gpu=self.gpu, source_modes=(feed.block, modes))
            arenas = tracer.wave_arena_stats()
            arena = arenas[len(arenas) - len(placed) + window]
            planes = []
            for component in (0, 1):
                shot = tracer.wave_arena_field_snapshot(arena['arena_id'], 0, component, 0)
                planes.append(np.asarray(shot['re'], np.float64) + 1j * np.asarray(shot['im'], np.float64))
            found.setdefault((window, source), []).append((lane, float(arena['sample_pitch_m']), np.stack(planes),
                                                           float(arena['field_power'])))
        records = []
        for (window, source), waves in found.items():
            slide, name, center = placed[window]
            lanes, pitches, fields, powers = zip(*waves)
            # The snapshot's own units become power: the march knows what power its field carries.
            fields = [f * np.sqrt(p / (np.square(np.abs(f)).sum() * pitch ** 2)) if p > 0 else f
                      for f, p, pitch in zip(fields, powers, pitches)]
            side, up = _across(slide.axis)
            records.append(WaveFieldRecord(f'{slide.part}-{name}', source, np.stack(fields).astype(np.complex64),
                                           np.array(lanes), np.asarray(job['wavelengths'])[list(lanes)] * 1e-6,
                                           pitches[0], center + slide.half_depth_m * slide.axis, side, up,
                                           np.asarray(slide.axis)))
        return records

    def _wave_tracer(self, lane):
        """The open tracer of one lane with the slides' T4 windows, made when first needed."""
        if lane not in self.waves:
            from camera_designer.studio_t5_scene import create_native_t5_tracer
            job, wavelengths = self.job, (self.job['wavelengths'][lane],)
            lenses, prisms, graph, _ = _optics(job['fixture'].get('optical_elements') or (), wavelengths)
            table = np.asarray(job['scene'][2], np.float32).reshape(-1, 32, 12)
            narrow = np.zeros_like(table)
            narrow[:, 0] = table[:, lane]
            scene = (*job['scene'][:2], narrow.reshape(-1, 12), *job['scene'][3:])
            tracer = create_native_t5_tracer(scene, wavelengths, job['spheres'], placed_lenses=lenses,
                                             placed_prisms=prisms, aperture_graph=graph, wave_slides=job['slides'],
                                             volume_bodies=job['bodies'], wave_windows=True)
            self.waves[lane] = tracer, scene, wavelengths, (lenses, prisms, graph)
        return self.waves[lane]

    def close(self):
        for tracer in (self.tracer, *(kept[0] for kept in self.waves.values())):
            tracer.stop_pipeline()


def main() -> int:
    payload, config, output = map(Path, sys.argv[1:4])
    archive_root = Path(sys.argv[4]) if len(sys.argv) == 5 else None
    try:
        result = render(payload, config, archive_root)
        output.write_text(json.dumps({'ok': True, **result}), encoding='utf-8')
        return 0
    except Exception as error:
        output.write_text(json.dumps({'ok': False, 'error': str(error)}), encoding='utf-8')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
