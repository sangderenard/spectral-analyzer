"""Bounded native T5 beam history for Marble Studio's current Phong scene.

The caller supplies the same admitted photo mesh/config arrays; no browser-side
surface law or decorative collision is substituted for native transport.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np

from camera_designer.studio_photo_geometry import prepare_photo_geometry
from camera_designer.studio_t5_scene import trace_native_studio_beams


def _measured_preview_edges(run_folder: Path, limit: int = 96) -> list[dict]:
    """Reservoir sample published entrance/exit rows for the watched scan."""
    chosen = []
    rng = random.Random(0)
    with (run_folder / 'transform-rows.jsonl').open(encoding='utf-8') as rows:
        for index, line in enumerate(rows):
            edge = json.loads(line)
            pair = {'entrance_point_local_m': edge['entrance_point_local_m'],
                    'exit_point_local_m': edge['exit_point_local_m']}
            if len(chosen) < limit:
                chosen.append(pair)
            else:
                slot = rng.randrange(index + 1)
                if slot < limit:
                    chosen[slot] = pair
    return chosen


def render(payload: Path, config_path: Path, archive_root: Path | None = None) -> dict:
    config = json.loads(config_path.read_text(encoding='utf-8'))
    fixture = config.get('fixtures')
    candidates = (fixture or {}).get('optics_receiver_candidates', [])
    if not isinstance(candidates, list):
        raise ValueError('native beam preview needs identified laser emitters')
    laser_materials = {int(item['material']): str(item['receiver'])[6:]
                       for item in candidates if isinstance(item, dict)
                       and str(item.get('receiver', '')).startswith('laser:')}
    if archive_root is not None:
        table_materials = fixture.get('table_light_material_ids') or []
        if not isinstance(table_materials, list) or len(table_materials) > 2:
            raise ValueError('native scan needs identified table lights')
        laser_materials.update({int(material): f'table-light:{index+1}'
                                for index, material in enumerate(table_materials)})
        if not config.get('gimbal_pose'):
            raise ValueError('native scan needs the current Machine gimbal pose')
    if not laser_materials:
        return {'segments': [], 'roots': 0, 'records': 0,
                'selection': 'native T5 amplitude top-k per bounce'}
    with np.load(payload, allow_pickle=False) as saved:
        vertices = np.asarray(saved['vertices'], np.float32)
        material_ids = np.asarray(saved['material_ids'], np.int32)
        pbr = np.asarray(saved['pbr'], np.float32)
    # Seven named fixed laser lines plus a 550 nm broadband table-light probe.
    # Each archived lane builds the native source and optical materials at
    # that wavelength. The normal live preview retains the camera RGB grid.
    wavelengths = ((.405, .450, .488, .532, .550, .594, .6328, .650)
                   if archive_root is not None else (.45, .55, .65))
    retained = []
    scene, spheres, stats, _ = prepare_photo_geometry(
        config, vertices, material_ids, pbr, prepare_sources=False,
        fixture_index_map_out=retained,
        wavelengths_override=wavelengths if archive_root is not None else None)
    original_ids = np.asarray(fixture['material_ids'], np.int32)
    native_to_laser = {stats['fixture_triangle_offset'] + i:
                       laser_materials[int(original_ids[original])]
                       for i, original in enumerate(retained)
                       if int(original_ids[original]) in laser_materials}
    native_ids = np.asarray(list(native_to_laser), np.int32)
    if not len(native_ids):
        return {'segments': [], 'roots': 0, 'records': 0,
                'selection': 'native T5 amplitude top-k per bounce'}
    from camera_designer.studio_native_emitters import native_emissive_sources
    sampling = config.get('emitter_sampling') or {}
    launch_scene = (scene[0][native_ids], scene[1][native_ids],
                    scene[2], scene[3][native_ids])
    roots = native_emissive_sources(
        launch_scene, wavelengths,
        ray_budget=int(sampling.get('ray_budget', 2048)),
        seed=int(sampling.get('seed', 42)))
    root_pdf_hz = None
    if archive_root is not None and len(roots):
        from camera_designer.studio_native_emitters import continuous_root_frequencies
        roots, root_pdf_hz = continuous_root_frequencies(
            roots, launch_scene, wavelengths,
            seed=int(sampling.get('seed', 42)), return_pdf=True)
    if len(roots):
        roots[:, 7] = native_ids[roots[:, 7].astype(np.int32) - 1] + 1
    elif archive_root is not None:
        raise ValueError('No powered light-table emitters produced native scan roots')
    elements = fixture.get('optical_elements') or ()
    lenses = prisms = ()
    aperture_graph = None
    if elements:
        from camera_designer.marble_preview_worker import _add_engine_toy_path
        _add_engine_toy_path()
        from camera_designer.studio_optical_elements import (
            placed_plano_convex_lenses, placed_equilateral_prisms,
            placed_circular_apertures, compile_aperture_rim_graph)
        lenses = placed_plano_convex_lenses(elements, wavelengths)
        prisms = placed_equilateral_prisms(elements, wavelengths)
        if any(item['kind'] == 'apertures' for item in elements):
            from engine_toy.studio_parts import studio_part_catalog
            catalogue = {part['key']: part for part in studio_part_catalog()['parts']}
            apertures = placed_circular_apertures(elements, catalogue)
            aperture_graph = compile_aperture_rim_graph(
                apertures, lane_count=len(wavelengths),
                patch_radius_m=60e-6, longitudinal_steps=8)
    from camera_designer.studio_volume_extinction import studio_t5_medium_from_config
    medium, _ = studio_t5_medium_from_config(config)
    low, high = scene[6]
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
                   'spectrum': {'mode': 'mixed-continuous:8', 'wavelengths_um': list(wavelengths),
                                'resolved_roots': int(np.count_nonzero(root_pdf_hz)),
                                'fixed_line_roots': int(np.count_nonzero(root_pdf_hz == 0.)),
                                'density_measure': 'per-Hz; zero PDF marks a fixed line'},
                   'transport': {'kernel': 'native-t5', 'max_bounces': int(config.get('max_bounces', 8)),
                                 'max_children': 2, 'min_amplitude': 1e-12}}
    result = trace_native_studio_beams(
        scene, wavelengths, spheres, roots,
        bounds_m=[np.asarray(low).tolist(), np.asarray(high).tolist()],
        placed_lenses=lenses, placed_prisms=prisms,
        aperture_graph=aperture_graph, participating_medium=medium,
        max_bounces=int(config.get('max_bounces', 8)),
        top_k_per_bounce=32,
        source_groups=native_to_laser,
        seed=int((config.get('emitter_sampling') or {}).get('seed', 42)),
        timeout_s=60. if archive_root is not None else 20.,
        archive_output_root=archive_root, archive_receipt=receipt,
        root_pdf_hz=root_pdf_hz)
    if archive_root is None:
        for segment in result['segments']:
            segment['laser_id'] = native_to_laser[segment['source_triangle']]
    else:
        result['segments'] = []
        run_folder = (Path(archive_root) / config['object_digest'] / 'runs' /
                      result['archive_run'])
        result['preview_edges'] = _measured_preview_edges(run_folder)
    result['scene_triangles'] = len(scene[3])
    result['laser_triangles'] = len(native_ids)
    return result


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
