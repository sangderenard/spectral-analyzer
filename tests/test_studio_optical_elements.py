from __future__ import annotations

import numpy as np
import pytest

from camera_designer.compound_optics import TerminationReason
from camera_designer.glass_catalog import glass
from camera_designer.studio_optical_elements import placed_plano_convex_lenses


@pytest.mark.parametrize("part_key,builder", [
    ("optical-housing/plano-convex-f100", "housing"),
    ("lamp-housing", "lamp"),
])
def test_canonical_studio_singlet_lowers_to_framed_exact_t2(part_key, builder):
    parts = pytest.importorskip("engine_toy.light_table_parts")
    studio = pytest.importorskip("engine_toy.studio_parts")
    machine = (parts.optical_housing(lens=parts.plano_convex(.100))
               if builder == "housing" else parts.lamp_housing())
    entry = studio.studio_part(part_key, machine)
    rotation = np.array(((0., 0., 1.), (0., 1., 0.), (-1., 0., 0.)))
    placement = (.11, .22, .33)
    frame = {"origin_m": placement, "rotation": rotation.tolist()}
    records = [{"part": "p1", "catalogue": part_key, "body": body["identity"],
                "kind": kind, "frame": frame, "declaration": body[kind]}
               for body in entry["bodies"] for kind in ("optic", "context_spheres")
               if kind in body]
    lenses = placed_plano_convex_lenses(records, (.450, .550, .650))
    assert len(lenses) == 1
    mounted = lenses[0]
    np.testing.assert_allclose(mounted.axes_world[0], rotation[:, 2])
    assert mounted.payload_f32[0] == 14949
    assert mounted.payload_f32[5] == 3
    assert mounted.context_radius_m > 0
    optic = next(record["declaration"] for record in records if record["kind"] == "optic")
    local_center = .5 * (np.asarray(optic["vertex_m"]) + np.asarray(optic["flat_m"]))
    np.testing.assert_allclose(mounted.origin_m, np.asarray(placement) + rotation @ local_center)
    surfaces = mounted.lens.elements
    x0 = min(float(surface.x_pos) for surface in surfaces)
    ray = mounted.lens.trace((x0 - .01, 0., 0.), (1., 0., 0.))
    assert ray.reason is TerminationReason.PASSED
    expected_n = [glass("N-BK7").n(w) for w in (.450, .550, .650)]
    assert any(np.allclose(surface.n_after_spectral, expected_n)
               for surface in surfaces if hasattr(surface, "n_after_spectral")
               and surface.n_after_spectral is not None)


def test_canonical_housing_context_traces_to_downstream_screen():
    import time
    from dataclasses import replace
    from camera_designer.compound_optics import CompoundLens

    kernels = pytest.importorskip("_spectral_kernels")
    parts = pytest.importorskip("engine_toy.light_table_parts")
    studio = pytest.importorskip("engine_toy.studio_parts")
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf

    key = "optical-housing/plano-convex-f100"
    entry = studio.studio_part(key, parts.optical_housing(lens=parts.plano_convex(.100)))
    frame = {"origin_m": [.11, .22, .33],
             "rotation": [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]}
    records = [{"part": "p1", "catalogue": key, "body": body["identity"],
                "kind": kind, "frame": frame, "declaration": body[kind]}
               for body in entry["bodies"] for kind in ("optic", "context_spheres")
               if kind in body]
    placed, = placed_plano_convex_lenses(records, (.633,))
    axes = np.asarray(placed.axes_world)
    origin = np.asarray(placed.origin_m)
    screen_x = max(float(s.x_pos) for s in placed.lens.elements) + .025
    screen_local = np.asarray([[screen_x, -.04, -.04],
                               [screen_x, .04, -.04],
                               [screen_x, 0., .04]])
    upstream_x = -.045
    upstream_local = np.asarray([[upstream_x, -.04, -.04],
                                 [upstream_x, .04, -.04],
                                 [upstream_x, 0., .04]])
    proxies = placed.proxy_triangles_m()
    receiver_id = len(proxies)
    upstream_id = receiver_id + 1
    triangles = np.concatenate((proxies,
                                (origin + screen_local @ axes)[None, ...],
                                (origin + upstream_local @ axes)[None, ...]))
    frequency = np.asarray([299_792_458. / 633e-9], np.float64)
    zero = np.zeros((len(triangles), 1), np.float64)
    diffusion = zero.copy()
    diffusion[receiver_id, 0] = 1.
    diffusion[upstream_id, 0] = 1.
    ids, materials, count = per_tri_spectral_to_mat_buf(zero, zero, diffusion, frequency)
    tracer = kernels.RayTracer(
        len(triangles), triangles.reshape(-1, 9),
        np.repeat(axes[0][None, :], len(triangles), axis=0),
        ids, materials, count, frequency, 299_792_458.,
        np.zeros(1, np.float64),
    )
    try:
        placed.register_native_context(tracer, range(receiver_id))
        tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12)
        incoming_local = np.asarray([-.03, .003, 0.])
        lane_oracle = CompoundLens()
        for surface in placed.lens.elements:
            lane_oracle.add(replace(
                surface,
                n_before=(float(surface.n_before_spectral[0])
                          if surface.n_before_spectral is not None else surface.n_before),
                n_after=(float(surface.n_after_spectral[0])
                         if surface.n_after_spectral is not None else surface.n_after),
            ))
        oracle = lane_oracle.trace(incoming_local, (1., 0., 0.))
        assert oracle.reason is TerminationReason.PASSED
        tracer.submit_rays(
            (origin + incoming_local @ axes).reshape(1, 3),
            axes[0].reshape(1, 3), np.ones((1, 1), np.complex128),
            max_bounces=2, min_amplitude=1e-12,
        )
        deadline = time.monotonic() + 10.
        while tracer.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.001)
        assert not tracer.in_flight_count()
        records = tracer.drain_records(16)
        hits = np.flatnonzero((np.asarray(records["kind"]) == 0)
                              & (np.asarray(records["hit_tri"]) == receiver_id))
        assert len(hits) == 1
        lens_bit = 1 << kernels.SCALE_CONTEXT_KIND_PARAMETRIC_LENS
        proxy_hits = np.flatnonzero((np.asarray(records["kind"]) == 0)
                                    & np.isin(records["hit_tri"], range(receiver_id)))
        assert len(proxy_hits) == 1
        assert not (int(records["interaction_flags"][proxy_hits[0]]) & lens_bit)
        hit = int(hits[0])
        assert int(records["interaction_flags"][hit]) & lens_bit
        downstream_t = (screen_x - oracle.origin[0]) / oracle.direction[0]
        expected = origin + (oracle.origin + downstream_t * oracle.direction) @ axes
        np.testing.assert_allclose(records["pos"][hit], expected, atol=1e-5)
        np.testing.assert_allclose(records["dir"][hit], oracle.direction @ axes, atol=3e-5)
        assert float(records["path_len"][hit]) == pytest.approx(
            oracle.opl + downstream_t, abs=3e-6,
        )
        from camera_designer.studio_caustic_photons import native_lens_photon_rows
        geom = np.zeros((len(triangles), 16), np.float32)
        shade = np.zeros_like(geom)
        shade[receiver_id, 1] = 1.  # Studio diffuse receiver
        shade[receiver_id, 7] = 1.  # opaque
        shade[receiver_id, 14] = np.asarray([42], np.uint32).view(np.float32)[0]
        photons = native_lens_photon_rows(records, geom, shade, frequency, frequency)
        with pytest.raises(ValueError, match='refracting T2 lane'):
            native_lens_photon_rows(records, geom, shade, frequency * (650. / 633.), frequency)
        assert photons.shape == (1, 12)
        np.testing.assert_allclose(photons[0, :3], records["pos"][hit], atol=1e-7)
        np.testing.assert_allclose(photons[0, 6:9], -records["dir"][hit], atol=1e-7)
        assert photons[0, 9] == pytest.approx(frequency[0], rel=2e-7)
        assert photons[0, 10] == pytest.approx(
            np.pi * (records["amp_re"][hit, 0] ** 2
                     + records["amp_im"][hit, 0] ** 2), rel=2e-6,
        )
        assert photons[:, 11].view(np.uint32).tolist() == [42]

        # A real downstream arrival is launched back through the same exact
        # housing. It must clear both trigger faces and hit upstream geometry.
        arrived = np.asarray(records["pos"][hit], np.float64)
        incoming = np.asarray(records["dir"][hit], np.float64)
        tracer.submit_rays(
            (arrived - incoming * 1e-5).reshape(1, 3),
            (-incoming).reshape(1, 3), np.ones((1, 1), np.complex128),
            color_flags=np.asarray([64], np.uint8),
            max_bounces=4, min_amplitude=1e-12,
        )
        deadline = time.monotonic() + 10.
        while tracer.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.001)
        assert not tracer.in_flight_count()
        reversed_records = tracer.drain_records(32)
        reversed_hits = np.flatnonzero(
            (np.asarray(reversed_records["kind"]) == 0)
            & (np.asarray(reversed_records["hit_tri"]) == upstream_id))
        assert len(reversed_hits) == 1
        reversed_hit = int(reversed_hits[0])
        assert int(reversed_records["interaction_flags"][reversed_hit]) & lens_bit
        np.testing.assert_allclose(
            reversed_records["dir"][reversed_hit], -axes[0], atol=3e-5)
        expected_back = origin + np.asarray([upstream_x, .003, 0.]) @ axes
        np.testing.assert_allclose(
            reversed_records["pos"][reversed_hit], expected_back, atol=1e-5)
    finally:
        tracer.stop_pipeline()


def test_full_studio_native_bridge_installs_placed_lens_context():
    import time
    from engine_toy import light_table_parts as parts, studio_parts as studio
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf
    from mat_flags import MAT_FLAG_EMISSIVE
    from camera_designer.studio_t5_scene import create_native_t5_tracer, native_t5_scene_inputs
    from camera_designer.studio_optical_elements import scene_with_lens_proxies

    key = 'optical-housing/plano-convex-f100'
    entry = studio.studio_part(key, parts.optical_housing(lens=parts.plano_convex(.100)))
    frame = {'origin_m': [.11, .22, .33],
             'rotation': [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]}
    declarations = [{'part': 'p1', 'catalogue': key, 'body': body['identity'],
                     'kind': kind, 'frame': frame, 'declaration': body[kind]}
                    for body in entry['bodies'] for kind in ('optic', 'context_spheres')
                    if kind in body]
    lens, = placed_plano_convex_lenses(declarations, (.633,))
    origin, axes = np.asarray(lens.origin_m), np.asarray(lens.axes_world)
    x_screen = max(float(surface.x_pos) for surface in lens.lens.elements) + .025
    local = np.array([
        [[-.05, .08, -.02], [-.05, .10, -.02], [-.05, .08, .02]],
        [[x_screen, -.04, -.04], [x_screen, .04, -.04], [x_screen, 0., .04]],
    ])
    tri = origin + local @ axes
    frequency = np.array([299792458. / 633e-9])
    diffusion = np.array([[0.], [1.]])
    emission = np.array([[1.], [0.]])
    zeros = np.zeros_like(diffusion)
    ids, materials, _ = per_tri_spectral_to_mat_buf(
        zeros, zeros, diffusion, frequency, emission_bands=emission)
    geom = np.zeros((2, 16), np.float32)
    geom[:, 12:15] = axes[0]
    geom[0, 15] = np.array([MAT_FLAG_EMISSIVE], np.uint32).view(np.float32)[0]
    shade = np.zeros_like(geom)
    shade[:, 14] = ids.view(np.float32)
    shade[1, 1] = shade[1, 7] = 1.
    scene = (geom, shade, materials, tri, np.zeros((0, 8), np.float32),
             {}, (tri.min(axis=(0, 1)), tri.max(axis=(0, 1))),
             np.zeros((0, 12), np.float32))
    native_scene = scene_with_lens_proxies(scene, (lens,))
    assert len(native_scene[3]) == 6
    np.testing.assert_array_equal(native_scene[3][:2], tri)
    np.testing.assert_array_equal(native_scene[2], materials)
    inputs = native_t5_scene_inputs(native_scene, (.633,))
    assert inputs['emitter_tri_ids'].tolist() == [0]
    tracer = create_native_t5_tracer(scene, (.633,), placed_lenses=(lens,))
    try:
        tracer.submit_rays((origin + np.array([-.03, .003, 0.]) @ axes).reshape(1, 3),
                           axes[0].reshape(1, 3), np.ones((1, 1), np.complex128),
                           max_bounces=2, min_amplitude=1e-12)
        deadline = time.monotonic() + 10.
        while tracer.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.001)
        assert not tracer.in_flight_count()
        records = tracer.drain_records(16)
        hits = np.flatnonzero((records['kind'] == 0) & (records['hit_tri'] == 1))
        assert len(hits) == 1
        import _spectral_kernels as native
        assert int(records['interaction_flags'][hits[0]]) & (1 << native.SCALE_CONTEXT_KIND_PARAMETRIC_LENS)
        from camera_designer.studio_caustic_photons import native_lens_photon_rows
        from camera_software.sensor_back import VectorBack
        photons = native_lens_photon_rows(records, geom, shade, frequency, frequency)
        assert photons.shape == (1, 12)
        back = VectorBack(origin + np.array([x_screen, 0., 0.]) @ axes,
                          -axes[0], axes[1], (.04, .04))
        arrivals = back.accept(photons, population=1)
        assert arrivals.shape == (1, len(VectorBack.EVENT_FIELDS))
        assert arrivals[0, 8] == pytest.approx(633., rel=2e-6)
    finally:
        tracer.stop_pipeline()
    camera_tri = tri.copy()
    camera_tri[0] = origin + np.array([
        [-.05, -.04, -.04], [-.05, .04, -.04], [-.05, 0., .04],
    ]) @ axes
    camera_scene = (geom[:1], shade[:1], materials, camera_tri[:1],
                    scene[4], scene[5],
                    (camera_tri[0].min(axis=0), camera_tri[0].max(axis=0)),
                    scene[7])
    camera = {
        'eye_m': (origin + np.array([.07, 0., 0.]) @ axes).tolist(),
        'target_m': origin.tolist(), 'up_m': axes[1].tolist(),
        'fov_degrees': 12., 'aperture_radius_m': .001,
    }
    camera_tracer = create_native_t5_tracer(
        camera_scene, (.633,), placed_lenses=(lens,),
        camera=camera, sensor_resolution=4)
    try:
        camera_tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12)
        submitted = camera_tracer.submit_sensor_sweep(
            max_bounces=4, min_amplitude=1e-12, max_rays=0, pix_offset=0,
            max_children=1, aperture_samples=1, seed=19, exposure_weight=1.)
        assert submitted == 16
        deadline = time.monotonic() + 10.
        while camera_tracer.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.001)
        assert not camera_tracer.in_flight_count()
        vertex_bytes = camera_tracer.drain_bdpt_vertices(128)
        optical_bytes = camera_tracer.drain_bdpt_optical(128)
        vertex_dtype = np.dtype({
            'names': ['subpath_id', 'stream', 'tri_id'],
            'formats': ['<u4', 'u1', '<i4'],
            'offsets': [0, 6, 16], 'itemsize': 112,
        })
        vertices = vertex_bytes.view(vertex_dtype).reshape(-1)
        optical_dtype = np.dtype({
            'names': ['subpath_id', 'stream'], 'formats': ['<u4', 'u1'],
            'offsets': [0, 9], 'itemsize': 112,
        })
        optical = optical_bytes.view(optical_dtype).reshape(-1)
        camera_emitter = vertices[(vertices['stream'] == 1) & (vertices['tri_id'] == 0)]
        camera_optical = optical[optical['stream'] == 1]
        assert len(camera_emitter) > 0
        assert np.intersect1d(
            camera_emitter['subpath_id'], camera_optical['subpath_id']).size > 0
    finally:
        camera_tracer.stop_pipeline()
    image_tracer = create_native_t5_tracer(
        camera_scene, (.633,), placed_lenses=(lens,),
        camera=camera, sensor_resolution=4)
    try:
        image_tracer.set_force_cpu_t5(True)
        flash_submitted = image_tracer.submit_emissive_triangles(
            np.array([0], np.int32), 32, 1., 1., 3, 0., 2, 19,
            False, False, '', 0., 0., 0., 0.)
        sensor_submitted = image_tracer.submit_sensor_sweep(
            max_bounces=4, min_amplitude=1e-12, max_rays=0, pix_offset=0,
            max_children=1, aperture_samples=1, seed=19, exposure_weight=1.)
        assert flash_submitted == 32 and sensor_submitted == 16
        deadline = time.monotonic() + 10.
        while image_tracer.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.001)
        assert not image_tracer.in_flight_count()
        image_tracer.signal_flash_dispatched()
        image_tracer.signal_sensor_dispatched()
        image_tracer.join_t5()
        latch = image_tracer.get_bdpt_latch_state()
        image = np.asarray(image_tracer.get_sensor_image_linear())
        assert latch['t5_fired'] >= 1
        assert image.shape == (4, 4, 3)
        assert np.isfinite(image).all() and np.any(image > 0)
    finally:
        image_tracer.stop_pipeline()
    from camera_designer.studio_caustic_photons import trace_native_lens_photons
    roots = np.zeros((1, 12), np.float32)
    roots[0, :3] = origin + np.array([-.03, .003, 0.]) @ axes
    roots[0, 4:7] = axes[0]
    roots[0, 8] = frequency[0]
    roots[0, 10] = 1.
    uv_pages = {}
    screen_diagnostics = {}
    replay = trace_native_lens_photons(scene, (.633,), None, (lens,), roots,
                                       max_bounces=2, seed=42, timeout_s=10.,
                                       uv_surfaces=({'part': 'screen', 'catalogue': 'gobo-screen',
                                                     'triangle_indices': [1],
                                                     'uv_coords': [0., 0., 1., 0., 0., 1.]},),
                                       uv_pages_out=uv_pages,
                                       diagnostics_out=screen_diagnostics)
    assert replay.shape == (1, 12)
    assert screen_diagnostics['screen_paths']['screen'] == {
        'hits': [1], 'prism': [0], 'lens': [1], 'wave': [0],
        'prism_lens': [0], 'prism_lens_wave': [0]}
    assert uv_pages['screen']['res'] == 256
    assert np.count_nonzero(uv_pages['screen']['count']) == 1
    assert np.count_nonzero(uv_pages['screen']['forward_mag']) == 1
    np.testing.assert_allclose(replay[0, :3], photons[0, :3], atol=1e-6)
    from camera_designer.studio_optical_elements import (
        compile_aperture_rim_graph, placed_circular_apertures,
    )
    laser_key = 'laser-module/laser_633nm_HeNe'
    laser_entry = studio.studio_part(laser_key,
                                     parts.laser_module(profile='laser_633nm_HeNe'))
    laser_local_center = np.array([0., .0055, .0359])
    desired_center = origin - .015*axes[0]
    laser_frame = {'origin_m': (desired_center - np.asarray(frame['rotation'])
                                @ laser_local_center).tolist(),
                   'rotation': frame['rotation']}
    laser_records = [{'part': 'laser', 'catalogue': laser_key,
                      'body': body['identity'], 'kind': kind,
                      'frame': laser_frame, 'declaration': body[kind]}
                     for body in laser_entry['bodies']
                     for kind in ('apertures', 'context_spheres') if kind in body]
    laser_apertures = placed_circular_apertures(laser_records, {laser_key: laser_entry})
    wave_graph = compile_aperture_rim_graph(laser_apertures, lane_count=1,
                                            patch_radius_m=60e-6, longitudinal_steps=8)
    edge_roots = roots.copy()
    edge_roots[0, :3] = origin + np.array([-.03, .00195, 0.]) @ axes
    camera_with_apertures = create_native_t5_tracer(
        camera_scene, (.633,), placed_lenses=(lens,), aperture_graph=wave_graph,
        camera=camera, sensor_resolution=4)
    try:
        camera_with_apertures.ensure_pipeline(
            max_children=1, min_amplitude=1e-12, wave_cohort_lanes=1)
        camera_with_apertures.submit_rays(
            edge_roots[:, :3].astype(np.float64),
            edge_roots[:, 4:7].astype(np.float64),
            np.ones((1, 1), np.complex128), max_bounces=4,
            min_amplitude=1e-12)
        deadline = time.monotonic() + 30.
        while camera_with_apertures.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.005)
        assert not camera_with_apertures.in_flight_count()
        assert any(arena['generation'] > 0
                   for arena in camera_with_apertures.wave_arena_stats())
    finally:
        camera_with_apertures.stop_pipeline()
    wave_diagnostics = {}
    through_both = trace_native_lens_photons(
        scene, (.633,), None, (lens,), edge_roots, max_bounces=4, seed=43,
        aperture_graph=wave_graph, timeout_s=30., diagnostics_out=wave_diagnostics)
    assert through_both.shape == (1, 12)
    assert np.isfinite(through_both[:, :11]).all()
    assert wave_diagnostics['field_records'] >= 1
    assert wave_diagnostics['active_wave_arenas'] >= 1
    assert wave_diagnostics['wave_state_bytes'] <= 64*1024*1024


@pytest.mark.parametrize("tilt", [0., 80.])
def test_placed_iris_edges_follow_body_roll(tilt):
    from camera_designer.studio_optical_elements import placed_circular_apertures

    aperture = dict(pattern='iris', blade_count=8, radius_m=.005, depth_m=.001,
                    center_m=[0., 0., 0.], axis=[0., 0., 1.], rotation_rad=.13)
    body = dict(identity='stop', material='blackened_steel', apertures=[aperture],
                context_spheres=[dict(kind='wave', center_m=[0., 0., 0.], radius_m=.02)])
    triangles = dict(body=[0], vertices_m=[[.01, 0., 0.], [0., .01, 0.], [.01, 0., .001]])
    catalogue = {'iris': dict(bodies=[body], triangles=triangles)}

    def centres(rotation):
        frame = dict(origin_m=[0., 0., 0.], rotation=rotation.tolist())
        records = [dict(part='p', catalogue='iris', body='stop', kind=kind,
                        frame=frame, declaration=body[kind])
                   for kind in ('apertures', 'context_spheres')]
        item, = placed_circular_apertures(records, catalogue)
        ex, ey, _ = item.aperture.frame(item.axis_world)
        return item.aperture.edge_segments().mean(axis=1) @ np.stack((ex, ey))

    roll, pitch = np.deg2rad([18., tilt])
    c, s = np.cos(roll), np.sin(roll)
    turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    c, s = np.cos(pitch), np.sin(pitch)
    rotation = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]]) @ turn
    np.testing.assert_allclose(centres(rotation), centres(np.eye(3)) @ rotation.T,
                               rtol=0., atol=1e-12)


def test_canonical_machine_apertures_lower_to_live_t4_materials():
    from engine_toy import studio_parts
    from camera_designer.studio_optical_elements import placed_circular_apertures

    catalogue = {part['key']: part for part in studio_parts.studio_part_catalog()['parts']}
    frame = {'origin_m': [.1, .2, .3],
             'rotation': [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]}
    keys = ('laser-module/laser_633nm_HeNe',
            'optical-housing/plano-convex-f100', 'mounted-pinhole')
    records = [{'part': f'p{j}', 'catalogue': key, 'body': body['identity'],
                'kind': kind, 'frame': frame, 'declaration': body[kind]}
               for j, key in enumerate(keys) for body in catalogue[key]['bodies']
               for kind in ('apertures', 'context_spheres') if kind in body]
    apertures = placed_circular_apertures(records, catalogue)
    assert len(apertures) == 4
    by_part = {part: [item for item in apertures if item.part == part]
               for part in ('p0', 'p1', 'p2')}
    assert [round(a.aperture.assembly_radius_m, 6) for a in by_part['p0']] == [.0045]
    assert [round(a.aperture.assembly_radius_m, 6) for a in by_part['p1']] == [.013145, .013145]
    assert [round(a.aperture.assembly_radius_m, 6) for a in by_part['p2']] == [.00508]
    assert by_part['p0'][0].aperture.material_name == 'black_anodize'
    assert by_part['p2'][0].aperture.material_name == 'blackened_steel'
    for item in apertures:
        np.testing.assert_allclose(item.axis_world, [1., 0., 0.])
        np.testing.assert_allclose(item.context_center_m, item.center_m)
        assert item.context_radius_m >= item.aperture.opening_x_m
        payload = item.aperture.wave_payload(item.axis_world)
        assert payload[6] == 41505434. and payload[8] == 5.
    from camera_designer.studio_optical_elements import compile_aperture_rim_graph
    from camera_software.optical_transport_graph import OpticalExecutionDomain
    graph = compile_aperture_rim_graph(by_part['p0'], lane_count=1,
                                       patch_radius_m=60e-6, longitudinal_steps=8)
    arenas = [node for node in graph.spec.nodes
              if node.domain is OpticalExecutionDomain.T4_WAVE_ARENA]
    assert len(arenas) == 105
    first = graph.t4_descriptors[arenas[0].key]
    np.testing.assert_allclose(first['axis'], [1., 0., 0.])
    assert np.linalg.norm(np.asarray(first['center_m'])
                          - np.asarray(by_part['p0'][0].center_m)) == pytest.approx(.002)
    assert first['aperture_payload'][7] == 3.
    # The graph is installable on the same native T1/T4 pipeline used by Studio.
    import time
    from tests.test_wave_t4_pipeline import _tracer
    from camera_software.optical_transport_graph import install_optical_graph
    tracer = _tracer(np.array([633e-9]))
    try:
        installed = install_optical_graph(tracer, graph, exact_t2_registered=False,
                                          clear_existing_scale_contexts=False)
        assert len(installed.wave_arenas) == len(arenas)
        tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12,
                               wave_cohort_lanes=1)
        patch_center = np.asarray(first['center_m'])
        axis = np.asarray(first['axis'])
        tracer.submit_rays((patch_center - .01*axis).reshape(1, 3), axis.reshape(1, 3),
                           np.ones((1, 1), np.complex128), max_bounces=2,
                           min_amplitude=1e-12)
        deadline = time.monotonic() + 30.
        while tracer.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.005)
        assert not tracer.in_flight_count()
        arena_stats = tracer.wave_arena_stats()
        assert any(arena['generation'] > 0 for arena in arena_stats)
        resident_bytes = sum(int(arena['state_float_count'])*4 for arena in arena_stats)
        assert resident_bytes <= 64*1024*1024, resident_bytes
        assert 3 in np.asarray(tracer.drain_records(16)['kind']).tolist()
    finally:
        tracer.stop_pipeline()


def test_placed_sensor_uses_canonical_meshed_face_and_accepts_arrival():
    from engine_toy.studio_parts import studio_part_catalog
    from camera_designer.studio_optical_elements import placed_vector_back

    catalogue = {part['key']: part for part in studio_part_catalog()['parts']}
    entry = catalogue['sensor-card']
    body = next(body for body in entry['bodies'] if 'sensor' in body)
    rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    origin = np.array([.1, .2, .3])
    row = {'part': 'card-1', 'catalogue': 'sensor-card', 'body': body['identity'],
           'kind': 'sensor',
           'frame': {'origin_m': origin.tolist(), 'rotation': rotation.tolist()},
           'declaration': body['sensor']}
    identity, back = placed_vector_back([row], catalogue)
    assert identity == 'card-1'
    local_center = np.array([0., .09144, -.0005])
    np.testing.assert_allclose(back.center, origin + rotation @ local_center)
    np.testing.assert_allclose(back.normal, rotation @ [0., 0., -1.])
    np.testing.assert_allclose(back.tangent, rotation @ [1., 0., 0.])
    np.testing.assert_allclose(back.half_extent, [.04, .04])
    arrival = np.zeros((1, 12), np.float32)
    arrival[0, :3] = back.center
    arrival[0, 3:6] = back.normal
    arrival[0, 6:9] = back.normal
    arrival[0, 9] = 299792458. / 633e-9
    arrival[0, 10] = 1.
    events = back.accept(arrival, population=3)
    assert events.shape == (1, 12)
    np.testing.assert_allclose(events[0, :2], [0., 0.], atol=1e-7)
    assert events[0, 8] == pytest.approx(633., rel=1e-7)
    assert events[0, 11] == 3
    bad = {**row, 'declaration': {**body['sensor'], 'face_normal': [0., 0., 1.]}}
    with pytest.raises(ValueError, match='differs from the canonical'):
        placed_vector_back([bad], catalogue)


def test_canonical_prism_t2_refracts_three_lanes_against_snell_oracle():
    import time
    from camera_designer.compound_optics import _snell
    from camera_designer.studio_optical_elements import placed_equilateral_prisms
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf

    native = pytest.importorskip('_spectral_kernels')
    from engine_toy.studio_parts import studio_part_catalog
    entry = next(part for part in studio_part_catalog()['parts']
                 if part['key'] == 'equilateral-prism')
    frame = {'origin_m': [0., 0., 0.],
             'rotation': np.eye(3).tolist()}
    records = [{'part': 'prism-1', 'catalogue': entry['key'], 'body': body['identity'],
                'kind': kind, 'frame': frame, 'declaration': body[kind]}
               for body in entry['bodies'] for kind in ('optic', 'context_spheres')
               if kind in body]
    wavelengths = np.array([.405, .532, .633])
    prism, = placed_equilateral_prisms(records, wavelengths)
    proxies = prism.proxy_triangles_m()
    front_z = float(np.asarray(prism.vertices_m)[0, 2])
    angle = np.deg2rad(56.5)
    incoming = np.array([np.sin(angle), 0., -np.cos(angle)])
    start = np.array([-.009, .0125, front_z]) - .03*incoming
    receiver_z = -.08
    receiver = np.array([
        [[-.2, -.1, receiver_z], [.2, -.1, receiver_z], [.2, .1, receiver_z]],
        [[-.2, -.1, receiver_z], [.2, .1, receiver_z], [-.2, .1, receiver_z]],
    ])
    triangles = np.concatenate((proxies, receiver))
    normals = np.cross(triangles[:, 1]-triangles[:, 0],
                       triangles[:, 2]-triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    frequencies = 299792458. / (wavelengths*1e-6)
    zero = np.zeros((len(triangles), len(wavelengths)))
    diffusion = zero.copy()
    diffusion[8:, :] = 1.
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zero, zero, diffusion, frequencies)
    tracer = native.RayTracer(
        len(triangles), triangles.reshape(-1, 9), normals,
        ids, materials, count, frequencies, 299792458.,
        np.zeros(len(wavelengths)))
    try:
        prism.register_native_context(tracer, range(8))
        tracer.ensure_pipeline(max_children=1, min_amplitude=1e-12)
        roots = np.repeat(start[None, :], 3, axis=0)
        directions = np.repeat(incoming[None, :], 3, axis=0)
        amplitudes = np.eye(3, dtype=np.complex128)
        tracer.submit_rays(roots, directions, amplitudes,
                           src_ids=np.arange(3, dtype=np.int32),
                           max_bounces=3, min_amplitude=1e-12)
        deadline = time.monotonic() + 30.
        chunks = []
        while tracer.in_flight_count() and time.monotonic() < deadline:
            chunk = tracer.drain_records(128)
            if len(chunk['kind']):
                chunks.append(chunk)
            time.sleep(.005)
        assert not tracer.in_flight_count()
        chunk = tracer.drain_records(128)
        if len(chunk['kind']):
            chunks.append(chunk)
        hit_rows = {int(c['src_id'][i]): (c, i)
                    for c in chunks for i in range(len(c['kind']))
                    if c['kind'][i] == 0 and c['hit_tri'][i] >= 8}
        hits = {source: chunk['pos'][i]
                for source, (chunk, i) in hit_rows.items()}
        assert len(hits) == 3
        n_out = np.array([np.sqrt(3.)/2., 0., -.5])
        from camera_designer.glass_catalog import glass
        for lane, wavelength in enumerate(wavelengths):
            index = glass('SF5').n(float(wavelength))
            inside = _snell(incoming, np.array([0., 0., 1.]), 1., index)
            assert inside is not None
            at_front = np.array([-.009, .0125, front_z])
            edge = np.asarray(prism.vertices_m)[1]
            distance = np.dot(edge-at_front, n_out) / np.dot(inside, n_out)
            at_exit = at_front + distance*inside
            outgoing = _snell(inside, -n_out, index, 1.)
            assert outgoing is not None
            outside_distance = (receiver_z-at_exit[2])/outgoing[2]
            expected = at_exit + outside_distance*outgoing
            np.testing.assert_allclose(hits[lane], expected, atol=2e-4)
            chunk, row = hit_rows[lane]
            assert int(chunk['interaction_flags'][row]) & (
                1 << native.SCALE_CONTEXT_KIND_PARAMETRIC_PRISM)
            assert float(chunk['path_len'][row]) == pytest.approx(
                .03 + index*distance + outside_distance, abs=4e-5)
        assert len({round(float(hits[i][0]), 6) for i in hits}) == 3
    finally:
        tracer.stop_pipeline()


def test_light_leaving_a_convex_face_never_crosses_the_lens_trigger_again():
    from camera_designer.compound_optics import CompoundLens, ConicSurface, FlatSurface
    from camera_designer.studio_optical_elements import PlacedStudioLens

    aperture, radius, conic = .0127, .02584, -2.30068
    lens = CompoundLens()
    lens.add(FlatSurface(-.00235, 1., 1.5168, aperture))
    lens.add(ConicSurface(.00235, -radius, 1.5168, 1., aperture, conic_k=conic))
    placed = PlacedStudioLens("p", "b", lens, (0., 0., 0.), tuple(map(tuple, np.eye(3))),
                              (0., 0., 0.), .02, np.zeros(1, np.float32))
    planes = np.unique(placed.proxy_triangles_m()[..., 0])
    height = np.linspace(0., aperture, 50)
    face = .00235 - height ** 2 / (radius * (1. + np.sqrt(1. - (1. + conic) * (height / radius) ** 2)))
    assert planes[0] == -.00235 and len(planes) == 2
    np.testing.assert_allclose(planes[1], face.min(), rtol=1e-12)
