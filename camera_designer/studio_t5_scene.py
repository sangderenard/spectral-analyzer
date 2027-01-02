"""Lossless Studio-scene inputs for the existing native BDPT/T5 tracer.

The Studio scene builder already uses MaterialDatabase. This bridge preserves
its triangle order and spectral material buffer rather than reconstructing
materials from display RGB or adding a second lighting interpretation.
"""

from __future__ import annotations

import numpy as np

from mat_flags import MAT_FLAG_EMISSIVE, MAX_SPECTRAL_BANDS
from .studio_region_gpu import region_records_from_geometry, validate_region_records


def native_t5_scene_inputs(scene: tuple, wavelengths_um, spheres=None) -> dict:
    """Extract exact native RayTracer constructor arrays from a Studio scene."""
    geom, shade, mat_buf, triangles, _contexts, _ctx_map, bounds, _sources = scene
    tri = np.asarray(triangles, np.float64)
    geom = np.asarray(geom, np.float32)
    shade = np.asarray(shade, np.float32)
    materials = np.asarray(mat_buf, np.float32)
    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    if (tri.ndim != 3 or tri.shape[1:] != (3, 3) or geom.shape != (len(tri), 16)
            or shade.shape != (len(tri), 16) or materials.ndim != 2
            or materials.shape[1] != 12 or len(materials) % MAX_SPECTRAL_BANDS
            or not 1 <= len(wavelengths) <= MAX_SPECTRAL_BANDS):
        raise ValueError("Studio scene does not match native T5 geometry/material ABI")
    if not (np.isfinite(tri).all() and np.isfinite(materials).all()
            and np.isfinite(wavelengths).all() and np.all(wavelengths > 0)):
        raise ValueError("Studio T5 scene contains nonfinite geometry or spectrum")
    mat_idx = shade[:, 14].view(np.int32).copy()
    n_mats = len(materials) // MAX_SPECTRAL_BANDS
    if np.any(mat_idx < 0) or np.any(mat_idx >= n_mats):
        raise ValueError("Studio triangle material index is outside native MatBuf")
    flags = geom[:, 15].view(np.uint32)
    emitted = materials.reshape(n_mats, MAX_SPECTRAL_BANDS, 12)[mat_idx, :len(wavelengths), 5]
    emitter_mask = ((flags & MAT_FLAG_EMISSIVE) != 0) & np.any(emitted > 0, axis=1)
    emitter_ids = np.ascontiguousarray(np.flatnonzero(emitter_mask), np.int32)
    if not len(emitter_ids):
        raise ValueError("native T5 needs authored emissive Studio triangles")
    # Keep the authenticated Studio boundary identity when lowering the scene.
    # The native T3 consumer must resolve these tags before it can claim media
    # parity; geometry and a material index alone lose bubble/rod/dye ownership.
    boundary_tags = np.ascontiguousarray(geom[:, [3, 7]], np.float32)
    if not np.isfinite(boundary_tags).all():
        raise ValueError("Studio boundary tags must be finite")
    region_records = region_records_from_geometry(geom)
    region_ids = np.full(len(geom), -1, np.int32)
    if region_records is None:
        region_records = np.empty((0, 4), np.float32)
    else:
        region_records = validate_region_records(region_records, geom, shade, n_mats)
        if len(region_records) > 0 and region_records[0, 2] == 1:
            raise ValueError("native T3 does not yet resolve axial rod bundles")
        tagged = boundary_tags[:, 0] <= -1
        region_ids[tagged] = ((-boundary_tags[tagged, 0] - 1) // 4).astype(np.int32)
        for region_id, record in enumerate(region_records):
            if record[0] == 4:
                standalone = (boundary_tags[:, 0] == 1) & (boundary_tags[:, 1] == record[1] + 2)
                region_ids[standalone] = region_id
    exact_spheres = np.empty((0, 5), np.float64)
    if spheres is not None:
        sphere_rows = np.asarray(spheres, np.float64)
        if sphere_rows.ndim != 2 or sphere_rows.shape[1] != 8 or not np.isfinite(sphere_rows).all():
            raise ValueError("exact Studio spheres require the validated (N,8) scene records")
        exact_spheres = np.ascontiguousarray(sphere_rows[:, :5], np.float64)
        owners = exact_spheres[:, 4]
        if (np.any(exact_spheres[:, 3] <= 0) or np.any(owners != np.floor(owners))
                or np.any(owners < 0) or np.any(owners >= len(tri))
                or len(set(owners.astype(int))) != len(owners)):
            raise ValueError("exact Studio sphere owner identity is invalid")
        for owner, center in zip(owners.astype(int), exact_spheres[:, :3]):
            if np.any(tri[owner] != center):
                raise ValueError("exact Studio sphere owner must be the degenerate scene triangle")
    return {
        "verts": np.ascontiguousarray(tri.reshape(-1, 9), np.float64),
        "normals": np.ascontiguousarray(geom[:, 12:15], np.float64),
        "mat_idx": np.ascontiguousarray(mat_idx, np.int32),
        "mat_buf": np.ascontiguousarray(materials, np.float32),
        "mat_n_mats": n_mats,
        "freq_hz": np.ascontiguousarray(299792458.0 / (wavelengths * 1e-6), np.float64),
        "emitter_tri_ids": emitter_ids,
        "bounds_min": np.ascontiguousarray(bounds[0], np.float32),
        "bounds_max": np.ascontiguousarray(bounds[1], np.float32),
        "boundary_tags": boundary_tags,
        "region_records": np.ascontiguousarray(region_records, np.float32),
        "native_region_media": np.ascontiguousarray(region_records[:, :2], np.int32),
        "tri_region_ids": region_ids,
        "exact_spheres": exact_spheres,
        "tri_flags": np.ascontiguousarray(flags, np.uint32),
    }


def create_native_t5_tracer(scene: tuple, wavelengths_um, spheres=None, *,
                            placed_lenses=(), placed_prisms=(), aperture_graph=None, wave_slides=(),
                            volume_bodies=(), wave_windows=False, camera=None, sensor_resolution=None, aperture_samples=1,
                            record_t5_connections=False, film_response=None):
    """Install the verified Studio scene on the existing native T1–T5 tracer.

    An optional Studio camera adds a physical pixel-cone sensor in the same
    world frame as the authored T2 and T4 contexts. The caller owns T5 dispatch.
    """
    import _spectral_kernels as native
    from bdpt_integrator import CAMERA_MODE_THIN_LENS_GEOMETRIC
    from .studio_optical_elements import scene_with_lens_proxies

    from .studio_wave_slides import install_wave_slides, scene_with_wave_slides
    scene, slide_triangles = scene_with_wave_slides(scene, wave_slides, wavelengths_um)
    placed_t2 = (*placed_lenses, *placed_prisms)
    proxy_start = len(scene[3])
    native_scene = scene_with_lens_proxies(scene, placed_t2)
    inputs = native_t5_scene_inputs(native_scene, wavelengths_um, spheres)
    sensor_ids = None
    focus_descriptor = {}
    if camera is not None:
        if sensor_resolution is None or not 1 <= int(sensor_resolution) <= 4096:
            raise ValueError("native Studio camera needs a bounded sensor resolution")
        if not 1 <= int(aperture_samples) <= 1024:
            raise ValueError("native Studio camera needs bounded aperture samples")
        eye = np.asarray(camera["eye_m"], np.float64)
        target = np.asarray(camera["target_m"], np.float64)
        up = np.asarray(camera.get("up_m", (0., 1., 0.)), np.float64)
        fov = float(camera["fov_degrees"])
        focal = float(camera.get("focal_length_m", .05))
        aperture = float(camera.get("aperture_radius_m", 0.))
        if (eye.shape != (3,) or target.shape != (3,) or up.shape != (3,)
                or not np.isfinite([*eye, *target, *up, fov, focal, aperture]).all()
                or not 0. < fov < 180. or focal <= 0. or aperture <= 0.):
            raise ValueError("invalid native Studio camera pose or lens")
        forward = target - eye
        if np.linalg.norm(forward) <= 1e-12:
            raise ValueError("native Studio camera eye and target coincide")
        forward /= np.linalg.norm(forward)
        up -= forward * np.dot(up, forward)
        if np.linalg.norm(up) <= 1e-12:
            raise ValueError("native Studio camera up is parallel to its view")
        up /= np.linalg.norm(up)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        if camera.get("optical_mode") == "analytical" and "focus_distance_m" in camera:
            focus_distance = float(camera["focus_distance_m"])
            if not np.isfinite(focus_distance) or focus_distance <= 0.0:
                raise ValueError("native Studio analytical camera needs a positive focus distance")
            if (camera.get("lens_projection", "rectilinear") != "rectilinear"
                    or any(camera.get("tilt_shift", (0., 0.)))
                    or any(camera.get("lens_tilt", (0., 0.)))
                    or camera.get("aperture_blades", 0)):
                raise ValueError("native Studio analytical focus requires a rectilinear camera with a circular pupil")
            focus_descriptor = {
                "camera_mode": CAMERA_MODE_THIN_LENS_GEOMETRIC,
                "effective_focal_m": focal,
                "focus_distance_m": focus_distance,
            }
        half = focal * np.tan(np.deg2rad(fov) * .5)
        center = eye - focal * forward
        corners = np.asarray((center - half * right - half * up,
                              center + half * right - half * up,
                              center + half * right + half * up,
                              center - half * right + half * up))
        sensor = np.asarray(((corners[0], corners[2], corners[1]),
                             (corners[0], corners[3], corners[2])))
        sensor_ids = np.asarray((len(inputs["mat_idx"]), len(inputs["mat_idx"]) + 1), np.int32)
        inputs["verts"] = np.ascontiguousarray(
            np.concatenate((inputs["verts"], sensor.reshape(2, 9))), np.float64)
        inputs["normals"] = np.ascontiguousarray(
            np.concatenate((inputs["normals"], np.tile(forward, (2, 1)))), np.float64)
        inputs["mat_idx"] = np.ascontiguousarray(
            np.r_[inputs["mat_idx"], inputs["mat_n_mats"], inputs["mat_n_mats"]], np.int32)
        inputs["mat_buf"] = np.ascontiguousarray(
            np.concatenate((inputs["mat_buf"], np.zeros((MAX_SPECTRAL_BANDS, 12), np.float32))))
        inputs["mat_n_mats"] += 1
        inputs["tri_flags"] = np.r_[inputs["tri_flags"], np.uint32(0), np.uint32(0)]
        inputs["tri_region_ids"] = np.r_[inputs["tri_region_ids"], -1, -1].astype(np.int32)
    tracer = native.RayTracer(
        len(inputs["verts"]), inputs["verts"], inputs["normals"],
        inputs["mat_idx"], inputs["mat_buf"], inputs["mat_n_mats"],
        inputs["freq_hz"], 299792458.0,
        np.zeros(len(inputs["freq_hz"]), np.float64),
    )
    try:
        if film_response is not None:
            from .marble_color_profile import response_matrix
            from .spectral_sensor_basis import FIXED3_WAVELENGTHS_NM
            nm = np.asarray(FIXED3_WAVELENGTHS_NM, np.float64)
            if not np.array_equal(np.sort(np.asarray(wavelengths_um, np.float64) * 1000), np.sort(nm)):
                raise ValueError("native T5 film response requires Studio fixed:3 transport")
            weights = response_matrix(film_response).T
            order = np.argsort(nm)
            nm = nm[order]
            weights = weights[order]
            nm = np.r_[nm[0] - 1., nm, nm[-1] + 1.]
            weights = np.vstack((weights[0], weights, weights[-1]))
            tracer.configure_sensor_observer(
                np.asarray(nm, np.float64), np.asarray(weights, np.float64))
        if sensor_ids is not None and not record_t5_connections:
            tracer.set_bdpt_connection_record_limit(0)
        flags = inputs["tri_flags"]
        edges = np.r_[0, np.flatnonzero(flags[1:] != flags[:-1]) + 1, len(flags)]
        for start, end in zip(edges[:-1], edges[1:]):
            tracer.set_tri_ior(int(start), int(end - start), int(flags[start]))
        if len(inputs["native_region_media"]):
            tracer.set_studio_regions(inputs["native_region_media"], inputs["tri_region_ids"])
        if len(inputs["exact_spheres"]):
            tracer.set_studio_spheres(inputs["exact_spheres"])
        next_proxy = proxy_start
        for optic in placed_t2:
            count = len(optic.proxy_triangles_m())
            optic.register_native_context(tracer, range(next_proxy, next_proxy + count))
            next_proxy += count
        for body in volume_bodies:
            body.register(tracer, wavelengths_um)
        if aperture_graph is not None:
            from camera_software.optical_transport_graph import install_optical_graph

            install_optical_graph(
                tracer, aperture_graph,
                exact_t2_registered=bool(placed_t2),
                clear_existing_scale_contexts=False,
            )
        if wave_windows:
            install_wave_slides(tracer, wave_slides, slide_triangles)
        if sensor_ids is not None:
            tracer.register_tri_group(
                native.TRI_GROUP_ROLE_EMISSIVE, native.TRI_GROUP_SAMPLE_AREA,
                inputs["emitter_tri_ids"])
            tracer.register_tri_group(
                native.TRI_GROUP_ROLE_SENSOR, native.TRI_GROUP_SAMPLE_PIXEL_CONE,
                sensor_ids, sensor_camera={
                    "pos": center, "fwd": forward, "up": up,
                    "sensor_w_m": 2. * half, "sensor_h_m": 2. * half,
                    "focal_m": focal, "aperture_radius_m": aperture,
                    "n_px": int(sensor_resolution), "n_py": int(sensor_resolution),
                    "n_aperture_samples": int(aperture_samples),
                    "pixel_stream_divisor": 1, "pixel_stream_phase": 0,
                    "pixel_stream_phase_from_seed": 0,
                    "aperture_stop_group_id": -1,
                    **focus_descriptor,
                })
            tracer.configure_sensor_image(
                float(center[0]), float(half), float(half), int(sensor_resolution),
                0.002, float(eye[0]), float(aperture),
                float(eye[1]), float(eye[2]), 0)
            tracer.configure_sensor_pose(center, right, up, eye, right, up)
    except Exception:
        tracer.stop_pipeline()
        raise
    return tracer



#: `hit_triangle` of a flight inside a volume body, and of a ray that met nothing
INSIDE, MET_NOTHING = -2, -1


def _group_names(source_groups):
    return [''] if source_groups is None else sorted(set(source_groups.values()))


def _visible_segments(records, active, bounds, max_bounces, source_groups, wavelengths_um, mean_beta):
    """One drained batch's strikes, misses and flights inside volume bodies, clipped to the display bounds: one array
    per field, one row per segment, in record order. `hit_triangle` is MET_NOTHING for a miss and INSIDE for a flight;
    `source_group` indexes `_group_names`.

    `phase_rad` is the native amplitude's phase per lane at the segment's drawn end, where it lands, and
    `path_at_end_m` the light's optical path there; d metres before it, in air, the phase is 2 pi d / wavelength less.
    Positions are 32-bit and know a wavelength only near the origin: take phase from here, not from distances."""
    from .studio_scattering_segments import clip_rays

    kind = np.asarray(records['kind'])
    rows = np.flatnonzero(((kind == 0) | (kind == 2) | (kind == 4)) & ~np.asarray(records['is_sensor'], bool))
    strike = kind[rows] != 2        # a segment with an end of its own
    start = np.asarray(records['seg_start'], np.float64)[rows]
    ray = np.where(strike[:, None], np.asarray(records['pos'], np.float64)[rows] - start,
                   np.asarray(records['dir'], np.float64)[rows])
    # Only a finite ray with a length and a stretch inside the bounds is drawn.
    usable = np.isfinite(ray).all(axis=1)
    usable[usable] = np.linalg.norm(ray[usable], axis=1) > 1e-12
    rows, strike, start, ray = rows[usable], strike[usable], start[usable], ray[usable]
    first, last, inside = clip_rays(start, ray, bounds[0], bounds[1], np.where(strike, 1., np.inf))
    rows, strike, start, ray, first, last = (value[inside] for value in (rows, strike, start, ray, first, last))
    bands = np.hypot(np.asarray(records['amp_re'], np.float64)[rows], np.asarray(records['amp_im'], np.float64)[rows])
    if not np.isfinite(bands).all():
        raise RuntimeError('native Studio beam amplitude is nonfinite')
    strength = np.linalg.norm(bands, axis=1)
    bounce = np.asarray(records['bounce'], np.int64)[rows]
    kept = (strength > 0) & (bounce >= 0) & (bounce < max_bounces)
    rows, strike, start, ray, first, last, bands, strength, bounce = (
        value[kept] for value in (rows, strike, start, ray, first, last, bands, strength, bounce))
    phase, path_at_end = _segment_phase(records, rows, strike, ray, last, wavelengths_um)
    source = np.asarray(records['src_id'], np.int64)[rows]
    if ((source < 0) | (source >= len(active))).any():
        raise RuntimeError('native Studio beam source identity is invalid')
    triangle = active[source, 7].astype(np.int64) - 1
    group = np.zeros(len(rows), np.int64)
    names = _group_names(source_groups)
    if source_groups is not None:
        placed, where = np.unique(triangle, return_inverse=True)
        if any(int(value) not in source_groups for value in placed):
            raise RuntimeError('native Studio beam source has no placed laser identity')
        group = np.asarray([names.index(source_groups[int(value)]) for value in placed], np.int64)[where]
    return {'start_m': start + first[:, None] * ray, 'end_m': start + last[:, None] * ray,
            'bands': bands, 'strength': strength, 'bounce': bounce,
            'ray_tag': np.asarray(records['tag'])[rows], 'source_id': source, 'source_triangle': triangle,
            'source_group': group, 'source_beta': active[source, 10].astype(np.float64),
            'source_mean_beta': np.array([mean_beta.get(name, np.nan) for name in names])[group],
            'path_id': np.asarray(records['path_id'], np.int64)[rows],
            'phase_rad': phase, 'path_at_end_m': path_at_end,
            'hit_triangle': np.where(kind[rows] == 0, np.asarray(records['hit_tri'], np.int64)[rows],
                                     np.where(strike, INSIDE, MET_NOTHING)),
            'path_at_seg_m': np.asarray(records['path_at_seg'], np.float64)[rows],
            'path_len_m': np.asarray(records['path_len'], np.float64)[rows]}


def _segment_phase(records, rows, strike, ray, last, wavelengths_um):
    """(phase per lane, optical path) at each drawn end, from the native complex amplitude at the record's own
    point: a strike's amplitude stands at its end, a miss's at its start."""
    path_end = np.asarray(records['path_len'], np.float64)[rows]     # at the record's own point, strike or miss
    path_seg = np.where(strike, np.asarray(records['path_at_seg'], np.float64)[rows], path_end)
    run = path_end - path_seg
    drawn = last * np.where(strike, run, np.linalg.norm(ray, axis=1))
    turns = (drawn - run)[:, None] / (np.asarray(wavelengths_um, np.float64) * 1e-6)
    at_record = np.arctan2(np.asarray(records['amp_im'], np.float64)[rows],
                           np.asarray(records['amp_re'], np.float64)[rows])
    return np.remainder(at_record + 2. * np.pi * np.remainder(turns, 1.), 2. * np.pi), path_seg + drawn


def _segment_row(batch, row):
    """One chosen segment as the display record."""
    strike = batch['hit_triangle'][row] >= 0
    return {'start_m': batch['start_m'][row].tolist(), 'end_m': batch['end_m'][row].tolist(),
            'bands': batch['bands'][row].tolist(), 'strength': float(batch['strength'][row]),
            'bounce': int(batch['bounce'][row]), 'ray_tag': int(batch['ray_tag'][row]),
            'source_id': int(batch['source_id'][row]), 'source_triangle': int(batch['source_triangle'][row]),
            'source_beta': float(batch['source_beta'][row]),
            'hit_triangle': int(batch['hit_triangle'][row]) if strike else None,
            'kind': 'strike' if strike else 'miss', 'path_at_seg_m': float(batch['path_at_seg_m'][row])}


#: emitter roots one beam trace takes
MAX_BEAM_ROOTS = 8192


def trace_native_studio_beams(scene: tuple, wavelengths_um, spheres, roots, *,
                              bounds_m, placed_lenses=(), placed_prisms=(),
                              aperture_graph=None, participating_medium=None, wave_slides=(), volume_bodies=(),
                              source_modes=None,
                              source_mean_beta=None,
                              max_bounces=8, top_k_per_bounce=32,
                              source_groups=None, seed=42, timeout_s=20.,
                              archive_output_root=None, archive_receipt=None,
                              root_pdf_hz=None, segment_sink=None, tracer=None, gpu=False):
    """Select visible paths from actual native Studio T5 emitter transport.

    The caller supplies roots from native_emissive_sources, filtered to its
    placed laser triangles. The native tracer owns hits, branching, media,
    amplitudes and path lengths. This readout only clips completed segments
    to the authored display bounds and keeps the strongest at each bounce.
    `tracer`: an open tracer on this scene (create_native_t5_tracer) that a burst session keeps between traces;
    the trace leaves it running and its owner stops it.
    `gpu`: run the tracer's compute stages on the card.
    `segment_sink` gets each drained batch as the arrays of `_visible_segments`.
    `wave_slides`: placed slit slides (studio_wave_slides); a tracer made here meets their solid metal and film.
    `volume_bodies`: closed bodies a tracer made here marches light through (volume_march_native); CPU stages only.
    `source_modes`: (operator state block, mode per root) of roots that are one coherent field per mode.
    `source_mean_beta`: {source: power of one of its mean drawn roots}, for roots that are not an ordinary draw.
    """
    import heapq
    import time
    from .studio_native_emitters import native_replay_origins

    roots = np.asarray(roots, np.float32)
    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    bounds = np.asarray(bounds_m, np.float64)
    if (roots.ndim != 2 or roots.shape[1] != 12 or not np.isfinite(roots).all()
            or wavelengths.ndim != 1 or not 1 <= len(wavelengths) <= 32
            or not np.isfinite(wavelengths).all() or np.any(wavelengths <= 0)
            or bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0])
            or type(max_bounces) is not int or not 1 <= max_bounces <= 200
            or type(top_k_per_bounce) is not int or not 1 <= top_k_per_bounce <= 256
            or type(seed) is not int or not 0 <= seed <= 2147483647
            or not np.isfinite(timeout_s) or not 0 < timeout_s <= 60):
        raise ValueError('invalid native Studio beam preview request')
    active_mask = roots[:, 10] > 0
    active = roots[active_mask]
    pdf = None
    if root_pdf_hz is not None:
        all_pdf = np.asarray(root_pdf_hz, np.float64)
        if (all_pdf.shape != (len(roots),) or not np.isfinite(all_pdf).all()
                or np.any(all_pdf < 0.)):
            raise ValueError('native Studio root PDFs must be finite nonnegative per-root values')
        pdf = all_pdf[active_mask]
    if source_groups is not None and (not isinstance(source_groups, dict) or
            any(type(key) is not int or not isinstance(group, str) or not group
                for key, group in source_groups.items())):
        raise ValueError('native Studio beam source groups need triangle-to-laser identities')
    if source_groups is not None and any(int(row[7]) - 1 not in source_groups for row in active):
        raise ValueError('native Studio beam root has no placed laser identity')
    if len(active) > MAX_BEAM_ROOTS:
        raise ValueError(f'native Studio beam preview is limited to {MAX_BEAM_ROOTS} emitter roots')
    if not len(active):
        return {'segments': [], 'roots': 0, 'records': 0,
                'selection': 'native T5 amplitude top-k per bounce'}
    # What one drawn root of a source carries on average: a segment's power is counted in these.
    mean_beta = dict(source_mean_beta or {})
    for name in _group_names(source_groups):
        own = [source_groups is None or source_groups[int(t) - 1] == name for t in active[:, 7]]
        if any(own) and name not in mean_beta:
            mean_beta[name] = float(active[own, 10].astype(np.float64).mean())
    frequency = 299792458. / (wavelengths * 1e-6)
    if pdf is None:
        lane = np.argmin(np.abs(active[:, 8, None] - frequency[None, :]), axis=1)
        if not np.allclose(active[:, 8], frequency[lane], rtol=2e-6, atol=0.):
            raise ValueError('native Studio beam root frequency differs from its optical lane')
    else:
        from .studio_named_emitters import transport_band_edges
        order, edges = transport_band_edges(wavelengths)
        root_nm = 299792458. / active[:, 8].astype(np.float64) * 1e9
        slot = np.searchsorted(edges, root_nm, side='right') - 1
        if np.any(slot < 0) or np.any(slot >= len(order)):
            raise ValueError('continuous root wavelength is outside its transport bands')
        lane = order[slot]
        fixed = pdf == 0.
        if not np.allclose(active[fixed, 8], frequency[lane[fixed]], rtol=2e-6, atol=0.):
            raise ValueError('fixed-line root differs from its transport lane')
    amplitudes = np.zeros((len(active), len(wavelengths)), np.complex128)
    # SourceRec12 beta is power. Native photon amplitudes square to that power.
    amplitudes[np.arange(len(active)), lane] = np.sqrt(active[:, 10].astype(np.float64))
    owned = tracer is None
    if owned:
        tracer = create_native_t5_tracer(
            scene, wavelengths, spheres, placed_lenses=placed_lenses,
            placed_prisms=placed_prisms, aperture_graph=aperture_graph, wave_slides=wave_slides,
            volume_bodies=volume_bodies)
    elif archive_output_root is not None:
        raise ValueError('a burst session traces without an archive')
    if (archive_output_root is None) != (archive_receipt is None):
        raise ValueError('native Studio archive needs output root and receipt together')
    writer = None
    if archive_output_root is not None:
        from .studio_transport_archive import NativeRunArchive
        native_boundary = archive_receipt.get('boundary', {}).get('measurement') == 'native-t1-complex-v1'
        if native_boundary:
            boundary = archive_receipt['boundary']
            tracer.set_observation_sphere(
                np.asarray(boundary['center_m'], np.float64), float(boundary['radius_m']))
        writer = NativeRunArchive(archive_output_root, archive_receipt, active,
                                  tracer.studio_transition_layout(), root_pdf_hz=pdf,
                                  boundary_layout=(tracer.boundary_sample_layout()
                                                   if native_boundary else None))
    heaps = {}
    groups = _group_names(source_groups)
    records_seen = 0
    sequence = 0
    try:
        from .studio_wave_slides import wave_grid_m
        tracer.set_force_cpu_t5(True)
        stages = {}
        if gpu:
            if participating_medium is not None or archive_output_root is not None:
                raise ValueError('the GPU stages carry neither an authored medium nor a transport archive')
            from pathlib import Path
            stages = dict(use_gpu_compute=True, gpu_all_stages=True,
                          shader_dir=str(Path(__file__).parents[1] / 'csrc' / 'shaders'))
            # This readout takes hit records, never connection records: ask for the smallest buffer, because
            # a burst's fixed time grows with it.
            tracer.set_bdpt_record_float_budget(1)
        if participating_medium is not None:
            from .studio_volume_extinction import ParticipatingMedium
            if not isinstance(participating_medium, ParticipatingMedium):
                raise ValueError('native Studio beam medium is not an authored participating medium')
            tracer.set_studio_air_extinction(
                participating_medium.extinction.sigma_t_m_inv,
                participating_medium.extinction.bounds_m)
        tracer.ensure_pipeline(max_children=2, min_amplitude=1e-12,
                               wave_cohort_lanes=len(wavelengths), seed=seed,
                               caller_queue_bound=65536, wave_grid_dx_m=wave_grid_m(wave_slides), **stages)
        resolved = (dict(resolved_frequencies_hz=np.where(pdf > 0., active[:, 8], 0.).astype(np.float64),
                         resolved_pdfs_hz=pdf)
                    if pdf is not None else {})
        if source_modes is not None:
            from camera_software.complex_optical_operators import install_source_mode_block
            resolved['tags'] = np.arange(1, len(active) + 1, dtype=np.uint64)
            install_source_mode_block(tracer, resolved['tags'], source_modes[0], mode_indices=source_modes[1])
        tracer.submit_rays(native_replay_origins(active),
                           active[:, 4:7].astype(np.float64), amplitudes,
                           max_bounces=max_bounces, min_amplitude=1e-12,
                           max_children=2, seed=seed, **resolved, **stages)
        deadline = time.monotonic() + timeout_s
        while True:
            # asked before the drain: a ray that ends after it would otherwise be missed
            idle = not tracer.in_flight_count()
            records = tracer.drain_records(65536)
            transitions = tracer.drain_studio_transitions(65536) if writer else ()
            boundary_samples = tracer.drain_boundary_samples(65536) if writer and writer.native_boundary else None
            count = len(records['kind'])
            if writer: writer.write(records, transitions, boundary_samples)
            records_seen += count
            if count:
                batch = _visible_segments(records, active, bounds, max_bounces, source_groups,
                                          wavelengths, mean_beta)
                if segment_sink is not None and len(batch['strength']):
                    # Every clipped segment, before the top-k display selection.
                    segment_sink(batch)
                bucket = batch['source_group'] * max_bounces + batch['bounce']
                for key in np.unique(bucket):
                    heap = heaps.setdefault((groups[key // max_bounces], int(key % max_bounces)), [])
                    # A full heap's weakest entry only rises, so rows at or below it now can never enter.
                    floor = heap[0][0] if len(heap) == top_k_per_bounce else -np.inf
                    rows = np.flatnonzero((bucket == key) & (batch['strength'] > floor))
                    for strength, row in zip(batch['strength'][rows].tolist(), rows.tolist()):
                        item = (strength, sequence + row, batch, row)
                        if len(heap) < top_k_per_bounce:
                            heapq.heappush(heap, item)
                        elif strength > heap[0][0]:
                            heapq.heapreplace(heap, item)
                sequence += len(batch['strength'])
            if (idle and not count and not len(transitions)
                    and (boundary_samples is None or not len(boundary_samples))):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('native Studio beam preview exceeded transport deadline')
            if not count:
                time.sleep(.001)
        chosen = [_segment_row(item[2], item[3]) for bucket in sorted(heaps)
                  for item in sorted(heaps[bucket], key=lambda item: (-item[0], item[1]))]
        archive = writer.publish() if writer else None
        return {'segments': chosen, 'roots': len(active), 'records': records_seen,
                'selection': 'native T5 amplitude top-k per laser per bounce' if source_groups is not None
                             else 'native T5 amplitude top-k per bounce',
                **({'archive_run': archive.name, 'archive_counts': writer.counts} if archive else {})}
    finally:
        if owned:
            tracer.stop_pipeline()
        if writer: writer.abort()

def render_native_t5_sensor(scene: tuple, wavelengths_um, spheres, roots, **settings):
    """Expose a Studio shutter slice on the native tracer's background workers."""
    exposure = _native_t5_sensor(scene, wavelengths_um, spheres, roots, **settings)
    try:
        next(exposure)
    except StopIteration as finished:
        return finished.value
    finally:
        exposure.close()
    raise RuntimeError('background Studio shutter slice unexpectedly requested a stage tick')


def begin_native_t5_sensor(scene: tuple, wavelengths_um, spheres, roots, **settings):
    """Open a Studio shutter slice for a host that owns the CPU stage ticks.

    Prime the generator with ``next``. Each yield gives the eligible stages
    and the work count from the preceding tick. Send one eligible stage on
    each host tick. Completion returns the ordinary linear image and receipt
    in ``StopIteration.value``. Close the generator to abandon the exposure.
    """
    return _native_t5_sensor(scene, wavelengths_um, spheres, roots,
                             external_stage_steps=True, **settings)


def _native_t5_sensor(scene: tuple, wavelengths_um, spheres, roots, *,
                            placed_lenses=(), placed_prisms=(), aperture_graph=None,
                            camera: dict, sensor_resolution: int,
                            film_response: dict, max_bounces: int,
                            exposure_weight: float, seed: int,
                            participating_medium=None, scatter_kernel_radius_m=None,
                            timeout_s: float = 420., return_scatter: bool = False,
                            cancel_requested=None, calibrated_boundary=None,
                            external_stage_steps=False):
    """Expose one Studio shutter slice on the exact native T2/T4 T5 camera.

    The caller owns the canonical SourceRec12 population and the shutter
    timeline. The returned image is linear film-sensor exposure in the same
    channel order consumed by the ordinary Studio snapshot publisher.
    """
    import time

    roots = np.asarray(roots, np.float32)
    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    if (roots.ndim != 2 or roots.shape[1] != 12 or not np.isfinite(roots).all()
            or np.any(roots[:, 10] < 0) or len(wavelengths) != 3
            or type(sensor_resolution) is not int or not 1 <= sensor_resolution <= 4096
            or type(max_bounces) is not int or not 1 <= max_bounces <= 200
            or not np.isfinite(exposure_weight) or exposure_weight <= 0
            or type(seed) is not int or not 0 <= seed <= 2147483647
            or not np.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError('invalid native Studio T5 shutter slice')
    if participating_medium is not None:
        from .studio_volume_extinction import ParticipatingMedium
        if (not isinstance(participating_medium, ParticipatingMedium)
                or scatter_kernel_radius_m is None or not np.isfinite(scatter_kernel_radius_m)
                or not 1e-4 <= scatter_kernel_radius_m <= 1.):
            raise ValueError('native T5 scattering needs a participating medium and bounded kernel radius')
    active = roots[roots[:, 10] > 0]
    if not len(active):
        empty = np.zeros((sensor_resolution, sensor_resolution, 3), np.float32)
        receipt = {'emitter_roots': 0, 'sensor_roots': 0, 't5_fired': 0}
        return (empty, receipt, empty.copy()) if return_scatter else (empty, receipt)
    frequency = 299792458. / (wavelengths * 1e-6)
    lane = np.argmin(np.abs(active[:, 8, None] - frequency[None, :]), axis=1)
    if not np.allclose(active[:, 8], frequency[lane], rtol=2e-6, atol=0.):
        raise ValueError('native Studio T5 root frequency differs from its optical lane')
    amplitudes = np.zeros((len(active), len(wavelengths)), np.complex128)
    # SourceRec12 stores the native emitter's linear spectral beta.  T5 uses
    # path betas directly; the caustic photon estimator takes its square root
    # only because that separate path later squares amplitude into flux.
    amplitudes[np.arange(len(active)), lane] = active[:, 10].astype(np.float64)
    calibrated_kernel = None
    if calibrated_boundary is not None:
        from .studio_boundary_point_lookup import load_boundary_point_record
        if (not isinstance(calibrated_boundary, dict)
                or not isinstance(calibrated_boundary.get('record'), dict)
                or not isinstance(calibrated_boundary.get('run_folders'), (list, tuple))
                or not calibrated_boundary['run_folders']):
            raise ValueError('calibrated Studio sensor needs a saved point model and native runs')
        calibrated_kernel = load_boundary_point_record(
            calibrated_boundary['record'], calibrated_boundary['run_folders'])
    tracer = create_native_t5_tracer(
        scene, wavelengths, spheres, placed_lenses=placed_lenses,
        placed_prisms=placed_prisms, aperture_graph=aperture_graph,
        camera=camera, sensor_resolution=sensor_resolution,
        aperture_samples=len(wavelengths), film_response=film_response)
    try:
        # Authored Studio regions currently have no GPU T1/T3 traversal.
        tracer.set_force_cpu_t5(True)
        if participating_medium is not None:
            tracer.set_studio_air_extinction(
                participating_medium.extinction.sigma_t_m_inv,
                participating_medium.extinction.bounds_m)
        pipeline_settings = {'external_stage_steps': True} if external_stage_steps else {}
        tracer.ensure_pipeline(max_children=2, min_amplitude=1e-12,
                               wave_cohort_lanes=len(wavelengths), seed=seed,
                               **pipeline_settings)
        from .studio_native_emitters import native_replay_origins
        tracer.submit_rays(native_replay_origins(active),
                           active[:, 4:7].astype(np.float64), amplitudes,
                           max_bounces=max_bounces, min_amplitude=1e-12,
                           max_children=2, seed=seed)
        coverage = None
        if calibrated_kernel is None:
            submitted = tracer.submit_sensor_sweep(
                max_bounces=max_bounces, min_amplitude=1e-12,
                max_rays=0, pix_offset=0, max_children=2,
                aperture_samples=len(wavelengths), seed=seed, exposure_weight=exposure_weight)
        else:
            from .studio_calibrated_sensor import map_native_sensor_roots
            coverage = {'sensor_roots': 0, 'shell_hits': 0, 'mapped_roots': 0,
                        'mapped_branches': 0, 'exact_fallback_roots': 0}
            submitted = 0
            scheduled = sensor_resolution * sensor_resolution * len(wavelengths)
            for offset in range(0, scheduled, 4096):
                if cancel_requested is not None and cancel_requested():
                    raise InterruptedError('native Studio calibrated sensor was canceled')
                sampled = tracer.sample_sensor_sweep(
                    max_bounces=max_bounces, min_amplitude=1e-12,
                    max_rays=min(4096, scheduled - offset), pix_offset=offset,
                    max_children=2, aperture_samples=len(wavelengths), seed=seed,
                    exposure_weight=exposure_weight)
                mapped = map_native_sensor_roots(
                    sampled, calibrated_kernel,
                    center_m=calibrated_boundary['center_m'],
                    object_rotation=calibrated_boundary['object_rotation'],
                    wavelengths_um=wavelengths)
                for key, count in mapped['coverage'].items():
                    coverage[key] += count
                n = len(mapped['origins'])
                tracer.submit_rays(mapped['origins'], mapped['directions'],
                                   mapped['amplitudes'], src_ids=mapped['pixels'],
                                   tags=mapped['tags'], color_flags=np.ones(n, np.uint8),
                                   sensor_origin_yz=mapped['film_yz'],
                                   initial_path_len_m=mapped['initial_path_len_m'],
                                   max_bounces=max_bounces, min_amplitude=1e-12,
                                   max_children=2, seed=seed)
                submitted += n
        # The native pixel cone cycles one spectral band per aperture sample.
        # Three samples expose every RGB lane at every sensor site.
        if (coverage is None and submitted != sensor_resolution * sensor_resolution * len(wavelengths)
                or coverage is not None and coverage['sensor_roots'] != scheduled):
            raise RuntimeError('native Studio T5 camera did not submit every spectral sensor site')
        deadline = time.monotonic() + timeout_s
        scatter_chunks = []
        stage_work = 0
        while True:
            if cancel_requested is not None and cancel_requested():
                raise InterruptedError('native Studio T5 sensor was canceled')
            active_count = tracer.in_flight_count()
            if not active_count and participating_medium is None:
                break
            records = tracer.drain_records(65536)
            if participating_medium is not None and len(records['kind']):
                from .studio_scattering_segments import pack_exterior_history
                scatter_chunks.append(pack_exterior_history(
                    records, participating_medium, len(wavelengths),
                    native_field_applied=True))
            active_count = tracer.in_flight_count()
            if not active_count and not len(records['kind']):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('native Studio T5 shutter slice exceeded transport deadline')
            if active_count:
                if external_stage_steps:
                    stage = yield (1, 2, 3, 4), stage_work
                    if cancel_requested is not None and cancel_requested():
                        raise InterruptedError('native Studio T5 sensor was canceled')
                    if time.monotonic() >= deadline:
                        raise TimeoutError('native Studio T5 shutter slice exceeded transport deadline')
                    if stage not in (1, 2, 3, 4):
                        raise ValueError('native Studio transport expects a T1–T4 tick')
                    stage_work = tracer.step_pipeline_stage(stage)
                else:
                    time.sleep(.001)
        tracer.signal_flash_dispatched()
        tracer.signal_sensor_dispatched()
        if external_stage_steps:
            stage = yield (5,), stage_work
            if cancel_requested is not None and cancel_requested():
                raise InterruptedError('native Studio T5 sensor was canceled')
            if time.monotonic() >= deadline:
                raise TimeoutError('native Studio T5 shutter slice exceeded transport deadline')
            if stage != 5:
                raise ValueError('native Studio connection expects a T5 tick')
            tracer.step_pipeline_stage(stage)
        else:
            tracer.join_t5()
        latch = dict(tracer.get_bdpt_latch_state())
        if latch['t5_fired'] < 1:
            raise RuntimeError('native Studio T5 shutter slice did not connect paths')
        image = np.asarray(tracer.get_sensor_image_linear(), np.float32)
        if image.shape != (sensor_resolution, sensor_resolution, 3) or not np.isfinite(image).all():
            raise RuntimeError('native Studio T5 camera returned an invalid linear image')
        # Native readback has already reversed its film-right axis.  Its
        # remaining axes are (right, up); Studio photos are (down, right).
        image = image.transpose(1, 0, 2).copy()
        receipt = {'emitter_roots': len(active), 'sensor_roots': submitted,
                   't5_fired': int(latch['t5_fired']),
                   'overflow': {name: int(count) for name, count in tracer.get_bdpt_overflow().items()}}
        if coverage is not None:
            receipt['calibrated_boundary'] = {
                'schema': 'studio-point-camera-sensor-v1',
                'model_id': calibrated_boundary.get('model_id'), **coverage}
        scatter = np.zeros_like(image) if return_scatter else None
        if participating_medium is not None and participating_medium.single_scattering_albedo > 0:
            from .marble_color_profile import response_matrix
            from .spectral_sensor_basis import FIXED3_WAVELENGTHS_NM
            from .studio_scattering_segments import native_single_scatter_packed
            nm = np.asarray(FIXED3_WAVELENGTHS_NM, np.float64)
            order = [int(np.flatnonzero(np.isclose(nm, w*1000, rtol=0, atol=1e-6))[0])
                     for w in wavelengths]
            weights = np.asarray(response_matrix(film_response).T, np.float64)[order]
            if scatter_chunks:
                packed = tuple(np.concatenate([chunk[k] for chunk in scatter_chunks], axis=0)
                               for k in range(5))
            else:
                packed = (np.empty((0, 6), np.float64), np.empty((0, len(wavelengths)), np.float64),
                          np.empty((0, 6), np.float64), np.empty((0, len(wavelengths)), np.float64),
                          np.empty((0, 2), np.float64))
            half = float(camera.get('focal_length_m', .05)) * np.tan(
                np.deg2rad(float(camera['fov_degrees']))*.5)
            scatter = native_single_scatter_packed(packed, participating_medium, weights,
                resolution=sensor_resolution, sensor_half_width_m=half,
                sensor_half_height_m=half, kernel_radius_m=scatter_kernel_radius_m)
            image += scatter
            if not np.isfinite(image).all():
                raise RuntimeError('native T5 scattering produced nonfinite film exposure')
            receipt['single_scatter'] = {
                'light_segments': len(packed[0]), 'camera_segments': len(packed[2]),
                'kernel_radius_m': float(scatter_kernel_radius_m),
                'medium': participating_medium.metadata()}
        return (image, receipt, scatter) if return_scatter else (image, receipt)
    finally:
        tracer.stop_pipeline()
