"""CPU-only scene preparation shared by preflight and actual photo jobs."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
from .camera_preset import thin_lens_housing_preset
from .camera_frame import thin_lens_housing_frame
from .scene_builder import append_saved_studio_mesh_to_gpu_scene, build_gpu_scene
from .studio_sphere_regions import validate_sphere_regions, pack_sphere_regions, geometry_statistics


CAMERA_GEOMETRY_VERSION = "native-housing-behind-thin-lens-v1"


def transport_wavelengths(transport):
    """The native source wavelengths (um) of a Studio transport."""
    return ([.5875618] if transport == "fixed:1" else
            [.650, .550, .450, .590, .365, .395, .850, .940] if transport == "fixed:8" else
            [.650, .550, .450, .850] if transport == "fixed:4" else [.450, .550, .650])


def camera_geometry_key(camera, target_default):
    """Only changes that physically move or resize the authored pupil."""
    return (tuple(np.asarray(camera.get("eye_m", [0, 0, .07]), np.float32)),
            tuple(np.asarray(camera.get("target_m", target_default), np.float32)),
            float(camera.get("aperture_radius_m", .005)),
            int(camera.get("aperture_blades", 0)),
            float(camera.get("aperture_rotation_radians", 0)),
            camera.get("optical_mode", "analytical"))


def prepare_photo_geometry(config, vertices, material_ids, pbr, *, material_lineage_out=None,
                           response_lineage_out=None, prepare_sources=True,
                           fixture_index_map_out=None, wavelengths_override=None):
    if response_lineage_out is not None and config.get('light_field_information') != 'evaluated-responses-v1':
        raise ValueError('response lineage copies require evaluated-responses-v1 opt-in')
    transport = config.get("transport", "fixed:1")
    optical_outside_policy=config.get("optical_outside_policy",
        "game-transparent-outside-authored-v1" if transport=="fixed:8" else "error")
    if optical_outside_policy not in ("error","game-transparent-outside-authored-v1") or (transport!="fixed:8" and optical_outside_policy!="error"):
        raise ValueError('unsupported optical outside-spectrum policy')
    wavelengths = transport_wavelengths(transport)
    if wavelengths_override is not None:
        selected = np.asarray(wavelengths_override, np.float64)
        from .studio_named_emitters import MAX_TRANSPORT_BANDS
        # An eight-lane near-UV/visible/NIR beam bake can move its lines
        # within the same spectral range as the eight-channel camera.
        wide = transport == 'fixed:8' and config.get("beam_bands") is not None
        lo, hi = (min(wavelengths), max(wavelengths)) if wide else (.38, .75)
        # The work-head diagram has three visible lines and a fourth
        # coincident spectral lane for the three polished fiber ends; a single-
        # line 1064 nm beam job (e.g. armored fiber adapter T2 verification)
        # runs on fixed:1 with broadband_lanes=0.
        _1064_profiles = ('laser_1064nm_YAG', 'jpt_m7_20w_1064nm',
                          'fiber_1064nm_20w_cutting', 'fiber_1064nm_20w_jpt_m2')
        if transport == 'fixed:4' and config.get('beam_bands') == {'broadband_lanes': 0}:
            from .studio_named_emitters import source_band_plan
            records=config['fixtures']['emitter_profiles']['records']
            lines,_=source_band_plan(records,broadband_lanes=0)
            if len(lines)!=4 or not np.array_equal(selected,lines) or not any(
                    r['profile'] in _1064_profiles for r in records):
                raise ValueError('Four-line diagram needs its named source wavelengths')
            lo,hi=.38,1.064
        elif transport == 'fixed:1' and config.get('beam_bands') == {'broadband_lanes': 0}:
            from .studio_named_emitters import source_band_plan
            records=config['fixtures']['emitter_profiles']['records']
            lines,_=source_band_plan(records,broadband_lanes=0)
            if len(lines)!=1 or not np.array_equal(selected,lines) or not records or not all(
                    r['profile'] in _1064_profiles for r in records):
                raise ValueError('Single-line 1064 nm job needs a named 1064 nm source profile')
            lo,hi=.38,1.064
        elif transport != 'fixed:3' and not wide:
            raise ValueError('Unsupported native wavelength override')
        if (selected.ndim != 1
                or (wide and len(selected) != 8)
                or not 1 <= len(selected) <= MAX_TRANSPORT_BANDS or
                not np.isfinite(selected).all() or np.any(selected < lo) or
                np.any(selected > hi) or len(set(selected.tolist())) != len(selected)):
            raise ValueError(f'native wavelength override needs distinct lanes within {lo}..{hi} um')
        wavelengths = selected.tolist()
    policy = config.get("sphere_coverage", "mesh")
    budget = None if config.get("_packaged_geometry") is True else config.get("triangle_budget", 250000)
    regions = None
    if policy == "exact":
        regions = validate_sphere_regions(config.get("analytic_spheres"), vertices, material_ids, pbr)
    calibrated_sphere = None
    calibrated_material_id = None
    if config.get("calibrated_sphere_index") is not None:
        from .studio_clear_sphere_calibration import ClearSphereIndexFit
        fit = ClearSphereIndexFit.from_record(config["calibrated_sphere_index"])
        if fit.object_digest != config.get("object_digest") or regions is None or len(regions["spheres"]) != 1:
            raise ValueError("calibrated sphere needs its saved exact-sphere object")
        sphere = regions["spheres"][0]
        if (not np.allclose(sphere["center"], 0., rtol=0., atol=1e-8)
                or not np.isclose(float(config.get("scale_m", .025)) * sphere["radius"],
                                  fit.sphere_radius_m, rtol=0., atol=1e-8)):
            raise ValueError("calibrated sphere differs from the measured object geometry")
        calibrated_sphere = fit
        calibrated_material_id = int(material_ids[sphere["start"]])
        outside = np.ones(len(material_ids), dtype=bool)
        outside[sphere["start"]:sphere["start"] + sphere["count"]] = False
        if np.any(np.asarray(material_ids)[outside] == calibrated_material_id):
            raise ValueError("calibrated sphere material is shared with other object geometry")
    camera = config.get("camera", {})
    camera_visible = config.get("camera_visible", True)
    if type(camera_visible) is not bool:
        raise ValueError("camera_visible must be boolean")
    compound_camera = camera.get("optical_mode", "analytical") in (
        "compound-four-group", "compound-manifest-four-group", "compound-prescription")
    if compound_camera:
        # The analytical housing puts a pupil at the front vertex. Its shell
        # blocks valid off-axis exits from the four-group physical lens.
        camera_visible = False
    if camera.get("optical_mode") == "bare-sensor":
        # A bare-sensor shot (studio_bare_sensor) has no thin-lens camera: its
        # housing is not in the scene the sensor looks out into.
        camera_visible = False
    preset = thin_lens_housing_preset(camera)
    checker = config.get("checker", {})
    checker_pos = checker.get("center_m", [0, 0, .30])
    checker_width = float(checker.get("width_m", .15))
    eye = camera.get("eye_m", [0, 0, .07])
    target = camera.get("target_m", checker_pos)
    camera_frame = thin_lens_housing_frame(preset, eye, target)
    lights = config.get("lights", [
        {"pos": [.14, .10, .17], "dir": [-.14, -.10, .13],
         "power": 1.0, "label": "preview-stage"},
    ])
    fixtures = config.get("fixtures")
    if fixtures is not None:
        # Studio sources come only from the completed authored geometry.
        # Empty/dark fixtures remain dark; no fallback or centroid lights.
        lights = []
    if fixtures is not None:
        # "fixtures" is the Phong preview's entire non-marble scene at the
        # moment of capture -- floor, plaster wall, backdrop roll, and
        # light fixtures, combined client-side into one buffer and
        # appended below exactly like the saved marble mesh. No separate
        # placeholder backdrop plane: that would be a second, independent
        # piece of geometry standing in for a room that's already present.
        scene_object = None
    else:
        scene_object = {"type": "checker_target", "checks": int(checker.get("checks", 4)),
                        "width": checker_width, "pos": checker_pos, "emissive": True,
                        "normal_sign": int(checker.get("normal_sign", -1))}
    scene = build_gpu_scene(
        preset, lights,
        scene_object=scene_object,
        wavelengths_um=wavelengths,
        camera_frame=camera_frame,
        include_camera_geometry=camera_visible,
    )
    object_offset = len(scene[0])
    response_lineage = None
    if response_lineage_out is not None:
        from .studio_response_lineage import NativeResponseLineage
        response_lineage = NativeResponseLineage(object_offset)
    from .studio_scene_engines import advanced_surface_triangles
    scene, original_indices = append_saved_studio_mesh_to_gpu_scene(
        scene, vertices, material_ids, pbr,
        advanced_surface_mask=advanced_surface_triangles(len(np.asarray(material_ids).reshape(-1))),
        scale_m=float(config.get("scale_m", .025)),
        center_m=config.get("object_center_m", [0, 0, .18]),
        rotation=config.get("object_rotation"),
        wavelengths_um=wavelengths,
        spectral_emission_rgb=(transport == "fixed:3"),
        boundary_media=config.get("boundary_media"),
        optical_media=config.get("optical_media"),
        optical_outside_policy=optical_outside_policy,
        region_media=config.get("region_media"),
        material_authoring=config.get("material_authoring"),
        canonical_volume_optics=config.get("canonical_volume_optics"),
        calibrated_sphere_index=calibrated_sphere,
        calibrated_material_id=calibrated_material_id,
        return_index_map=True,
        material_lineage_out=material_lineage_out,
        response_lineage_out=response_lineage,
        response_source=(1, 'subject'),
    )
    # Real emissive fixture geometry (the Studio light housings/panels),
    # appended through the exact same function used for the saved marble
    # mesh -- any triangle in here whose PBR row carries emission becomes a
    # genuine area light via Spectral's own MAT_FLAG_EMISSIVE detection,
    # not a synthetic point-light stand-in. Already baked to real photo-
    # metre coordinates client-side, so scale/center here are the identity.
    if fixtures is not None:
        fx_verts = np.asarray(fixtures["vertices"], np.float32).reshape(-1, 3, 3)
        fixture_triangle_offset = len(scene[0])
        from .studio_scene_engines import project_scene_engines, advanced_surface_triangles, ADVANCED_CONDUCTOR_RUNTIME_ENABLED
        fx_ids, fx_pbr, fx_boundary, fx_optics = project_scene_engines(fixtures)
        fixture_append = append_saved_studio_mesh_to_gpu_scene(
            scene, fx_verts, fx_ids, fx_pbr,
            scale_m=1.0, center_m=[0.0, 0.0, 0.0],
            material_authoring=fixtures.get("material_authoring"),
            emitter_profiles=fixtures.get("emitter_profiles"),
            volume_bodies=fixtures.get("volume_bodies"),
            boundary_media=fx_boundary, optical_media=fx_optics,
            optical_outside_policy=optical_outside_policy,
            advanced_surface_mask=advanced_surface_triangles(len(np.asarray(fixtures['material_ids']).reshape(-1))),
            wavelengths_um=wavelengths,
            spectral_emission_rgb=(transport == "fixed:3"),
            material_lineage_out=material_lineage_out,
            lineage_source=(fixtures["material_ids"], np.asarray(fixtures["pbr"],np.float32).reshape(-1,16)),
            response_lineage_out=response_lineage,
            response_source=(2, 'fixtures'),
            return_index_map=fixture_index_map_out is not None,
        )
        if fixture_index_map_out is not None:
            scene, retained_fixture_indices = fixture_append
            fixture_index_map_out.extend(retained_fixture_indices.tolist())
        else:
            scene = fixture_append
    # A vector back that names its owner (a subject triangle range) reads the
    # packed material those triangles carry, from the same original-index map
    # the exact spheres use; it must be one material.
    owner = (config.get("vector_back") or {}).get("owner")
    owner_record = None
    if owner is not None:
        indices = np.asarray(original_indices, np.int64)
        selected = np.flatnonzero((indices >= owner["start"]) & (indices < owner["start"] + owner["count"])) + int(object_offset)
        if len(selected) != owner["count"]:
            raise ValueError("vector back owner range is not wholly in the packed subject")
        materials = np.unique(np.ascontiguousarray(scene[1][selected, 14]).view(np.uint32))
        if len(materials) != 1:
            raise ValueError("vector back owner triangles carry more than one material")
        owner_record = dict(owner, material=int(materials[0]), packed_triangles=int(len(selected)))
    input_count = len(scene[0])
    spheres = np.zeros((0, 8), np.float32)
    index_map = None
    if regions is not None:
        index_map = {}
        pre_sphere_count = len(scene[0])
        scene, spheres = pack_sphere_regions(scene, original_indices, object_offset, regions,
            scale_m=float(config.get("scale_m", .025)), center_m=config.get("object_center_m", [0,0,.18]),
            rotation=config.get("object_rotation"),response_lineage_out=response_lineage,
            index_map_out=index_map)
        if fixtures is not None:
            fixture_triangle_offset -= pre_sphere_count - len(scene[0])
    # Mesh sensors (studio_mesh_sensors): each sensor's subject ordinals, as
    # packed rows of the final scene, in declaration order.
    mesh_sensor_rows = None
    if config.get("mesh_sensors") is not None:
        from .studio_mesh_sensors import settings as mesh_sensor_settings, resolve_rows
        sensors = mesh_sensor_settings(config)["multisensor"]
        mesh_sensor_rows = [resolve_rows(sensors.ordinals(k), original_indices, object_offset, index_map).tolist()
                            for k in range(len(sensors.sensors))]
    if fixtures is not None and prepare_sources:
        from .studio_native_emitters import native_emissive_sources, sampling_settings
        sampling=sampling_settings(config)
        sources = native_emissive_sources(scene, wavelengths,ray_budget=sampling['ray_budget'],seed=sampling['seed'])
        if sampling['refresh_each_sweep'] and len(sources)>config['live'].get('ray_batch_size',8192):raise ValueError(f'live ray_batch_size must cover all {len(sources)} rounded native source roots')
        scene = (*scene[:7], sources)
    stats = geometry_statistics(input_triangles=input_count, packed_triangles=len(scene[0]),
        sphere_count=len(spheres), policy=policy, budget=budget)
    stats['optical_outside_policy']=optical_outside_policy
    if owner_record is not None:
        stats['vector_back_owner'] = owner_record
    if mesh_sensor_rows is not None:
        stats['mesh_sensor_rows'] = mesh_sensor_rows
    if fixtures is not None:
        stats['fixture_triangle_offset'] = fixture_triangle_offset
        from .studio_native_emitters import VERSION
        stats['emissive_sampling'] = {'version': VERSION, 'root_samples': len(scene[7]),
            'geometry': 'authored emissive triangles', 'independent_lights': False,
            'camera_estimator': 'area NEE plus camera paths and existing forward field',
            'voxel_field_in_image': True}
    if fixtures is not None:
        engines=fixtures.get("material_engines")
        stats["scene_material_engines"] = {
            "stage": next((g["engine"] for g in engines["groups"] if g["name"]=="stage"), "auto") if engines else "auto",
            "room": next((g["engine"] for g in engines["groups"] if g["name"]=="room"), "auto") if engines else "auto",
            "surface_law": "one law for subject, stage and room; Legacy engine retired",
            "closed_optical_volumes": len(engines["volumes"]) if engines else 0,
            "optical_law": "shared real-index Fresnel/Snell and spectral Beer absorption; no volume scattering",
            "advanced_conductor_enabled": ADVANCED_CONDUCTOR_RUNTIME_ENABLED,
            "opaque_metal_law": "single-scatter GGX with canonical roughness; explicit native n/k or artistic spectral F0" if ADVANCED_CONDUCTOR_RUNTIME_ENABLED else "existing surface compatibility law; new conductor path pending release",
        }
    stats["camera_geometry"] = {
        "version": CAMERA_GEOMETRY_VERSION,
        "body_dimensions_m": [preset.body.width, preset.body.height, preset.body.depth],
        "eye_m": list(map(float, eye)), "target_m": list(map(float, target)),
        "pupil_radius_m": float(preset.aperture_stop.r_outer),
        "front_clearance_m": float(preset.aperture_stop.thickness_m),
        "optics": ("exact spectral conics; per-frame physical film focus"
                   if compound_camera else
                   "analytical thin lens; native nonrefractive housing behind pupil"),
        "housing_visible": camera_visible,
    }
    if response_lineage_out is not None:
        response_lineage_out.update(response_lineage.snapshot(
            geometry_sha256=config.get('geometry_sha256'), revision=config.get('live_revision'),
            fixture_parts=(fixtures or {}).get('response_lineage')))
    return scene, spheres, stats, checker_pos


def main():
    # No renderer import, GL context, service access, or exposure side effect.
    payload, config_path = map(Path, sys.argv[1:3])
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        with np.load(payload, allow_pickle=False) as saved:
            _, _, stats, _ = prepare_photo_geometry(config, saved["vertices"], saved["material_ids"], saved["pbr"])
        print(json.dumps({"ok": True, "geometry_stats": stats}), flush=True)
    except ImportError as error:
        print(json.dumps({"ok": False, "kind": "dependency", "error": str(error)}), flush=True)
        raise SystemExit(2)
    except Exception as error:
        print(json.dumps({"ok": False, "error": str(error)}), flush=True)
        raise SystemExit(2)

if __name__ == "__main__":
    main()
