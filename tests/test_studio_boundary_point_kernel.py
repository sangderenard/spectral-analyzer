"""Held-out native rays bound the measured point kernel's geometric error."""
import json
from unittest import mock
import numpy as np
import pytest

from camera_designer.studio_boundary_point_lookup import (
    BoundaryPointKernel, BoundaryPointLookup,
    build_boundary_point_record, load_boundary_point_record,
    query_boundary_point_record, map_boundary_camera_record,
    validate_boundary_point_record)
from camera_designer.studio_transport_archive import (archive_completed_native_run,
                                                      native_boundary_point_edges)
from ray_tracer_bridge import per_tri_spectral_to_mat_buf


native = pytest.importorskip("_spectral_kernels")
C = 299792458.


def _scan(tmp_path, x, tilt, name, *, y=(0.,), tilt_y=(0.,)):
    frequency = C / 550e-9
    zeros = np.zeros((1, 1))
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, np.array([frequency]),
        transmittance_bands=np.ones((1, 1)),
        ior_real_bands=np.full((1, 1), 1.5))
    tracer = native.RayTracer(
        1, np.zeros((1, 9)), np.array([[0., 0., 1.]]),
        ids, materials, count, np.array([frequency]), C, np.zeros(1))
    x, y, tilt, tilt_y = np.meshgrid(x, y, tilt, tilt_y, indexing="ij")
    n = x.size
    origin = np.column_stack((x.ravel(), y.ravel(), np.full(n, -.03)))
    direction = np.column_stack((tilt.ravel(), tilt_y.ravel(), np.ones(n)))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    roots = np.zeros((n, 12), np.float32)
    roots[:, :3] = origin
    roots[:, 4:7] = direction
    roots[:, 8] = frequency
    roots[:, 10] = 1.
    boundary = {"kind": "passive-sphere-observer-v1", "center_m": [0., 0., 0.],
                "radius_m": .011, "exact_sphere_radius_m": .01,
                "object_rotation": np.eye(3).tolist(),
                "measurement": "native-t1-complex-v1"}
    try:
        tracer.set_studio_regions(
            np.array([[0, int(ids[0])]], np.int32), np.array([0], np.int32))
        tracer.set_studio_spheres(np.array([[0., 0., 0., .01, 0.]]))
        tracer.set_observation_sphere(np.zeros(3), .011)
        tracer.set_force_cpu_t5(True)
        tracer.submit_rays(origin, direction, np.ones((n, 1), np.complex128),
                           max_bounces=3, max_children=2, min_amplitude=1e-10)
        return archive_completed_native_run(tracer, tmp_path, {
            "object_digest": "a" * 64, "scene_digest": "b" * 64,
            "source": {"kind": name},
            "gimbal_pose": {"yaw_deg": 0., "pitch_deg": 0.},
            "spectrum": {"wavelengths_nm": [550.]},
            "transport": {"kernel": "native-t5", "max_bounces": 3},
            "boundary": boundary,
        }, roots, timeout_s=15.)
    finally:
        tracer.stop_pipeline()


def test_kernel_exit_candidates_cover_held_out_native_transmissions(tmp_path):
    train = _scan(tmp_path, np.linspace(-.006, .006, 13),
                  np.linspace(-.1, .1, 5), "train")
    held = _scan(tmp_path, np.linspace(-.0055, .0055, 12),
                 np.linspace(-.075, .075, 4), "held-out")
    model = BoundaryPointKernel(
        BoundaryPointLookup.from_runs([train]), point_width_m=.0015,
        direction_width_rad=.08, relative_frequency_width=.02,
        neighbors=16, support_radius=2.)
    measured = [edge for edge in native_boundary_point_edges(held)
                if edge["entrance_bounce"] == 0 and edge["exit_bounce"] == 2
                and abs(edge["entrance_amplitude"]) > 0]
    assert len(measured) > 20
    inputs = np.stack([edge["entrance_point_local_m"] for edge in measured])
    directions = np.stack([edge["entrance_direction_local"] for edge in measured])
    output = model.query(inputs, directions,
                         np.array([edge["frequency_hz"] for edge in measured]))
    errors = []
    for i, edge in enumerate(measured):
        start, stop = output["offsets"][i:i + 2]
        primary = output["exit_bounce"][start:stop] == 2
        if not primary.any():
            continue
        candidates = output["exit_point_local_m"][start:stop][primary]
        errors.append(float(np.min(np.linalg.norm(
            candidates - edge["exit_point_local_m"], axis=1))))
    assert len(errors) >= .9 * len(measured)
    assert np.sqrt(np.mean(np.square(errors))) < .0006
    view = BoundaryPointKernel(
        model.lookup, point_width_m=.0015, direction_width_rad=.08,
        relative_frequency_width=.02, neighbors=16, support_radius=2.,
        side="exit")
    reverse = view.query(
        np.stack([edge["exit_point_local_m"] for edge in measured]),
        -np.stack([edge["exit_direction_local"] for edge in measured]),
        np.array([edge["frequency_hz"] for edge in measured]))
    reverse_errors = []
    for i, edge in enumerate(measured):
        start, stop = reverse["offsets"][i:i + 2]
        primary = reverse["forward_exit_bounce"][start:stop] == 2
        if not primary.any():
            continue
        candidates = reverse["exit_point_local_m"][start:stop][primary]
        reverse_errors.append(float(np.min(np.linalg.norm(
            candidates - edge["entrance_point_local_m"], axis=1))))
    assert len(reverse_errors) >= .9 * len(measured)
    assert np.sqrt(np.mean(np.square(reverse_errors))) < .0006
    assert "complex_transfer" not in reverse
    record = build_boundary_point_record(
        [train], point_width_m=.0015, direction_width_rad=.08,
        relative_frequency_width=.02, neighbors=16, support_radius=2.)
    assert record["schema"] == "studio-boundary-point-kernel-v1"
    assert record["measured_edges"] == len(model.lookup.exit_observation)
    assert record["entrance_states"] == len(model.lookup.keys)
    assert record["differential_probe"]["supported_edges"] == 0
    assert len(json.dumps(record)) < 2048
    restored = load_boundary_point_record(record, [train])
    assert restored.lookup.object_digest == model.lookup.object_digest
    edge = next(native_boundary_point_edges(train))
    queried = query_boundary_point_record(record, [train],
        point_local_m=[edge["entrance_point_local_m"]],
        direction_local=[edge["entrance_direction_local"]],
        frequency_hz=[edge["frequency_hz"]])
    assert queried["offsets"][-1] >= 1
    assert np.any(np.all(np.isclose(
        queried["exit_point_local_m"], edge["exit_point_local_m"]), axis=1))
    assert len(queried["transfer_re_im"]) == queried["offsets"][-1]
    viewed = query_boundary_point_record(record, [train],
        point_local_m=[edge["exit_point_local_m"]],
        direction_local=[[-v for v in edge["exit_direction_local"]]],
        frequency_hz=[edge["frequency_hz"]], side="exit")
    assert np.any(np.all(np.isclose(
        viewed["exit_point_local_m"], edge["entrance_point_local_m"]), axis=1))
    assert "transfer_re_im" not in viewed
    rank_deficient = BoundaryPointKernel(model.lookup, point_width_m=.006,
        direction_width_rad=.1, relative_frequency_width=.02,
        neighbors=64, support_radius=4.)
    center = next(i for i in range(len(model.lookup.frequency_hz))
                  if model.lookup.exit_bounce[i] == 2
                  and np.linalg.norm(model.lookup.entrance_point_local_m[i, :2]) < 1e-8
                  and np.linalg.norm(model.lookup.entrance_direction_local[i, :2]) < 1e-8)
    with pytest.raises(ValueError, match="four local phase-space axes"):
        rank_deficient.local_differential(center, neighbors=64)
    with pytest.raises(ValueError, match="no longer matches"):
        load_boundary_point_record({**record, "measured_edges": 0}, [train])


def test_native_four_axis_point_scan_supports_reversible_local_differential(tmp_path):
    train = _scan(tmp_path, [-.004, 0., .004], [-.12, 0., .12], "four-axis-train",
                  y=[-.004, 0., .004], tilt_y=[-.12, 0., .12])
    held = _scan(tmp_path, [-.002, .002], [-.06, .06], "four-axis-held",
                 y=[-.002, .002], tilt_y=[-.06, .06])
    lookup = BoundaryPointLookup.from_runs([train])
    kernel = BoundaryPointKernel(lookup, point_width_m=.004,
                                 direction_width_rad=.12, relative_frequency_width=.02,
                                 neighbors=64, support_radius=2.)
    anchor = next(i for i in range(len(lookup.frequency_hz))
                  if lookup.exit_bounce[i] == 2
                  and np.linalg.norm(lookup.entrance_point_local_m[i, :2]) < 1e-8
                  and np.linalg.norm(lookup.entrance_direction_local[i, :2]) < 1e-8)
    differential = kernel.local_differential(anchor, neighbors=64)
    record = build_boundary_point_record(
        [train], point_width_m=.004, direction_width_rad=.12,
        relative_frequency_width=.02, neighbors=64, support_radius=2.)
    assert record["differential_probe"]["supported_edges"] > 0
    holdout_quality = validate_boundary_point_record(record, [train], held)
    assert holdout_quality["sampled_edges"] > 12
    assert holdout_quality["supported_edges"] > 0
    assert holdout_quality["exit_point_rms_m"] < .0003
    assert holdout_quality["exit_direction_rms_rad"] < .05
    with pytest.raises(ValueError, match="must not be a training run"):
        validate_boundary_point_record(record, [train], train)
    assert differential.measured_neighbors >= 25
    assert abs(differential.etendue_ratio - 1.) < .1
    point_errors = []
    direction_errors = []
    optical_path_errors = []
    for edge in native_boundary_point_edges(held):
        if edge["exit_bounce"] != 2:
            continue
        point, direction = differential.evaluate(edge["entrance_point_local_m"],
                                                 edge["entrance_direction_local"],
                                                 edge["frequency_hz"])
        point_errors.append(np.linalg.norm(point - edge["exit_point_local_m"]))
        direction_errors.append(np.linalg.norm(direction - edge["exit_direction_local"]))
        optical_path_errors.append(abs(differential.evaluate_optical_path(
            edge["entrance_point_local_m"], edge["entrance_direction_local"],
            edge["frequency_hz"]) -
            (edge["exit_path_len_m"] - edge["entrance_path_len_m"])))
    assert len(point_errors) >= 12
    assert np.sqrt(np.mean(np.square(point_errors))) < .0002
    assert np.sqrt(np.mean(np.square(direction_errors))) < .02
    assert np.sqrt(np.mean(np.square(optical_path_errors))) < .00005
    measured = [edge for edge in native_boundary_point_edges(held)
                if edge["exit_bounce"] == 2]
    forward_batch = kernel.predict(
        np.stack([edge["entrance_point_local_m"] for edge in measured]),
        np.stack([edge["entrance_direction_local"] for edge in measured]),
        np.array([edge["frequency_hz"] for edge in measured]))
    camera_edge = measured[0]
    camera_direction = camera_edge["entrance_direction_local"]
    camera_origin = camera_edge["entrance_point_local_m"] - .03 * camera_direction
    camera_map = kernel.map_camera_rays(
        camera_origin, np.stack((camera_direction, np.array([1., 0., 0.]))),
        np.repeat(camera_edge["frequency_hz"], 2))
    assert camera_map["shell_hit"].tolist() == [True, False]
    assert camera_map["offsets"][0] == 0
    assert camera_map["offsets"][1] == forward_batch["offsets"][1] > 0
    assert camera_map["offsets"][2] == camera_map["offsets"][1]
    assert np.allclose(camera_map["entrance_point_local_m"][0],
                       camera_edge["entrance_point_local_m"], atol=1e-8)
    assert np.max(np.linalg.norm(
        camera_map["exit_point_local_m"] -
        forward_batch["exit_point_local_m"][:camera_map["offsets"][1]], axis=1)) < .00005
    assert np.allclose(camera_map["complex_transfer"],
                       forward_batch["complex_transfer"][:camera_map["offsets"][1]])
    for branch, edge_index in enumerate(camera_map["source_edge_index"]):
        measured_transfer = (lookup.exit_amplitude[edge_index] /
                             lookup.entrance_amplitude[edge_index])
        assert np.isclose(abs(camera_map["complex_transfer"][branch]),
                          abs(measured_transfer), rtol=1e-10)
    serial_camera = map_boundary_camera_record(
        record, [train], origin_local_m=camera_origin.tolist(),
        direction_local=[camera_direction.tolist()],
        frequency_hz=[camera_edge["frequency_hz"]])
    assert len(serial_camera["transfer_re_im"]) == serial_camera["offsets"][-1]
    assert np.allclose(serial_camera["transfer_re_im"],
                       np.column_stack((camera_map["complex_transfer"].real,
                                        camera_map["complex_transfer"].imag)))
    repeated = measured[0]
    with mock.patch.object(kernel, "local_differential",
                           wraps=kernel.local_differential) as fit:
        repeated_batch = kernel.predict(
            np.repeat([repeated["entrance_point_local_m"]], 8, axis=0),
            np.repeat([repeated["entrance_direction_local"]], 8, axis=0),
            np.repeat([repeated["frequency_hz"]], 8))
    anchors = [call.args[0] for call in fit.call_args_list]
    assert repeated_batch["offsets"][-1] > 0
    assert len(anchors) == len(set(anchors))
    assert len(anchors) < repeated_batch["offsets"][-1]
    predicted_errors = []
    for i, edge in enumerate(measured):
        start, stop = forward_batch["offsets"][i:i + 2]
        candidates = forward_batch["exit_point_local_m"][start:stop]
        candidates = candidates[candidates[:, 2] > 0]
        if len(candidates):
            predicted_errors.append(np.min(np.linalg.norm(
                candidates - edge["exit_point_local_m"], axis=1)))
    assert len(predicted_errors) == len(measured)
    assert np.sqrt(np.mean(np.square(predicted_errors))) < .0003
    assert np.isfinite(forward_batch["phase_space_jacobian"]).all()
    assert len(forward_batch["optical_path_delta_m"]) == forward_batch["offsets"][-1]
    assert np.all(forward_batch["optical_path_delta_m"] > 0)
    serial = query_boundary_point_record(record, [train],
        point_local_m=[measured[0]["entrance_point_local_m"]],
        direction_local=[measured[0]["entrance_direction_local"]],
        frequency_hz=[measured[0]["frequency_hz"]], differential=True)
    assert serial["offsets"][-1] >= 1
    assert len(serial["phase_space_jacobian"][0]) == 4
    assert len(serial["transfer_re_im"]) == serial["offsets"][-1]
    view = BoundaryPointKernel(lookup, point_width_m=.004,
                                direction_width_rad=.12, relative_frequency_width=.02,
                                neighbors=64, support_radius=3., side="exit")
    reverse = view.local_differential(anchor, neighbors=64)
    assert abs(reverse.etendue_ratio - 1.) < .1
    reverse_errors = []
    for edge in native_boundary_point_edges(held):
        if edge["exit_bounce"] != 2:
            continue
        point, _ = reverse.evaluate(edge["exit_point_local_m"],
                                    -edge["exit_direction_local"], edge["frequency_hz"])
        reverse_errors.append(np.linalg.norm(point - edge["entrance_point_local_m"]))
    assert len(reverse_errors) >= 12
    assert np.sqrt(np.mean(np.square(reverse_errors))) < .0003
    reverse_batch = view.predict(
        np.stack([edge["exit_point_local_m"] for edge in measured]),
        -np.stack([edge["exit_direction_local"] for edge in measured]),
        np.array([edge["frequency_hz"] for edge in measured]))
    reverse_batch_errors = []
    for i, edge in enumerate(measured):
        start, stop = reverse_batch["offsets"][i:i + 2]
        candidates = reverse_batch["exit_point_local_m"][start:stop]
        candidates = candidates[candidates[:, 2] < 0]
        if len(candidates):
            reverse_batch_errors.append(np.min(np.linalg.norm(
            candidates - edge["entrance_point_local_m"], axis=1)))
    assert len(reverse_batch_errors) == len(measured)
    assert np.sqrt(np.mean(np.square(reverse_batch_errors))) < .0001
    with pytest.raises(ValueError, match="wavelength"):
        differential.evaluate(lookup.entrance_point_local_m[anchor],
                              lookup.entrance_direction_local[anchor],
                              lookup.frequency_hz[anchor] * 1.01)
