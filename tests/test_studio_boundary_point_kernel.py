"""Held-out native rays bound the measured point kernel's geometric error."""
import json
import numpy as np
import pytest

from camera_designer.studio_boundary_point_lookup import (
    BoundaryPointKernel, BoundaryPointLookup,
    build_boundary_point_record, load_boundary_point_record,
    query_boundary_point_record)
from camera_designer.studio_transport_archive import (archive_completed_native_run,
                                                      native_boundary_point_edges)
from ray_tracer_bridge import per_tri_spectral_to_mat_buf


native = pytest.importorskip("_spectral_kernels")
C = 299792458.


def _scan(tmp_path, x, tilt, name):
    frequency = C / 550e-9
    zeros = np.zeros((1, 1))
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, np.array([frequency]),
        transmittance_bands=np.ones((1, 1)),
        ior_real_bands=np.full((1, 1), 1.5))
    tracer = native.RayTracer(
        1, np.zeros((1, 9)), np.array([[0., 0., 1.]]),
        ids, materials, count, np.array([frequency]), C, np.zeros(1))
    x, tilt = np.meshgrid(x, tilt)
    n = x.size
    origin = np.column_stack((x.ravel(), np.zeros(n), np.full(n, -.03)))
    direction = np.column_stack((tilt.ravel(), np.zeros(n), np.ones(n)))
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
    with pytest.raises(ValueError, match="no longer matches"):
        load_boundary_point_record({**record, "measured_edges": 0}, [train])
