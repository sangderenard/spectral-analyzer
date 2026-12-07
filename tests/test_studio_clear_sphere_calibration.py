"""A native clear sphere scan determines its spectral index and exit geometry."""
import json
import sys
import time
import numpy as np
import pytest

from ray_tracer_bridge import per_tri_spectral_to_mat_buf
from camera_designer.studio_clear_sphere_calibration import (ClearSphereIndexFit,
                                                             _index_from_boundary_points,
                                                             fit_clear_sphere_index, main)
from camera_designer.studio_photo_geometry import prepare_photo_geometry
from camera_designer.studio_boundary_point_lookup import BoundaryPointKernel, BoundaryPointLookup
from camera_designer.studio_transport_archive import (archive_completed_native_run,
                                                      native_boundary_graph_rows,
                                                      native_boundary_point_edges)


native = pytest.importorskip("_spectral_kernels")
C = 299792458.


def test_inverse_index_requires_the_measured_exit_point():
    fit = ClearSphereIndexFit(np.array([C / 650e-9, C / 450e-9]),
                              np.array([1.5, 1.5]), 40, 8, 0., 0., 0.,
                              "a" * 64, .01, .011)
    entrance = np.array([[.004, 0., -np.sqrt(.011 ** 2 - .004 ** 2)]])
    incoming = np.array([[0., 0., 1.]])
    outgoing_point, outgoing_direction = fit.primary_exit(
        entrance, incoming, np.array([C / 550e-9]))
    index = _index_from_boundary_points(entrance[0], incoming[0],
                                        outgoing_point[0], outgoing_direction[0], .01)
    assert index == pytest.approx(1.5, abs=1e-10)
    changed = outgoing_point[0] + [.0001, 0., 0.]
    changed *= .011 / np.linalg.norm(changed)
    assert abs(_index_from_boundary_points(entrance[0], incoming[0],
                                          changed, outgoing_direction[0], .01) - index) > .01


def test_native_clear_sphere_graph_fits_index_from_exterior_points(tmp_path, monkeypatch, capsys):
    knots_nm = np.array([450., 550., 650.])
    band_frequency = C / (knots_nm * 1e-9)
    zeros = np.zeros((1, 3))
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, band_frequency,
        transmittance_bands=np.ones((1, 3)),
        ior_real_bands=np.array([[1.52, 1.50, 1.48]]))
    tracer = native.RayTracer(
        1, np.zeros((1, 9)), np.array([[0., 0., 1.]]),
        ids, materials, count, band_frequency, C, np.zeros(3))
    rng = np.random.default_rng(11)
    n = 320
    origin = np.stack([rng.uniform(-.006, .006, n), np.zeros(n),
                       np.full(n, -.03)], axis=1)
    direction = np.stack([rng.uniform(-.2, .2, n), np.zeros(n),
                          np.ones(n)], axis=1)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    frequency = C / (rng.uniform(450., 650., n) * 1e-9)
    amplitude = np.zeros((n, 3), np.complex128)
    amplitude[:, 1] = 1.
    roots = np.zeros((n, 12), np.float32)
    roots[:, :3] = origin
    roots[:, 4:7] = direction
    roots[:, 8] = frequency
    roots[:, 10] = 1.
    boundary = {"kind": "passive-sphere-observer-v1", "center_m": [0., 0., 0.],
                "radius_m": .011, "padding_m": .001,
                "exact_sphere_radius_m": .01,
                "object_rotation": np.eye(3).tolist(),
                "measurement": "native-t1-complex-v1"}
    try:
        tracer.set_studio_regions(
            np.array([[0, int(ids[0])]], np.int32), np.array([0], np.int32))
        tracer.set_studio_spheres(np.array([[0., 0., 0., .01, 0.]]))
        tracer.set_observation_sphere(np.zeros(3), .011)
        tracer.set_force_cpu_t5(True)
        tracer.submit_rays(origin, direction, amplitude,
                           max_bounces=4, max_children=2, min_amplitude=1e-8,
                           resolved_frequencies_hz=frequency,
                           resolved_pdfs_hz=np.ones(n))
        folder = archive_completed_native_run(
            tracer, tmp_path, {
                "object_digest": "a" * 64, "scene_digest": "b" * 64,
                "source": {"kind": "native-clear-sphere-control"},
                "gimbal_pose": {"yaw_deg": 0., "pitch_deg": 0.},
                "spectrum": {"wavelengths_nm": knots_nm.tolist()},
                "transport": {"kernel": "native-t5", "max_bounces": 4},
                "boundary": boundary,
            }, roots, timeout_s=15.)
        fit = fit_clear_sphere_index([folder], knot_wavelengths_nm=knots_nm)
        np.testing.assert_allclose(fit.n_real[::-1], [1.52, 1.5, 1.48], atol=2e-4)
        assert fit.measurements > 200
        assert fit.holdout_measurements > 30
        assert fit.holdout_index_rms < 2e-4
        assert fit.holdout_exit_point_rms_m < 2e-5
        assert fit.holdout_exit_angle_rms_rad < 2e-3
        point_edges = list(native_boundary_point_edges(folder))
        assert len(point_edges) >= fit.measurements
        assert all(edge["entrance_point_local_m"].shape == (3,)
                   and edge["exit_point_local_m"].shape == (3,)
                   and edge["frequency_hz"] > 0
                   and np.isfinite(edge["entrance_amplitude"])
                   and np.isfinite(edge["exit_amplitude"])
                   for edge in point_edges)
        assert any(first["entrance_observation"] == second["entrance_observation"]
                   and first["exit_observation"] != second["exit_observation"]
                   for first, second in zip(point_edges, point_edges[1:]))
        lookup = BoundaryPointLookup.from_runs([folder])
        edge = next(first for first in point_edges
                    if abs(first["entrance_amplitude"]) > 0
                    and first["exit_bounce"] == 2
                    and any(second["entrance_observation"] == first["entrance_observation"]
                            and second["exit_observation"] != first["exit_observation"]
                            for second in point_edges))
        nearby = edge["entrance_point_local_m"] + [.0001, 0., 0.]
        nearby *= fit.boundary_radius_m / np.linalg.norm(nearby)
        query = lookup.query(
            np.stack([edge["entrance_point_local_m"],
                      nearby]),
            np.stack([edge["entrance_direction_local"]] * 2),
            [edge["frequency_hz"]] * 2)
        assert query["offsets"][1] >= 2
        assert query["offsets"][2] == query["offsets"][1]
        assert edge["exit_observation"] in query["exit_observation"]
        assert edge["exit_amplitude"] in query["exit_amplitude"]
        kernel = BoundaryPointKernel(lookup, point_width_m=.002,
                                     direction_width_rad=.2,
                                     relative_frequency_width=.1,
                                     support_radius=2.)
        smoothed = kernel.query(
            np.stack([edge["entrance_point_local_m"],
                      nearby,
                      -edge["entrance_point_local_m"]]),
            np.stack([edge["entrance_direction_local"]] * 3),
            [edge["frequency_hz"]] * 3)
        assert smoothed["offsets"][1] >= 2
        assert smoothed["offsets"][2] > smoothed["offsets"][1]
        assert smoothed["offsets"][3] == smoothed["offsets"][2]
        assert np.isfinite(smoothed["complex_transfer"]).all()
        assert np.all(smoothed["sample_weight"] > 0)
        matched = np.flatnonzero(smoothed["exit_observation"][:smoothed["offsets"][1]]
                              == edge["exit_observation"])
        assert any(smoothed["complex_transfer"][i] == pytest.approx(
            edge["exit_amplitude"] / edge["entrance_amplitude"]) for i in matched)
        predicted_point, predicted_direction = fit.primary_exit(
            nearby[None, :], edge["entrance_direction_local"][None, :],
            np.array([edge["frequency_hz"]]))
        mid = slice(smoothed["offsets"][1], smoothed["offsets"][2])
        primary = smoothed["exit_bounce"][mid] == 2
        assert primary.any()
        assert np.min(np.linalg.norm(
            smoothed["exit_point_local_m"][mid][primary] - predicted_point[0],
            axis=1)) < .001
        assert np.max(np.sum(smoothed["exit_direction_local"][mid][primary]
                             * predicted_direction[0], axis=1)) > np.cos(.1)
        repeated = BoundaryPointKernel(
            BoundaryPointLookup.from_runs([folder, folder]),
            point_width_m=.002, direction_width_rad=.2,
            relative_frequency_width=.1, support_radius=2.).query(
                edge["entrance_point_local_m"][None, :],
                edge["entrance_direction_local"][None, :],
                [edge["frequency_hz"]])
        assert repeated["offsets"][1] == 2 * smoothed["offsets"][1]
        np.testing.assert_allclose(repeated["sample_weight"], .5)
        samples = []
        for graph in native_boundary_graph_rows(folder):
            for i, j in graph["edges"]:
                entrance, exit_ = graph["entrance"], graph["exit"]
                if entrance["bounce"][i] != 0 or exit_["bounce"][j] != 2:
                    continue
                lane = int(np.argmax(np.abs(entrance["amplitude"][i])))
                samples.append((entrance["point_local_m"][i],
                                entrance["direction_local"][i],
                                exit_["point_local_m"][j],
                                exit_["direction_local"][j],
                                entrance["frequency_hz"][i, lane]))
                if len(samples) == 32:
                    break
            if len(samples) == 32:
                break
        assert len(samples) == 32
        start, incoming, end, outgoing, resolved = (np.asarray([sample[k] for sample in samples])
                                                     for k in range(5))
        forward = fit.view_rays(start - .02 * incoming, incoming, resolved)
        assert forward["valid"].all() and forward["glass_hit"].all()
        np.testing.assert_allclose(forward["exit_point_local_m"], end, atol=2e-5)
        np.testing.assert_allclose(forward["exit_direction_local"], outgoing, atol=2e-3)
        reverse = fit.view_rays(end + .02 * outgoing, -outgoing, resolved)
        assert reverse["valid"].all() and reverse["glass_hit"].all()
        np.testing.assert_allclose(reverse["exit_point_local_m"], start, atol=2e-5)
        np.testing.assert_allclose(reverse["exit_direction_local"], -incoming, atol=2e-3)
        grazing = np.array([.0105, 0., -.03])
        blank = fit.view_rays(np.stack([grazing, [0., .03, -.03], grazing]),
                              np.tile([0., 0., 1.], (3, 1)),
                              [resolved[0], resolved[0], C / (700e-9)])
        np.testing.assert_array_equal(blank["valid"], [True, False, False])
        assert not blank["glass_hit"].any()
        np.testing.assert_allclose(blank["exit_direction_local"][0], [0., 0., 1.])
        record = fit.to_record()
        assert record["schema"] == "studio-clear-sphere-index-v1"
        restored = ClearSphereIndexFit.from_record(json.loads(json.dumps(record)))
        assert restored.to_record() == record
        np.testing.assert_allclose(restored.view_rays(start - .02 * incoming,
                                                      incoming, resolved)["exit_point_local_m"],
                                   end, atol=2e-5)
        assert record["source_runs"][0]["run"] == folder.name
        assert record["source_runs"][0]["gimbal_pose"] == {"yaw_deg": 0., "pitch_deg": 0.}
        request = tmp_path / "fit-request.json"
        request.write_text(json.dumps({"run_folders": [str(folder)],
                                       "knot_wavelengths_nm": knots_nm.tolist()}))
        monkeypatch.setattr(sys, "argv", ["studio_clear_sphere_calibration", str(request)])
        assert main() == 0
        response = json.loads(capsys.readouterr().out)
        assert response["ok"] is True
        np.testing.assert_allclose(response["record"]["n_real"], fit.n_real)
        request.write_text(json.dumps({"action": "view", "record": response["record"],
                                       "origin_local_m": (start - .02 * incoming).tolist(),
                                       "direction_local": incoming.tolist(),
                                       "frequency_hz": resolved.tolist()}))
        assert main() == 0
        view = json.loads(capsys.readouterr().out)
        assert view["ok"] is True and all(view["valid"])
        np.testing.assert_allclose(view["exit_point_local_m"], end, atol=2e-5)
        with pytest.raises(ValueError, match="does not cover every spectral knot"):
            fit_clear_sphere_index([folder], sphere_radius_m=.01,
                                   knot_wavelengths_nm=[405., 450., 550., 650., 700.])
    finally:
        tracer.stop_pipeline()


def test_saved_sphere_fit_changes_its_native_spectral_material_only():
    points = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                       [0, 0, 1], [0, 0, -1]], np.float32)
    faces = []
    for x in (0, 1):
        for y in (2, 3):
            for z in (4, 5):
                triangle = points[[x, y, z]].copy()
                if np.dot(np.cross(triangle[1] - triangle[0],
                                   triangle[2] - triangle[0]), triangle[0]) < 0:
                    triangle = triangle[[0, 2, 1]]
                faces.append(triangle)
    vertices = np.asarray(faces)
    ids = np.zeros(8, np.int32)
    pbr = np.zeros((1, 16), np.float32)
    pbr[0, :3] = 1.
    pbr[0, 5:8] = [1., 1.5, 0.]
    digest = "a" * 64
    frequencies = np.sort(C / (np.array([450., 550., 650.]) * 1e-9))
    fit = ClearSphereIndexFit(frequencies, np.array([1.48, 1.50, 1.52]),
                              100, 20, 0., 0., 0., digest, .01, .011,
                              ({"run": "native-scan", "manifest_sha256": "b" * 64,
                                "gimbal_pose": {"yaw_deg": 0., "pitch_deg": 0.}},))
    config = {"transport": "fixed:3", "object_digest": digest,
              "object_center_m": [0., 0., .18], "scale_m": .01,
              "sphere_coverage": "exact", "camera_visible": False,
              "analytic_spheres": {"version": 1, "spheres": [{"start": 0,
                 "count": 8, "center": [0, 0, 0], "radius": 1}]}}
    baseline, *_ = prepare_photo_geometry(config, vertices, ids, pbr)
    calibrated, spheres, _, _ = prepare_photo_geometry(
        {**config, "calibrated_sphere_index": fit.to_record()}, vertices, ids, pbr)
    assert len(spheres) == 1
    for band, expected in enumerate([1.52, 1.50, 1.48]):
        owner = int(calibrated[1][-1, 14].view(np.int32))
        native_material = calibrated[2].reshape(-1, 32, 12)
        assert native_material[owner, band, 7] == pytest.approx(expected, abs=.003)
    original_owner = int(baseline[1][-1, 14].view(np.int32))
    original_material = baseline[2].reshape(-1, 32, 12)
    np.testing.assert_allclose(original_material[original_owner, :3, 7], 1.5,
                               atol=.003)
    def transmitted_exit(scene):
        tracer = native.RayTracer(
            len(scene[3]), np.ascontiguousarray(scene[3].reshape(-1, 9), np.float64),
            np.ascontiguousarray(scene[0][:, 12:15], np.float64),
            np.ascontiguousarray(scene[1][:, 14].view(np.int32)),
            np.ascontiguousarray(scene[2]), len(scene[2]) // 32,
            C / (np.array([.450, .550, .650]) * 1e-6), C, np.zeros(3))
        try:
            tracer.set_studio_spheres(np.ascontiguousarray(spheres[:, :5], np.float64))
            amplitude = np.zeros((1, 3), np.complex128)
            amplitude[0, 2] = 1.
            tracer.submit_rays(np.array([[.004, 0., .15]]),
                               np.array([[0., 0., 1.]]), amplitude,
                               max_bounces=2, max_children=2, min_amplitude=1e-8)
            hits = []
            deadline = time.monotonic() + 5.
            while True:
                records = tracer.drain_records(256)
                hits.extend(np.asarray(records['pos'][i], np.float64)
                    for i in range(len(records['kind']))
                    if records['kind'][i] == 0 and records['bounce'][i] == 1
                    and records['pos'][i, 2] > .18)
                if not tracer.in_flight_count() and not len(records['kind']):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError('native sphere material did not exhaust')
                if not len(records['kind']):
                    time.sleep(.001)
            assert hits
            return hits[0]
        finally:
            tracer.stop_pipeline()
    authored_exit = transmitted_exit(baseline)
    measured_exit = transmitted_exit(calibrated)
    assert measured_exit[0] > authored_exit[0] + 1e-5
    with pytest.raises(ValueError, match="measured object geometry"):
        prepare_photo_geometry({**config, "scale_m": .02,
            "calibrated_sphere_index": fit.to_record()}, vertices, ids, pbr)
    with pytest.raises(ValueError, match="saved exact-sphere object"):
        prepare_photo_geometry({**config, "object_digest": "c" * 64,
            "calibrated_sphere_index": fit.to_record()}, vertices, ids, pbr)
