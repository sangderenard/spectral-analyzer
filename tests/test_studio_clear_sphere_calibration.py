"""A native clear sphere scan determines its spectral index and exit geometry."""
import json
import sys
import numpy as np
import pytest

from ray_tracer_bridge import per_tri_spectral_to_mat_buf
from camera_designer.studio_clear_sphere_calibration import (ClearSphereIndexFit,
                                                             fit_clear_sphere_index, main)
from camera_designer.studio_transport_archive import (archive_completed_native_run,
                                                      native_boundary_graph_rows)


native = pytest.importorskip("_spectral_kernels")
C = 299792458.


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
