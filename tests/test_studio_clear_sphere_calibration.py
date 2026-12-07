"""A native clear sphere scan determines its spectral index and exit geometry."""
import json
import sys
import numpy as np
import pytest

from ray_tracer_bridge import per_tri_spectral_to_mat_buf
from camera_designer.studio_clear_sphere_calibration import fit_clear_sphere_index, main
from camera_designer.studio_transport_archive import archive_completed_native_run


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
        record = fit.to_record()
        assert record["schema"] == "studio-clear-sphere-index-v1"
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
        with pytest.raises(ValueError, match="does not cover every spectral knot"):
            fit_clear_sphere_index([folder], sphere_radius_m=.01,
                                   knot_wavelengths_nm=[405., 450., 550., 650., 700.])
    finally:
        tracer.stop_pipeline()
