"""Clear-glass archive receipt from the real native sphere/region transport."""
import hashlib
import json

import numpy as np
import pytest

from ray_tracer_bridge import per_tri_spectral_to_mat_buf
from camera_designer.studio_transport_archive import archive_completed_native_run, NativeRunArchive

native = pytest.importorskip("_spectral_kernels")


def test_clear_marble_keeps_entrance_interior_exit_and_exhaustion(tmp_path):
    radius = .01
    frequency = np.array([299792458. / 550e-9], np.float64)
    zeros = np.zeros((1, 1), np.float64)
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, frequency,
        transmittance_bands=np.ones((1, 1)),
        ior_real_bands=np.full((1, 1), 1.5),
    )
    # A degenerate owner row is the existing exact-sphere ABI, not a mesh
    # approximation of the marble surface.
    tracer = native.RayTracer(
        1, np.zeros((1, 9), np.float64),
        np.array([[0., 0., 1.]], np.float64), ids, materials,
        count, frequency, 299792458., np.zeros(1, np.float64),
    )
    try:
        tracer.set_studio_regions(
            np.array([[0, int(ids[0])]], np.int32), np.array([0], np.int32))
        tracer.set_studio_spheres(
            np.array([[0., 0., 0., radius, 0.]], np.float64))
        tracer.submit_rays(
            np.array([[0., 0., -.03]], np.float64),
            np.array([[0., 0., 1.]], np.float64),
            np.ones((1, 1), np.complex128),
            max_bounces=12, max_children=2, min_amplitude=1e-12,
        )
        folder = archive_completed_native_run(
            tracer, tmp_path, {
                "object_digest": "a" * 64,
                "scene_digest": "b" * 64,
                "source": {"kind": "calibration-ray", "origin_m": [0, 0, -.03],
                           "direction": [0, 0, 1]},
                "gimbal_pose": {"yaw_deg": 0, "pitch_deg": 0},
                "spectrum": {"wavelengths_nm": [550.]},
                "transport": {"engine": "native-T5", "max_bounces": 12,
                              "max_children": 2, "min_amplitude": 1e-12},
            }, np.array([[0., 0., -.03, 1., 0., 0., 1., 0., frequency[0], 0., 1., 0.]],
                        np.float32), timeout_s=10.)
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["counts"]["roots"] == 1
        assert manifest["counts"]["records"] > 12
        assert manifest["counts"]["transitions"] >= 2
        assert all(hashlib.sha256((folder / row["file"]).read_bytes()).hexdigest()
                   == row["sha256"] for row in manifest["chunks"])
        rows = []
        crossings = []
        for chunk in manifest["chunks"]:
            with np.load(folder / chunk["file"], allow_pickle=False) as data:
                if chunk["file"].startswith("records"):
                    rows.append({key: data[key].copy() for key in data.files})
                elif chunk["file"].startswith("transitions"):
                    crossings.append(data["raw"].copy())
                else:
                    assert data["source_rec12"].shape == (1, 12)
        kind = np.concatenate([row["kind"] for row in rows])
        medium = np.concatenate([row["segment_medium_mat_idx"] for row in rows])
        hit_z = np.concatenate([row["pos"][:, 2] for row in rows])
        assert {0, 1, 2}.issubset(set(kind.tolist()))
        assert np.any((kind == 0) & (medium == -1) & np.isclose(hit_z, -radius, atol=1e-8))
        assert np.any((kind == 0) & (medium == int(ids[0])) &
                      np.isclose(hit_z, radius, atol=1e-8))
        raw = np.concatenate(crossings)
        offset = manifest["transition_layout"]["before_n_real"]
        before_n = raw[:, offset:offset + 8].copy().view("<f8").reshape(-1)
        offset = manifest["transition_layout"]["after_n_real"]
        after_n = raw[:, offset:offset + 8].copy().view("<f8").reshape(-1)
        assert np.any(np.isclose(before_n, 1.) & np.isclose(after_n, 1.5))
        assert np.any(np.isclose(before_n, 1.5) & np.isclose(after_n, 1.))
        assert manifest["association"] == "raw native records; no passive boundary graph"
    finally:
        tracer.stop_pipeline()


def test_root_chunks_reconstruct_submitted_source_order(tmp_path):
    roots = np.arange(84, dtype=np.float32).reshape(7, 12)
    receipt = {"object_digest": "c" * 64, "scene_digest": "d" * 64,
               "source": {}, "gimbal_pose": {}, "spectrum": {}, "transport": {}}
    writer = NativeRunArchive(tmp_path, receipt, roots,
                              {"version": 1, "stride": 8}, drain_rows=3)
    try:
        folder = writer.publish()
    finally:
        writer.abort()
    manifest = json.loads((folder / "manifest.json").read_text())
    chunks = [row for row in manifest["chunks"] if row["file"].startswith("roots-")]
    assert [row["rows"] for row in chunks] == [3, 3, 1]
    rebuilt = []
    for row in chunks:
        with np.load(folder / row["file"], allow_pickle=False) as data:
            rebuilt.append(data["source_rec12"].copy())
    np.testing.assert_array_equal(np.concatenate(rebuilt), roots)
