"""Native T3 must stop deterministic Fresnel children at the requested amplitude floor."""
import time

import numpy as np
import pytest

from ray_tracer_bridge import per_tri_spectral_to_mat_buf


native = pytest.importorskip("_spectral_kernels")


def _clear_sphere_history(min_amplitude, owner_normal=(0., 0., 1.)):
    frequency = np.array([299792458. / 550e-9], np.float64)
    zeros = np.zeros((1, 1), np.float64)
    ids, materials, count = per_tri_spectral_to_mat_buf(
        zeros, zeros, zeros, frequency,
        transmittance_bands=np.ones((1, 1)),
        ior_real_bands=np.full((1, 1), 1.5),
    )
    tracer = native.RayTracer(
        1, np.zeros((1, 9), np.float64),
        np.array([owner_normal], np.float64), ids, materials,
        count, frequency, 299792458., np.zeros(1, np.float64),
    )
    try:
        tracer.set_studio_regions(
            np.array([[0, int(ids[0])]], np.int32), np.array([0], np.int32))
        tracer.set_studio_spheres(
            np.array([[0., 0., 0., .01, 0.]], np.float64))
        tracer.submit_rays(
            np.array([[0., 0., -.03]], np.float64),
            np.array([[0., 0., 1.]], np.float64),
            np.ones((1, 1), np.complex128),
            max_bounces=64, max_children=2,
            min_amplitude=min_amplitude,
        )
        bounces = []
        amplitudes = []
        deadline = time.monotonic() + 10.
        while True:
            records = tracer.drain_records(1024)
            tracer.drain_studio_transitions(1024)
            if len(records["kind"]):
                bounces.extend(records["bounce"].tolist())
                amplitudes.extend(np.abs(
                    np.asarray(records["amp_re"])
                    + 1j * np.asarray(records["amp_im"])).max(axis=1).tolist())
            if not tracer.in_flight_count() and not len(records["kind"]):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("native clear-glass transport did not exhaust")
            if not len(records["kind"]):
                time.sleep(.001)
        return np.asarray(bounces), np.asarray(amplitudes)
    finally:
        tracer.stop_pipeline()


def test_studio_glass_fresnel_children_obey_amplitude_floor():
    coarse_bounces, coarse_amplitudes = _clear_sphere_history(1e-4)
    fine_bounces, fine_amplitudes = _clear_sphere_history(1e-12)
    assert len(coarse_bounces) and len(fine_bounces)
    assert coarse_bounces.max() < fine_bounces.max() < 64
    assert len(coarse_bounces) < len(fine_bounces)
    # The final observed hit may itself fall below the floor. No child should
    # keep bouncing down to zero after that hit.
    assert np.all(coarse_amplitudes > 0)
    assert np.all(fine_amplitudes > 0)


def test_exact_sphere_transport_ignores_owner_mesh_normal():
    reference, _ = _clear_sphere_history(1e-4, (0., 0., 1.))
    for normal in ((1., 0., 0.), (0.577, 0.577, 0.577)):
        observed, _ = _clear_sphere_history(1e-4, normal)
        assert sorted(observed.tolist()) == sorted(reference.tolist())
