"""The ray-bundle contract an emitter declares across its mesh (RayBundleContract, 2026-12-04).

Closed forms: a Lambertian law's participation solid angle is 3 pi / 2 and its median polar
angle 45 deg; a Gaussian beam I ~ exp(-2 theta^2 / theta_d^2) has median theta_d sqrt(ln 2 / 2)
and solid angle pi theta_d^2. The native launcher samples the declared law (launch_mode 2),
records its PDF, tags rays uniquely when asked, and a coherent reception reads the declared
tube from the source mode.
"""
import math

import numpy as np
import pytest
import yaml

from camera_designer.emitter_profile import (AngularDistribution, CoherenceModel, DirectionalModel,
                                             EmitterProfile, PhaseState, PolarizationMode,
                                             PolarizationState, emitter_from_dict)
from camera_designer.emitter_ray_bundles import (LAW_NODES, BundleCoherence, bundle_source_block,
                                                 ray_bundle_contract, submit_ray_bundle)

C_LIGHT = 299_792_458.0


def _preset(key):
    with open(f"presets/emitters/{key}.emitter.yaml", encoding="utf-8") as handle:
        return emitter_from_dict(yaml.safe_load(handle))


def test_lambertian_and_gaussian_laws_match_closed_forms():
    lamb = ray_bundle_contract(EmitterProfile(name="panel"), [0.55])
    assert lamb.angular.lambertian and lamb.launch_kwargs() == {"launch_mode": 0}
    assert lamb.angular.solid_angle_sr[0] == pytest.approx(1.5 * math.pi, rel=1e-4)
    assert lamb.angular.theta[0, LAW_NODES // 2] == pytest.approx(math.pi / 4, rel=1e-4)
    assert lamb.coherence is BundleCoherence.INCOHERENT
    laser = ray_bundle_contract(_preset("laser_532nm_green"), [0.532])
    theta_d = 0.532 / (math.pi * 500.0)
    assert laser.coherence is BundleCoherence.COHERENT and not laser.angular.lambertian
    assert laser.angular.theta[0, LAW_NODES // 2] == pytest.approx(theta_d * math.sqrt(math.log(2) / 2), rel=1e-3)
    assert laser.angular.solid_angle_sr[0] == pytest.approx(math.pi * theta_d ** 2, rel=1e-3)
    assert [w for w, _ in laser.polarization_modes] == [1.0]


def test_composite_law_follows_each_bands_component_share():
    led = ray_bundle_contract(_preset("led_cool_white"), [0.65, 0.45])
    # Red is all phosphor (Lambertian); blue is mostly the in-plane dipole die, wider than Lambertian.
    assert led.angular.solid_angle_sr[0] == pytest.approx(1.5 * math.pi, rel=1e-3)
    assert led.angular.solid_angle_sr[1] > 1.6 * math.pi
    assert led.coherence is BundleCoherence.INCOHERENT
    assert [w for w, _ in led.polarization_modes] == [0.5, 0.5]


@pytest.mark.parametrize("profile", [
    EmitterProfile(name="measured", directional=AngularDistribution(model=DirectionalModel.MEASURED)),
    EmitterProfile(name="cone", directional=AngularDistribution(model=DirectionalModel.PROJECTIVE)),
    EmitterProfile(name="radial", polarization=PolarizationState(mode=PolarizationMode.RADIAL)),
    EmitterProfile(name="mixed", components=[
        (0.5, EmitterProfile(name="a", phase=PhaseState(model=CoherenceModel.COHERENT))),
        (0.5, EmitterProfile(name="b"))]),
])
def test_undeclarable_bundles_are_refused(profile):
    with pytest.raises(ValueError):
        ray_bundle_contract(profile, [0.55])


def test_coherent_block_splits_power_by_mode_and_declares_the_tube():
    profile = EmitterProfile(name="half", phase=PhaseState(model=CoherenceModel.COHERENT),
                             polarization=PolarizationState(mode=PolarizationMode.LINEAR,
                                                            degree_of_polarization=0.5))
    contract = ray_bundle_contract(profile, [0.55])
    block, index = bundle_source_block(contract, 10, coherence_id=40, axis=(0, 0, 1), tube=(2e-12, 3e-7))
    words = block.freeze()["source_modes"]
    floats = words.view(np.float32)
    counts = np.bincount(index)
    assert counts.tolist() == [8, 2]                              # 0.75 / 0.25 of the rays
    assert floats[:, 4] * counts == pytest.approx([7.5, 2.5])     # power weights carry the split
    assert words[:, 5].tolist() == [40, 41]                        # one coherence id per mode
    assert floats[:, 10] == pytest.approx([2e-12] * 2) and floats[:, 11] == pytest.approx([3e-7] * 2)


def _emitter_tracer(bands=(550e-9,)):
    kernels = pytest.importorskip("_spectral_kernels")
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf
    freq = C_LIGHT / np.asarray(bands)
    n = len(bands)
    emission = np.ones((2, n))
    zero = np.zeros((2, n))
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(zero, zero, zero, freq, emission_bands=emission)
    tris = np.asarray([[[0, 0, 0], [1e-3, 0, 0], [0, 1e-3, 0]],
                       [[1e-3, 0, 0], [1e-3, 1e-3, 0], [0, 1e-3, 0]]], np.float64)
    tr = kernels.RayTracer(2, tris.reshape(-1, 9), np.asarray([[0, 0, 1.0]] * 2), mat_idx, mat_buf,
                           int(mat_count), freq, C_LIGHT, np.zeros(n))
    tr.set_tri_ior(0, 2, int(kernels.MAT_FLAG_EMISSIVE))
    return kernels, tr, tris


def _roots(tr, expected):
    import time
    from bdpt_records import BDPT_VERTEX_RECORD_DTYPE
    deadline = time.time() + 20
    while tr.in_flight_count():
        assert time.time() < deadline
        time.sleep(0.002)
    raw = np.asarray(tr.drain_bdpt_vertices(expected * 3 + 1)).tobytes()
    vertices = np.frombuffer(raw, dtype=BDPT_VERTEX_RECORD_DTYPE)
    return vertices[(vertices["vertex_index"] == 0) & (vertices["stream"] == 0)]


def test_native_launch_samples_the_declared_law():
    _, tr, _ = _emitter_tracer()
    try:
        profile = EmitterProfile(name="beam", directional=AngularDistribution(
            model=DirectionalModel.GAUSSIAN_BEAM, divergence_half_angle_rad=0.05))
        contract = ray_bundle_contract(profile, [0.55])
        n = 4096
        submitted = tr.submit_emissive_triangles(np.array([0], np.int32), n, max_bounces=1, min_amplitude=0.0,
                                                 max_children=1, seed=7, **contract.launch_kwargs())
        roots = _roots(tr, submitted)
        assert len(roots) == submitted == n
        theta = np.arccos(np.clip(roots["dir_out"][:, 2], -1, 1))
        # theta^2 is exponential with mean theta_d^2 / 2.
        assert np.median(theta) == pytest.approx(0.05 * math.sqrt(math.log(2) / 2), rel=0.03)
        expected_pdf = np.exp(-2 * theta ** 2 / 0.05 ** 2) * 2 / (math.pi * 0.05 ** 2)
        assert np.median(roots["pdf_fwd"] / expected_pdf) == pytest.approx(1.0, rel=0.01)
    finally:
        tr.stop_pipeline()


def test_unique_tags_bind_a_coherent_bundle_with_its_tube():
    _, tr, tris = _emitter_tracer()
    try:
        tr.ensure_pipeline(max_children=1, min_amplitude=0.0, seed=3)
        laser = ray_bundle_contract(_preset("laser_532nm_green"), [0.55])
        submitted, tube = submit_ray_bundle(tr, tris, [0, 1], laser, 64, coherence_id=9, seed=3,
                                            max_bounces=1, min_amplitude=0.0, max_children=1)
        assert submitted == 64
        assert tube[0] == pytest.approx(1e-6 / 64) and tube[1] == pytest.approx(
            math.pi * (0.532 / (math.pi * 500.0)) ** 2 / 64, rel=1e-3)
        roots = _roots(tr, submitted)
        theta = np.arccos(np.clip(roots["dir_out"][:, 2], -1, 1))
        assert np.max(theta) < 8 * 0.532 / (math.pi * 500.0)
    finally:
        tr.stop_pipeline()


def _window(contract_tube, xy, path_m):
    """A coherent reception window fed by one bound plane-wave class on a lattice."""
    from camera_software.complex_optical_operators import (
        ComplexOperatorStateBlock, ComplexOpticalOperator, ComplexSourceMode, TransverseBasis,
        install_source_mode_block)
    from camera_software.optical_transport_graph import WaveReceptionContract, WaveReceptionPolicy
    import time
    kernels = pytest.importorskip("_spectral_kernels")
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf
    freq = np.array([C_LIGHT / 550e-9]); zero = np.zeros((1, 1))
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(zero, zero, zero, freq)
    far = np.asarray([[-1, -1, 1.0, 1, -1, 1.0, 0, 1, 1.0]], np.float64)
    tr = kernels.RayTracer(1, far, np.asarray([[0, 0, -1.0]]), mat_idx, mat_buf, int(mat_count), freq,
                           C_LIGHT, np.zeros(1))
    trailer = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES).trailer()
    tr.add_scale_context(pos=np.zeros(3), radius=10e-6, scale_type=1, dt_m=1e-6, n_substeps=4,
                         n_real=1.0, n_imag=0.0, context_kind=1,
                         payload=np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, *trailer], np.float64))
    block = ComplexOperatorStateBlock()
    block.add_basis(TransverseBasis.from_direction((0.0, 0.0, 1.0)))
    block.add_operator(ComplexOpticalOperator())
    block.add_source_mode(ComplexSourceMode(jones=np.asarray([1.0, 0.0]), power_weight=1.0, coherence_id=5,
                                            basis_id=0, tube_area_m2=contract_tube[0],
                                            tube_solid_angle_sr=contract_tube[1]))
    tags = np.arange(1, len(xy) + 1, dtype=np.uint64)
    install_source_mode_block(tr, tags, block, mode_indices=np.zeros(len(tags), np.uint32))
    tr.ensure_pipeline(max_children=1, min_amplitude=1e-14, seed=1, capture_wave_exit_states=True,
                       wave_grid_dx_m=0.5e-6)
    origins = np.column_stack([xy, np.full(len(xy), -path_m)])
    tr.submit_rays(origins, np.tile([0.0, 0.0, 1.0], (len(xy), 1)), np.ones((len(xy), 1), np.complex128),
                   tags=tags, max_bounces=3, min_amplitude=1e-14)
    deadline = time.time() + 60
    while tr.in_flight_count():
        assert time.time() < deadline
        time.sleep(0.002)
    ledger = tr.wave_arena_stats()[0]["reception"]
    tr.stop_pipeline()
    return ledger


def test_reception_reads_the_declared_tube():
    # 7 x 7 lattice, 1 um pitch: each ray stands for 1 um^2. The declared field is a / sqrt(tube)
    # wherever the class covers the window, so the reconstruction carries the lattice's power plus
    # the partition's spill past its edge (about 2 sigma, sigma = the tube's width), reported.
    g = (np.arange(7) - 3) * 1e-6
    xy = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    near = _window((1e-12, 0.0), xy, 3e-5)
    ratio = near["reconstructed_power"] / near["carried_power"]
    assert 1.0 < ratio < (7 + 4 * 2) ** 2 / 7 ** 2
    # A solid angle per ray widens the tube with the path: (a0 + L^2 w) quadruples it here,
    # halving the field and doubling the spill width; the result differs from the near case.
    far = _window((1e-12, 3e-12 / (3e-5) ** 2), xy, 3e-5)
    assert far["reconstructed_power"] != pytest.approx(near["reconstructed_power"], rel=1e-3)
    for ledger in (near, far):
        out = ledger["geometric_power"] + ledger["diffracted_power"] + ledger["evanescent_power"]
        assert out == pytest.approx(ledger["marched_power"], rel=1e-5)


def test_studio_roots_launch_the_materials_declared_law(monkeypatch):
    import runpy
    import camera_designer.studio_native_emitters as emitters
    fixture = runpy.run_path("tests/test_studio_native_emitters.py")["fixture"]
    scene = fixture((1.0, 2.0, 3.0))
    beam = ray_bundle_contract(EmitterProfile(name="beam", directional=AngularDistribution(
        model=DirectionalModel.GAUSSIAN_BEAM, divergence_half_angle_rad=0.02)), [0.45, 0.55, 0.65])
    monkeypatch.setattr(emitters, "material_ray_bundle", lambda m, w: beam)
    rows = emitters.native_emissive_sources(scene, [0.45, 0.55, 0.65], ray_budget=600)
    theta = np.arccos(np.clip(rows[:, 4], -1, 1))            # the faces emit along +x
    assert np.median(theta) == pytest.approx(0.02 * math.sqrt(math.log(2) / 2), rel=0.06)
    # The law moves directions, never power: each triangle still carries area * emission.
    for tri, area in ((0, 0.5), (1, 4.5)):
        assert rows[rows[:, 7] == tri + 1, 10].sum() == pytest.approx(area * 6.0, rel=3e-6)
    monkeypatch.setattr(emitters, "material_ray_bundle", lambda m, w: None)
    lambert = emitters.native_emissive_sources(scene, [0.45, 0.55, 0.65], ray_budget=600)
    assert np.median(np.arccos(np.clip(lambert[:, 4], -1, 1))) == pytest.approx(math.pi / 4, rel=0.05)
