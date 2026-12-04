"""Coherent reception at a T4 window (WaveReceptionContract, 2026-12-04).

Rays whose source declares a coherence identity are held at a reception arena until the pipeline
is quiescent, summed per class (coherence id, direction, spectral identity, BDPT family) into one
field from their samples, solved once, and leave as rays drawn from that field. Rays without a
declared identity keep the per-ray path. The arena's ledger reports every power it handled.
"""
import math

import numpy as np
import pytest

from camera_software.optical_transport_graph import (
    WaveReceptionContract,
    WaveReceptionPolicy,
    wave_context_nodes,
)

LAM = 550e-9
C_LIGHT = 299_792_458.0
COHERENT = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES)


def _scene(contract=COHERENT, modes=None):
    """A wave window at the origin (radius 10 um, axis +z) and an absorbing far plane."""
    kernels = pytest.importorskip("_spectral_kernels")
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf
    freq = np.array([C_LIGHT / LAM]); zero = np.zeros((1, 1))
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(zero, zero, zero, freq)
    far = np.asarray([[-1, -1, 1.0, 1, -1, 1.0, 0, 1, 1.0]], np.float64)
    tr = kernels.RayTracer(1, far, np.asarray([[0, 0, -1.0]]), mat_idx, mat_buf, int(mat_count), freq,
                           C_LIGHT, np.zeros(1))
    payload = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, *contract.trailer()], np.float64)
    tr.add_scale_context(pos=np.zeros(3), radius=10e-6, scale_type=1, dt_m=1e-6, n_substeps=4,
                         n_real=1.0, n_imag=0.0, context_kind=1, payload=payload)
    if modes is not None:
        _bind(tr, *modes)
    tr.ensure_pipeline(max_children=1, min_amplitude=1e-14, seed=1, capture_wave_exit_states=True,
                       wave_grid_dx_m=0.5e-6)
    return tr


def _bind(tr, tags, coherence_ids):
    """Bind each ray tag to a linearly polarized source mode with the given coherence id."""
    from camera_software.complex_optical_operators import (
        ComplexOperatorStateBlock, ComplexOpticalOperator, ComplexSourceMode, TransverseBasis,
        install_source_mode_block)
    block = ComplexOperatorStateBlock()
    block.add_basis(TransverseBasis.from_direction((0.0, 0.0, 1.0)))
    block.add_operator(ComplexOpticalOperator())
    ids = sorted(set(coherence_ids))
    for cid in ids:
        block.add_source_mode(ComplexSourceMode(jones=np.asarray([1.0, 0.0]), power_weight=1.0,
                                                coherence_id=int(cid), basis_id=0))
    install_source_mode_block(tr, np.asarray(tags, np.uint64), block,
                              mode_indices=np.asarray([ids.index(c) for c in coherence_ids], np.uint32))


def _run(tr, xy, amplitudes, tags):
    import time
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    origins = np.column_stack([xy, np.full(len(xy), -3e-5)])
    tr.submit_rays(origins, np.tile([0.0, 0.0, 1.0], (len(xy), 1)),
                   np.asarray(amplitudes, np.complex128).reshape(-1, 1),
                   tags=np.asarray(tags, np.uint64), max_bounces=3, min_amplitude=1e-14)
    deadline = time.time() + 60
    while tr.in_flight_count():
        assert time.time() < deadline, "reception never closed"
        time.sleep(0.002)
    records = np.asarray(tr.drain_wave_exit_states(10 ** 6)).reshape(-1, 160)
    ledger = tr.wave_arena_stats()[0]["reception"]
    return records, ledger


def _floats(records):
    return records.view(np.float32).reshape(-1, 40)


def _closes(ledger):
    """Every power the arena handled is accounted for."""
    out = ledger["geometric_power"] + ledger["diffracted_power"] + ledger["evanescent_power"]
    assert out == pytest.approx(ledger["marched_power"], rel=1e-5)
    assert ledger["marched_power"] + ledger["absorbed_power"] == pytest.approx(
        ledger["reconstructed_power"], rel=2e-3)


def test_coherent_rays_add_as_fields():
    tags = [11, 12]
    tr = _scene(modes=(tags, [7, 7]))
    _, ledger = _run(tr, [(0, 0), (0, 0)], [1.0, 1.0], tags)
    assert (ledger["epochs"], ledger["classes"], ledger["contributions"]) == (1, 1, 2)
    # Transport to the window costs 5.6e-5 of the power before reception (the per-ray path's
    # entry power is the same 0.999944 per ray).
    assert ledger["carried_power"] == pytest.approx(2.0, rel=1e-4)
    # One phase, one amplitude: the class is reconstructed with exactly the power it carries.
    assert ledger["reconstructed_power"] == pytest.approx(ledger["carried_power"], rel=1e-5)
    assert ledger["pending"] == 0 and ledger["diffracted_rays"] == 2
    _closes(ledger)


def test_opposite_phases_cancel():
    tags = [21, 22]
    tr = _scene(modes=(tags, [7, 7]))
    records, ledger = _run(tr, [(0, 0), (0, 0)], [1.0, -1.0], tags)
    assert ledger["carried_power"] == pytest.approx(2.0, rel=1e-4)
    assert ledger["reconstructed_power"] < 1e-10
    assert ledger["diffracted_rays"] == 0 and len(records) == 0


def test_distinct_coherence_ids_add_in_power():
    tags = [31, 32]
    tr = _scene(modes=(tags, [7, 8]))
    _, ledger = _run(tr, [(0, 0), (0, 0)], [1.0, -1.0], tags)
    assert (ledger["classes"], ledger["contributions"]) == (2, 2)
    assert ledger["reconstructed_power"] == pytest.approx(ledger["carried_power"], rel=1e-5)
    _closes(ledger)


def test_undeclared_coherence_keeps_the_per_ray_path():
    tr = _scene()
    records, ledger = _run(tr, [(0, 0), (1e-6, 0)], [1.0, 1.0], [41, 42])
    assert ledger["contributions"] == 0 and ledger["epochs"] == 0
    flags = records.view(np.uint32).reshape(-1, 40)[:, 7]
    assert len(records) == 2 and np.all(flags & 1)          # WAVE_EXIT_REPRESENTATIVE_RAY


def test_arrival_order_does_not_change_the_exit():
    rng = np.random.default_rng(5)
    xy = rng.uniform(-4e-6, 4e-6, (40, 2))
    amp = np.exp(1j * rng.uniform(0, 2 * np.pi, 40))
    tags = np.arange(100, 140)
    runs = []
    for order in (np.arange(40), rng.permutation(40)):
        tr = _scene(modes=(tags, [3] * 40))
        records, ledger = _run(tr, xy[order], amp[order], tags[order])
        f = _floats(records)
        rows = np.column_stack([f[:, 8:11], f[:, 12:15], f[:, 30:34]]).astype(np.float64)
        runs.append((rows[np.lexsort(rows.T[::-1])], ledger))
        _closes(ledger)
    assert runs[0][0].shape == runs[1][0].shape and len(runs[0][0]) > 0
    np.testing.assert_allclose(runs[0][0], runs[1][0], rtol=0, atol=1e-6)
    assert runs[0][1]["reconstructed_power"] == pytest.approx(runs[1][1]["reconstructed_power"], rel=1e-6)


def test_contract_trailer_and_graph_parameters():
    trailer = COHERENT.trailer()
    assert trailer[-1] == 1_380_143_188.0 and trailer[-2] == 6.0 and trailer[0] == 1.0
    assert WaveReceptionContract().trailer()[0] == 0.0
    for bad in (dict(exit_rays_per_contribution=0.0), dict(capacity=0), dict(max_exit_rays=0),
                dict(policy="every-ray-for-itself")):
        with pytest.raises(ValueError):
            WaveReceptionContract(**bad).trailer()
    nodes, _ = wave_context_nodes("w", 1, reception_contract=WaveReceptionContract(
        policy=WaveReceptionPolicy.COHERENCE_CLASSES, exit_rays_per_contribution=4.0))
    arena = next(node for node in nodes if node.key == "w.arena")
    assert arena.parameters["reception_contract"]["policy"] == "coherence-classes"
    assert arena.parameters["reception_contract"]["exit_rays_per_contribution"] == 4.0
    assert math.isfinite(arena.parameters["reception_contract"]["capacity"])
