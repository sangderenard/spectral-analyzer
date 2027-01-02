"""Release gates for source -> field -> ray -> field energy transfer.

These exercise the existing native CPU pipeline, not a reference solver.
A ray that leaves one T4 region carries its polarization to the next one.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_wave_t4_pipeline import _tracer, _wait


def _two_arena_output_powers(*, linked: bool, source_weight: float):
    from camera_software.complex_optical_operators import (
        ComplexOpticalOperator,
        ComplexOperatorStateBlock,
        ComplexSourceMode,
        TransverseBasis,
        install_source_mode_block,
    )

    tracer = _tracer(np.asarray([550.0e-9]))
    centers = (-8.0e-6, 8.0e-6) if linked else (-100.0e-6, 100.0e-6)
    contexts = [
        tracer.add_scale_context(
            np.asarray([0.0, 0.0, z]),
            64.0e-6, 1, 2.0e-6, 8, 1.0, 0.0, 1,
            np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        )
        for z in centers
    ]
    if linked:
        tracer.add_wave_context_link(*contexts)

    block = ComplexOperatorStateBlock()
    block.add_basis(TransverseBasis.from_direction((0.0, 0.0, 1.0)))
    block.add_operator(ComplexOpticalOperator())
    block.add_source_mode(ComplexSourceMode(
        jones=np.asarray([1.0, 0.0]),
        power_weight=source_weight,
        coherence_id=77,
        basis_id=0,
        operator_id=0,
    ))
    install_source_mode_block(tracer, np.asarray([1], np.uint64), block)
    tracer.ensure_pipeline(max_children=1, min_amplitude=1.0e-12)
    # Negative x/y keep the ray clear of the helper's ordinary triangle.
    tracer.submit_rays(
        np.asarray([[-10.0e-6, -10.0e-6, -1.0e-3]]),
        np.asarray([[0.0, 0.0, 1.0]]),
        np.asarray([[1.0 + 0.0j]]),
        tags=np.asarray([1], np.uint64),
        max_bounces=3,
        min_amplitude=1.0e-12,
    )
    _wait(tracer)
    arenas = tracer.wave_arena_stats()
    assert [arena["generation"] for arena in arenas] == [1, 1]
    assert all(arena["field_power"] > 0.0 for arena in arenas)
    # Compare matching unit-weight controls so ordinary ray propagation and
    # the numerical exterior cancel; this tests only source-energy accounting.
    return np.asarray([arena["field_power"] for arena in arenas])


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("source_weight", [0.25, 0.5])
def test_source_energy_is_applied_once_across_two_wave_regions(
    linked: bool, source_weight: float,
):
    unit = _two_arena_output_powers(linked=linked, source_weight=1.0)
    weighted = _two_arena_output_powers(
        linked=linked, source_weight=source_weight,
    )
    np.testing.assert_allclose(
        weighted / unit,
        [source_weight, source_weight],
        rtol=3.0e-5,
        atol=1.0e-8,
    )


def test_jones_interface_output_survives_an_ordinary_ray_gap():
    from camera_software.complex_optical_operators import (
        ComplexOpticalOperator,
        ComplexOperatorStateBlock,
        ComplexSourceMode,
        TransverseBasis,
        install_source_mode_block,
    )

    tracer = _tracer(np.asarray([550.0e-9]))
    contexts = [
        tracer.add_scale_context(
            np.asarray([0.0, 0.0, z]),
            64.0e-6, 1, 2.0e-6, 8, 1.0, 0.0, 1,
            np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        )
        for z in (-108.0e-6, -92.0e-6, 100.0e-6)
    ]
    swap = np.asarray([[[0.0, 1.0], [1.0, 0.0]]], np.complex64)
    tracer.add_wave_context_interface_link(
        contexts[0], contexts[1], 0, swap.real, swap.imag,
    )
    block = ComplexOperatorStateBlock()
    block.add_basis(TransverseBasis.from_direction((0.0, 0.0, 1.0)))
    block.add_operator(ComplexOpticalOperator())
    block.add_source_mode(ComplexSourceMode(
        jones=np.asarray([1.0, 0.0]),
        power_weight=1.0,
        coherence_id=77,
        basis_id=0,
        operator_id=0,
    ))
    install_source_mode_block(tracer, np.asarray([1], np.uint64), block)
    tracer.ensure_pipeline(max_children=1, min_amplitude=1.0e-12)
    tracer.submit_rays(
        np.asarray([[-10.0e-6, -10.0e-6, -1.0e-3]]),
        np.asarray([[0.0, 0.0, 1.0]]),
        np.asarray([[1.0 + 0.0j]]),
        tags=np.asarray([1], np.uint64),
        max_bounces=3,
        min_amplitude=1.0e-12,
    )
    _wait(tracer)
    arenas = tracer.wave_arena_stats()
    assert [arena["generation"] for arena in arenas] == [1, 1, 1]
    p_fractions = []
    for arena_id in (1, 2):
        component_powers = []
        for component in (0, 1):
            field = tracer.wave_arena_field_snapshot(
                arena_id, 0, component, 0,
            )
            values = np.asarray(field["re"]) + 1j * np.asarray(field["im"])
            component_powers.append(float(np.sum(np.abs(values) ** 2)))
        assert sum(component_powers) > 0.0
        p_fractions.append(component_powers[1] / sum(component_powers))
    np.testing.assert_allclose(p_fractions, [1.0, 1.0], atol=3.0e-5)


def _through_films(first, second, jones=(1.0, 1.0j), lanes=1, launch=(0.0, 0.0, 1.0)):
    """Light through film, 184 um of ordinary ray flight, film. Returns the power
    of each lane just after each film and the tracer's polarization counts."""
    from camera_software.complex_optical_operators import (
        ComplexOpticalOperator, ComplexOperatorStateBlock, ComplexSourceMode,
        TransverseBasis, compile_film_interface, install_source_mode_block)

    tracer = _tracer(np.linspace(550.0e-9, 850.0e-9, lanes) if lanes > 1 else np.asarray([850.0e-9]))
    basis = TransverseBasis(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
    contexts = [tracer.add_scale_context(
        np.asarray([0.0, 0.0, z]), 64.0e-6, 1, 2.0e-6, 8, 1.0, 0.0, 1,
        np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
        for z in (-108.0e-6, -92.0e-6, 100.0e-6, 116.0e-6)]
    for at, film in ((0, first), (2, second)):
        link = compile_film_interface(basis, basis, film, lanes)
        m = np.asarray(link.jones, np.complex64)
        tracer.add_wave_context_interface_link(
            contexts[at], contexts[at + 1], int(link.coordinate_map), m.real, m.imag)
    block = ComplexOperatorStateBlock()
    block.add_basis(TransverseBasis.from_direction((0.0, 0.0, 1.0)))
    block.add_operator(ComplexOpticalOperator())
    block.add_source_mode(ComplexSourceMode(jones=np.asarray(jones), power_weight=1.0,
                                            coherence_id=5, basis_id=0, operator_id=0))
    install_source_mode_block(tracer, np.asarray([1], np.uint64), block)
    tracer.ensure_pipeline(max_children=1, min_amplitude=1.0e-12)
    tracer.submit_rays(np.asarray([[-10.0e-6, -10.0e-6, -1.0e-3]]), np.asarray([launch]),
                       np.ones((1, lanes), complex), tags=np.asarray([1], np.uint64),
                       max_bounces=6, min_amplitude=1.0e-12)
    _wait(tracer)

    def power(arena, lane):
        out = 0.0
        for component in (0, 1):
            f = tracer.wave_arena_field_snapshot(arena, 0, component, lane)
            out += float(np.sum(np.asarray(f["re"], float) ** 2 + np.asarray(f["im"], float) ** 2))
        return out
    return (np.array([[power(a, b) for b in range(lanes)] for a in (1, 3)]),
            tracer.wave_polarization_stats(), tracer.wave_arena_stats())


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0, 60.0, 90.0])
def test_two_linear_films_across_a_gap_follow_malus(angle):
    from camera_software.complex_optical_operators import polarizing_film
    (after, last), stats, _ = _through_films(
        polarizing_film("linear", 20.0), polarizing_film("linear", 20.0 + angle))
    (_, whole), _, _ = _through_films(
        polarizing_film("linear", 20.0), polarizing_film("linear", 20.0))
    np.testing.assert_allclose(last / whole, np.cos(np.radians(angle)) ** 2, atol=2.0e-5)
    assert after[0] > 0.0 and stats["resumed"] >= 1 and stats["unknown"] == 0


def test_circular_films_across_a_gap_know_their_own_sense():
    from camera_software.complex_optical_operators import polarizing_film
    right, left = polarizing_film("right"), polarizing_film("left")
    (_, same), _, _ = _through_films(right, right, jones=(1.0, 0.0))
    (_, other), _, _ = _through_films(right, left, jones=(1.0, 0.0))
    (_, linear), _, _ = _through_films(right, polarizing_film("linear", 33.0), jones=(1.0, 0.0))
    assert other[0] / same[0] < 1.0e-5
    np.testing.assert_allclose(linear / same, 0.5, atol=2.0e-5)


def test_a_film_that_turns_each_wavelength_differently_keeps_them_apart():
    from camera_software.complex_optical_operators import polarizing_film
    angles = (0.0, 40.0, 75.0)
    (_, last), stats, arenas = _through_films(
        [polarizing_film("linear", a) for a in angles], polarizing_film("linear", 0.0), lanes=3)
    (_, whole), _, _ = _through_films(
        polarizing_film("linear", 0.0), polarizing_film("linear", 0.0), lanes=3)
    assert stats["stored"] >= 3          # one continuation per polarization
    assert last.max() > 0.0 and whole.min() > 0.0
