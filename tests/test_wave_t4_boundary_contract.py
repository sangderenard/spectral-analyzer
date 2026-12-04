"""The T4 window boundary, declared by contract (wave_t4::BoundaryKind, 2026-12-04).

The physical kinds act per metre (Beer-Lambert), so a march divided into more steps loses the same
power; the old sponge (exp(-strength * step_fraction * u^4)) has no units. A material wall takes a
real material's n and kappa and reports the Fresnel reflectance T4 cannot march backwards.
"""
import math

import numpy as np
import pytest

from camera_software.optical_transport_graph import (
    NATIVE_WAVE_BOUNDARY_KIND,
    WaveBoundaryContract,
    WaveBoundaryStyle,
    wave_context_nodes,
)

LAM = 550e-9
N, DX = 128, 0.25e-6


def _tracer():
    pytest.importorskip("_spectral_kernels")
    from camera_designer.wave_t4_calibrations import tracer
    return tracer([LAM])


def _apply(tr, kind, dz, field, **contract):
    re = np.ascontiguousarray(field.real, np.float32)[None].copy()
    im = np.ascontiguousarray(field.imag, np.float32)[None].copy()
    info = tr.t4_apply_boundary(1, N, N, kind, DX, dz, np.asarray([LAM]), re, im, **contract)
    return re[0] + 1j * im[0], info


def test_graded_absorber_is_per_metre_not_per_step():
    tr = _tracer()
    field = np.ones((N, N), np.complex128)
    once, info = _apply(tr, 2, 1e-6, field, thickness_m=20 * LAM)
    half, _ = _apply(tr, 2, 0.5e-6, field, thickness_m=20 * LAM)
    twice, _ = _apply(tr, 2, 0.5e-6, half, thickness_m=20 * LAM)
    assert np.allclose(twice, once, rtol=1e-5, atol=1e-7)
    # kappa_max removes 60 dB of a 60 deg beam crossing the coating once (quadratic ramp).
    cells = info["absorber_cells"]
    assert cells == math.ceil(20 * LAM / DX - 1e-9)
    axial = cells * DX / math.tan(math.pi / 3)
    expected = 60 * math.log(10) / 10 * 3 / (2 * (2 * math.pi / LAM) * axial)
    assert info["extinction_max"][0] == pytest.approx(expected, rel=1e-12)
    # The outermost cell is attenuated by exp(-2 pi kappa_max dz / lambda); the window inside is untouched.
    assert abs(once[0, N // 2]) == pytest.approx(math.exp(-2 * math.pi * expected * 1e-6 / LAM), rel=1e-5)
    assert once[N // 2, N // 2] == 1.0
    assert info["border_absorbed_power"] == pytest.approx(info["absorbed_power"])


def test_material_wall_uses_its_index_and_reports_fresnel():
    tr = _tracer()
    n, kappa, dz = 1.52, 0.01, 1e-6
    out, info = _apply(tr, 3, dz, np.ones((N, N), np.complex128),
                       wall_n_real=[n], wall_n_imag=[kappa], absorber_cells=8)
    wall = out[0, N // 2]
    assert abs(wall) == pytest.approx(math.exp(-2 * math.pi * kappa * dz / LAM), rel=1e-5)
    phase = (2 * math.pi * (n - 1.0) * dz / LAM + math.pi) % (2 * math.pi) - math.pi
    assert np.angle(wall) == pytest.approx(phase, abs=1e-5)
    assert out[0 + 8, N // 2] == 1.0          # first cell inside the wall's 8 is open
    assert info["wall_normal_reflectance"][0] == pytest.approx(abs((1 - (n + 1j * kappa)) / (1 + n + 1j * kappa)) ** 2)
    assert info["material_absorbed_power"] == pytest.approx(info["absorbed_power"])


def test_periodic_leaves_the_field_alone():
    tr = _tracer()
    field = np.exp(1j * np.arange(N * N).reshape(N, N) * 0.01)
    out, info = _apply(tr, 0, 1e-6, field)
    assert np.allclose(out, field, atol=1e-6)
    assert info["absorbed_power"] == 0.0


def test_contract_trailer_and_refusals():
    contract = WaveBoundaryContract(thickness_m=5e-6, wall_n_real=(1.5,), wall_n_imag=(0.1,))
    trailer = contract.trailer(WaveBoundaryStyle.MATERIAL_WALL, 1)
    assert trailer[-1] == 1_112_425_561.0 and trailer[-2] == len(trailer)
    assert trailer[0] == NATIVE_WAVE_BOUNDARY_KIND[WaveBoundaryStyle.MATERIAL_WALL]
    assert trailer[6] == 1 and trailer[7:9] == (1.5, 0.1)
    for style in (WaveBoundaryStyle.OPEN_MODAL, WaveBoundaryStyle.REFLECTIVE):
        with pytest.raises(RuntimeError, match="does not implement"):
            WaveBoundaryContract().trailer(style, 1)
    with pytest.raises(ValueError, match="material wall"):
        wave_context_nodes("w", 1, boundary=WaveBoundaryStyle.MATERIAL_WALL,
                           boundary_contract=WaveBoundaryContract(thickness_m=5e-6))
    nodes, _ = wave_context_nodes("w", 1, boundary_contract=WaveBoundaryContract(attenuation_db=80.0))
    arena = next(node for node in nodes if node.key == "w.arena")
    assert arena.parameters["boundary"] == "padded-absorbing"
    assert arena.parameters["boundary_contract"]["attenuation_db"] == 80.0
