"""Canonical Jones and differential operators for complex optical transport.

The ordinary ray record remains compact.  Rays that enter a complex optical
context refer to persistent basis/operator records in an arena-owned state
block.  This module is the deterministic CPU/reference implementation of the
same conventions declared by ``complex_optical_operators.h`` and its GLSL
include.

Conventions
-----------
* A transverse basis is right handed: ``s × p = k``.
* Jones vectors are column vectors ``[E_s, E_p]``.
* Operator composition follows ray order: ``B.compose(A)`` means ``B @ A``.
* Differential state is canonical ``[q_s, q_p, p_s, p_p]`` with transverse
  optical momentum ``p = n * direction_transverse`` at a plane normal to k.
* The complete signed 4x4 tangent map is retained.  Its determinant is a
  diagnostic, not a replacement for the map.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
from typing import Any, Callable, Sequence

import numpy as np


WAVE_EXIT_STATE_DTYPE = np.dtype({
    "names": (
        "ray_tag", "subpath_id", "vertex_index", "stream", "direction",
        "arena_id", "state_lane", "band_id", "record_flags",
        "position_m", "path_length_m", "ray_direction",
        "phase_anchor_quality", "basis_s", "basis_p",
        "frequency_hi", "frequency_lo", "optical_path_hi",
        "optical_path_lo", "spectral_pdf", "transport_jacobian",
        "amplitude_s_re", "amplitude_s_im", "amplitude_p_re",
        "amplitude_p_im", "coherence_lo", "coherence_hi", "sample_id",
        "lane_flags", "basis_id", "operator_id",
    ),
    "formats": (
        "<u8", "<u4", "<u2", "u1", "u1",
        "<i4", "<i4", "<u4", "<u4",
        ("<f4", (3,)), "<f4", ("<f4", (3,)),
        "<f4", ("<f4", (4,)), ("<f4", (4,)),
        "<f4", "<f4", "<f4", "<f4", "<f4", "<f4",
        "<f4", "<f4", "<f4", "<f4", "<u4", "<u4", "<u4",
        "<u4", "<u4", "<u4",
    ),
    "offsets": (
        0, 8, 12, 14, 15,
        16, 20, 24, 28,
        32, 44, 48,
        60, 64, 80,
        96, 100, 104, 108, 112, 116,
        120, 124, 128, 132, 136, 140, 144,
        148, 152, 156,
    ),
    "itemsize": 160,
})


def parse_wave_exit_states(raw: np.ndarray) -> np.ndarray:
    """View native 160-byte T4 exit rows as immutable structured records."""

    values = np.ascontiguousarray(raw, dtype=np.uint8)
    if values.ndim != 2 or values.shape[1] != WAVE_EXIT_STATE_DTYPE.itemsize:
        raise ValueError("wave exit records must have uint8 shape (N, 160)")
    records = values.reshape(-1).view(WAVE_EXIT_STATE_DTYPE).reshape(-1)
    records.flags.writeable = False
    return records


COMPLEX_OPTICAL_OPERATOR_SCHEMA = "complex-optical-operators-v1"
_EPS = 1.0e-12
_C_M_S = 299_792_458.0


def _unit(value: Sequence[float], *, name: str) -> np.ndarray:
    vector = np.asarray(value, np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= _EPS:
        raise ValueError(f"{name} must be a finite non-zero 3-vector")
    return vector / norm


@dataclass(frozen=True)
class TransverseBasis:
    """Right-handed local polarization basis ``(s, p, k)``."""

    s: np.ndarray
    p: np.ndarray
    k: np.ndarray

    def __post_init__(self) -> None:
        k = _unit(self.k, name="basis k")
        s_raw = np.asarray(self.s, np.float64).reshape(3)
        s = s_raw - k * float(np.dot(k, s_raw))
        s = _unit(s, name="basis s")
        p = np.cross(k, s)
        p = _unit(p, name="basis p")
        if float(np.dot(p, np.asarray(self.p, np.float64))) < 0.0:
            s = -s
            p = -p
        object.__setattr__(self, "s", s)
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "k", k)

    @classmethod
    def from_direction(
        cls,
        direction: Sequence[float],
        reference: Sequence[float] = (0.0, 0.0, 1.0),
    ) -> "TransverseBasis":
        k = _unit(direction, name="direction")
        reference_axis = _unit(reference, name="reference")
        s = np.cross(k, reference_axis)
        if float(np.linalg.norm(s)) <= 1.0e-8:
            fallback = np.array((0.0, 1.0, 0.0), np.float64)
            if abs(float(np.dot(k, fallback))) > 0.95:
                fallback = np.array((1.0, 0.0, 0.0), np.float64)
            s = np.cross(k, fallback)
        s = _unit(s, name="derived s")
        return cls(s=s, p=np.cross(k, s), k=k)

    @classmethod
    def incidence(
        cls,
        direction: Sequence[float],
        interface_normal: Sequence[float],
        *,
        shared_s: Sequence[float] | None = None,
    ) -> "TransverseBasis":
        k = _unit(direction, name="direction")
        if shared_s is None:
            normal = _unit(interface_normal, name="interface normal")
            s = np.cross(k, normal)
            if float(np.linalg.norm(s)) <= 1.0e-8:
                return cls.from_direction(k)
        else:
            s = np.asarray(shared_s, np.float64)
        s = _unit(s - k * float(np.dot(k, s)), name="incidence s")
        return cls(s=s, p=np.cross(k, s), k=k)

    def packed(self) -> np.ndarray:
        """Two std430 vec4 slots; k is reconstructed as ``cross(s,p)``."""

        return np.asarray(
            [*self.s, 0.0, *self.p, 0.0],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class JonesOperator:
    """Complex 2x2 electric-field operator in declared input/output bases."""

    matrix: np.ndarray

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, np.complex128)
        if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
            raise ValueError("Jones operator must be a finite complex 2x2 matrix")
        object.__setattr__(self, "matrix", matrix)

    @classmethod
    def identity(cls) -> "JonesOperator":
        return cls(np.eye(2, dtype=np.complex128))

    @classmethod
    def diagonal(cls, s: complex, p: complex) -> "JonesOperator":
        return cls(np.diag(np.asarray([s, p], np.complex128)))

    def apply(self, field: Sequence[complex] | np.ndarray) -> np.ndarray:
        values = np.asarray(field, np.complex128)
        if values.shape[-1] != 2:
            raise ValueError("Jones field's last dimension must be 2")
        return np.einsum("ij,...j->...i", self.matrix, values)

    def compose(self, earlier: "JonesOperator") -> "JonesOperator":
        return JonesOperator(self.matrix @ earlier.matrix)

    def adjoint(self) -> "JonesOperator":
        return JonesOperator(self.matrix.conj().T)

    def reciprocal_reverse(self) -> "JonesOperator":
        """Reverse a reciprocal device under the same port conventions."""

        return JonesOperator(self.matrix.T)

    def packed(self) -> np.ndarray:
        """Two vec4 rows: ``(m0.re,m0.im,m1.re,m1.im)``."""

        m = self.matrix
        return np.asarray([
            m[0, 0].real, m[0, 0].imag, m[0, 1].real, m[0, 1].imag,
            m[1, 0].real, m[1, 0].imag, m[1, 1].real, m[1, 1].imag,
        ], np.float32)


class RigidFieldMap(IntEnum):
    IDENTITY = 0
    FLIP_X = 1
    FLIP_Y = 2
    FLIP_XY = 3
    TRANSPOSE = 4
    TRANSPOSE_FLIP_X = 5
    TRANSPOSE_FLIP_Y = 6
    TRANSPOSE_FLIP_XY = 7


@dataclass(frozen=True)
class RigidFieldInterface:
    """Cold exact-grid field map plus one Jones matrix per spectral lane."""

    coordinate_map: RigidFieldMap
    jones: np.ndarray
    source_basis: TransverseBasis
    destination_basis: TransverseBasis
    interaction: str
    material_name: str

    def __post_init__(self) -> None:
        matrices = np.ascontiguousarray(self.jones, np.complex64)
        if (
            matrices.ndim != 3
            or matrices.shape[1:] != (2, 2)
            or not np.all(np.isfinite(matrices))
        ):
            raise ValueError("rigid field interface Jones data must be [lanes,2,2]")
        object.__setattr__(self, "jones", matrices)

    @property
    def lane_count(self) -> int:
        return int(self.jones.shape[0])

    def graph_parameters(self) -> dict[str, Any]:
        return {
            "operator": "rigid-complex-field-interface",
            "coordinate_map": int(self.coordinate_map),
            "jones_re": self.jones.real.tolist(),
            "jones_im": self.jones.imag.tolist(),
            "lane_count": self.lane_count,
            "interaction": self.interaction,
            "material": self.material_name,
            "allocation": "cold-only",
            "resampling": "none-exact-signed-permutation",
        }


def _rigid_field_map(
    source_basis: TransverseBasis,
    destination_basis: TransverseBasis,
    world_transform: np.ndarray,
    *,
    tolerance: float = 1.0e-8,
) -> RigidFieldMap:
    transform = np.asarray(world_transform, np.float64).reshape(3, 3)
    if not np.allclose(transform.T@transform, np.eye(3), atol=tolerance):
        raise ValueError("rigid field transform must be orthogonal")
    source_axes = np.column_stack((source_basis.s, source_basis.p))
    destination_axes = np.column_stack((
        destination_basis.s, destination_basis.p
    ))
    mapping = source_axes.T@transform.T@destination_axes
    candidates = {
        RigidFieldMap.IDENTITY: ((1, 0), (0, 1)),
        RigidFieldMap.FLIP_X: ((-1, 0), (0, 1)),
        RigidFieldMap.FLIP_Y: ((1, 0), (0, -1)),
        RigidFieldMap.FLIP_XY: ((-1, 0), (0, -1)),
        RigidFieldMap.TRANSPOSE: ((0, 1), (1, 0)),
        RigidFieldMap.TRANSPOSE_FLIP_X: ((0, -1), (1, 0)),
        RigidFieldMap.TRANSPOSE_FLIP_Y: ((0, 1), (-1, 0)),
        RigidFieldMap.TRANSPOSE_FLIP_XY: ((0, -1), (-1, 0)),
    }
    for key, candidate in candidates.items():
        if np.allclose(mapping, candidate, atol=tolerance, rtol=0.0):
            return key
    raise ValueError(
        "field frames require non-rigid resampling; exact interface refused"
    )


def _basis_matrix(
    source: TransverseBasis,
    destination: TransverseBasis,
) -> np.ndarray:
    return np.asarray([
        [np.dot(destination.s, source.s), np.dot(destination.s, source.p)],
        [np.dot(destination.p, source.s), np.dot(destination.p, source.p)],
    ], np.complex128)


def compile_planar_reflection_interface(
    source_basis: TransverseBasis,
    destination_basis: TransverseBasis,
    interface_normal: Sequence[float],
    wavelengths_m: Sequence[float],
    *,
    material_name: str = "aluminum_mirror",
    n_incident: float = 1.0,
) -> RigidFieldInterface:
    """Compile a conductor reflection into an exact rigid field-port map."""

    from camera_designer.optical_material import MATERIAL_CATALOG

    try:
        material = MATERIAL_CATALOG[str(material_name)]
    except KeyError as exc:
        raise ValueError(f"unknown mirror material {material_name!r}") from exc
    normal = _unit(interface_normal, name="interface normal")
    incident = source_basis.k
    if float(np.dot(incident, normal)) > 0.0:
        normal = -normal
    reflected = _unit(
        incident-2.0*float(np.dot(incident, normal))*normal,
        name="reflected direction",
    )
    if float(np.dot(reflected, destination_basis.k)) < 1.0-1.0e-8:
        raise ValueError("destination field basis does not follow reflection")
    world_reflection = np.eye(3)-2.0*np.outer(normal, normal)
    coordinate_map = _rigid_field_map(
        source_basis, destination_basis, world_reflection
    )
    shared_s = np.cross(incident, normal)
    incident_basis = TransverseBasis.incidence(
        incident, normal,
        shared_s=None if np.linalg.norm(shared_s) <= _EPS else shared_s,
    )
    reflected_basis = TransverseBasis.incidence(
        reflected, normal, shared_s=incident_basis.s
    )
    source_to_incidence = _basis_matrix(source_basis, incident_basis)
    reflected_to_destination = _basis_matrix(
        reflected_basis, destination_basis
    )
    cos_i = max(0.0, -float(np.dot(incident, normal)))
    sin2_i = max(0.0, 1.0-cos_i*cos_i)
    matrices = []
    for wavelength in np.asarray(wavelengths_m, np.float64).reshape(-1):
        if not np.isfinite(wavelength) or wavelength <= 0.0:
            raise ValueError("interface wavelengths must be finite and positive")
        n2 = complex(material.n_at(float(wavelength)*1.0e6), material.k)
        eta = complex(float(n_incident), 0.0)/n2
        cos_t = np.sqrt(1.0-eta*eta*sin2_i+0.0j)
        if cos_t.real < 0.0:
            cos_t = -cos_t
        rs = (n_incident*cos_i-n2*cos_t)/(n_incident*cos_i+n2*cos_t)
        rp = (n2*cos_i-n_incident*cos_t)/(n2*cos_i+n_incident*cos_t)
        matrices.append(
            reflected_to_destination@np.diag((rs, rp))@source_to_incidence
        )
    return RigidFieldInterface(
        coordinate_map, np.stack(matrices), source_basis, destination_basis,
        "conductor-reflection", str(material_name),
    )


def compile_normal_transmission_interface(
    source_basis: TransverseBasis,
    destination_basis: TransverseBasis,
    interface_normal: Sequence[float],
    wavelengths_m: Sequence[float],
    *,
    incident_material: str = "air",
    transmitted_material: str = "BK7",
) -> RigidFieldInterface:
    """Compile a normal-incidence dispersive dielectric field boundary."""

    from camera_designer.optical_material import MATERIAL_CATALOG

    try:
        material_in = MATERIAL_CATALOG[str(incident_material)]
        material_out = MATERIAL_CATALOG[str(transmitted_material)]
    except KeyError as exc:
        raise ValueError(f"unknown dielectric material {exc.args[0]!r}") from exc
    normal = _unit(interface_normal, name="interface normal")
    if abs(float(np.dot(source_basis.k, normal))) < 1.0-1.0e-8:
        raise ValueError(
            "normal transmission interface refuses oblique field resampling"
        )
    if float(np.dot(source_basis.k, destination_basis.k)) < 1.0-1.0e-8:
        raise ValueError("normal transmission must preserve propagation axis")
    coordinate_map = _rigid_field_map(
        source_basis, destination_basis, np.eye(3)
    )
    source_to_destination = _basis_matrix(
        source_basis, destination_basis
    )
    matrices = []
    for wavelength in np.asarray(wavelengths_m, np.float64).reshape(-1):
        if not np.isfinite(wavelength) or wavelength <= 0.0:
            raise ValueError("interface wavelengths must be finite and positive")
        n_in = material_in.n_at(float(wavelength)*1.0e6)
        n_out = material_out.n_at(float(wavelength)*1.0e6)
        boundary = dielectric_interface(
            source_basis.k, normal, n_in, n_out
        )
        if boundary.transmission is None:
            raise ValueError("normal dielectric boundary unexpectedly produced TIR")
        matrices.append(
            source_to_destination@boundary.transmission.matrix
        )
    return RigidFieldInterface(
        coordinate_map, np.stack(matrices), source_basis, destination_basis,
        "dielectric-transmission",
        f"{incident_material}->{transmitted_material}",
    )


def compile_normal_dielectric_field_pair(
    source_basis: TransverseBasis,
    reflected_basis: TransverseBasis,
    transmitted_basis: TransverseBasis,
    interface_normal: Sequence[float],
    n_incident_by_lane: Sequence[float],
    n_transmitted_by_lane: Sequence[float],
    *,
    material_name: str,
) -> tuple[RigidFieldInterface, RigidFieldInterface]:
    """Lower an authored normal dielectric boundary to both coherent products.

    The existing dielectric_interface law owns Fresnel amplitude and phase.
    Bulk complex-index attenuation belongs to each adjacent T4 arena, so this
    real-index interface retains the Studio weak-extinction admission regime.
    """
    incident = np.asarray(n_incident_by_lane, np.float64).reshape(-1)
    transmitted = np.asarray(n_transmitted_by_lane, np.float64).reshape(-1)
    if (not len(incident) or incident.shape != transmitted.shape
        or np.any(~np.isfinite(incident)) or np.any(~np.isfinite(transmitted))
        or np.any(incident <= 0.0) or np.any(transmitted <= 0.0)):
        raise ValueError("dielectric field pair requires matching positive index lanes")
    normal = _unit(interface_normal, name="interface normal")
    if abs(float(np.dot(source_basis.k, normal))) < 1.0-1.0e-8:
        raise ValueError("dielectric field pair requires a normal local patch")
    if float(np.dot(source_basis.k, transmitted_basis.k)) < 1.0-1.0e-8:
        raise ValueError("transmitted field basis must follow incident direction")
    if float(np.dot(source_basis.k, reflected_basis.k)) > -1.0+1.0e-8:
        raise ValueError("reflected field basis must reverse incident direction")
    if float(np.dot(source_basis.k, normal)) > 0.0:
        normal = -normal
    world_reflection = np.eye(3)-2.0*np.outer(normal, normal)
    reflect_map = _rigid_field_map(source_basis, reflected_basis, world_reflection)
    transmit_map = _rigid_field_map(source_basis, transmitted_basis, np.eye(3))
    reflection = []
    transmission = []
    for ni, nt in zip(incident, transmitted):
        boundary = dielectric_interface(source_basis.k, normal, ni, nt)
        reflection.append(
            _basis_matrix(boundary.reflected_basis, reflected_basis)
            @ boundary.reflection.matrix
            @ _basis_matrix(source_basis, boundary.incident_basis)
        )
        transmission.append(
            _basis_matrix(boundary.transmitted_basis, transmitted_basis)
            @ boundary.transmission.matrix
            @ _basis_matrix(source_basis, boundary.incident_basis)
        )
    return (
        RigidFieldInterface(reflect_map, np.stack(reflection), source_basis,
                            reflected_basis, "dielectric-reflection", material_name),
        RigidFieldInterface(transmit_map, np.stack(transmission), source_basis,
                            transmitted_basis, "dielectric-transmission", material_name),
    )


def polarizing_film(
    kind: str,
    angle_deg: float = 0.0,
    *,
    transmission: float = 1.0,
    leakage: float = 0.0,
) -> JonesOperator:
    """A flat polarizing film, in the basis of the light entering it.

    ``linear`` passes the field at ``angle_deg`` from s toward p. ``right`` and
    ``left`` pass one circular sense and reject the other: with exp(-iwt) the
    passed unit fields are (1, i)/sqrt(2) and (1, -i)/sqrt(2). ``transmission``
    and ``leakage`` are the powers of the passed and the rejected field that
    get through.
    """
    if not (np.isfinite([angle_deg, transmission, leakage]).all()
            and 0.0 <= leakage <= transmission <= 1.0):
        raise ValueError("film powers need 0 <= leakage <= transmission <= 1")
    if kind == "linear":
        a = math.radians(float(angle_deg))
        passed = np.array([math.cos(a), math.sin(a)], np.complex128)
    elif kind in ("right", "left"):
        passed = np.array([1.0, 1j if kind == "right" else -1j]) / math.sqrt(2.0)
    else:
        raise ValueError(f"unknown polarizing film {kind!r}")
    keep = np.outer(passed, passed.conj())
    return JonesOperator(
        math.sqrt(transmission) * keep
        + math.sqrt(leakage) * (np.eye(2) - keep)
    )


def compile_film_interface(
    source_basis: TransverseBasis,
    destination_basis: TransverseBasis,
    films: JonesOperator | Sequence[JonesOperator],
    lanes: int,
) -> RigidFieldInterface:
    """A film between two T4 regions; one operator, or one per wavelength lane."""
    if float(np.dot(source_basis.k, destination_basis.k)) < 1.0 - 1.0e-8:
        raise ValueError("a film does not turn the light")
    chosen = [films] * int(lanes) if isinstance(films, JonesOperator) else list(films)
    if len(chosen) != int(lanes):
        raise ValueError("one film operator is required per lane")
    turn = _basis_matrix(source_basis, destination_basis)
    return RigidFieldInterface(
        _rigid_field_map(source_basis, destination_basis, np.eye(3)),
        np.stack([turn @ film.matrix for film in chosen]),
        source_basis, destination_basis, "polarizing-film", "film",
    )


def basis_change(
    source: TransverseBasis,
    destination: TransverseBasis,
) -> JonesOperator:
    """Rotate Jones coordinates without changing the physical field."""

    if float(np.dot(source.k, destination.k)) < 1.0 - 1.0e-8:
        raise ValueError("basis change requires the same propagation direction")
    return JonesOperator(np.asarray([
        [np.dot(destination.s, source.s), np.dot(destination.s, source.p)],
        [np.dot(destination.p, source.s), np.dot(destination.p, source.p)],
    ], np.complex128))


@dataclass(frozen=True)
class DielectricInterfaceResult:
    reflected_direction: np.ndarray
    transmitted_direction: np.ndarray | None
    incident_basis: TransverseBasis
    reflected_basis: TransverseBasis
    transmitted_basis: TransverseBasis | None
    reflection: JonesOperator
    transmission: JonesOperator | None
    cos_incident: float
    cos_transmitted: float
    total_internal_reflection: bool


def dielectric_interface(
    direction: Sequence[float],
    interface_normal: Sequence[float],
    n_incident: float,
    n_transmitted: float,
) -> DielectricInterfaceResult:
    """Power-normalized lossless dielectric Fresnel/Jones scattering."""

    ni, nt = float(n_incident), float(n_transmitted)
    if not (math.isfinite(ni) and math.isfinite(nt) and ni > 0.0 and nt > 0.0):
        raise ValueError("dielectric indices must be finite and positive")
    k = _unit(direction, name="incident direction")
    normal = _unit(interface_normal, name="interface normal")
    if float(np.dot(k, normal)) > 0.0:
        normal = -normal
    cos_i = min(1.0, max(0.0, -float(np.dot(k, normal))))
    reflected = _unit(k + 2.0 * cos_i * normal, name="reflected direction")
    shared_s = np.cross(k, normal)
    if float(np.linalg.norm(shared_s)) <= 1.0e-8:
        incident_basis = TransverseBasis.from_direction(k)
        shared_s = incident_basis.s
    incident_basis = TransverseBasis.incidence(k, normal, shared_s=shared_s)
    reflected_basis = TransverseBasis.incidence(
        reflected, normal, shared_s=shared_s
    )

    eta = ni / nt
    sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
    if sin2_t > 1.0:
        cos_t_complex = 1j * math.sqrt(sin2_t - 1.0)
        rs = (ni * cos_i - nt * cos_t_complex) / (
            ni * cos_i + nt * cos_t_complex
        )
        rp = (nt * cos_i - ni * cos_t_complex) / (
            nt * cos_i + ni * cos_t_complex
        )
        return DielectricInterfaceResult(
            reflected, None, incident_basis, reflected_basis, None,
            JonesOperator.diagonal(rs, rp), None,
            cos_i, 0.0, True,
        )

    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    transmitted = _unit(
        eta * k + (eta * cos_i - cos_t) * normal,
        name="transmitted direction",
    )
    transmitted_basis = TransverseBasis.incidence(
        transmitted, normal, shared_s=shared_s
    )
    denom_s = ni * cos_i + nt * cos_t
    denom_p = nt * cos_i + ni * cos_t
    rs = (ni * cos_i - nt * cos_t) / denom_s
    rp = (nt * cos_i - ni * cos_t) / denom_p
    ts = 2.0 * ni * cos_i / denom_s
    tp = 2.0 * ni * cos_i / denom_p
    power_scale = math.sqrt(nt * cos_t / max(ni * cos_i, _EPS))
    return DielectricInterfaceResult(
        reflected, transmitted, incident_basis, reflected_basis,
        transmitted_basis, JonesOperator.diagonal(rs, rp),
        JonesOperator.diagonal(ts * power_scale, tp * power_scale),
        cos_i, cos_t, False,
    )


_SYMPLECTIC_FORM = np.block([
    [np.zeros((2, 2)), np.eye(2)],
    [-np.eye(2), np.zeros((2, 2))],
])


@dataclass(frozen=True)
class PhaseSpaceJacobian:
    """Signed 4x4 tangent map in canonical transverse ray coordinates."""

    matrix: np.ndarray

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, np.float64)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("phase-space Jacobian must be a finite 4x4 matrix")
        object.__setattr__(self, "matrix", matrix)

    @classmethod
    def identity(cls) -> "PhaseSpaceJacobian":
        return cls(np.eye(4, dtype=np.float64))

    @classmethod
    def finite_difference(
        cls,
        mapping: Callable[[np.ndarray], np.ndarray],
        state: Sequence[float],
        step: float | Sequence[float] = 1.0e-6,
    ) -> "PhaseSpaceJacobian":
        x = np.asarray(state, np.float64).reshape(4)
        h = np.broadcast_to(np.asarray(step, np.float64), (4,))
        if np.any(~np.isfinite(h)) or np.any(h <= 0.0):
            raise ValueError("finite-difference steps must be finite and positive")
        columns = []
        for index in range(4):
            delta = np.zeros(4, np.float64)
            delta[index] = h[index]
            plus = np.asarray(mapping(x + delta), np.float64).reshape(4)
            minus = np.asarray(mapping(x - delta), np.float64).reshape(4)
            columns.append((plus - minus) / (2.0 * h[index]))
        return cls(np.column_stack(columns))

    @property
    def determinant(self) -> float:
        return float(np.linalg.det(self.matrix))

    @property
    def symplectic_residual(self) -> float:
        error = self.matrix.T @ _SYMPLECTIC_FORM @ self.matrix - _SYMPLECTIC_FORM
        return float(np.linalg.norm(error, ord="fro"))

    def compose(self, earlier: "PhaseSpaceJacobian") -> "PhaseSpaceJacobian":
        return PhaseSpaceJacobian(self.matrix @ earlier.matrix)

    def inverse(self) -> "PhaseSpaceJacobian":
        return PhaseSpaceJacobian(np.linalg.inv(self.matrix))

    def packed(self) -> np.ndarray:
        """Column-major mat4 matching GLSL."""

        return np.asarray(self.matrix, np.float32).reshape(-1, order="F")

    def configuration_amplitude_gain(self, *, floor: float = 1.0e-12) -> float:
        """Geometric field gain for the fixed-input-momentum q→q map.

        This is ``1/sqrt(abs(det(dq_out/dq_in)))``.  It deliberately raises at
        a caustic: a wave/caustic operator must resolve that neighborhood rather
        than allowing a ray adapter to manufacture infinite amplitude.
        """

        determinant = float(np.linalg.det(self.matrix[:2, :2]))
        if not math.isfinite(determinant) or abs(determinant) <= float(floor):
            raise ValueError("configuration map is singular or at a caustic")
        return 1.0 / math.sqrt(abs(determinant))


def optical_phase(
    frequency_hz: float,
    optical_path_m: float,
    *,
    reference_optical_path_m: float = 0.0,
) -> complex:
    """Return carrier phase after removing an explicit reference OPL.

    Reducing cycles modulo one before multiplying by 2π avoids needlessly
    passing a huge visible-light phase to ``sin``/``cos``.  A coherent cohort
    must use one shared reference path.
    """

    frequency = float(frequency_hz)
    delta_opl = float(optical_path_m) - float(reference_optical_path_m)
    if not math.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("frequency must be finite and positive")
    if not math.isfinite(delta_opl):
        raise ValueError("optical path must be finite")
    fractional_cycles = math.remainder(frequency * delta_opl / _C_M_S, 1.0)
    phase = 2.0 * math.pi * fractional_cycles
    return complex(math.cos(phase), math.sin(phase))


@dataclass(frozen=True)
class ComplexOpticalOperator:
    """One indexed persistent record used by a complex transport boundary."""

    jones: JonesOperator = field(default_factory=JonesOperator.identity)
    phase_space: PhaseSpaceJacobian = field(
        default_factory=PhaseSpaceJacobian.identity
    )

    def compose(self, earlier: "ComplexOpticalOperator") -> "ComplexOpticalOperator":
        return ComplexOpticalOperator(
            self.jones.compose(earlier.jones),
            self.phase_space.compose(earlier.phase_space),
        )

    def packed(self) -> np.ndarray:
        return np.concatenate((self.jones.packed(), self.phase_space.packed()))


@dataclass(frozen=True)
class ComplexSourceMode:
    """One coherent Jones source mode stored outside ordinary ray records."""

    jones: np.ndarray
    power_weight: float
    coherence_id: int
    basis_id: int
    operator_id: int = 0
    flags: int = 0
    # The ray bundle's declared tube per ray (RayBundleContract): emitting area
    # per ray [m^2] and solid angle per ray [sr]. 0 = undeclared.
    tube_area_m2: float = 0.0
    tube_solid_angle_sr: float = 0.0

    def __post_init__(self) -> None:
        field = np.asarray(self.jones, np.complex128).reshape(2)
        norm = float(np.linalg.norm(field))
        if not np.all(np.isfinite(field)) or norm <= _EPS:
            raise ValueError("source Jones mode must be finite and non-zero")
        weight = float(self.power_weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("source-mode power weight must be finite and non-negative")
        if not 0 <= int(self.coherence_id) <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("coherence_id must fit uint64")
        for name, value in (
            ("basis_id", self.basis_id),
            ("operator_id", self.operator_id),
            ("flags", self.flags),
        ):
            if not 0 <= int(value) <= 0xFFFFFFFF:
                raise ValueError(f"{name} must fit uint32")
        for name in ("tube_area_m2", "tube_solid_angle_sr"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0 or value > float(np.finfo(np.float32).max):
                raise ValueError(f"{name} must be finite, non-negative and fit float32")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "jones", field / norm)
        object.__setattr__(self, "power_weight", weight)

    def packed_words(self) -> np.ndarray:
        """Three std430 vec4 slots represented as exact uint32 words."""

        words = np.zeros(12, np.uint32)
        floats = words.view(np.float32)
        floats[:5] = (
            self.jones[0].real,
            self.jones[0].imag,
            self.jones[1].real,
            self.jones[1].imag,
            self.power_weight,
        )
        coherence = int(self.coherence_id)
        words[5] = np.uint32(coherence & 0xFFFFFFFF)
        words[6] = np.uint32((coherence >> 32) & 0xFFFFFFFF)
        words[7] = np.uint32(self.basis_id)
        words[8] = np.uint32(self.operator_id)
        words[9] = np.uint32(self.flags)
        floats[10] = self.tube_area_m2
        floats[11] = self.tube_solid_angle_sr
        return words


class ComplexOperatorStateBlock:
    """Contiguous cold-built basis/operator tables with stable integer handles."""

    def __init__(self) -> None:
        self._bases: list[TransverseBasis] = []
        self._operators: list[ComplexOpticalOperator] = []
        self._source_modes: list[ComplexSourceMode] = []

    def add_basis(self, basis: TransverseBasis) -> int:
        self._bases.append(basis)
        return len(self._bases) - 1

    def add_operator(self, operator: ComplexOpticalOperator) -> int:
        self._operators.append(operator)
        return len(self._operators) - 1

    def add_source_mode(self, mode: ComplexSourceMode) -> int:
        self._source_modes.append(mode)
        return len(self._source_modes) - 1

    def add_polarization_modes(
        self,
        polarization: Any,
        *,
        basis_id: int,
        operator_id: int = 0,
        coherence_seed: int = 0,
    ) -> tuple[int, ...]:
        handles = []
        for mode_index, (weight, jones) in enumerate(
            polarization.coherent_mode_decomposition()
        ):
            handles.append(self.add_source_mode(ComplexSourceMode(
                jones=jones,
                power_weight=float(weight),
                coherence_id=int(coherence_seed) + mode_index,
                basis_id=int(basis_id),
                operator_id=int(operator_id),
            )))
        return tuple(handles)

    def freeze(self) -> dict[str, Any]:
        bases = np.ascontiguousarray(
            np.stack([value.packed() for value in self._bases], axis=0)
            if self._bases else np.empty((0, 8), np.float32)
        )
        operators = np.ascontiguousarray(
            np.stack([value.packed() for value in self._operators], axis=0)
            if self._operators else np.empty((0, 24), np.float32)
        )
        source_modes = np.ascontiguousarray(
            np.stack(
                [value.packed_words() for value in self._source_modes], axis=0
            )
            if self._source_modes else np.empty((0, 12), np.uint32)
        )
        return {
            "schema": COMPLEX_OPTICAL_OPERATOR_SCHEMA,
            "bases": bases,
            "operators": operators,
            "source_modes": source_modes,
            "basis_stride_bytes": 32,
            "operator_stride_bytes": 96,
            "source_mode_stride_bytes": 48,
        }


def install_source_mode_block(
    tracer: Any,
    ray_tags: np.ndarray,
    state: ComplexOperatorStateBlock | dict[str, Any],
    mode_indices: np.ndarray | None = None,
) -> dict[str, int]:
    """Install cold Jones/coherence modes using ray tags as stable handles.

    ``mode_indices`` maps each tag onto a deduplicated source-mode record.  If
    omitted, the block retains the convenient one-tag-per-mode convention.
    """

    frozen = state.freeze() if isinstance(
        state, ComplexOperatorStateBlock
    ) else dict(state)
    tags = np.ascontiguousarray(ray_tags, np.uint64).reshape(-1)
    modes = np.ascontiguousarray(frozen["source_modes"], np.uint32)
    bases = np.ascontiguousarray(frozen["bases"], np.float32)
    operators = np.ascontiguousarray(frozen["operators"], np.float32)
    if modes.ndim != 2 or modes.shape[1] != 12:
        raise ValueError("source mode block must have shape [N,12]")
    if len(modes) and (len(bases) == 0 or len(operators) == 0):
        raise ValueError(
            "source modes require declared basis and operator tables"
        )
    if mode_indices is None:
        if len(tags) != len(modes):
            raise ValueError(
                "one stable ray tag is required per source mode unless "
                "mode_indices is supplied"
            )
        indices = np.arange(len(tags), dtype=np.uint32)
    else:
        raw_indices = np.asarray(mode_indices)
        if raw_indices.ndim != 1 or len(raw_indices) != len(tags):
            raise ValueError("mode_indices must have one entry per ray tag")
        if not np.issubdtype(raw_indices.dtype, np.integer):
            raise ValueError("mode_indices must contain integers")
        if np.any(raw_indices < 0) or np.any(raw_indices >= len(modes)):
            raise ValueError("mode_indices contains an invalid source mode")
        indices = np.ascontiguousarray(raw_indices, np.uint32)
    if len(np.unique(tags)) != len(tags):
        raise ValueError("source mode ray tags must be unique")
    configure = getattr(tracer, "configure_complex_source_modes", None)
    if not callable(configure):
        raise TypeError(
            "optical tracer does not expose complex source-mode installation"
        )
    configure(tags, indices, modes, bases, operators)
    return {
        "source_binding_count": int(len(tags)),
        "source_binding_stride_bytes": 16,
        "source_mode_count": int(len(modes)),
        "source_mode_stride_bytes": int(
            frozen.get("source_mode_stride_bytes", 48)
        ),
    }


@dataclass(frozen=True)
class LensPhaseSpaceBatch:
    matrices: np.ndarray
    determinants: np.ndarray
    symplectic_residuals: np.ndarray
    valid: np.ndarray
    backend: str


def estimate_compound_lens_phase_space(
    lens: Any,
    origins: np.ndarray,
    directions: np.ndarray,
    *,
    spectral_lane: int = -1,
    n_input: float = 1.0,
    n_output: float = 1.0,
    q_step_m: float = 1.0e-6,
    p_step: float = 1.0e-6,
    n_threads: int = 0,
) -> LensPhaseSpaceBatch:
    """Evaluate full exact-lens tangent maps, preferring the native helper."""

    ray_origins = np.ascontiguousarray(origins, np.float64)
    ray_directions = np.ascontiguousarray(directions, np.float64)
    if (
        ray_origins.ndim != 2
        or ray_origins.shape[1] != 3
        or ray_directions.shape != ray_origins.shape
    ):
        raise ValueError("origins and directions must have shape (N, 3)")
    payload = np.ascontiguousarray(lens.build_gpu_payload(), np.float32)
    try:
        import _spectral_kernels as native

        estimate = getattr(native, "estimate_lens_phase_space_jacobians")
    except (ImportError, AttributeError):
        estimate = None
    if estimate is not None:
        matrices, determinants, residuals, valid = estimate(
            payload,
            ray_origins,
            ray_directions,
            spectral_lane=int(spectral_lane),
            n_input=float(n_input),
            n_output=float(n_output),
            q_step_m=float(q_step_m),
            p_step=float(p_step),
            n_threads=int(n_threads),
        )
        return LensPhaseSpaceBatch(
            np.asarray(matrices, np.float64),
            np.asarray(determinants, np.float64),
            np.asarray(residuals, np.float64),
            np.asarray(valid, np.uint8).astype(bool),
            "native-cpp",
        )

    from camera_designer.compound_optics import TerminationReason

    matrices = np.zeros((len(ray_origins), 4, 4), np.float64)
    determinants = np.zeros(len(ray_origins), np.float64)
    residuals = np.full(len(ray_origins), np.inf, np.float64)
    valid = np.zeros(len(ray_origins), bool)
    steps = np.asarray((q_step_m, q_step_m, p_step, p_step), np.float64)
    for ray_index, (origin, direction) in enumerate(
        zip(ray_origins, ray_directions)
    ):
        direction = _unit(direction, name="ray direction")
        axial_sign = 1.0 if direction[0] >= 0.0 else -1.0
        state = np.asarray((
            origin[1], origin[2],
            float(n_input) * direction[1],
            float(n_input) * direction[2],
        ))

        def mapping(value: np.ndarray) -> np.ndarray:
            transverse2 = (
                value[2] * value[2] + value[3] * value[3]
            ) / (float(n_input) ** 2)
            if transverse2 >= 1.0:
                raise ValueError("perturbed ray has no real axial direction")
            perturbed_origin = np.asarray(
                (origin[0], value[0], value[1]), np.float64
            )
            perturbed_direction = np.asarray((
                axial_sign * math.sqrt(max(0.0, 1.0 - transverse2)),
                value[2] / float(n_input),
                value[3] / float(n_input),
            ))
            result = lens.trace(perturbed_origin, perturbed_direction)
            if result.reason is not TerminationReason.PASSED:
                raise ValueError("perturbed ray terminates in compound lens")
            return np.asarray((
                result.origin[1], result.origin[2],
                float(n_output) * result.direction[1],
                float(n_output) * result.direction[2],
            ))

        try:
            jacobian = PhaseSpaceJacobian.finite_difference(
                mapping, state, steps
            )
        except ValueError:
            continue
        matrices[ray_index] = jacobian.matrix
        determinants[ray_index] = jacobian.determinant
        residuals[ray_index] = jacobian.symplectic_residual
        valid[ray_index] = True
    return LensPhaseSpaceBatch(
        matrices, determinants, residuals, valid, "python-reference"
    )


def canonical_operator_contract() -> dict[str, Any]:
    return {
        "schema": COMPLEX_OPTICAL_OPERATOR_SCHEMA,
        "jones_basis": "right-handed-local-s-p; s-cross-p=k",
        "jones_vector": "column-[E_s,E_p]",
        "fresnel": "power-normalized-electric-field",
        "phase_space_coordinates": "[q_s,q_p,n*k_s,n*k_p]",
        "phase_space_map": "signed-4x4",
        "ray_field_gain": "abs(det(dq_out/dq_in))^-1/2; caustics-forbidden",
        "carrier_phase": "reference-opl-reduced-exp(i*2pi*f*delta-opl/c)",
        "storage": "persistent-contiguous-indexed-state-block",
        "lane_references": {
            "word14": "basis_id",
            "word15": "operator_id",
        },
    }


__all__ = [
    "COMPLEX_OPTICAL_OPERATOR_SCHEMA",
    "WAVE_EXIT_STATE_DTYPE",
    "parse_wave_exit_states",
    "TransverseBasis",
    "JonesOperator",
    "RigidFieldMap",
    "RigidFieldInterface",
    "compile_planar_reflection_interface",
    "compile_normal_transmission_interface",
    "polarizing_film",
    "compile_film_interface",
    "DielectricInterfaceResult",
    "dielectric_interface",
    "basis_change",
    "PhaseSpaceJacobian",
    "optical_phase",
    "ComplexOpticalOperator",
    "ComplexSourceMode",
    "ComplexOperatorStateBlock",
    "install_source_mode_block",
    "LensPhaseSpaceBatch",
    "estimate_compound_lens_phase_space",
    "canonical_operator_contract",
]
