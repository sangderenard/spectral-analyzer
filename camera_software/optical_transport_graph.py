"""Compiled graph contracts joining parametric T2 and wave-arena T4 transport.

This module is deliberately not an optical solver.  It gives the existing
``GraphSolver`` topology authority over modular optical systems, then lowers
nodes into artifacts consumed by the existing pipeline:

* fused exact-parametric payloads execute in T2;
* transverse field propagation executes in persistent T4 wave arenas;
* explicit adapter nodes cross ray/complex-ray/field representations.

The graph is never interpreted node-by-node in a ray shader hot loop.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .complex_optical_operators import (
    ComplexOpticalOperator,
    ComplexOperatorStateBlock,
    JonesOperator,
    PhaseSpaceJacobian,
    RigidFieldInterface,
    TransverseBasis,
    canonical_operator_contract,
)
from .optical_transport_contracts import (
    OpticalProductKind,
    OpticalScatteringProductSpec,
    OpticalTimingSpec,
    commensurate_refresh_rate_hz,
)
from .coherent_reception import (
    CompiledOpticalReception,
    OpticalPredecessorDeclaration,
)


OPTICAL_GRAPH_SCHEMA = "optical-transport-graph-v1"
SUPPORTED_LANE_COUNTS = (1, 3, 4, 8, 16, 32)


class OpticalExecutionDomain(str, Enum):
    PIPELINE_PORT = "pipeline-port"
    T2_PARAMETRIC = "t2-parametric"
    T3_MATERIAL = "t3-material"
    T4_WAVE_ARENA = "t4-wave-arena"
    MAXWELL_ARTIFACT = "maxwell-artifact"


class OpticalRepresentation(str, Enum):
    RAY = "ray"
    COMPLEX_RAY = "complex-ray"
    TRANSVERSE_FIELD = "transverse-complex-field"
    SCATTERING_OPERATOR = "polarized-scattering-operator"


class WavePropagationStyle(str, Enum):
    ANGULAR_SPECTRUM_FFT = "angular-spectrum-fft"
    SPLIT_STEP_FFT = "split-step-fft"
    MAXWELL_PATCH = "maxwell-patch"


class WaveBoundaryStyle(str, Enum):
    PADDED_ABSORBING = "padded-absorbing"
    OPEN_MODAL = "open-modal"
    REFLECTIVE = "reflective"
    PERIODIC = "periodic"
    MATERIAL_WALL = "material-wall"


# The boundary styles the native T4 arena implements, as wave_t4::BoundaryKind
# values (csrc/include/wave_t4.h). Declared styles without a native kind are
# refused at install, never substituted.
NATIVE_WAVE_BOUNDARY_KIND: dict[WaveBoundaryStyle, int] = {
    WaveBoundaryStyle.PERIODIC: 0,
    WaveBoundaryStyle.PADDED_ABSORBING: 2,
    WaveBoundaryStyle.MATERIAL_WALL: 3,
}
WAVE_BOUNDARY_TRAILER_MAGIC = 1_112_425_561.0  # 0x424E4459, "BNDY"


@dataclass(frozen=True)
class WaveBoundaryContract:
    """The physical terms of a T4 window boundary (2026-12-04).

    ``padded-absorbing``: a graded black coating in the padding, extinction
    kappa(u) = kappa_max u^profile_power, Beer-Lambert per metre.  It is at least
    ``thickness_m`` deep (0: 20 vacuum wavelengths of the longest lane) and
    ``min_cells`` cells, and kappa_max removes ``attenuation_db`` of a beam
    crossing it once at ``design_angle_rad``.  Steeper beams are absorbed less.
    ``material-wall``: a real material ``thickness_m`` deep with complex index
    ``wall_n_real + i wall_n_imag`` per lane, starting abruptly; T4 marches forward
    only, so its Fresnel reflection is reported, not simulated.
    """

    thickness_m: float = 0.0
    min_cells: int = 12
    attenuation_db: float = 60.0
    design_angle_rad: float = math.pi / 3.0
    profile_power: int = 2
    wall_n_real: tuple[float, ...] = ()
    wall_n_imag: tuple[float, ...] = ()

    def trailer(self, style: WaveBoundaryStyle, lane_count: int) -> tuple[float, ...]:
        """The arena payload's BNDY trailer (ray_tracer.cpp wave_boundary_trailer)."""
        kind = NATIVE_WAVE_BOUNDARY_KIND.get(style)
        if kind is None:
            raise RuntimeError(
                f"native T4 does not implement the {style.value!r} boundary; "
                "refusing a scientifically false substitution"
            )
        walls = style is WaveBoundaryStyle.MATERIAL_WALL
        lanes = lane_count if walls else 0
        record = (
            float(kind), float(self.thickness_m), float(self.min_cells),
            float(self.attenuation_db), float(self.design_angle_rad),
            float(self.profile_power), float(lanes),
            *(self.wall_n_real if walls else ()),
            *(self.wall_n_imag if walls else ()),
        )
        return (*record, float(len(record) + 2), WAVE_BOUNDARY_TRAILER_MAGIC)

    def validate(self, style: WaveBoundaryStyle, lane_count: int) -> None:
        if not (math.isfinite(self.thickness_m) and self.thickness_m >= 0.0):
            raise ValueError("boundary thickness_m must be finite and non-negative")
        if int(self.min_cells) < 1 or int(self.profile_power) < 0:
            raise ValueError("boundary min_cells must be >= 1 and profile_power >= 0")
        if not (math.isfinite(self.attenuation_db) and self.attenuation_db > 0.0):
            raise ValueError("boundary attenuation_db must be positive")
        if not 0.0 < self.design_angle_rad < math.pi / 2.0:
            raise ValueError("boundary design_angle_rad must lie in (0, pi/2)")
        if style is WaveBoundaryStyle.MATERIAL_WALL:
            n = np.asarray(self.wall_n_real, np.float64)
            k = np.asarray(self.wall_n_imag, np.float64)
            if (n.size != lane_count or k.size != lane_count
                    or np.any(~np.isfinite(n)) or np.any(n <= 0.0)
                    or np.any(~np.isfinite(k)) or np.any(k < 0.0)):
                raise ValueError("a material wall needs n > 0 and kappa >= 0 for every lane")
            if not self.thickness_m > 0.0:
                raise ValueError("a material wall needs a thickness")


class WaveReceptionPolicy(str, Enum):
    """How a T4 window receives arriving rays (WaveArena::reception_policy)."""

    PER_RAY = "per-ray"
    COHERENCE_CLASSES = "coherence-classes"


NATIVE_WAVE_RECEPTION_POLICY: dict[WaveReceptionPolicy, int] = {
    WaveReceptionPolicy.PER_RAY: 0,
    WaveReceptionPolicy.COHERENCE_CLASSES: 1,
}
WAVE_RECEPTION_TRAILER_MAGIC = 1_380_143_188.0  # 0x52435054, "RCPT"


@dataclass(frozen=True)
class WaveReceptionContract:
    """The terms on which a T4 window receives rays (2026-12-04).

    ``per-ray``: one march and one representative exit per arriving ray.
    ``coherence-classes``: every ray whose source declares a coherence identity
    (a complex source-mode binding) is held until the epoch closes -- the
    pipeline's quiescent frontier, or ``capacity`` held rays.  Rays of one class
    (coherence id, direction, spectral identity, BDPT family) are summed as one
    field from their samples and solved once; the class leaves as rays drawn
    from its field, ``exit_rays_per_contribution`` per held ray for the share of
    exit power that is not geometric, at most ``max_exit_rays``.  Rays with no
    declared coherence identity are one-ray classes and keep the per-ray path.
    """

    policy: WaveReceptionPolicy = WaveReceptionPolicy.PER_RAY
    exit_rays_per_contribution: float = 1.0
    max_exit_rays: int = 4096
    capacity: int = 4096

    def validate(self) -> None:
        WaveReceptionPolicy(self.policy)
        if not (math.isfinite(self.exit_rays_per_contribution)
                and self.exit_rays_per_contribution > 0.0):
            raise ValueError("reception exit_rays_per_contribution must be positive")
        if int(self.max_exit_rays) < 1 or int(self.capacity) < 1:
            raise ValueError("reception max_exit_rays and capacity must be >= 1")

    def trailer(self) -> tuple[float, ...]:
        """The arena payload's RCPT trailer (ray_tracer.cpp wave_reception_trailer)."""
        self.validate()
        return (
            float(NATIVE_WAVE_RECEPTION_POLICY[WaveReceptionPolicy(self.policy)]),
            float(self.exit_rays_per_contribution), float(self.max_exit_rays),
            float(self.capacity), 6.0, WAVE_RECEPTION_TRAILER_MAGIC,
        )


WAVE_SOLID_TRAILER_MAGIC = 1_397_705_796.0  # 0x534F4C44, "SOLD"


def wave_solid_trailer(
    ranges: Sequence[tuple[int, int]], *, painted: bool = False,
) -> tuple[float, ...]:
    """The arena payload's SOLD trailer (ray_tracer.cpp wave_solid_trailer).

    Each range ``(first_triangle, triangle_count)`` names one closed, outward-wound
    solid among the tracer's triangles; its triangles share one material row, whose
    complex index is the solid's.  The arena's obstacle is then those triangles: its
    screens are their chords along the axis, its Keller shadow their silhouette.
    ``painted`` declares a patch on the edge of a larger obstacle (it exits by Keller).
    """
    solids = [(int(start), int(count)) for start, count in ranges]
    if not 1 <= len(solids) <= 8:
        raise ValueError("an arena declares 1 to 8 solids")
    if any(start < 0 or count < 1 for start, count in solids):
        raise ValueError("a solid is a non-empty range of existing triangles")
    return (
        *(float(v) for pair in solids for v in pair),
        1.0 if painted else 0.0, float(len(solids)), float(2 * len(solids) + 4),
        WAVE_SOLID_TRAILER_MAGIC,
    )


WAVE_JOIN_TRAILER_MAGIC = 1_246_710_094.0  # 0x4A4F494E, "JOIN"


@dataclass(frozen=True)
class WaveJoinContract:
    """Painted patches of one obstacle that leave as one field (2026-12-04).

    Every arena that declares the same ``join_id`` closes with the others at the
    quiescent frontier (never at capacity).  Each member deposits its neighbours'
    samples near its window, into its padding as well, so its march sees the light
    beside it.  The join then lays every member's exit field on one plane, centred
    on ``center_m`` projected on the members' exit plane, x axis ``frame_x`` about
    their common axis, and fills the opening around them with the plain rays'
    field: every ray of the join (the members' and the opening's) deposited on that
    plane and carried across the slab, at most ``reach_m`` from the windows
    (tapered to zero over the outer half of that).  The plane then has no border
    but the obstacle's own edges, and the diffracted rays are drawn from its far
    field outside the straight light's forward cone.  Use a reach that covers the
    part of the opening the source lights.

    ``opening=True`` declares the join's opening instead of a member
    (``iris_opening_wave_region``): an arena that holds the rays crossing the open
    part of the obstacle outside every patch, is never marched, and lets them leave
    straight with the members' geometric rays, every straight ray dimmed by the one
    share of the light the diffracted rays carry.  Without it the plain rays are
    not reached, and that share is carried twice (the ledger's
    ``join_overcarried_power``).
    """

    join_id: int
    reach_m: float
    frame_x: tuple[float, float, float] = (1.0, 0.0, 0.0)
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    opening: bool = False

    def validate(self) -> None:
        if int(self.join_id) < 0:
            raise ValueError("a join id is a non-negative integer")
        if not (math.isfinite(self.reach_m) and self.reach_m >= 0.0):
            raise ValueError("a join reach is a non-negative length")
        for value in (*self.frame_x, *self.center_m):
            if not math.isfinite(float(value)):
                raise ValueError("a join frame and centre are finite")

    def trailer(self) -> tuple[float, ...]:
        """The arena payload's JOIN trailer (ray_tracer.cpp wave_join_trailer)."""
        self.validate()
        return (
            float(int(self.join_id)), float(self.reach_m),
            *(float(v) for v in self.frame_x), *(float(v) for v in self.center_m),
            1.0 if self.opening else 0.0, 11.0, WAVE_JOIN_TRAILER_MAGIC,
        )


@dataclass(frozen=True)
class OpticalNodeSpec:
    key: str
    operation: str
    domain: OpticalExecutionDomain
    input_representation: OpticalRepresentation
    output_representation: OpticalRepresentation
    lane_count: int
    polarization_components: int = 2
    directionality: str = "bidirectional"
    persistent_state: bool = False
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.key.strip() or not self.operation.strip():
            raise ValueError("optical graph nodes require non-empty key and operation")
        if self.lane_count not in SUPPORTED_LANE_COUNTS:
            raise ValueError(
                f"unsupported optical lane count {self.lane_count}; "
                f"expected {SUPPORTED_LANE_COUNTS}"
            )
        if self.polarization_components not in (1, 2):
            raise ValueError("optical nodes support one or two field components")
        if self.directionality not in {"forward", "backward", "bidirectional"}:
            raise ValueError("unsupported optical node directionality")
        if (
            self.domain is OpticalExecutionDomain.T4_WAVE_ARENA
            and not self.persistent_state
        ):
            raise ValueError("T4 wave nodes require persistent state")
        if (
            self.output_representation is OpticalRepresentation.TRANSVERSE_FIELD
            and self.polarization_components != 2
        ):
            raise ValueError("transverse field nodes require two components")
        if "refresh_rate_hz" in self.parameters:
            refresh_rate = float(self.parameters["refresh_rate_hz"])
            if not np.isfinite(refresh_rate) or refresh_rate <= 0.0:
                raise ValueError("optical component refresh rate must be positive")


@dataclass(frozen=True)
class OpticalLinkSpec:
    src_key: str
    dst_key: str
    semantic_role: str = "optical-transport"
    adapter: str = ""
    parameters: Mapping[str, Any] = field(default_factory=dict)
    product: OpticalScatteringProductSpec | None = None

    def resolved_product(self) -> OpticalScatteringProductSpec:
        if self.product is not None:
            self.product.validate()
            return self.product
        role = self.semantic_role.strip() or "optical-transport"
        kind = OpticalProductKind.TRANSPORT
        for candidate in OpticalProductKind:
            if candidate.value in role:
                kind = candidate
                break
        return OpticalScatteringProductSpec(
            key=f"{self.src_key}:{role}:{self.dst_key}",
            kind=kind,
        )


@dataclass(frozen=True)
class OpticalScheduleRegion:
    """One all-edge strongly connected region in the physical graph."""

    region_id: int
    node_keys: tuple[str, ...]
    cyclic: bool
    minimum_internal_group_delay_s: float
    has_positive_delay_edge: bool
    contains_zero_delay_cycle: bool
    contains_branch: bool
    contains_join: bool


@dataclass(frozen=True)
class CompiledOpticalSchedule:
    """Cold branch/timing plan consumed by specialized optical executors."""

    regions: tuple[OpticalScheduleRegion, ...]
    region_order: tuple[int, ...]
    outgoing_link_indices: Mapping[str, tuple[int, ...]]
    incoming_link_indices: Mapping[str, tuple[int, ...]]
    branch_node_keys: tuple[str, ...]
    join_node_keys: tuple[str, ...]
    cyclic_region_ids: tuple[int, ...]
    zero_delay_cycle_region_ids: tuple[int, ...]
    requires_branch_frontier: bool
    requires_cycle_solver: bool
    requires_timed_worklist: bool
    has_timestamped_edges: bool
    maximum_fanout: int
    receptions: tuple[CompiledOpticalReception, ...] = ()
    clock_policy: str = "lcm-commensurate-event-timestamp-otherwise"
    component_rates_hz: tuple[float, ...] = ()
    clock_rate_hz: float | None = None

    def contract(self) -> dict[str, Any]:
        return {
            "regions": [{
                "region_id": region.region_id,
                "node_keys": list(region.node_keys),
                "cyclic": region.cyclic,
                "minimum_internal_group_delay_s":
                    region.minimum_internal_group_delay_s,
                "has_positive_delay_edge": region.has_positive_delay_edge,
                "contains_zero_delay_cycle": region.contains_zero_delay_cycle,
                "contains_branch": region.contains_branch,
                "contains_join": region.contains_join,
            } for region in self.regions],
            "region_order": list(self.region_order),
            "branch_node_keys": list(self.branch_node_keys),
            "join_node_keys": list(self.join_node_keys),
            "cyclic_region_ids": list(self.cyclic_region_ids),
            "zero_delay_cycle_region_ids":
                list(self.zero_delay_cycle_region_ids),
            "requires_branch_frontier": self.requires_branch_frontier,
            "requires_cycle_solver": self.requires_cycle_solver,
            "requires_timed_worklist": self.requires_timed_worklist,
            "has_timestamped_edges": self.has_timestamped_edges,
            "maximum_fanout": self.maximum_fanout,
            "receptions": [
                reception.contract() for reception in self.receptions
            ],
            "clock_policy": self.clock_policy,
            "component_rates_hz": list(self.component_rates_hz),
            "clock_rate_hz": self.clock_rate_hz,
        }


@dataclass(frozen=True)
class OpticalTransportGraphSpec:
    nodes: tuple[OpticalNodeSpec, ...]
    links: tuple[OpticalLinkSpec, ...]
    entry_keys: tuple[str, ...]
    product_keys: tuple[str, ...]
    schema: str = OPTICAL_GRAPH_SCHEMA

    def validate(self) -> None:
        if self.schema != OPTICAL_GRAPH_SCHEMA:
            raise ValueError(f"unsupported optical graph schema {self.schema!r}")
        by_key: dict[str, OpticalNodeSpec] = {}
        for node in self.nodes:
            node.validate()
            if node.key in by_key:
                raise ValueError(f"duplicate optical node {node.key!r}")
            by_key[node.key] = node
        for key in self.entry_keys + self.product_keys:
            if key not in by_key:
                raise ValueError(f"optical graph references unknown endpoint {key!r}")
        product_keys_by_source: dict[str, set[str]] = {}
        for link in self.links:
            if link.src_key not in by_key or link.dst_key not in by_key:
                raise ValueError("optical link references an unknown node")
            product = link.resolved_product()
            source_products = product_keys_by_source.setdefault(link.src_key, set())
            if product.key in source_products:
                raise ValueError(
                    f"duplicate scattering product {product.key!r} "
                    f"from optical node {link.src_key!r}"
                )
            source_products.add(product.key)
            src = by_key[link.src_key]
            dst = by_key[link.dst_key]
            if src.lane_count != dst.lane_count:
                raise ValueError(
                    "lane-count changes require an explicit rechannel module"
                )
            if src.output_representation != dst.input_representation:
                if not link.adapter:
                    raise ValueError(
                        f"{src.key}->{dst.key} changes "
                        f"{src.output_representation.value} to "
                        f"{dst.input_representation.value} without an adapter"
                    )


@dataclass
class CompiledOpticalTransportGraph:
    """Cold-compiled topology plus pipeline-owned runtime artifacts."""

    spec: OpticalTransportGraphSpec
    topology_solver: Any
    t2_payloads: dict[str, np.ndarray]
    t4_descriptors: dict[str, dict[str, Any]]
    operator_state_block: dict[str, Any]
    field_interfaces: dict[tuple[str, str], RigidFieldInterface]
    schedule: CompiledOpticalSchedule

    def contract(self) -> dict[str, Any]:
        stats = self.topology_solver.graph_stats()
        return {
            "schema": self.spec.schema,
            "graph_engine": "GraphSolver",
            "execution": "compiled-not-hot-interpreted",
            "complex_operator_contract": canonical_operator_contract(),
            "operator_state_block": {
                "schema": self.operator_state_block["schema"],
                "basis_count": int(self.operator_state_block["bases"].shape[0]),
                "operator_count": int(
                    self.operator_state_block["operators"].shape[0]
                ),
                "source_mode_count": int(
                    self.operator_state_block["source_modes"].shape[0]
                ),
                "basis_stride_bytes": int(
                    self.operator_state_block["basis_stride_bytes"]
                ),
                "operator_stride_bytes": int(
                    self.operator_state_block["operator_stride_bytes"]
                ),
                "source_mode_stride_bytes": int(
                    self.operator_state_block["source_mode_stride_bytes"]
                ),
                "ownership": "compiled-graph-persistent",
            },
            "entry_keys": list(self.spec.entry_keys),
            "product_keys": list(self.spec.product_keys),
            "nodes": [{
                "key": node.key,
                "operation": node.operation,
                "domain": node.domain.value,
                "input": node.input_representation.value,
                "output": node.output_representation.value,
                "lane_count": node.lane_count,
                "polarization_components": node.polarization_components,
                "directionality": node.directionality,
                "persistent_state": node.persistent_state,
                "parameters": dict(node.parameters),
            } for node in self.spec.nodes],
            "links": [{
                "src": link.src_key,
                "dst": link.dst_key,
                "semantic_role": link.semantic_role,
                "adapter": link.adapter,
                "parameters": dict(link.parameters),
                "product": link.resolved_product().contract(),
            } for link in self.spec.links],
            "t2_payload_keys": sorted(self.t2_payloads),
            "t4_descriptor_keys": sorted(self.t4_descriptors),
            "field_interface_keys": [
                f"{src}->{dst}" for src, dst in sorted(self.field_interfaces)
            ],
            "graph_stats": dict(stats),
            "schedule": self.schedule.contract(),
        }


@dataclass(frozen=True)
class InstalledWaveArena:
    """One graph-declared T4 arena registered with the native pipeline."""

    node_key: str
    context_id: int
    propagation: str
    center_m: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius_m: float
    longitudinal_step_m: float
    longitudinal_steps: int
    aperture_material: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class InstalledWaveLink:
    """A native full-field edge between compatible persistent T4 ports."""

    src_node_key: str
    dst_node_key: str
    src_context_id: int
    dst_context_id: int
    interface: str = "aligned-direct"
    coordinate_map: int = -1


@dataclass
class InstalledOpticalTransportGraph:
    """Cold installation receipt and payload-lifetime owner.

    The native scale-context ABI currently borrows payload memory.  Keeping the
    axis payload arrays here makes their lifetime visibly identical to the
    installation lifetime instead of relying on an incidental local variable.
    """

    compiled: CompiledOpticalTransportGraph
    wave_arenas: tuple[InstalledWaveArena, ...]
    wave_links: tuple[InstalledWaveLink, ...]
    borrowed_payloads: tuple[np.ndarray, ...]
    exact_t2_registration: str

    def contract(self) -> dict[str, Any]:
        return {
            "schema": self.compiled.spec.schema,
            "exact_t2_registration": self.exact_t2_registration,
            "wave_arenas": [
                {
                    "node_key": arena.node_key,
                    "context_id": arena.context_id,
                    "propagation": arena.propagation,
                    "center_m": list(arena.center_m),
                    "axis": list(arena.axis),
                    "radius_m": arena.radius_m,
                    "boundary_geometry": "oriented-plane-to-plane-patch",
                    "transverse_half_extent_m": arena.radius_m,
                    "longitudinal_extent_m": (
                        arena.longitudinal_step_m * arena.longitudinal_steps
                    ),
                    "longitudinal_step_m": arena.longitudinal_step_m,
                    "longitudinal_steps": arena.longitudinal_steps,
                    "aperture_material": (
                        dict(arena.aperture_material)
                        if arena.aperture_material is not None else None
                    ),
                }
                for arena in self.wave_arenas
            ],
            "wave_links": [
                {
                    "src_node_key": link.src_node_key,
                    "dst_node_key": link.dst_node_key,
                    "src_context_id": link.src_context_id,
                    "dst_context_id": link.dst_context_id,
                    "transfer": "persistent-full-field",
                    "interface": link.interface,
                    "coordinate_map": link.coordinate_map,
                    "resampling": (
                        "forbidden" if link.coordinate_map < 0
                        else "none-exact-signed-permutation"
                    ),
                }
                for link in self.wave_links
            ],
            "transition_telemetry": {
                "source": "native-wave-arena-stats",
                "available_after_pipeline_start": True,
                "field_texture_source": "persistent-t4-state-display-resolve",
                "field_texture_opt_in": True,
                "entry_adapter": "unit-l2-gaussian-with-transverse-phase",
                "exit_adapter": "power-preserving-first-moment-ray",
            },
        }


def wave_context_nodes(
    key: str,
    lane_count: int,
    *,
    propagation: WavePropagationStyle = WavePropagationStyle.ANGULAR_SPECTRUM_FFT,
    boundary: WaveBoundaryStyle = WaveBoundaryStyle.PADDED_ABSORBING,
    periodic_explicit: bool = False,
    boundary_contract: WaveBoundaryContract | None = None,
    reception_contract: WaveReceptionContract | None = None,
    center_m: Sequence[float] | None = None,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    radius_m: float | None = None,
    longitudinal_step_m: float | None = None,
    longitudinal_steps: int | None = None,
    medium_n_real: float = 1.0,
    medium_n_imag: float = 0.0,
    medium_n_by_lane: Sequence[float] | None = None,
    medium_n_imag_by_lane: Sequence[float] | None = None,
    aperture_material: Any | None = None,
    aperture_center_m: Sequence[float] | None = None,
    aperture_frame_x: Sequence[float] | None = None,
    aperture_solids: Sequence[tuple[int, int]] | None = None,
    aperture_solids_painted: bool = False,
    parametric_lens_element: Mapping[str, Any] | None = None,
) -> tuple[tuple[OpticalNodeSpec, ...], tuple[OpticalLinkSpec, ...]]:
    """Return explicit complex-ray→field→complex-ray T4 boundary modules.

    ``aperture_solids``: triangle ranges of the tracer's own scene that are this
    arena's obstacle (``wave_solid_trailer``); they replace the analytic pattern.
    """

    if boundary is WaveBoundaryStyle.PERIODIC and not periodic_explicit:
        raise ValueError("periodic FFT boundaries must be explicitly authored")
    contract = boundary_contract or WaveBoundaryContract()
    contract.validate(boundary, lane_count)
    reception = reception_contract or WaveReceptionContract()
    reception.validate()
    prefix = str(key)
    entry = OpticalNodeSpec(
        key=f"{prefix}.entry",
        operation="complex-ray-to-transverse-field",
        domain=OpticalExecutionDomain.PIPELINE_PORT,
        input_representation=OpticalRepresentation.COMPLEX_RAY,
        output_representation=OpticalRepresentation.TRANSVERSE_FIELD,
        lane_count=lane_count,
        polarization_components=2,
    )
    physical: dict[str, Any] = {}
    if center_m is not None:
        center = np.asarray(center_m, np.float64).reshape(-1)
        if center.size != 3 or not np.all(np.isfinite(center)):
            raise ValueError("wave arena center_m must contain three finite values")
        physical["center_m"] = tuple(float(v) for v in center)
    direction = np.asarray(axis, np.float64).reshape(-1)
    if direction.size != 3 or not np.all(np.isfinite(direction)):
        raise ValueError("wave arena axis must contain three finite values")
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-12:
        raise ValueError("wave arena axis must be non-zero")
    physical["axis"] = tuple(float(v) for v in direction / norm)
    if radius_m is not None:
        if not np.isfinite(radius_m) or radius_m <= 0.0:
            raise ValueError("wave arena radius_m must be positive")
        physical["radius_m"] = float(radius_m)
    if longitudinal_step_m is not None:
        if not np.isfinite(longitudinal_step_m) or longitudinal_step_m <= 0.0:
            raise ValueError("wave arena longitudinal_step_m must be positive")
        physical["longitudinal_step_m"] = float(longitudinal_step_m)
    if longitudinal_steps is not None:
        if int(longitudinal_steps) <= 0:
            raise ValueError("wave arena longitudinal_steps must be positive")
        physical["longitudinal_steps"] = int(longitudinal_steps)
    if not np.isfinite(medium_n_real) or medium_n_real <= 0.0:
        raise ValueError("wave arena medium_n_real must be positive")
    if not np.isfinite(medium_n_imag) or medium_n_imag < 0.0:
        raise ValueError("wave arena medium_n_imag must be non-negative")
    if medium_n_by_lane is not None:
        lane_indices = np.asarray(medium_n_by_lane, np.float64).reshape(-1)
        if (
            lane_indices.size != lane_count
            or np.any(~np.isfinite(lane_indices))
            or np.any(lane_indices <= 0.0)
        ):
            raise ValueError(
                "wave arena medium_n_by_lane must match exact positive lanes"
            )
        physical["medium_n_by_lane"] = tuple(
            float(value) for value in lane_indices
        )
    if medium_n_imag_by_lane is not None:
        if medium_n_by_lane is None:
            raise ValueError("per-lane extinction requires per-lane real indices")
        lane_extinction = np.asarray(medium_n_imag_by_lane, np.float64).reshape(-1)
        if (lane_extinction.size != lane_count
            or np.any(~np.isfinite(lane_extinction))
            or np.any(lane_extinction < 0.0)):
            raise ValueError("wave arena extinction must match nonnegative lanes")
        physical["medium_n_imag_by_lane"] = tuple(float(v) for v in lane_extinction)
    if aperture_material is not None:
        graph_parameters = getattr(aperture_material, "graph_parameters", None)
        wave_payload = getattr(aperture_material, "wave_payload", None)
        if not callable(graph_parameters) or not callable(wave_payload):
            raise TypeError(
                "aperture_material must implement the live physical-aperture contract"
            )
        aperture_contract = dict(graph_parameters())
        painted = None
        if aperture_center_m is not None and center_m is not None:
            offset = (np.asarray(aperture_center_m, np.float64).reshape(-1)
                      - np.asarray(center_m, np.float64).reshape(-1))
            if offset.size != 3 or not np.all(np.isfinite(offset)):
                raise ValueError("aperture centre must contain three finite values")
            # Same 1 um tolerance that matches a region to its stop plane: below it the
            # aperture is centred in its region, and the payload stays version 1.
            if float(np.linalg.norm(offset)) > 1e-6:
                painted = np.asarray(aperture_center_m, np.float64).reshape(-1)
        if painted is not None:
            # A patch painted on the edge of a larger aperture: the patch must lie
            # inside the aperture's material assembly, which it does not contain.
            transverse = offset - np.dot(offset, direction / norm) * (direction / norm)
            if radius_m is not None and (
                float(np.linalg.norm(transverse)) + float(radius_m)
                > float(aperture_contract["assembly_radius_m"])
            ):
                raise ValueError("painted wave patch reaches outside the aperture assembly")
            aperture_contract["painted_center_m"] = tuple(float(v) for v in painted)
            if aperture_frame_x is not None:
                # The patch's transverse x axis along the edge it is painted on
                # (payload version 3): that edge then lies on the march grid.
                aperture_contract["painted_frame_x"] = tuple(
                    float(v) for v in np.asarray(aperture_frame_x, np.float64).reshape(-1))
        elif aperture_frame_x is not None:
            raise ValueError("a declared aperture frame needs a painted patch")
        elif radius_m is not None and (
            float(aperture_contract["assembly_radius_m"]) > float(radius_m)
        ):
            raise ValueError("physical aperture assembly does not fit in wave arena")
        if (
            longitudinal_step_m is not None
            and longitudinal_steps is not None
            and float(aperture_contract["thickness_m"])
            > float(longitudinal_step_m)*int(longitudinal_steps)
        ):
            raise ValueError(
                "physical aperture thickness does not fit in wave arena"
            )
        physical["aperture_material"] = aperture_contract
        physical["aperture_payload"] = tuple(
            float(value) for value in (
                wave_payload(direction / norm) if painted is None
                else wave_payload(direction / norm, center_m=painted)
                if aperture_frame_x is None
                else wave_payload(direction / norm, center_m=painted,
                                  frame_x=aperture_frame_x))
        )
    if aperture_solids is not None:
        wave_solid_trailer(aperture_solids, painted=aperture_solids_painted)
        physical["solid_contract"] = {
            "ranges": tuple((int(a), int(b)) for a, b in aperture_solids),
            "painted": bool(aperture_solids_painted),
        }
    elif aperture_solids_painted:
        raise ValueError("a painted solid needs declared solids")
    if parametric_lens_element is not None:
        physical["parametric_lens_element"] = dict(parametric_lens_element)

    arena = OpticalNodeSpec(
        key=f"{prefix}.arena",
        operation="wave-propagation",
        domain=OpticalExecutionDomain.T4_WAVE_ARENA,
        input_representation=OpticalRepresentation.TRANSVERSE_FIELD,
        output_representation=OpticalRepresentation.TRANSVERSE_FIELD,
        lane_count=lane_count,
        polarization_components=2,
        persistent_state=True,
        parameters={
            "propagation": propagation.value,
            "boundary": boundary.value,
            "boundary_contract": dataclasses.asdict(contract),
            "reception_contract": {
                **dataclasses.asdict(reception),
                "policy": WaveReceptionPolicy(reception.policy).value,
            },
            "state_layout": "solid-contiguous-state-block",
            "allocation": "cold-only",
            "medium_n_real": float(medium_n_real),
            "medium_n_imag": float(medium_n_imag),
            **physical,
        },
    )
    exit_node = OpticalNodeSpec(
        key=f"{prefix}.exit",
        operation="transverse-field-to-complex-ray",
        domain=OpticalExecutionDomain.PIPELINE_PORT,
        input_representation=OpticalRepresentation.TRANSVERSE_FIELD,
        output_representation=OpticalRepresentation.COMPLEX_RAY,
        lane_count=lane_count,
        polarization_components=2,
    )
    return (
        (entry, arena, exit_node),
        (
            OpticalLinkSpec(entry.key, arena.key, "wave-arena-entry"),
            OpticalLinkSpec(arena.key, exit_node.key, "wave-arena-exit"),
        ),
    )


def install_optical_graph(
    tracer: Any,
    compiled: CompiledOpticalTransportGraph,
    *,
    exact_t2_registered: bool,
    clear_existing_scale_contexts: bool = True,
) -> InstalledOpticalTransportGraph:
    """Install graph-declared arenas through the existing native T4 ABI.

    This does not register a second lens transform.  The fused T2 payload must
    already have been installed by the authoritative camera builder, and the
    caller must explicitly attest to that fact.

    The native implementation owns an exact-lane, padded, bidirectional
    two-component angular-spectrum arena. Unsupported propagation styles are
    rejected rather than silently substituted.
    """

    if compiled.t2_payloads and not exact_t2_registered:
        raise RuntimeError(
            "compiled graph contains exact T2 artifacts but the camera builder "
            "did not confirm their native registration"
        )
    wave_keys = {
        node.key for node in compiled.spec.nodes
        if node.domain is OpticalExecutionDomain.T4_WAVE_ARENA
    }
    cyclic_wave_regions = [
        region.region_id for region in compiled.schedule.regions
        if region.cyclic and any(key in wave_keys for key in region.node_keys)
    ]
    if cyclic_wave_regions:
        raise RuntimeError(
            "native T4 delayed/resonant cycle execution is not installed yet; "
            f"cyclic regions={cyclic_wave_regions}"
        )
    wave_incoming = {key: 0 for key in wave_keys}
    for link in compiled.spec.links:
        if link.src_key in wave_keys and link.dst_key in wave_keys:
            wave_incoming[link.dst_key] += 1
    wave_joins = [
        key for key, count in wave_incoming.items() if count > 1
    ]
    if wave_joins:
        raise RuntimeError(
            "native T4 coherent fan-in accumulation is not installed yet; "
            f"join nodes={wave_joins}"
        )
    add_context = getattr(tracer, "add_scale_context", None)
    clear_contexts = getattr(tracer, "clear_scale_contexts", None)
    if not callable(add_context):
        raise TypeError("tracer does not expose the native scale-context API")
    if clear_existing_scale_contexts:
        if not callable(clear_contexts):
            raise TypeError("tracer cannot clear pre-graph scale contexts")
        clear_contexts()

    installed: list[InstalledWaveArena] = []
    payloads: list[np.ndarray] = []
    for node in compiled.spec.nodes:
        if node.domain is not OpticalExecutionDomain.T4_WAVE_ARENA:
            continue
        descriptor = compiled.t4_descriptors[node.key]
        propagation = str(descriptor.get("propagation", ""))
        if propagation != WavePropagationStyle.ANGULAR_SPECTRUM_FFT.value:
            raise RuntimeError(
                f"T4 node {node.key!r} requests {propagation!r}, but the live "
                "native backend implements only 'angular-spectrum-fft'; "
                "refusing a scientifically false backend substitution"
            )
        missing = [
            key for key in (
                "center_m", "radius_m", "longitudinal_step_m",
                "longitudinal_steps",
            )
            if key not in descriptor
        ]
        if missing:
            raise ValueError(
                f"T4 node {node.key!r} is not physically installable; "
                f"missing {missing}"
            )
        center = np.asarray(descriptor["center_m"], np.float64).reshape(-1)
        axis = np.asarray(descriptor.get("axis", (0.0, 0.0, 1.0)), np.float64)
        axis = axis.reshape(-1)
        if center.size != 3 or axis.size != 3:
            raise ValueError(f"T4 node {node.key!r} has invalid placement")
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm <= 1.0e-12:
            raise ValueError(f"T4 node {node.key!r} has a zero propagation axis")
        axis = axis / axis_norm
        # Native WaveArena reads its propagation axis from payload[3:6].
        if "aperture_payload" in descriptor:
            payload = np.ascontiguousarray(
                descriptor["aperture_payload"], np.float64
            )
            if "medium_n_by_lane" in descriptor:
                # APTR retains its 19-value prefix. Its optional tail carries
                # the same lane indices that a WAVE-only payload would carry.
                lane_indices = np.asarray(
                    descriptor["medium_n_by_lane"], np.float64
                ).reshape(-1)
                payload = np.ascontiguousarray(
                    [*payload, float(len(lane_indices)), *lane_indices],
                    np.float64,
                )
        elif "medium_n_by_lane" in descriptor:
            lane_indices = np.asarray(
                descriptor["medium_n_by_lane"], np.float64
            ).reshape(-1)
            payload = np.ascontiguousarray([
                0.0, 0.0, 0.0, axis[0], axis[1], axis[2],
                57_415_645.0, 1.0, float(len(lane_indices)),
                *lane_indices,
            ], np.float64)
        else:
            payload = np.ascontiguousarray(
                [0.0, 0.0, 0.0, axis[0], axis[1], axis[2]],
                np.float64,
            )
        if "medium_n_imag_by_lane" in descriptor:
            payload = np.ascontiguousarray([
                *payload, *descriptor["medium_n_imag_by_lane"],
            ], np.float64)
        style = WaveBoundaryStyle(descriptor.get(
            "boundary", WaveBoundaryStyle.PADDED_ABSORBING.value))
        contract = WaveBoundaryContract(**{
            key: tuple(value) if isinstance(value, list) else value
            for key, value in dict(descriptor.get("boundary_contract", {})).items()
        })
        reception = WaveReceptionContract(**dict(
            descriptor.get("reception_contract", {})))
        solids = descriptor.get("solid_contract")
        payload = np.ascontiguousarray(
            [*payload, *contract.trailer(style, node.lane_count),
             *reception.trailer(),
             *(wave_solid_trailer(solids["ranges"], painted=solids["painted"])
               if solids else ())], np.float64
        )
        payloads.append(payload)
        context_id = int(add_context(
            pos=np.ascontiguousarray(center, np.float64),
            radius=float(descriptor["radius_m"]),
            scale_type=1,  # RT_SCALE_WAVE
            dt_m=float(descriptor["longitudinal_step_m"]),
            n_substeps=int(descriptor["longitudinal_steps"]),
            n_real=float(descriptor.get("medium_n_real", 1.0)),
            n_imag=float(descriptor.get("medium_n_imag", 0.0)),
            context_kind=1,  # SCALE_CONTEXT_KIND_WAVE_HELMHOLTZ
            payload=payload,
        ))
        installed.append(InstalledWaveArena(
            node_key=node.key,
            context_id=context_id,
            propagation=propagation,
            center_m=tuple(float(v) for v in center),
            axis=tuple(float(v) for v in axis),
            radius_m=float(descriptor["radius_m"]),
            longitudinal_step_m=float(descriptor["longitudinal_step_m"]),
            longitudinal_steps=int(descriptor["longitudinal_steps"]),
            aperture_material=(
                dict(descriptor["aperture_material"])
                if "aperture_material" in descriptor else None
            ),
        ))
    installed_by_node = {arena.node_key: arena for arena in installed}
    native_links: list[InstalledWaveLink] = []
    add_wave_link = getattr(tracer, "add_wave_context_link", None)
    add_wave_interface_link = getattr(
        tracer, "add_wave_context_interface_link", None
    )
    nodes_by_key = {node.key: node for node in compiled.spec.nodes}
    for link in compiled.spec.links:
        src = nodes_by_key[link.src_key]
        dst = nodes_by_key[link.dst_key]
        if (
            src.domain is not OpticalExecutionDomain.T4_WAVE_ARENA
            or dst.domain is not OpticalExecutionDomain.T4_WAVE_ARENA
        ):
            continue
        src_arena = installed_by_node[src.key]
        dst_arena = installed_by_node[dst.key]
        interface = compiled.field_interfaces.get((src.key, dst.key))
        if interface is None:
            if not callable(add_wave_link):
                raise TypeError(
                    "tracer does not expose native persistent wave-context links"
                )
            add_wave_link(src_arena.context_id, dst_arena.context_id)
            interface_name = "aligned-direct"
            coordinate_map = -1
        else:
            if not callable(add_wave_interface_link):
                raise TypeError(
                    "tracer does not expose native rigid field-interface links"
                )
            add_wave_interface_link(
                src_arena.context_id,
                dst_arena.context_id,
                int(interface.coordinate_map),
                np.ascontiguousarray(interface.jones.real, np.float32),
                np.ascontiguousarray(interface.jones.imag, np.float32),
            )
            interface_name = interface.interaction
            coordinate_map = int(interface.coordinate_map)
        native_links.append(InstalledWaveLink(
            src_node_key=src.key,
            dst_node_key=dst.key,
            src_context_id=src_arena.context_id,
            dst_context_id=dst_arena.context_id,
            interface=interface_name,
            coordinate_map=coordinate_map,
        ))
    return InstalledOpticalTransportGraph(
        compiled=compiled,
        wave_arenas=tuple(installed),
        wave_links=tuple(native_links),
        borrowed_payloads=tuple(payloads),
        exact_t2_registration=(
            "camera-builder-confirmed" if compiled.t2_payloads else "not-required"
        ),
    )


def _compile_optical_schedule(
    spec: OpticalTransportGraphSpec,
) -> CompiledOpticalSchedule:
    """Compile all-edge SCC and fan-out metadata without interpreting nodes.

    Signal ``GraphSolver`` continues to validate the complex network surface
    and may use an LCM-derived clock for commensurate component-rate bands.
    This optical schedule remains separate because carrier OPL and arbitrary
    event timestamps must not be quantized onto any finite global tick clock.
    """

    node_keys = [node.key for node in spec.nodes]
    node_index = {key: index for index, key in enumerate(node_keys)}
    outgoing: dict[str, list[int]] = {key: [] for key in node_keys}
    incoming: dict[str, list[int]] = {key: [] for key in node_keys}
    adjacency: list[list[int]] = [[] for _ in node_keys]
    for link_index, link in enumerate(spec.links):
        outgoing[link.src_key].append(link_index)
        incoming[link.dst_key].append(link_index)
        adjacency[node_index[link.src_key]].append(node_index[link.dst_key])

    next_index = 0
    indices = [-1] * len(node_keys)
    low = [-1] * len(node_keys)
    stack: list[int] = []
    on_stack = [False] * len(node_keys)
    components: list[list[int]] = []

    def visit(vertex: int) -> None:
        nonlocal next_index
        indices[vertex] = low[vertex] = next_index
        next_index += 1
        stack.append(vertex)
        on_stack[vertex] = True
        for destination in adjacency[vertex]:
            if indices[destination] < 0:
                visit(destination)
                low[vertex] = min(low[vertex], low[destination])
            elif on_stack[destination]:
                low[vertex] = min(low[vertex], indices[destination])
        if low[vertex] != indices[vertex]:
            return
        component: list[int] = []
        while True:
            member = stack.pop()
            on_stack[member] = False
            component.append(member)
            if member == vertex:
                break
        components.append(sorted(component))

    for index in range(len(node_keys)):
        if indices[index] < 0:
            visit(index)

    component_by_node: dict[int, int] = {}
    for component_id, component in enumerate(components):
        for index in component:
            component_by_node[index] = component_id

    component_edges: dict[int, set[int]] = {
        component_id: set() for component_id in range(len(components))
    }
    indegree = [0] * len(components)
    for link in spec.links:
        source = component_by_node[node_index[link.src_key]]
        destination = component_by_node[node_index[link.dst_key]]
        if source == destination or destination in component_edges[source]:
            continue
        component_edges[source].add(destination)
        indegree[destination] += 1
    ready = sorted(index for index, degree in enumerate(indegree) if degree == 0)
    component_order: list[int] = []
    while ready:
        component_id = ready.pop(0)
        component_order.append(component_id)
        for destination in sorted(component_edges[component_id]):
            indegree[destination] -= 1
            if indegree[destination] == 0:
                ready.append(destination)
                ready.sort()
    if len(component_order) != len(components):
        raise RuntimeError("optical SCC condensation unexpectedly contains a cycle")

    regions: list[OpticalScheduleRegion] = []
    for component_id, component in enumerate(components):
        keys = tuple(node_keys[index] for index in component)
        key_set = set(keys)
        self_loop = any(
            link.src_key == link.dst_key and link.src_key in key_set
            for link in spec.links
        )
        internal_links = [
            link for link in spec.links
            if link.src_key in key_set and link.dst_key in key_set
        ]
        delays = [
            link.resolved_product().timing.group_delay_s
            for link in internal_links
        ]
        zero_delay_adjacency = {key: [] for key in keys}
        for link, delay in zip(internal_links, delays):
            if delay == 0.0:
                zero_delay_adjacency[link.src_key].append(link.dst_key)
        zero_visit = {key: 0 for key in keys}

        def zero_delay_cycle(key: str) -> bool:
            state = zero_visit[key]
            if state == 1:
                return True
            if state == 2:
                return False
            zero_visit[key] = 1
            for destination in zero_delay_adjacency[key]:
                if zero_delay_cycle(destination):
                    return True
            zero_visit[key] = 2
            return False

        has_zero_delay_cycle = any(
            zero_delay_cycle(key) for key in keys if zero_visit[key] == 0
        )
        regions.append(OpticalScheduleRegion(
            region_id=component_id,
            node_keys=keys,
            cyclic=len(component) > 1 or self_loop,
            minimum_internal_group_delay_s=min(delays, default=0.0),
            has_positive_delay_edge=any(delay > 0.0 for delay in delays),
            contains_zero_delay_cycle=has_zero_delay_cycle,
            contains_branch=any(len(outgoing[key]) > 1 for key in keys),
            contains_join=any(len(incoming[key]) > 1 for key in keys),
        ))

    branch_keys = tuple(key for key in node_keys if len(outgoing[key]) > 1)
    join_keys = tuple(key for key in node_keys if len(incoming[key]) > 1)
    cyclic_ids = tuple(region.region_id for region in regions if region.cyclic)
    zero_delay_cycle_ids = tuple(
        region.region_id for region in regions
        if region.contains_zero_delay_cycle
    )
    has_delay = any(
        link.resolved_product().timing.group_delay_s > 0.0
        for link in spec.links
    )
    has_delayed_cycle = any(
        region.cyclic and region.has_positive_delay_edge
        for region in regions
    )
    component_rates = tuple(sorted({
        float(node.parameters["refresh_rate_hz"])
        for node in spec.nodes
        if float(node.parameters.get("refresh_rate_hz", 0.0)) > 0.0
    }))
    clock_rate = commensurate_refresh_rate_hz(component_rates)
    receptions: list[CompiledOpticalReception] = []
    for pool_id, key in enumerate(join_keys):
        link_indices = tuple(incoming[key])
        products = tuple(
            spec.links[index].resolved_product() for index in link_indices
        )
        policies = {
            (product.coherent, product.deterministic) for product in products
        }
        if policies != {(True, True)}:
            raise ValueError(
                f"optical join {key!r} mixes unsupported coherence or "
                "stochastic policies"
            )
        destination = spec.nodes[node_index[key]]
        receptions.append(CompiledOpticalReception(
            pool_id=pool_id,
            destination_node=key,
            destination_port=str(
                destination.parameters.get("reception_port", "input")
            ),
            predecessors=tuple(
                OpticalPredecessorDeclaration(
                    slot=slot,
                    product_id=link_index,
                    product_key=product.key,
                )
                for slot, (link_index, product) in enumerate(
                    zip(link_indices, products)
                )
            ),
            lane_count=destination.lane_count,
            representation=destination.input_representation.value,
            grid_id=int(destination.parameters.get("grid_id", 0)),
            capacity=int(destination.parameters.get("reception_capacity", 64)),
        ))
    return CompiledOpticalSchedule(
        regions=tuple(regions),
        region_order=tuple(component_order),
        outgoing_link_indices={
            key: tuple(indices) for key, indices in outgoing.items()
        },
        incoming_link_indices={
            key: tuple(indices) for key, indices in incoming.items()
        },
        branch_node_keys=branch_keys,
        join_node_keys=join_keys,
        cyclic_region_ids=cyclic_ids,
        zero_delay_cycle_region_ids=zero_delay_cycle_ids,
        requires_branch_frontier=bool(branch_keys or join_keys),
        requires_cycle_solver=bool(cyclic_ids),
        requires_timed_worklist=has_delayed_cycle,
        has_timestamped_edges=has_delay,
        maximum_fanout=max((len(value) for value in outgoing.values()), default=0),
        receptions=tuple(receptions),
        component_rates_hz=component_rates,
        clock_rate_hz=clock_rate,
    )


def compile_optical_graph(
    spec: OpticalTransportGraphSpec,
    *,
    t2_payloads: Mapping[str, np.ndarray] | None = None,
    field_interfaces: Mapping[
        tuple[str, str], RigidFieldInterface
    ] | None = None,
) -> CompiledOpticalTransportGraph:
    """Validate with GraphSolver and lower nodes to T2/T4 artifacts."""

    spec.validate()
    schedule = _compile_optical_schedule(spec)
    from graph_solver import GraphSolver, NetworkClock, TensorEdge, TensorNode

    graph_nodes = [
        TensorNode(
            key=node.key,
            layer="master" if node.key in spec.product_keys else node.domain.value,
            transform=None,
            natural_rate_hz=float(node.parameters.get("refresh_rate_hz", 0.0)),
            subscription_ports=("optical_contract",),
            subscription_contracts={"optical_contract": {
                "operation": node.operation,
                "domain": node.domain.value,
                "input_representation": node.input_representation.value,
                "output_representation": node.output_representation.value,
                "lane_count": node.lane_count,
                "persistent_state": node.persistent_state,
            }},
        )
        for node in spec.nodes
    ]
    graph_edges = [
        TensorEdge(
            src_key=link.src_key,
            dst_key=link.dst_key,
            weight=1.0 + 0.0j,
            semantic_role=link.semantic_role,
            contract_key=OPTICAL_GRAPH_SCHEMA,
            contract_semantic_role=link.adapter or "representation-preserving",
        )
        for link in spec.links
    ]
    graph_clock_rate = schedule.clock_rate_hz or 48_000.0
    solver = GraphSolver(
        graph_nodes,
        graph_edges,
        sample_rate=graph_clock_rate,
        network_clock=NetworkClock(dt=1.0/graph_clock_rate),
    )
    payload_map = {
        str(key): np.ascontiguousarray(value, np.float32)
        for key, value in dict(t2_payloads or {}).items()
    }
    node_map = {node.key: node for node in spec.nodes}
    unknown_payloads = set(payload_map) - set(node_map)
    if unknown_payloads:
        raise ValueError(f"T2 payloads reference unknown nodes {sorted(unknown_payloads)}")
    for key, payload in payload_map.items():
        if node_map[key].domain is not OpticalExecutionDomain.T2_PARAMETRIC:
            raise ValueError(f"payload node {key!r} is not a T2 node")
        if payload.size < 8 or float(payload[0]) != 14949.0:
            raise ValueError(f"T2 node {key!r} does not contain an exact lens payload")
        if int(payload[5]) != node_map[key].lane_count:
            raise ValueError(f"T2 node {key!r} payload lane count is inconsistent")

    t4 = {
        node.key: dict(node.parameters)
        for node in spec.nodes
        if node.domain is OpticalExecutionDomain.T4_WAVE_ARENA
    }
    interfaces = dict(field_interfaces or {})
    link_keys = {(link.src_key, link.dst_key) for link in spec.links}
    unknown_interfaces = set(interfaces)-link_keys
    if unknown_interfaces:
        raise ValueError(
            f"field interfaces reference unknown links {sorted(unknown_interfaces)}"
        )
    for key, interface in interfaces.items():
        if interface.lane_count != node_map[key[0]].lane_count:
            raise ValueError(f"field interface {key!r} lane count is inconsistent")
        link = next(
            value for value in spec.links
            if (value.src_key, value.dst_key) == key
        )
        if link.adapter != "rigid-complex-field-interface":
            raise ValueError(
                f"field interface {key!r} requires its explicit rigid adapter"
            )
        if (
            node_map[key[0]].output_representation
            is not OpticalRepresentation.TRANSVERSE_FIELD
            or node_map[key[1]].input_representation
            is not OpticalRepresentation.TRANSVERSE_FIELD
        ):
            raise ValueError("rigid field interfaces require field-to-field links")

    operator_builder = ComplexOperatorStateBlock()
    operator_builder.add_basis(
        TransverseBasis.from_direction((1.0, 0.0, 0.0))
    )
    operator_builder.add_operator(ComplexOpticalOperator())
    for interface in interfaces.values():
        operator_builder.add_basis(interface.source_basis)
        operator_builder.add_basis(interface.destination_basis)
        for lane_matrix in interface.jones:
            operator_builder.add_operator(ComplexOpticalOperator(
                JonesOperator(lane_matrix),
                PhaseSpaceJacobian.identity(),
            ))
    operator_state = operator_builder.freeze()
    return CompiledOpticalTransportGraph(
        spec, solver, payload_map, t4, operator_state, interfaces, schedule
    )


def stop_rim_wave_regions(
    key: str,
    stop_x_m: float,
    stop_radius_m: float,
    aperture_material: Any,
    *,
    patch_radius_m: float,
    longitudinal_step_m: float,
    longitudinal_steps: int,
    count: int | None = None,
    edge_aligned: bool = False,
) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Wave regions painted on a lens stop's rim, for ``compile_compound_lens_graph``.

    The wave sim works on small regions at the edge where light interacts.
    A camera stop is millimetres across, far beyond one wave grid, but its
    diffraction happens at its edge: this paints that edge with ``count``
    patches of radius ``patch_radius_m``, centred on the rim and touching
    (by default), each holding the stop's own aperture about the lens axis.
    Rays through the interior of the pupil stay geometric.  With
    ``edge_aligned`` each patch declares the rim tangent at its centre as its
    transverse x axis, so the rim runs along the march grid there.
    """
    r, a = float(stop_radius_m), float(patch_radius_m)
    if not (r > 0 and a > 0 and a < r):
        raise ValueError("rim patches must be smaller than the stop")
    if count is None:
        count = max(3, int(math.ceil(2.0 * math.pi * r / (2.0 * a))))
    regions = []
    for i in range(int(count)):
        phi = 2.0 * math.pi * i / count
        region = {
            "center_m": (float(stop_x_m), r * math.cos(phi), r * math.sin(phi)),
            "axis": (1.0, 0.0, 0.0),
            "radius_m": a,
            "longitudinal_step_m": float(longitudinal_step_m),
            "longitudinal_steps": int(longitudinal_steps),
            "aperture_material": aperture_material,
            "aperture_center_m": (float(stop_x_m), 0.0, 0.0),
        }
        if edge_aligned:
            region["aperture_frame_x"] = (0.0, -math.sin(phi), math.cos(phi))
        regions.append((f"{key}.rim{i:04d}", region))
    return tuple(regions)


def iris_edge_wave_regions(
    key: str,
    aperture: Any,
    center_m: Sequence[float],
    axis: Sequence[float],
    *,
    patch_radius_m: float,
    longitudinal_step_m: float,
    longitudinal_steps: int,
    edge_aligned: bool = False,
) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Wave regions painted along an iris polygon's blade edges.

    The polygon counterpart of ``stop_rim_wave_regions``: each straight blade
    edge is covered by touching patches of radius ``patch_radius_m``, centred
    on the edge, each holding the whole iris (``aperture`` is its
    ``LivePhysicalAperture``) about its own centre ``center_m``.  Patches are
    placed in the aperture's frame (``LivePhysicalAperture.frame``), which is
    the native arena's, so they lie on the edges the kernel cuts.  Rays
    through the interior of the opening and through the blades stay
    geometric.  The regions are ``compile_compound_lens_graph`` wave regions.
    With ``edge_aligned`` each patch declares its edge's direction as its
    transverse x axis (payload version 3), so every blade edge lies on the
    march grid rather than only the edges the default frame happens to align.
    """
    a = float(patch_radius_m)
    if not a > 0:
        raise ValueError("edge patches need a positive radius")
    edges = aperture.edge_segments()
    ex, ey, ez = type(aperture).frame(axis)
    centre = np.asarray(center_m, np.float64).reshape(3)
    regions = []
    for k, (p0, p1) in enumerate(edges):
        length = float(np.linalg.norm(p1 - p0))
        if not a < 0.5 * length:
            raise ValueError("edge patches must be smaller than half a blade edge")
        # Touching patches; an edge exactly n diameters long gets n, not n + 1 by rounding.
        count = max(1, int(math.ceil(length / (2.0 * a) - 1e-9)))
        tangent = (p1 - p0) / length
        for j in range(count):
            local = p0 + (p1 - p0) * (j + 0.5) / count
            region = {
                "center_m": tuple(float(v) for v in centre + local[0] * ex + local[1] * ey),
                "axis": tuple(float(v) for v in ez),
                "radius_m": a,
                "longitudinal_step_m": float(longitudinal_step_m),
                "longitudinal_steps": int(longitudinal_steps),
                "aperture_material": aperture,
                "aperture_center_m": tuple(float(v) for v in centre),
            }
            if edge_aligned:
                region["aperture_frame_x"] = tuple(
                    float(v) for v in tangent[0] * ex + tangent[1] * ey)
            regions.append((f"{key}.edge{k:02d}.{j:03d}", region))
    return tuple(regions)


def iris_opening_wave_region(
    key: str,
    aperture: Any,
    center_m: Sequence[float],
    axis: Sequence[float],
    *,
    longitudinal_step_m: float,
    longitudinal_steps: int,
) -> tuple[str, dict[str, Any]]:
    """The wave region of an iris's opening, beside its edge patches.

    One square region, in the aperture's frame (``LivePhysicalAperture.frame``),
    centred on ``center_m`` and wide enough to hold the polygon's corners, with the
    edge patches' longitudinal extent.  Declared with ``WaveJoinContract(opening=True)``
    it is the join's opening: it holds the rays that cross the open part of the iris
    outside every edge patch (rays onto a blade still meet the blade; rays in a patch
    stay the patch's), and they leave straight with the patches' geometric rays.
    """
    edges = aperture.edge_segments()
    corner = max(float(np.linalg.norm(p)) for segment in edges for p in segment)
    ex, _ey, ez = type(aperture).frame(axis)
    centre = np.asarray(center_m, np.float64).reshape(3)
    return (f"{key}.opening", {
        "center_m": tuple(float(v) for v in centre),
        "axis": tuple(float(v) for v in ez),
        "radius_m": corner,
        "longitudinal_step_m": float(longitudinal_step_m),
        "longitudinal_steps": int(longitudinal_steps),
        "aperture_material": aperture,
        "aperture_center_m": tuple(float(v) for v in centre),
        "aperture_frame_x": tuple(float(v) for v in ex),
    })


def compile_compound_lens_graph(
    lens: Any,
    *,
    lane_count: int,
    wave_key: str | None = None,
    wave_regions: Sequence[tuple[str, Mapping[str, Any]]] = (),
    propagation: WavePropagationStyle = WavePropagationStyle.ANGULAR_SPECTRUM_FFT,
    boundary: WaveBoundaryStyle = WaveBoundaryStyle.PADDED_ABSORBING,
    transport_direction: str = "forward",
    source_contract: Mapping[str, Any] | None = None,
    origin_m: Sequence[float] | None = None,
    axes_world: Sequence[Sequence[float]] | None = None,
) -> CompiledOpticalTransportGraph:
    """Compile the existing exact lens payload as the first fused T2 module.

    ``forward`` is scene-to-sensor camera transport.  ``backward`` starts at
    the physical projector back and exits toward the scene through the same
    reciprocal exact lens payload.
    """

    if (origin_m is None) != (axes_world is None):
        raise ValueError("exact lens frame requires both origin_m and axes_world")
    payload = np.ascontiguousarray(
        lens.build_gpu_payload() if origin_m is None else
        lens.build_native_payload(origin_m=origin_m, axes_world=axes_world),
        np.float32,
    )
    if int(payload[5]) != int(lane_count):
        raise ValueError("compound lens spectral payload does not match lane_count")
    if transport_direction not in {"forward", "backward"}:
        raise ValueError("transport_direction must be 'forward' or 'backward'")
    is_projection = transport_direction == "backward"
    if source_contract is not None and not is_projection:
        raise ValueError("source_contract is only valid for backward projection")
    surface_count = int(payload[1])
    spectral_count = int(payload[5])
    spectral_offset = int(payload[6])
    spectral_stride = int(payload[7])
    if surface_count < 1 or payload.size < 8 + 8 * surface_count:
        raise ValueError("exact lens payload has no complete surface list")
    lens_elements = []
    for surface in range(surface_count):
        base = 8 + 8 * surface
        stop = bool(int(payload[base + 6]) & 1)
        if spectral_count:
            start = spectral_offset + surface * spectral_stride
            end = start + 2 * spectral_count
            if spectral_stride < 2 * spectral_count or end > payload.size:
                raise ValueError("exact lens spectral surface data is incomplete")
            before = tuple(float(v) for v in payload[start:start + spectral_count])
            after = tuple(float(v) for v in payload[start + spectral_count:end])
        else:
            before = (float(payload[base + 2]),) * lane_count
            after = (float(payload[base + 3]),) * lane_count
        lens_elements.append({
            "element_index": surface,
            "kind": "aperture-stop" if stop else "exact-conic-interface",
            "vertex_x_m": float(payload[base]),
            "conic_radius_m": float(payload[base + 1]),
            "conic_k": float(payload[base + 5]),
            "aperture_radius_m": float(payload[base + 4]),
            "before_n_by_lane": before,
            "after_n_by_lane": after,
        })
    entry_key = (
        "camera.projector-back-port" if is_projection else "scene.complex-rays"
    )
    product_key = (
        "scene.projected-field" if is_projection else "camera.sensor-port"
    )
    scene = OpticalNodeSpec(
        entry_key,
        "physical-source-plane" if is_projection else "pipeline-entry",
        OpticalExecutionDomain.PIPELINE_PORT,
        OpticalRepresentation.COMPLEX_RAY,
        OpticalRepresentation.COMPLEX_RAY,
        lane_count,
        directionality=transport_direction,
        parameters=(
            {
                "emissive_source": dict(source_contract),
                "source_state": "pipeline-owned-contiguous-block",
            }
            if source_contract is not None else {}
        ),
    )
    fused = OpticalNodeSpec(
        "camera.exact-compound-lens",
        "fused-exact-compound-lens",
        OpticalExecutionDomain.T2_PARAMETRIC,
        OpticalRepresentation.COMPLEX_RAY,
        OpticalRepresentation.COMPLEX_RAY,
        lane_count,
        directionality=transport_direction,
        parameters={
            "payload_magic": 14949,
            "execution": "existing-t2-parametric-core",
            "hot_interpreter": False,
            "reciprocal_direction": transport_direction,
            "complex_operator_schema": canonical_operator_contract()["schema"],
            "jones_transport": "indexed-2x2-complex",
            "differential_transport": "indexed-canonical-4x4",
            "operator_state": "persistent-contiguous-block",
            "parametric_elements": tuple(lens_elements),
        },
    )
    sensor = OpticalNodeSpec(
        product_key,
        "projected-field-product" if is_projection else "pipeline-product",
        OpticalExecutionDomain.PIPELINE_PORT,
        OpticalRepresentation.COMPLEX_RAY,
        OpticalRepresentation.COMPLEX_RAY,
        lane_count,
        directionality=transport_direction,
    )
    nodes: list[OpticalNodeSpec] = [scene, fused]
    links: list[OpticalLinkSpec] = [
        OpticalLinkSpec(
            scene.key,
            fused.key,
            "projector-back-entry" if is_projection else "camera-entry",
        )
    ]
    tail = fused.key
    authored_regions = list(wave_regions)
    if wave_key:
        if authored_regions:
            raise ValueError("use wave_key or wave_regions, not both")
        authored_regions.append((
            wave_key,
            {"propagation": propagation, "boundary": boundary},
        ))
    for region_key, raw_parameters in authored_regions:
        parameters = dict(raw_parameters)
        if "aperture_material" in parameters and "center_m" not in parameters:
            raise ValueError("exact lens aperture wave context requires center_m")
        if "aperture_material" in parameters and "center_m" in parameters:
            # The aperture can sit between exact refracting surfaces. The
            # native T4 arena must march through the stop's authored optical
            # medium, including its per-lane dispersion, rather than silently
            # treating the interior of the lens as vacuum.
            center = np.asarray(parameters["center_m"], np.float64).reshape(-1)
            if center.size != 3:
                raise ValueError("aperture wave center must have three coordinates")
            matches = [element for element in lens_elements
                       if element["kind"] == "aperture-stop"
                       and abs(float(center[0]) - element["vertex_x_m"]) <= 1e-6]
            if len(matches) != 1:
                raise ValueError("aperture wave context must identify one exact lens stop")
            element = matches[0]
            stop_medium = element["before_n_by_lane"]
            if "medium_n_by_lane" in parameters:
                authored = np.asarray(
                    parameters["medium_n_by_lane"], np.float64
                ).reshape(-1)
                if authored.size != lane_count or not np.allclose(
                    authored, stop_medium, rtol=1e-5, atol=1e-6
                ):
                    raise ValueError(
                        "aperture wave medium disagrees with exact lens stop"
                    )
            parameters["medium_n_by_lane"] = stop_medium
            parameters["medium_n_real"] = stop_medium[0]
            # The stop's aperture is centred on the lens axis at the stop plane; a
            # region away from the axis is a patch painted on its rim.
            parameters.setdefault("aperture_center_m", (float(element["vertex_x_m"]), 0.0, 0.0))
            parameters["parametric_lens_element"] = {
                "node_key": fused.key,
                "element_index": element["element_index"],
                "kind": element["kind"],
            }
        if "propagation" in parameters:
            parameters["propagation"] = WavePropagationStyle(
                parameters["propagation"]
            )
        if "boundary" in parameters:
            parameters["boundary"] = WaveBoundaryStyle(parameters["boundary"])
        if isinstance(parameters.get("boundary_contract"), Mapping):
            parameters["boundary_contract"] = WaveBoundaryContract(
                **parameters["boundary_contract"])
        if isinstance(parameters.get("reception_contract"), Mapping):
            parameters["reception_contract"] = WaveReceptionContract(
                **parameters["reception_contract"])
        wave_nodes, wave_links = wave_context_nodes(
            str(region_key),
            lane_count,
            **parameters,
        )
        nodes.extend(wave_nodes)
        links.append(OpticalLinkSpec(tail, wave_nodes[0].key, "wave-port-connect"))
        links.extend(wave_links)
        tail = wave_nodes[-1].key
    nodes.append(sensor)
    links.append(OpticalLinkSpec(
        tail,
        sensor.key,
        "projected-scene-product" if is_projection else "camera-product",
    ))
    return compile_optical_graph(
        OpticalTransportGraphSpec(
            nodes=tuple(nodes),
            links=tuple(links),
            entry_keys=(scene.key,),
            product_keys=(sensor.key,),
        ),
        t2_payloads={fused.key: payload},
    )


def compile_projector_back_graph(
    lens: Any,
    *,
    lane_count: int,
    wave_key: str | None = None,
    wave_regions: Sequence[tuple[str, Mapping[str, Any]]] = (),
    propagation: WavePropagationStyle = WavePropagationStyle.ANGULAR_SPECTRUM_FFT,
    boundary: WaveBoundaryStyle = WaveBoundaryStyle.PADDED_ABSORBING,
    source_contract: Mapping[str, Any] | None = None,
) -> CompiledOpticalTransportGraph:
    """Compile sensor-plane-to-scene projection through reciprocal optics."""
    return compile_compound_lens_graph(
        lens,
        lane_count=lane_count,
        wave_key=wave_key,
        wave_regions=wave_regions,
        propagation=propagation,
        boundary=boundary,
        transport_direction="backward",
        source_contract=source_contract,
    )


__all__ = [
    "OPTICAL_GRAPH_SCHEMA",
    "SUPPORTED_LANE_COUNTS",
    "OpticalExecutionDomain",
    "OpticalRepresentation",
    "WavePropagationStyle",
    "WaveBoundaryStyle",
    "WaveBoundaryContract",
    "NATIVE_WAVE_BOUNDARY_KIND",
    "WaveReceptionPolicy",
    "WaveReceptionContract",
    "WaveJoinContract",
    "WAVE_JOIN_TRAILER_MAGIC",
    "NATIVE_WAVE_RECEPTION_POLICY",
    "OpticalNodeSpec",
    "OpticalLinkSpec",
    "OpticalTransportGraphSpec",
    "CompiledOpticalTransportGraph",
    "InstalledWaveArena",
    "InstalledOpticalTransportGraph",
    "wave_context_nodes",
    "install_optical_graph",
    "compile_optical_graph",
    "compile_compound_lens_graph",
    "compile_projector_back_graph",
]
