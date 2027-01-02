# Optical transport graph integration contract

Status: compiler/ABI scaffold with native T4 installation  
Schema: `optical-transport-graph-v1`

The graph's loadable component boundary and its native inspection commands are
documented in `OPTICAL_COMPONENT_ARENA.md`. Components compile into this graph;
they do not add a second graph evaluator or numerical solver.

## Purpose

The optical transport graph gives the existing `GraphSolver` authority over
modular optical topology without moving numerical solvers into the graph
runtime. It connects the existing pipeline systems:

- T1 discovers geometric transport boundaries.
- T2 executes compiled parametric/network segments.
- T3 performs ordinary material interaction and ray continuation.
- T4 owns persistent spatial wave fields.
- Maxwell patch compilers produce cached scattering artifacts used by T2/T4.

`MultiEngineRenderGraph` remains the outer engine/job coordinator. It is not
the optical module graph.

## Non-negotiable ownership

The graph owns:

- named ports and products;
- topology, branching, and bidirectional connectivity;
- representation and lane compatibility;
- causal delays and SCC scheduling;
- cold compilation and artifact identity;
- selection of an execution domain for each module.

The graph does not own:

- conic intersection or Snell/Fresnel mathematics;
- ray/BVH traversal;
- FFT or spatial field propagation;
- Maxwell discretization;
- hot allocation;
- texture presentation.

The shader pipeline never interprets arbitrary Python graph nodes. Cold
compilation lowers graph segments to compact artifacts and schedules consumed
by specialized pipeline runners.

## Execution domains

### Pipeline port

A typed boundary between the ordinary ray pipeline and a compiled segment.
Ports may carry ordinary rays, complex-ray sidecars, transverse field planes,
or cached polarized scattering operators.

### T2 parametric

Local algebraic or compiled network transport. The first authoritative module
is `fused-exact-compound-lens`, whose artifact is the existing magic-14949
exact-conic payload. Graph adoption must not replace it with a generic shader
interpreter or tessellated refraction.

Future T2 modules include:

- exact propagation spans;
- individual conic/material boundaries;
- physical aperture and baffle boundaries;
- mirrors and beam splitters;
- cached Jones/modal operators;
- Maxwell scattering artifact applications;
- explicit rechannel and basis-change operations.

Adjacent compatible nodes may be fused at cold compile time.

### T4 wave arena

Spatial field propagation with one persistent, solid, contiguous state block
per arena. State is allocated/resized outside the hot dispatch sequence.

The production default is:

- two transverse complex field components;
- bidirectional vector angular-spectrum Helmholtz propagation;
- FFT execution for homogeneous spans;
- padded absorbing borders;
- explicit Jones/modal scattering at physical interfaces.

Available backend declarations include the production angular-spectrum
backend, reserved split-step spans, and Maxwell-patch artifacts. A declaration
selects an existing backend; it does not put that backend's numerical
implementation in the graph.

An arena's obstacle may be the scene's own solid (SOLD trailer,
`wave_solid_trailer(ranges, painted=)`; `aperture_solids` on
`wave_context_nodes`). Each range of the tracer's triangles is one closed,
outward-wound solid whose triangles share one material row; its complex index
is the solid's. At build the arena takes every triangle whose projection meets
its padded plane, in its own frame, and measures each cell's column along the
axis: whole when its centre and four corners agree, else 8 x 8 sub-columns, each
a list of intervals inside the solid. In the march each slice applies the screen
`mean over sub-columns of exp(i k0 (n - n_bg) L - k0 kappa L)` with L the
sub-column's chord in that slice and k0 the vacuum wavenumber. The Keller exit
reads the solid's silhouette (projected edges whose two sides differ in
occupancy) as its shadow. A declared solid replaces the analytic pattern; a
payload may still carry APTR for its frame. Measured 2026-12-04: an extruded
iris declared as its mesh marches as its pattern (fitted lines equal, powers to
3e-8), and a bevelled blade absorbs its chord integral (0.1133 against 0.1143;
the same blade extruded, 0.1634) (`tests/test_wave_solid_obstacle.py`).

## FFT and border policy

`angular-spectrum-fft` is the default propagation style, not a declaration of
periodic physical boundaries. The default border is `padded-absorbing`:

1. map the physical port into a padded field plane;
2. apply the declared absorbing edge treatment;
3. propagate with energy-normalized FFT operators;
4. crop/publish the declared physical port.

Periodic borders require explicit authoring. Raw FFT wraparound is never an
implicit fallback.

The boundary is a contract (`WaveBoundaryStyle` + `WaveBoundaryContract`,
2026-12-04), carried to the native arena as the payload's `BNDY` trailer and
applied after every step by `wave_t4::apply_boundary`, in physical units:

| style | native kind | what lies beyond the window |
|---|---|---|
| `padded-absorbing` (default) | `GradedAbsorber` | open space, as a graded black coating in the padding: extinction kappa_max u^p, Beer-Lambert per metre. Default 20 vacuum wavelengths deep (at least 12 cells), p = 2, kappa_max removing 60 dB of a 60 deg beam in one crossing |
| `material-wall` | `MaterialWall` | a real material (n + i kappa per lane, e.g. a data-sheet glass) `thickness_m` deep; its normal-incidence Fresnel reflectance is reported, not simulated (T4 marches forward only) |
| `periodic` | `Periodic` | the window tiles the plane |
| `open-modal`, `reflective` | none | refused at install, never substituted |

The depth in wavelengths, not the strength, sets a graded coating's
reflection: at 550 nm a 60 deg beam leaves -29 dB behind a 12-cell (5 lambda)
quadratic ramp at any strength and -77 dB behind 44 cells (20 lambda). Beams
steeper than the design angle are absorbed less. The original unitless sponge
(`exp(-8 step_fraction u^4)`, -1.6 dB) remains only as the `NumericalSponge`
kind of the legacy `t4_apply_absorbing_border` entry.

Sharp material interfaces, physical blades, and baffles are boundary
operators/geometry. Split-step material phase is reserved for genuinely smooth
inhomogeneous spans.

## Reception: how a window receives rays

How a T4 window receives arriving rays is a contract too
(`WaveReceptionContract`, 2026-12-04), carried as the payload's `RCPT` trailer
(trailers may come in any order):

| policy | what the window does |
|---|---|
| `per-ray` (default) | one march and one representative exit per arriving ray |
| `coherence-classes` | rays whose source declares a coherence identity (a complex source-mode binding) are held until the epoch closes; each class (coherence id, direction, spectral identity, BDPT family) becomes one field, the classes share one batched march, and each class leaves as rays drawn from its field |

The epoch closes at the pipeline's quiescent frontier: every live ray is held
in a pool, so no further contribution can arrive (the `in_flight` authority
that releases T5). The credit is an explicit `WaveIntentRole::ReceptionClosure`
queue item. A full pool (`capacity`) closes early and is counted. Rays are
sorted by (class, tag) before reduction, so arrival order does not change the
result. Rays without a declared identity are one-ray classes and keep the
per-ray path, so coherent and incoherent light share a window.

Each ray is a sample of its class's field: a partition-of-unity weight and the
tube area the ray stands for. When the source declares its tube (the ray-bundle
contract below, carried in the source mode), the tube at arrival is
`(a0 + L^2 w) / |cos|` (emitting area and solid angle per ray, optical path,
obliquity) and the field is `a / sqrt(tube)` wherever the class covers the
window: a sampled plane wave is uniform whatever the sample positions, and the
partition's spill past the bundle's edge (about two tube widths) shows as
reconstructed power above carried power in the ledger. This free-space law does
not follow optics between emitter and window. Without a declared tube the area
is estimated from the class's own samples (Gaussian of the mean sample spacing,
chosen so a class of one phase and amplitude keeps exactly its carried power),
which leaves the random sampling's density ripple in the field. On a patch
painted on an aperture edge the exit follows Keller: the geometric field is the
class's incident field propagated freely and cut by the opening's shadow, its
rays continue on their own lines. The shadow's line is fitted by projection, as
the geometric amplitude is: the opening moved inward by the offset whose cut
field takes the most of the marched field (`aperture_open_distance`, cell
fractions on the march's 8 x 8 lattice, searched within the blade's thickness
plus a wavelength). A blade the march cuts at more than one plane has its wave
edge inside the geometric line (0.15 um for a 2 um blade at 1 um slices, more
as the slices are refined); cut at the geometric line, the sliver between them
left as one-sided diffraction. The edge-diffracted remainder leaves as rays
drawn from its angular spectrum, `exit_rays_per_contribution` per held ray
whatever its share of the power (at most `max_exit_rays`), each carrying its
share of that power. The arena's `wave_arena_stats()[i]["reception"]` ledger
reports carried, reconstructed, marched, absorbed, geometric, diffracted and
evanescent power, and the fitted shadow lines (`shadow_line_fits`,
`shadow_line_offset_sum_m`, `shadow_line_offset_abs_max_m`,
`shadow_line_bracket_hits`: a fit at the search's end). It also reports the
transverse momentum, in world coordinates, of the marched field (its angular
spectrum, sum of power times sin) and of every exit (power times the exit
direction's transverse part): `marched_transverse_momentum` and
`exit_transverse_momentum`. Geometric rays leave straight, so the difference is
the momentum the split did not carry out, including the lost cross term of
G and S.

A painted patch may declare its transverse x axis (aperture payload version 3:
`wave_payload(axis, center_m, frame_x)`, `aperture_frame_x` on a wave region,
`edge_aligned` in `iris_edge_wave_regions` / `stop_rim_wave_regions`); the
material's rotation is re-expressed in that frame. Measured 2026-12-04: an edge
laid on the march grid does not help. Its fitted line and two-sidedness depend
on where the edge falls inside a cell (balance -0.59 to +0.46 over a half-cell
shift), while an oblique edge crosses every phase along its length and gives one
answer. The default frame stays; see WAVE_T4_CALIBRATION_FAILURES_2026-12-04.md.

### Joins: the patches of one obstacle leave as one field

A patch's window is not an edge of the obstacle, but a field cut off at the
window's border diffracts as if it were one: its tails run along the window's
axes, as strong as the blade's own. The Keller split removed them only by also
removing the blade edge's own far-field tail (the 1/theta^2 envelope). So the
painted patches of one obstacle leave together (`WaveJoinContract`, the
payload's `JOIN` trailer, 2026-12-04): every arena that declares the same
`join_id` closes with the others at the quiescent frontier, never at capacity.
The join is per obstacle (one iris), not per edge: two edges joined apart would
each cut the light at the other's corner, and a corner's light would be counted
in both.

- Each member deposits its neighbours' rays near its window (a halo, 24 cells
  past the window, into its padding), so its march sees the light beside it,
  and fits its shadow line and geometric amplitude on its own window.
- The join lays every member's exit field E and geometric field G on one plane
  (the join frame: `center_m` projected on the members' exit plane, `frame_x`
  about their axis). Inside a window it takes the member's fields; across the
  window's border it blends to the plain rays' field over sqrt(lambda depth).
  The plain rays' field is every ray of the join, deposited on the plane as a
  member deposits its own and carried across the slab with the same
  angular-spectrum step. Beyond the windows it fills only the open part of the
  obstacle (the nearest member's fitted line) that is joined to a window
  without crossing the obstacle, at most `reach_m` from the windows (tapered
  over the outer half of that).
- The diffracted rays are drawn from that plane's far field: all of it outside
  the forward cone (the first Airy zero of the lit extent, 1.22 lambda / D), and
  inside it the plane's field less G (the Keller remainder there).
- The straight light leaving is G's far field inside the cone. The straight
  rays the join holds share it by their own geometric power; G's tail outside
  the cone leaves as diffracted rays.

The join's opening (`WaveJoinContract(opening=True)`,
`iris_opening_wave_region`) is one more arena over the whole obstacle. It holds
the rays that cross the open part outside every patch: a ray onto a blade still
meets the blade, and a patch keeps any ray that enters it within the opening's
slab. It is never marched. Its rays enter the plain field and leave straight
with the members' geometric rays, each dimmed by the same share. Without an
opening the plain rays are not held, and the share they should give up is
carried twice (`join_overcarried_power`; measured 2026-12-04 at 14.0k of 104k
on a 6-blade iris). With it, what leaves is the joined plane's power.

Ledger keys (booked on the member that leads the class, the lowest arena id):
`joined_classes`, `join_planes`, `join_halo_contributions`, `join_halo_power`,
`join_fill_power` (the plain field's power on the plane), `join_plane_power`,
`join_tail_power` (G's power outside the cone), `join_tail_taken_power`,
`join_overcarried_power`, `join_geometric_excess_power` (held straight power
above G's: a window holds its neighbours' light where windows overlap, which
the plane counts once; taken with the tail), `join_forward_cone_max_rad`,
`join_capacity_overflows`, `join_opening_rays`, `join_opening_power`,
`join_opening_refused` (rays routed to an opening that it could not pool:
finished, never marched).

## Ray bundles: what an emitter declares

An emitting mesh (a Studio light panel, a Phong shop light, any emissive
surface) launches rays that are samples of one source.
`camera_designer.emitter_ray_bundles.RayBundleContract` is the declaration,
derived from the emitter's `EmitterProfile`:

| field | from | used by |
|---|---|---|
| coherence | `PhaseState`: coherent / spatially coherent bind one coherence id per polarization mode; incoherent and partial stay unbound (surface points are mutually incoherent) | coherent reception |
| polarization | `coherent_mode_decomposition`, phase offset applied | source modes |
| angular law | `AngularDistribution.radiance_weight` about the face normal, front hemisphere, per band for composites | native launch (`launch_mode=2` quantile tables; Lambertian keeps `launch_mode=0`), Studio camera NEE and direct emitter hits |
| tube | emitting area / N, participation solid angle / N | coherent reception |

`submit_ray_bundle` launches a bundle with unique tags
(`tri_id << 32 | j`) and binds a coherent bundle's tags before launch. Studio's
named emitters carry `ray_bundle: {version, profile}` on their material; native
roots launch that law and the camera evaluates the same law
(`p(theta) pi / cos(theta)`, 1 for Lambertian) from rows appended to its
camera-only NEE view. LightSpec configs declare no law and stay the Lambertian,
incoherent, unpolarized surface. Refused: measured and projective laws,
radial/azimuthal polarization, mixed-coherence and coherent composite profiles.

## Shared port ABI

Every port declares:

- representation;
- execution domain;
- exact lane count (`1, 3, 4, 8, 16, 32`);
- one or two complex field components;
- forward/backward/bidirectional behavior;
- persistent-state requirement;
- representation normalization and basis through its module contract.

The generated native ABI must additionally preserve:

- frequency high/low;
- optical path high/low;
- local s/p basis and handedness;
- PDF and phase-space Jacobian;
- coherence, sample, source, and lane identity;
- medium, material, port, and artifact identity;
- validity and transition flags.

Ordinary geometric rays remain compact. Extended complex state is attached
through the existing sidecar/rechannel mechanism only when a graph port
requires it.

## Representation transitions

Representation changes must be explicit adapter modules or explicitly named
link adapters. Required adapters include:

- ray to complex-ray sidecar;
- complex-ray bundle to transverse field;
- transverse field to outgoing complex-ray distribution;
- material/Jones basis change;
- fixed-lane rechannel;
- Maxwell scattering artifact to ray or field result.

Direct complex-ray-to-field links without an adapter are invalid.

The initial wave context is therefore:

```text
complex ray
  -> complex-ray-to-transverse-field
  -> persistent T4 arena
  -> transverse-field-to-complex-ray
  -> complex ray
```

## Branching and bidirectional systems

Mirrors, beam splitters, interferometers, folded lenses, and center-obscured
systems are graph branches. Each product edge retains its semantic role
(`reflected`, `transmitted`, `diffracted-order-N`, and so on).

Zero-delay feedback retains `GraphSolver`'s exact/vectorized SCC path. Declared
causal delay uses its FIFO/delayed schedule. Spatial wave marching remains T4
state and must not be emulated by graph sample delay.

## Cold compilation products

`compile_optical_graph()` currently produces:

- a `GraphSolver` topology used for structural/SCC validation;
- T2 payloads keyed by graph node;
- T4 arena descriptors keyed by graph node;
- a serializable contract for diagnostics and future native code generation.

`RebuiltCameraArtifact.compile_transport_graph()` opt-in compiles the current
camera without adding graph/Torch startup cost to ordinary rendering.

The current compound-lens lowering must preserve its source payload exactly.
This equivalence is a regression gate.

`install_optical_graph()` now performs the first graph-to-pipeline lowering:

- it requires the authoritative camera builder to confirm that the exact T2
  artifact was registered; it never installs a surrogate thin/thick lens;
- it clears non-graph scale contexts when requested and installs each physical
  graph T4 region through the existing native scale-context ABI;
- it retains borrowed axis payload storage for the installation lifetime;
- it returns node-to-context receipts and identifies native
  `wave_arena_stats()` as the transition-telemetry authority.
- direct T4-field-to-T4-field graph edges lower to native persistent field
  links. Forward transport follows source to destination and backward
  transport follows the reciprocal edge. Multiple outgoing field products
  lower into cold-allocated per-arena adjacency vectors; the original singular
  neighbor fields remain the linear-chain fast path. Cold pipeline construction
  still rejects cycles, coherent field joins, lane/grid mismatch,
  basis/index mismatch, or noncoincident planes; it never inserts an implicit
  resampler.

Every graph link now resolves to a typed scattering-product contract. Products
name their physical role, coherence behavior, stochastic-selection PDF when
applicable, conservative power bound, and separate geometric length, carrier
OPL, and group delay. The cold optical schedule performs all-edge SCC
decomposition and records branches, joins, cycles, and continuous timing
without quantizing carrier phase onto a global tick.

Commensurate component/control rates may still use `GraphSolver` with an
LCM-derived clock. Free or incommensurate arrivals remain event timestamps.
Nodus is the eventual host authority for this optical pillar. If general
branch-frontier execution outgrows the pipeline queues, the integration
boundary is the existing Nodus KPN/tensor project rather than a second manager.
The standalone optical frontend remains a focused host of the same API. See
`NODUS_OPTICAL_KPN_INTEGRATION.md` and the fixed-stride handle sidecar in
`csrc/include/optical_branch_abi.h`.

Repository ownership, the current Pluck `submit()`/`poll()` path, the target
Nodus-driven cold/hot process loops, GL publication boundary, and
return-to-optics-bench acceptance gates are specified in
`OPTICAL_ENGINE_REPOSITORY_INTEGRATION.md`.

The installed production code identifies itself as `AngularSpectrum`.
`angular-spectrum-fft` graph nodes lower directly to the exact-lane native
arena. The arena owns padded forward/backward S/P complex planes in one
persistent contiguous block. The current native transform executor is CPU
radix-2; GPU-routed work uses that same kernel on the GL owner thread until the
staged GLSL FFT plan is attached. Unsupported split-step and Maxwell
declarations fail explicitly.

The shared `transport.complex-accumulation` 3D texture is resolved from ray-hit
accumulation. It is an honest complex-ray/path layer, but it is not a readout
of the persistent T4 state block.

The separate `wave.arena-state` 2D texture is now resolved from one selected
band and direction of that persistent block. Hue encodes phase and value
encodes fourth-root field power; alpha is zero only where field power is zero.
It is a presentation product, while `wave_arena_field_snapshot()` is the
bounded raw complex-field calibration/capture API. The display resolve is
opt-in through the optical request's `wave_arena` product so an unobserved
arena does not pay CPU staging or texture-upload cost.

## Ray/field boundary contract

An installed T4 region is an oriented plane-to-plane patch. `radius_m` is its
transverse half-extent; its longitudinal extent is exactly
`longitudinal_step_m * longitudinal_steps`. CPU and GPU T1 intersect that same
oriented box, so routing geometry cannot silently disagree with the distance
advanced by the angular-spectrum kernel.

The current scalar entry adapter deposits each complex-ray lane as a compact
three-cell Gaussian reconstruction kernel. The kernel has unit discrete L2
power and carries the ray's transverse phase ramp, preserving input power,
phase, position, and paraxial direction. This is explicitly an adapter kernel:
a geometric ray contains no authored beam waist.

The current exit adapter emits one representative complex ray per lane using
the field's power centroid and global phase-correlation direction. Its complex
amplitude magnitude is the square root of total lane power. This preserves
power but intentionally discards higher spatial moments; graph contracts call
it `power-preserving-first-moment-ray`. Systems requiring the complete exit
field must connect it to another field/operator port rather than use this
reduction.

The scalar continuation is now accompanied by one fixed-stride
`WaveExitStateRecord` per active lane. Ray tag plus BDPT subpath/vertex join the
record to the ordinary continuation. It preserves independent complex S/P
amplitudes, an explicit exit basis, exact continuous-frequency/PDF/coherence
identity, and reduction flags without changing the ordinary ray or GPU SSBO
layout. The native drain API is `drain_wave_exit_states()` and the Python
structured view is `parse_wave_exit_states()`.
Capture is opt-in at pipeline creation, so ordinary production wave work does
not accumulate an unbounded diagnostic queue or pay the extra reduction.

The same record steers what follows. Each exit stores its field direction (one
unit complex world vector) in a cold-allocated contiguous block indexed by path
id, and the next T4 region on that path resumes it, turned with the ray by the
smallest rotation. Ordinary rays are not widened and T1-T3 do not know about
polarization. Lanes that left with different polarizations leave as one ray per
polarization. Two limits:

- A surface T4 does not own (any T3 child) ends the lineage. The next region then
  uses the source's own polarization, without applying its power weight again, and
  `wave_polarization_stats()["unknown"]` counts it.
- GPU T1 does not carry path ids, so rays it routes still start from the source.

That complete-field connection now exists for compatible ports. It
copies active S/P complex planes directly between already-allocated contiguous
state blocks and marches the destination before any ray extraction. There is
no hot allocation. A field fan-out copies the same source field through every
declared Jones/coordinate product and each terminal field port emits its own
representative continuation. `linked_transfers`, `next_forward`,
`next_backward`, and boundary `linked_from_arena`/`linked_to_arena` telemetry
make the linear fast route observable; typed graph products are the authority
for general adjacency.

`wave_arena_stats()` exposes entry/exit world and local coordinates,
directions, input/seeded/propagated/output power, adapter identity, and the
transition generation without adding per-ray state to ordinary pipeline
records.

## Projector-back source plane

Reverse projection uses the camera's existing large back plane; it is not a
point light and does not instantiate another tracer. `ProjectorBackSpec`
lowers to the common `EmitterProfile` contract and may therefore author
spectrum, coherence, carrier phase, angular distribution, polarization, and
an emissive/Jones texture. Fixed-lane scalar complex launch is currently
implemented. Full Jones launch and continuous-frequency source sidecars remain
explicit follow-on ABI work.

The physical order is:

```text
projector back source plane
  -> spectrally colored transmissive sensor scrim
  -> reciprocal exact compound lens
  -> optional scene-side T4 regions
  -> projected scene field
```

Projector mode retains the sensor geometry as an authored transmissive scrim
with per-lane transmission and diffusion. It removes only the opaque
sensor-bay back wall. Ordinary camera mode retains the absorbing sensor and
back wall.

`compile_projector_back_graph()` declares the reverse route through the same
magic-14949 T2 payload. Native intents use a dedicated reverse-optics flag,
separate from the sensor/BDPT-backward bit, so a physical projector source
does not acquire sensor ownership or sensor splat semantics. The source plane
is sampled across its full area and aimed through the analytically derived
exit pupil. Current pupil quadrature uses the center site; finite pupil-fill
and illumination-optics modules are the next source-optics layer.

## Adoption gates

1. **Contract scaffold**
   - typed nodes, links, domains, representations, lanes, FFT/border policies;
   - typed scattering products, continuous timing, accuracy, and solve reports;
   - all-edge branch/join/cycle schedule;
   - exact payload equivalence;
   - branching and invalid-transition tests.
2. **Native graph installation** *(first vertical slice complete)*
   - physical T4 placement and axis lower into native scale contexts;
   - exact T2 registration is externally attested, not duplicated;
   - native transition telemetry proves graph-declared T4 generations.
3. **Generated native ABI**
   - generate C++/GLSL/Torch layout constants from one schema;
   - round-trip every supported lane width.
4. **T2 schedule runner**
   - execute a short compiled opcode/fused-segment schedule;
   - retain the exact compound-lens fused operation;
   - prohibit hot allocation and generic per-node interpretation.
5. **T4 transition runner**
   - use graph port metadata to seed/extract persistent arenas;
   - compatible full-field arena links are complete on the native CPU
     executor; replace readback-steered arena routing with GPU-resident cohort
     assembly.
   - cold-allocated native fan-out is complete; coherent fan-in and cyclic
     resonator execution remain explicit gates.
   - bounded raw field snapshots and an opt-in shared display texture are
     complete; direct GPU FFT state-to-display resolution remains.
6. **Scientific equivalence**
   - compare graph-compiled camera transport against the current exact camera;
   - pass reciprocity, energy, phase, polarization, prism, aperture, and lens
     calibration gates.
7. **Authority transition**
   - make graph compilation the canonical camera/bench assembly path only
     after equivalence and performance gates pass;
   - retire duplicate assembly logic after live acceptance.

## Current limitations

- The graph contract is Python-side and not yet generated into native layouts.
- T2 consumes the exact lens payload directly; it does not yet consume a
  multi-operation graph schedule.
- T4 descriptors construct the vector angular-spectrum arena, but the native
  GPU FFT executor is not implemented; the production CPU kernel is used.
- Persistent field links support compatible grids plus exact signed rigid
  coordinate maps and per-lane Jones operators. Cold-allocated field fan-out
  is supported. Coherent fan-in, resampling, and cyclic resonator execution are
  still rejected until their accumulation/convergence contracts are installed.
  The patch join (`JOIN` trailer) is a reception contract between painted
  patches of one obstacle, placed on their payloads directly (as
  `painted_iris` does); `install_optical_graph` does not install joins, and its
  fan-in refusal is unchanged.
- The live T4 texture is currently staged from CPU-resident production state.
  It is never generated unless requested, but will become a direct GPU resolve
  when the GLSL FFT executor owns the arena state.
- Ray/field adapters are not yet implemented as production GPU kernels. Native
  CPU T4 entry accepts configured Jones source records, and a later T4 region
  resumes the polarization of the earlier one's exit. T3 does not consume it.
- Projector launch currently maps its authored frequency to an exact fixed
  lane. Continuous-frequency source launch needs the planned frequency
  sidecar; it is not represented by an arbitrary nearest-lane approximation.
- Projector pupil quadrature currently aims each source-plane site at the exit
  pupil center. Finite pupil-fill, condenser/relay optics, and textured Jones
  field sampling remain light-source-optics work.
- T4 state is not yet published as a zero-copy OpenGL texture; the existing
  complex volume is ray-hit accumulation.
- Maxwell artifact nodes are reserved contract space, not an implemented patch
  compiler.

These limitations must remain visible. Demonstrations must not label graph
topology validation as a completed wave solve.
