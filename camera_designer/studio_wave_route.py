"""The Studio -> T4 route (W3): painted wave regions in a Studio photograph.

Owner, 2026-12-03: painted scale/context regions are central -- you identify the area, and the
system manages the transitions, rays in, waves through T4, rays out, with every resolved piece
of metadata.  Owner, 2026-12-04, the route's design:

- Declaration.  A painted aperture is one ``LivePhysicalAperture`` placed in the scene (centre,
  axis).  Its solid is scene geometry (the scene author adds its ``triangle_mesh``; rays onto the
  blades away from the regions meet it as they always did).  Its painted regions, the patches
  along its blade edges and the join's opening, painted by ``paint_iris_contexts`` exactly as
  the native calibration paints them, are Studio's own wave ScaleContext spheres (binding 8),
  held as one contiguous range ``[uWaveRouteFirst, +uWaveRouteCount)``.  The display-constant
  wave physics (``apply_wave_context_physics``, the multiscale splat) never reads that range.
- Capture.  A forward photon whose segment enters a route sphere stops at its entry.  In a
  photon pass (mode 1) it is written to the crossing buffer (binding 27).  Outside photon passes
  the regions stop rays all the same: their light belongs to the route.
- Solve.  The worker hands the crossings to a native tracer built as ``painted_iris`` builds
  its own (``iris_scene_tracer`` + ``paint_iris_contexts``, the emitter's ray-bundle contract
  as source modes), in the aperture's frame.  Each ray restarts, in double precision from its
  emitter root, on the plane before every region, carrying amplitude sqrt(power) exp(i k L) and
  its path L from the emitter (``submit_rays(initial_path_len_m=)``), so the declared tube's
  free-space law (a0 + L^2 w) / |cos| holds exactly.
- Return.  The exits come back in pieces as photon populations of their own (mode 2): the wave
  event is a specular event, so their first diffuse hit stores a caustic photon, and they are
  never captured again (a ray crosses at most one painted aperture; chains wait on W1).
- NEE.  A camera shadow ray or camera path that meets a route sphere is refused: that light
  belongs to the route.  The route's light reaches the camera through the caustic photons it
  stores on diffuse surfaces (and the vector back records its arrivals); a camera that looks
  straight through a painted aperture at its emitter sees nothing of it.

Refused, never substituted: coherent crossings that are not the first segment from their
emitter root (their phase would not be k L); a coherent population whose roots are traced more
than once (identical copies would add as amplitudes); incoherent emitters (each ray its own
coherence class needs a reception per ray); apertures other than an iris (the ring is next);
a crossing buffer or photon store that overflows.
"""
from __future__ import annotations

import math
import time

import numpy as np

VERSION = 'studio-wave-route-v1'
BINDING = 27              # crossing buffer (forward); the camera reads its spheres at binding 8
HEADER_WORDS = 4          # [0] count [1] dropped [2,3] reserved
RECORD_WORDS = 12
C_LIGHT = 299792458.0
FLAG_SPECULAR, FLAG_DIFFUSE = 1, 2

DECLARE_GLSL = r'''#define STUDIO_WAVE_ROUTE 1
uniform int uWaveRouteFirst;   // first ScaleContext row of the painted-aperture route
uniform int uWaveRouteCount;   // its rows (0: no route)
uniform int uWaveRouteMode;    // 0 stop at the regions; 1 also record crossings; 2 wave exits
'''

# Entry distance of the nearest route sphere along (ro, rd) before tmax, -1 if none.  The
# closest-approach form (Haines et al., Ray Tracing Gems ch. 7): |oc|^2 - r^2 cancels in float32
# when a 25 um patch sits 0.1 m from the ray origin; the closest-approach vector does not.
ROUTE_GLSL = r'''
bool studio_wave_route_row(int ci){return ci>=uWaveRouteFirst&&ci<uWaveRouteFirst+uWaveRouteCount;}
float studio_wave_route_entry(vec3 ro,vec3 rd,float tmax,out int which){
    which=-1;float best=tmax;
    for(int i=0;i<uWaveRouteCount;++i){
        vec4 s=scale_ctxs[uWaveRouteFirst+i].center_radius;
        vec3 oc=ro-s.xyz;float tca=-dot(oc,rd);
        vec3 q=oc+tca*rd;float d2=dot(q,q),r2=s.w*s.w;
        if(d2>r2)continue;
        float thc=sqrt(r2-d2);
        if(tca+thc<=0.0)continue;
        float t=max(tca-thc,0.0);
        if(t<best){best=t;which=i;}
    }
    return which>=0?best:-1.0;
}
'''

FORWARD_GLSL = r'''
layout(std430,binding=27) buffer StudioWaveCrossings {uint studio_wave_crossing[];};
uniform uint uWaveCrossingCapacity;
void studio_wave_route_record(vec3 p,vec3 rd,vec4 packet,int root,int sphere,int bounce,uint flags){
    uint i=atomicAdd(studio_wave_crossing[0],1u);
    if(i>=uWaveCrossingCapacity){atomicAdd(studio_wave_crossing[1],1u);return;}
    uint b=4u+i*12u;
    studio_wave_crossing[b+0u]=floatBitsToUint(p.x);studio_wave_crossing[b+1u]=floatBitsToUint(p.y);studio_wave_crossing[b+2u]=floatBitsToUint(p.z);
    studio_wave_crossing[b+3u]=floatBitsToUint(rd.x);studio_wave_crossing[b+4u]=floatBitsToUint(rd.y);studio_wave_crossing[b+5u]=floatBitsToUint(rd.z);
    studio_wave_crossing[b+6u]=floatBitsToUint(packet.x);studio_wave_crossing[b+7u]=floatBitsToUint(packet.z);
    studio_wave_crossing[b+8u]=uint(root);studio_wave_crossing[b+9u]=uint(sphere);
    studio_wave_crossing[b+10u]=uint(bounce);studio_wave_crossing[b+11u]=flags;
}
'''

CAMERA_GLSL = r'''
struct ScaleContext {
    vec4 center_radius;
    vec4 dtm_nre_nim_type;
};
layout(std430, binding = 8) readonly buffer ScaleContextBuf { ScaleContext scale_ctxs[]; };
'''

_HEAD = '#version 430 core\n'
_FORWARD_ANCHOR = 'layout(std430, binding = 8) readonly buffer ScaleContextBuf { ScaleContext scale_ctxs[]; };\n'
_CAMERA_ANCHOR = 'float sample_direct_light('


def with_wave_route(source, *, camera):
    """Turn on the route in a Studio source: the forward pass (capture) or the camera (refusal)."""
    if source.count(_HEAD) != 1 or source[:source.index(_HEAD)].strip():
        raise ValueError('wave route seam changed: #version header')
    if '#define STUDIO_WAVE_ROUTE 1' in source:
        raise ValueError('wave route already installed')
    source = source.replace(_HEAD, _HEAD + DECLARE_GLSL, 1)
    if camera:
        if source.count(_CAMERA_ANCHOR) != 1 or 'ScaleContextBuf' in source:
            raise ValueError('wave route seam changed: camera direct light')
        return source.replace(_CAMERA_ANCHOR, CAMERA_GLSL + ROUTE_GLSL + '\n' + _CAMERA_ANCHOR, 1)
    if source.count(_FORWARD_ANCHOR) != 1:
        raise ValueError('wave route seam changed: forward ScaleContext buffer')
    return source.replace(_FORWARD_ANCHOR, _FORWARD_ANCHOR + ROUTE_GLSL + FORWARD_GLSL, 1)


_APERTURE_KEYS = {'aperture', 'center_m', 'axis', 'patch_radius_m', 'grid_dx_m', 'join', 'obstacle',
                  'edge_aligned', 'exit_rays_per_contribution', 'max_exit_rays', 'seed'}


def settings(config):
    """None (no route) or the validated ``config['wave_route']``."""
    value = config.get('wave_route')
    if value is None:
        return None
    base = dict(version=1, apertures=[], crossing_capacity=1 << 20, exit_piece=1 << 20)
    if not isinstance(value, dict) or not set(value) <= set(base) or value.get('version') != 1:
        raise ValueError('invalid wave_route settings')
    base.update(value)
    if not isinstance(base['apertures'], list) or not base['apertures']:
        raise ValueError('a wave route paints at least one aperture')
    for key in ('crossing_capacity', 'exit_piece'):
        if type(base[key]) is not int or not 1 << 10 <= base[key] <= 1 << 24:
            raise ValueError(f'wave route {key} must be 1024..16777216')
    apertures = []
    for item in base['apertures']:
        if not isinstance(item, dict) or not {'aperture', 'center_m', 'axis'} <= set(item) or not set(item) <= _APERTURE_KEYS:
            raise ValueError('invalid painted aperture declaration')
        entry = dict(patch_radius_m=25e-6, grid_dx_m=0.5e-6, join=True, obstacle='mesh', edge_aligned=False,
                     exit_rays_per_contribution=512.0, max_exit_rays=65536, seed=1)
        entry.update(item)
        if entry['obstacle'] not in ('mesh', 'analytic'):
            raise ValueError("painted aperture obstacle is 'mesh' or 'analytic'")
        apertures.append(entry)
    base['apertures'] = apertures
    return base


def aperture_from_parameters(params):
    """The ``LivePhysicalAperture`` its ``graph_parameters()`` describe."""
    from camera_software.physical_aperture import AperturePattern, LivePhysicalAperture
    if not isinstance(params, dict) or params.get('schema') != 'live-physical-aperture-v1':
        raise ValueError('painted aperture must carry live-physical-aperture-v1 parameters')
    pattern = AperturePattern[str(params['pattern']).upper().replace('-', '_')]
    aperture = LivePhysicalAperture(
        key=str(params['key']), pattern=pattern,
        opening_x_m=float(params['opening_x_m']), opening_y_m=float(params['opening_y_m']),
        assembly_radius_m=float(params['assembly_radius_m']), thickness_m=float(params['thickness_m']),
        material_name=str(params['material_name']), material_n_real=float(params['material_n_real']),
        material_n_imag=float(params['material_n_imag']), element_count=int(params['element_count']),
        pitch_x_m=float(params['pitch_x_m']), pitch_y_m=float(params['pitch_y_m']),
        rotation_rad=float(params['rotation_rad']))
    aperture.validate()
    return aperture


class ApertureFrame:
    """The painted aperture's frame: world points and directions <-> the native solve's frame,
    where the aperture is centred on the origin with axis +z (the frame ``painted_iris`` and
    ``iris_scene_tracer`` use).  Both are spanned by ``LivePhysicalAperture.frame``, so the solid
    ``triangle_mesh(axis=, center_m=)`` puts in the scene is the solid the native solve holds."""

    def __init__(self, center_m, axis):
        from camera_software.physical_aperture import LivePhysicalAperture
        self.center = np.asarray(center_m, np.float64).reshape(3)
        self.world = np.stack(LivePhysicalAperture.frame(axis))            # rows ex, ey, ez
        self.local = np.stack(LivePhysicalAperture.frame((0.0, 0.0, 1.0)))
        for basis in (self.world, self.local):
            if not np.allclose(basis @ basis.T, np.eye(3), atol=1e-12):
                raise ValueError('aperture frame is not orthonormal')

    def to_local(self, p, *, direction=False):
        p = np.asarray(p, np.float64)
        coords = (p if direction else p - self.center) @ self.world.T
        return coords @ self.local

    def to_world(self, q, *, direction=False):
        coords = np.asarray(q, np.float64) @ self.local.T
        out = coords @ self.world
        return out if direction else out + self.center


class PaintedAperture:
    """One declared aperture: its regions in its frame and as world ScaleContext rows."""

    def __init__(self, index, entry):
        from camera_software.physical_aperture import AperturePattern
        self.index = int(index)
        self.entry = dict(entry)
        self.aperture = aperture_from_parameters(entry['aperture'])
        if self.aperture.pattern is not AperturePattern.IRIS_POLYGON:
            raise ValueError('the Studio wave route paints an iris; the ring is next')
        self.frame = ApertureFrame(entry['center_m'], entry['axis'])
        # The regions exactly as the solve paints them (one dry tracer is not needed: the region
        # list is pure geometry, the same call paint_iris_contexts makes).
        from camera_software.optical_transport_graph import iris_edge_wave_regions, iris_opening_wave_region
        axis = (0.0, 0.0, 1.0)
        regions = list(iris_edge_wave_regions(self.aperture.key, self.aperture, (0.0, 0.0, 0.0), axis,
                                              patch_radius_m=float(entry['patch_radius_m']),
                                              longitudinal_step_m=1e-6, longitudinal_steps=4,
                                              edge_aligned=bool(entry['edge_aligned'])))
        if entry['join']:
            regions.append(iris_opening_wave_region(self.aperture.key, self.aperture, (0.0, 0.0, 0.0), axis,
                                                    longitudinal_step_m=1e-6, longitudinal_steps=4))
        self.regions = regions
        centres = np.asarray([r['center_m'] for _k, r in regions], np.float64)
        radii = np.asarray([r['radius_m'] for _k, r in regions], np.float64)
        self.local_centres, self.radii = centres, radii
        # Every ray restarts on this plane, before every region along +z.
        self.start_z = -float(np.max(np.abs(centres[:, 2]) + radii)) - 5e-6
        rows = np.zeros((len(regions), 8), np.float32)
        rows[:, :3] = self.frame.to_world(centres)
        rows[:, 3] = radii
        rows[:, 4] = [r['longitudinal_step_m'] for _k, r in regions]
        rows[:, 5] = 1.0
        rows[:, 7] = 1.0          # a wave context (RT_SCALE_WAVE), held in the route's range
        self.rows = rows
        self.first = 0            # its first row within the route

    def solve(self, frequency_hz, crossings, roots, contracts, *, piece, ledger):
        """Hand one frequency's crossings to the native T4 solve; yield the exits in pieces of
        SourceRec12 rows (world frame, beta = exit power)."""
        import _spectral_kernels  # noqa: F401  (the solve's module; fail here, not mid-run)
        from camera_designer.emitter_ray_bundles import bundle_source_block
        from camera_designer.wave_t4_calibrations import (CALLER_QUEUE_BOUND, DRAIN_PIECE, iris_scene_tracer,
                                                          paint_iris_contexts)
        from camera_software.complex_optical_operators import install_source_mode_block
        from camera_software.optical_transport_graph import WaveReceptionContract, WaveReceptionPolicy
        e = self.entry
        lam = C_LIGHT / float(frequency_hz)
        root = crossings['root']
        rec = roots[root].astype(np.float64)
        origin = rec[:, :3]
        direction = rec[:, 4:7] / np.linalg.norm(rec[:, 4:7], axis=1, keepdims=True)
        o_l = self.frame.to_local(origin)
        d_l = self.frame.to_local(direction, direction=True)
        if np.any(d_l[:, 2] <= 0) or np.any(o_l[:, 2] >= self.start_z):
            raise ValueError('a coherent crossing must come from an emitter before the painted '
                             'aperture, travelling along its axis')
        t = (self.start_z - o_l[:, 2]) / d_l[:, 2]
        start = o_l + t[:, None] * d_l
        k = 2.0 * math.pi / lam
        # The captured ray's power: its beta at the region (pi beta: one native root traced once,
        # studio_caustic_photons.flux_scale), as an amplitude with the phase of its path.
        power = math.pi * crossings['beta'].astype(np.float64)
        amplitude = (np.sqrt(power) * np.exp(1j * k * t))[:, None]
        tags = np.arange(1, len(root) + 1, dtype=np.uint64)
        tr, solid_tail = iris_scene_tracer(self.aperture, lam, (0.0, 0.0, 1.0), 0.0, e['obstacle'])
        reception = WaveReceptionContract(policy=WaveReceptionPolicy.COHERENCE_CLASSES,
                                          exit_rays_per_contribution=float(e['exit_rays_per_contribution']),
                                          max_exit_rays=int(e['max_exit_rays']), capacity=1 << 16)
        paint_iris_contexts(tr, self.aperture, (0.0, 0.0, 1.0), 0.0, reception, solid_tail,
                            patch=float(e['patch_radius_m']), join=bool(e['join']), join_id=self.index + 1,
                            edge_aligned=bool(e['edge_aligned']))
        # Source modes: every emitter's ray-bundle contract, its rays bound to its modes.
        mode_index = np.zeros(len(root), np.uint32)
        block = None
        lanes = 0
        for g, (contract, members, tube, axis) in enumerate(contracts):
            sel = np.flatnonzero(members)
            if not len(sel):
                continue
            # The modes' transverse basis lives in the solve's frame, as the rays do.
            emitter_block, index = bundle_source_block(contract, len(sel), coherence_id=1 + 64 * g,
                                                       axis=self.frame.to_local(axis, direction=True), tube=tube)
            if block is not None:
                raise ValueError('one coherent emitter per painted aperture solve (several: next)')
            block = emitter_block
            mode_index[sel] = index
            lanes = len(contract.polarization_modes)
        install_source_mode_block(tr, tags, block, mode_indices=mode_index)
        tr.ensure_pipeline(max_children=1, min_amplitude=1e-30, seed=int(e['seed']), capture_wave_exit_states=True,
                           wave_grid_dx_m=float(e['grid_dx_m']), caller_queue_bound=CALLER_QUEUE_BOUND,
                           wave_cohort_lanes=max(1, min(32, lanes)))
        t0 = time.time()
        tr.submit_rays(start, d_l, amplitude, tags=tags, max_bounces=3, min_amplitude=1e-30, initial_path_len_m=t)
        rows, held = [], 0
        out_power, out_count = 0.0, 0
        while True:
            busy = tr.in_flight_count()
            chunk = np.asarray(tr.drain_wave_exit_states(DRAIN_PIECE))
            got = len(chunk) + len(tr.drain_records_raw(DRAIN_PIECE))
            if len(chunk):
                r = chunk.reshape(-1, 160).view(np.float32).reshape(-1, 40)
                p = np.sum(r[:, 30:34].astype(np.float64) ** 2, axis=1)
                out = np.zeros((len(r), 12), np.float32)
                out[:, :3] = self.frame.to_world(r[:, 8:11])
                out[:, 3] = 1.0
                out[:, 4:7] = self.frame.to_world(r[:, 12:15], direction=True)
                out[:, 8] = frequency_hz
                out[:, 10] = p
                rows.append(out); held += len(out)
                out_power += float(p.sum()); out_count += len(out)
                if held >= piece:
                    yield np.concatenate(rows); rows, held = [], 0
            if not busy and not got:
                break
            if not got:
                time.sleep(.005)
        if rows:
            yield np.concatenate(rows)
        reception_ledger = {}
        for stats in tr.wave_arena_stats():
            for key, value in stats["reception"].items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    reception_ledger[key] = (max(reception_ledger.get(key, 0), value) if key.endswith("_max_m")
                                             else reception_ledger.get(key, 0) + value)
        tr.stop_pipeline()
        ledger.append(dict(aperture=self.aperture.key, frequency_hz=float(frequency_hz), crossings=int(len(root)),
                           submitted_power=float(power.sum()), exit_rays=int(out_count), exit_power=out_power,
                           seconds=time.time() - t0, reception=reception_ledger))


class WaveRoute:
    """The route's GL side (route rows, crossing buffer, camera spheres) and its native solves."""

    def __init__(self, options, scene, wavelengths_um):
        self.options = dict(options)
        self.apertures = [PaintedAperture(i, entry) for i, entry in enumerate(options['apertures'])]
        offset = 0
        for ap in self.apertures:
            ap.first = offset
            offset += len(ap.rows)
        self.rows = np.concatenate([ap.rows for ap in self.apertures])
        self.first = None          # set when the rows join the scene's ScaleContext rows
        self.scene = scene
        self.wavelengths_um = tuple(float(w) for w in wavelengths_um)
        self.capacity = int(options['crossing_capacity'])
        self.crossing_buffer = 0
        self.sphere_buffer = 0
        self.ledger = []
        self.passes = []

    def append_to(self, contexts):
        """The scene's ScaleContext rows with the route's rows after them."""
        contexts = np.asarray(contexts, np.float32).reshape(-1, 8)
        self.first = len(contexts)
        return np.ascontiguousarray(np.vstack([contexts, self.rows]), np.float32)

    def _buffers(self):
        if self.crossing_buffer:
            return
        from OpenGL.GL import (glGenBuffers, glBindBuffer, glBufferData, GL_SHADER_STORAGE_BUFFER,
                               GL_DYNAMIC_DRAW, GL_STATIC_DRAW)
        self.crossing_buffer = int(glGenBuffers(1))
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.crossing_buffer)
        glBufferData(GL_SHADER_STORAGE_BUFFER, (HEADER_WORDS + self.capacity * RECORD_WORDS) * 4, None, GL_DYNAMIC_DRAW)
        self.sphere_buffer = int(glGenBuffers(1))
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.sphere_buffer)
        glBufferData(GL_SHADER_STORAGE_BUFFER, self.rows.nbytes, self.rows, GL_STATIC_DRAW)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)

    def _mode(self, prog, mode):
        from OpenGL.GL import glUseProgram, glGetUniformLocation, glUniform1i
        glUseProgram(prog)
        glUniform1i(glGetUniformLocation(prog, b'uWaveRouteMode'), int(mode))
        glUseProgram(0)

    def bind_forward(self, prog):
        """The forward program's route uniforms (mode 0) and crossing buffer."""
        from OpenGL.GL import (glUseProgram, glGetUniformLocation, glUniform1i, glUniform1ui,
                               glBindBufferBase, GL_SHADER_STORAGE_BUFFER)
        if self.first is None:
            raise ValueError('the route rows were never added to the scene contexts')
        self._buffers()
        glUseProgram(prog)
        glUniform1i(glGetUniformLocation(prog, b'uWaveRouteFirst'), int(self.first))
        glUniform1i(glGetUniformLocation(prog, b'uWaveRouteCount'), int(len(self.rows)))
        glUniform1i(glGetUniformLocation(prog, b'uWaveRouteMode'), 0)
        glUniform1ui(glGetUniformLocation(prog, b'uWaveCrossingCapacity'), self.capacity)
        glUseProgram(0)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BINDING, self.crossing_buffer)

    def bind_camera(self, prog):
        """The camera reads the route's spheres alone, at binding 8."""
        from OpenGL.GL import glGetUniformLocation, glUniform1i, glBindBufferBase, GL_SHADER_STORAGE_BUFFER
        self._buffers()
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, self.sphere_buffer)
        glUniform1i(glGetUniformLocation(prog, b'uWaveRouteFirst'), 0)
        glUniform1i(glGetUniformLocation(prog, b'uWaveRouteCount'), int(len(self.rows)))

    def _clear_crossings(self):
        from OpenGL.GL import (glBindBuffer, glClearBufferSubData, GL_SHADER_STORAGE_BUFFER, GL_R32UI,
                               GL_RED_INTEGER, GL_UNSIGNED_INT)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.crossing_buffer)
        glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, 0, HEADER_WORDS * 4, GL_RED_INTEGER,
                             GL_UNSIGNED_INT, np.zeros(1, np.uint32))
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)

    def _read_crossings(self):
        from OpenGL.GL import (glBindBuffer, glGetBufferSubData, glMemoryBarrier, GL_SHADER_STORAGE_BUFFER,
                               GL_BUFFER_UPDATE_BARRIER_BIT, GL_SHADER_STORAGE_BARRIER_BIT)
        # The forward pass wrote the buffer through shader storage: make it visible to the read.
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.crossing_buffer)
        header = np.frombuffer(glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, HEADER_WORDS * 4), np.uint32)
        count, dropped = int(header[0]), int(header[1])
        if dropped or count > self.capacity:
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
            raise RuntimeError(f'wave route crossing buffer overflowed ({count} crossings, capacity '
                               f'{self.capacity}): raise wave_route.crossing_capacity')
        raw = glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, HEADER_WORDS * 4, max(count, 1) * RECORD_WORDS * 4)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        words = np.frombuffer(raw, np.uint32).reshape(-1, RECORD_WORDS)[:count]
        floats = words.view(np.float32)
        return dict(point=floats[:, 0:3].copy(), direction=floats[:, 3:6].copy(), frequency=floats[:, 6].copy(),
                    beta=floats[:, 7].copy(), root=words[:, 8].astype(np.int64), sphere=words[:, 9].astype(np.int64),
                    bounce=words[:, 10].astype(np.int64), flags=words[:, 11].copy())

    def begin_capture(self, prog):
        from OpenGL.GL import glBindBufferBase, GL_SHADER_STORAGE_BUFFER
        self._buffers()
        self._clear_crossings()
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BINDING, self.crossing_buffer)
        self._mode(prog, 1)

    def _contracts(self, roots, frequency_hz, members_of):
        """(contract, member mask, tube, axis) per coherent emitter material among the crossings."""
        from camera_designer.emitter_ray_bundles import BundleCoherence
        from camera_designer.studio_native_emitters import material_ray_bundle
        geom, shade, _materials, triangles = self.scene[:4]
        mat_ids = np.ascontiguousarray(shade[:, 14]).view(np.uint32)
        tri = np.asarray(triangles, np.float64).reshape(-1, 3, 3)
        root_tri = roots[:, 7].astype(np.int64) - 1
        if np.any(root_tri < 0):
            raise ValueError('a wave route crossing came from a root with no emitting triangle')
        root_mat = mat_ids[root_tri]
        same_band = np.isclose(roots[:, 8].astype(np.float64), frequency_hz, rtol=2e-6, atol=0.0)
        out = []
        for material in np.unique(root_mat[members_of]):
            contract = material_ray_bundle(int(material), self.wavelengths_um)
            if contract is None or contract.coherence is not BundleCoherence.COHERENT:
                raise ValueError('the Studio wave route solves coherent emitters; an incoherent '
                                 'emitter needs a reception per ray (not wired)')
            tris = np.unique(root_tri[root_mat == material])
            area = float(np.sum(0.5 * np.linalg.norm(np.cross(tri[tris, 1] - tri[tris, 0],
                                                              tri[tris, 2] - tri[tris, 0]), axis=1)))
            band_roots = int(np.count_nonzero((root_mat == material) & same_band))
            normal = np.cross(tri[tris, 1] - tri[tris, 0], tri[tris, 2] - tri[tris, 0]).sum(axis=0)
            out.append((contract, root_mat == material, contract.tube(area, band_roots), normal))
        return out

    def trace_exits(self, prog, roots, *, rays, n_sources, trace):
        """After a captured photon population: solve its crossings and trace the exits.

        ``trace(rows)`` traces one piece of exit roots into the current photon map (photon flux
        = beta, the exit power).  Returns this pass's ledger."""
        self._mode(prog, 0)
        crossings = self._read_crossings()
        record = dict(version=VERSION, crossings=int(len(crossings['root'])), solves=[])
        if not len(crossings['root']):
            self.passes.append(record)
            return record
        if rays != n_sources:
            raise ValueError('a coherent wave route traces every root once per population '
                             f'(rays {rays}, roots {n_sources}): identical copies would add as amplitudes')
        indirect = (crossings['bounce'] != 0) | ((crossings['flags'] & (FLAG_SPECULAR | FLAG_DIFFUSE)) != 0)
        if np.any(indirect):
            raise ValueError(f'{int(indirect.sum())} wave route crossings did not come straight from their '
                             'emitter root; their phase is not k L')
        roots = np.asarray(roots, np.float32)
        self._mode(prog, 2)
        try:
            for ap in self.apertures:
                mine = (crossings['sphere'] >= ap.first) & (crossings['sphere'] < ap.first + len(ap.rows))
                for frequency in np.unique(crossings['frequency'][mine]):
                    sel = mine & (crossings['frequency'] == frequency)
                    part = {key: value[sel] for key, value in crossings.items()}
                    members = np.zeros(len(roots), bool); members[part['root']] = True
                    contracts = [(c, m[part['root']], tube, axis)
                                 for c, m, tube, axis in self._contracts(roots, float(frequency), members)]
                    for piece in ap.solve(float(frequency), part, roots, contracts,
                                          piece=int(self.options['exit_piece']), ledger=record['solves']):
                        trace(piece)
        finally:
            self._mode(prog, 0)
        self.passes.append(record)
        return record

    def summary(self):
        return dict(version=VERSION, apertures=[dict(key=ap.aperture.key, regions=len(ap.rows),
                                                     first_row=int((self.first or 0) + ap.first),
                                                     start_z_m=ap.start_z, parameters=ap.aperture.graph_parameters(),
                                                     center_m=[float(v) for v in ap.frame.center],
                                                     axis=[float(v) for v in ap.frame.world[2]])
                                                for ap in self.apertures],
                    passes=self.passes)

    def destroy(self):
        from OpenGL.GL import glDeleteBuffers
        for name in ('crossing_buffer', 'sphere_buffer'):
            buffer = getattr(self, name)
            if buffer:
                glDeleteBuffers(1, [buffer])
                setattr(self, name, 0)
