"""Progressive caustic photon map for Studio photos (replaces the frozen voxel read).

Light reaching a non-delta surface through one or more specular events and no
diffuse event (L S+ D) cannot be found by area NEE (its shadow rays stop at
glass and mirrors) and is found by camera paths only by luck. The forward pass
already traces the native emitter roots through the shared specular laws
(studio_specular_laws); with STUDIO_CAUSTICS on it stores a photon at every
L S+ D vertex. The camera gathers them at each non-delta vertex with the same
BSDF as NEE:

    L(x, wo) = sum_p f(wi_p, wo) * Phi_p / (pi r^2)

Phi_p is the photon's flux in watts-per-band units of the emitter MatBuf: a
native root carries beta = area * L / count (cosine-weighted directions), so
tracing each root n/N times gives Phi = pi * beta * N / n per traced ray.

Design follows the native VCM merge (csrc/shaders/vcm_grid_build.comp.glsl,
vcm_merge.comp.glsl): photons are stored only at real non-delta surface
vertices, hashed by cell (size = radius), and merged only on the same
material, on the same side, within the plane gate 0.125 r.

Storage (one buffer, binding 26; ABI shared with studio_specular_laws):

    [0] count [1] dropped [2] index cursor [3] reserved
    heads[H]          after the build: start of the bucket's index range, or ~0 if empty
    index[2C]         per non-empty bucket: its photon count c, then c photon indices
    photons[C * 12]

The build is a counting sort into contiguous bucket ranges (count, allocate, scatter), so a
gather knows each bucket's size before it reads a photon.

Gather: an unbiased subsample (owner, 2026-12-04).  A dense caustic can put 10^4..10^5 photons
around one point; visiting all of them costs a path more than the GPU watchdog allows.  When the
27 buckets around p hold more than the ``visit_limit`` budget, each bucket gets a share k of the
budget in proportion to its size c and is visited by circular systematic sampling from a random
start: every photon is included with probability exactly k / c and weighed c / k, so the
estimate's expectation is the full sum.  A smaller budget costs variance, never bias; passes
(and the time slices of an exposure) average it away like the rest of the estimator.

Progressive, never frozen: each pass expires the previous map, traces a new
photon population with a new seed (and, when the caller refreshes the native
roots, new emission points), and shrinks the radius by the probabilistic
progressive photon mapping recurrence (Knaus and Zwicker 2011)
    r_{k+1}^2 = r_k^2 (k + alpha) / (k + 1),     k = 1, 2, ...
whose closed form is the native ray_tracer.cpp R0 (k+1)^((alpha-1)/2) law.
The sensor averages the per-pass estimates, so bias and variance both vanish
as passes accumulate.
"""
from __future__ import annotations
import math
import numpy as np

VERSION = 'studio-caustic-photons-v1'
BINDING = 26
RECORD_FLOATS = 12
HEADER_WORDS = 4

HASH_GLSL = r'''
uint studio_caustic_hash(ivec3 c){
    uint h=uint(c.x)*0x8da6b343u;
    h^=uint(c.y)*0xd8163841u;
    h^=uint(c.z)*0xcb1ab31fu;
    h^=h>>16;h*=0x7feb352du;h^=h>>15;
    return h&(uCausticHashSize-1u);
}
'''

# Camera gather; inserted after the opaque PBR helpers (it uses studio_pbr_eval).
GATHER_GLSL = HASH_GLSL + r'''
uniform float uCausticRadius;
uniform uint uCausticVisitLimit;
uniform uint uCausticSeed;
uint studio_caustic_mix(uint h){h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;return h;}
// Per-band sum over merge-eligible photons near p: irradiance (pbr=false,
// for a constant BRDF lobe applied by the caller) or outgoing radiance with
// the shared opaque PBR BSDF (pbr=true).  Over budget, an unbiased subsample
// (module docstring): bucket share k ~ c * budget / total, circular systematic
// sampling from a random start, weight c / k.
void studio_caustic_visit(vec3 p,vec3 n,vec3 wo,Tri t,bool pbr,out float l[8]){
    for(int i=0;i<8;++i)l[i]=0.0;
    float r=uCausticRadius;uint count=min(studio_caustic[0],uCausticCapacity);
    if(!(r>0.0)||count==0u)return;
    ivec3 center=ivec3(floor(p/r));uint material=floatBitsToUint(t.emissive.z);
    uint photon_base=studio_caustic_photon_base(),index_base=4u+uCausticHashSize;
    float area=3.14159265358979323846*r*r;
    uint start[27];uint size[27];uint total=0u;
    for(int k=0;k<27;++k){
        ivec3 cell=center+ivec3(k%3-1,(k/3)%3-1,k/9-1);
        uint head=studio_caustic[4u+studio_caustic_hash(cell)];
        start[k]=head;size[k]=head==0xffffffffu?0u:studio_caustic[index_base+head-1u];
        total+=size[k];
    }
    if(total==0u)return;
    uint budget=max(uCausticVisitLimit,1u);
    uint h=studio_caustic_mix(floatBitsToUint(p.x)^studio_caustic_mix(floatBitsToUint(p.y)
          ^studio_caustic_mix(floatBitsToUint(p.z)^(uCausticSeed*0x9e3779b9u))));
    for(int k=0;k<27;++k){
        uint c=size[k];
        if(c==0u)continue;
        ivec3 cell=center+ivec3(k%3-1,(k/3)%3-1,k/9-1);
        uint take=total<=budget?c:min(c,max(1u,uint(ceil(float(budget)*float(c)/float(total)))));
        float stride=float(c)/float(take),weight=stride;
        h=studio_caustic_mix(h+0x632be5abu);
        float origin=float(h&0x00ffffffu)/16777216.0*float(c);
        for(uint j=0u;j<take;++j){
            uint slot=uint(origin+float(j)*stride);
            if(slot>=c)slot-=c;
            if(slot>=c)slot=c-1u;
            uint photon=studio_caustic[index_base+start[k]+slot];
            if(photon>=count)continue;
            uint b=photon_base+photon*12u;
            vec3 q=vec3(uintBitsToFloat(studio_caustic[b]),uintBitsToFloat(studio_caustic[b+1u]),uintBitsToFloat(studio_caustic[b+2u]));
            if(any(notEqual(ivec3(floor(q/r)),cell)))continue;
            if(studio_caustic[b+11u]!=material)continue;
            vec3 d=q-p;float plane=dot(d,n);vec3 tangent=d-n*plane;
            if(abs(plane)>0.125*r||dot(tangent,tangent)>r*r)continue;
            vec3 pn=vec3(uintBitsToFloat(studio_caustic[b+3u]),uintBitsToFloat(studio_caustic[b+4u]),uintBitsToFloat(studio_caustic[b+5u]));
            if(dot(pn,n)<0.8)continue;
            vec3 wi=vec3(uintBitsToFloat(studio_caustic[b+6u]),uintBitsToFloat(studio_caustic[b+7u]),uintBitsToFloat(studio_caustic[b+8u]));
            if(dot(wi,n)<=0.0)continue;
            float frequency=uintBitsToFloat(studio_caustic[b+9u]);
            int band=studio_band_index(frequency);
            if(band<0||band>=8)continue;
            // Photon counting on the sensor the dichroics send it to (DichroicPrismBack).
            float flux=weight*uintBitsToFloat(studio_caustic[b+10u])*studio_band_photon_weight(frequency)/area;
            if(pbr){float pdf;flux*=studio_pbr_eval(t,wo,wi,n,studio_band_frequency(band),pdf);}
            l[band]+=flux;
        }
    }
}
void studio_caustic_irradiance(vec3 p,vec3 n,Tri t,out float e[8]){studio_caustic_visit(p,n,n,t,false,e);}
void studio_caustic_pbr(vec3 p,vec3 n,vec3 wo,Tri t,out float l[8]){studio_caustic_visit(p,n,wo,t,true,l);}
'''

BUILD_GLSL = r'''#version 430 core
layout(local_size_x=128) in;
layout(std430,binding=26) buffer StudioCausticPhotons {uint studio_caustic[];};
uniform uint uCausticCapacity;
uniform uint uCausticHashSize;
uniform float uCausticRadius;
uniform int uCausticBuildStage;   // 0 count per bucket, 1 allocate ranges, 2 scatter
''' + HASH_GLSL + r'''
void main(){
    uint i=gl_GlobalInvocationID.x+gl_GlobalInvocationID.y*gl_NumWorkGroups.x*128u;
    uint index_base=4u+uCausticHashSize;
    if(uCausticBuildStage==1){
        if(i>=uCausticHashSize)return;
        uint c=studio_caustic[4u+i];
        if(c==0u){studio_caustic[4u+i]=0xffffffffu;return;}
        uint s=atomicAdd(studio_caustic[2],c+1u);
        studio_caustic[index_base+s]=c;
        studio_caustic[4u+i]=s+1u+c;                     // the scatter fills downward
        return;
    }
    uint count=min(studio_caustic[0],uCausticCapacity);
    if(i>=count)return;
    uint b=4u+uCausticHashSize+2u*uCausticCapacity+i*12u;
    vec3 p=vec3(uintBitsToFloat(studio_caustic[b]),uintBitsToFloat(studio_caustic[b+1u]),uintBitsToFloat(studio_caustic[b+2u]));
    uint cell=studio_caustic_hash(ivec3(floor(p/uCausticRadius)));
    if(uCausticBuildStage==0){atomicAdd(studio_caustic[4u+cell],1u);return;}
    uint slot=atomicAdd(studio_caustic[4u+cell],0xffffffffu)-1u;   // ends at the range start
    studio_caustic[index_base+slot]=i;
}
'''


def subsample(sizes, budget, origins):
    """The gather's selection (GATHER_GLSL), for checking: per bucket the visited slots and the
    weight c / k.  ``origins`` are the random starts in [0, 1), one per bucket."""
    sizes = [int(c) for c in sizes]
    total = sum(sizes)
    out = []
    for c, u in zip(sizes, origins):
        if c == 0:
            out.append(([], 0.0))
            continue
        take = c if total <= budget else min(c, max(1, math.ceil(budget * c / total)))
        stride = c / take
        origin = np.float32(u) * np.float32(c)
        slots = []
        for j in range(take):
            slot = int(np.float32(origin + np.float32(j) * np.float32(stride)))
            slot = slot - c if slot >= c else slot
            slots.append(min(slot, c - 1))
        out.append((slots, stride))
    return out


def settings(config, *, default_on):
    """None (off) or the validated photon settings.

    Default on for corrected Studio transport; config['caustic_photons']=False
    keeps the legacy frozen forward-field read for old bit-parity.
    """
    value = config.get('caustic_photons', True if default_on else None)
    if value is None or value is False:
        return None
    base = dict(version=1, rays=65536, radius_fraction=0.004, alpha=2.0 / 3.0,
                capacity=1 << 20, visit_limit=1024, spectrum='band-lines', roots=None)
    if value is not True:
        if not isinstance(value, dict) or not set(value) <= set(base) or value.get('version', 1) != 1:
            raise ValueError('invalid caustic_photons settings')
        base.update(value)
    if type(base['rays']) is not int or not 1024 <= base['rays'] <= 1 << 22:
        raise ValueError('caustic photon rays must be 1024..4194304')
    # roots: the root budget of one population (native emitter roots are capped at 262144);
    # rays beyond it trace each root rays / roots times (flux pi N / n).  None: roots = rays.
    if base['roots'] is not None and (type(base['roots']) is not int
                                      or not 1024 <= base['roots'] <= min(base['rays'], 262144)):
        raise ValueError('caustic photon roots must be 1024..min(rays, 262144)')
    if not 0 < float(base['radius_fraction']) <= 0.1:
        raise ValueError('caustic radius fraction must be in (0, 0.1]')
    if type(base['visit_limit']) is not int or not 1 <= base['visit_limit'] <= 1 << 20:
        raise ValueError('caustic gather budget (visit_limit) must be 1..1048576 photons')
    if not 0 < float(base['alpha']) <= 1:
        raise ValueError('caustic alpha must be in (0, 1] (1 holds the radius fixed)')
    if type(base['capacity']) is not int or not 1 << 12 <= base['capacity'] <= 1 << 23:
        raise ValueError('caustic capacity must be 4096..8388608')
    # 'band-lines': every photon at its band centre (fixed transport as before).
    # 'continuous': each photon at its own wavelength, drawn from its source's
    # spectrum inside its band's bin (studio_native_emitters.continuous_root_frequencies).
    if base['spectrum'] not in ('band-lines', 'continuous'):
        raise ValueError("caustic photon spectrum must be 'band-lines' or 'continuous'")
    return base


def with_caustic_photons(source, *, camera):
    """Turn on photon capture (forward) or gather (camera) in a Studio source."""
    head = '#version 430 core\n'
    if source.count(head) != 1 or source[:source.index(head)].strip():
        raise ValueError('caustic photon seam changed: #version header')
    if '#define STUDIO_CAUSTICS 1' in source:
        raise ValueError('caustic photons already installed')
    if 'bool studio_path_caustic()' not in source:
        raise ValueError('caustic photons need the shared specular laws')
    source = source.replace(head, head + '#define STUDIO_CAUSTICS 1\n', 1)
    if camera:
        if 'bool studio_pbr_opaque(' not in source:
            raise ValueError('caustic gather needs the opaque PBR camera lane')
        if source.count('void main() {') != 1:
            raise ValueError('caustic photon seam changed: main')
        source = source.replace('void main() {', GATHER_GLSL + '\nvoid main() {', 1)
    return source


def radius_schedule(r0, alpha, passes):
    """Radii for passes 1..passes (Knaus-Zwicker recurrence, r_1 = r0)."""
    radii = [float(r0)]
    r2 = float(r0) ** 2
    for k in range(1, passes):
        r2 *= (k + alpha) / (k + 1.0)
        radii.append(math.sqrt(r2))
    return radii


def flux_scale(n_sources, n_rays):
    """pi * N / n: each of N roots traced n/N times, beta = area*L/count."""
    if n_sources <= 0 or n_rays <= 0 or n_rays % n_sources:
        raise ValueError('photon rays must be a positive multiple of the root count')
    return math.pi * n_sources / n_rays


def native_lens_photon_rows(records, geom, shade, root_frequencies_hz, transport_frequencies_hz,
                            *, context_kind=None):
    """Convert first post-optic native receiver strikes to Studio PhotonRec12.

    Submit each Studio SourceRec12 root once with amplitude sqrt(root beta),
    preserving its source index as src_id. Native complex power at a strike is
    then |amp|²; the existing Studio photon pass applies pi for one trace per
    cosine-sampled root. The native T1/T2 attenuation already lives in amp.
    """
    import _spectral_kernels as native
    from mat_flags import MAT_FLAG_SPECTRAL_REFLECTOR

    geom = np.asarray(geom, np.float32)
    shade = np.asarray(shade, np.float32)
    frequencies = np.asarray(root_frequencies_hz, np.float64).reshape(-1)
    transport = np.asarray(transport_frequencies_hz, np.float64).reshape(-1)
    if (geom.ndim != 2 or geom.shape[1] != 16 or shade.shape != geom.shape
            or not len(frequencies) or not np.isfinite(frequencies).all()
            or np.any(frequencies <= 0) or not len(transport)
            or not np.isfinite(transport).all() or np.any(transport <= 0)):
        raise ValueError('native lens photons need packed Studio geometry and source frequencies')
    root_lane = np.argmin(np.abs(frequencies[:, None] - transport[None, :]), axis=1)
    if not np.allclose(frequencies, transport[root_lane], rtol=2e-6, atol=0.):
        raise ValueError('native lens root frequency differs from its refracting T2 lane')
    required = ('kind', 'hit_tri', 'src_id', 'interaction_flags', 'amp_re',
                'amp_im', 'pos', 'normal', 'dir')
    if any(key not in records for key in required):
        raise ValueError('native lens photon records are incomplete')
    hits = np.asarray(records['hit_tri'], np.int64)
    sources = np.asarray(records['src_id'], np.int64)
    if np.any((sources < 0) | (sources >= len(frequencies))):
        raise ValueError('native lens photon source identity is outside the population')
    flags = np.asarray(records['interaction_flags'], np.uint32)
    if context_kind is None:
        context_kind = native.SCALE_CONTEXT_KIND_PARAMETRIC_LENS
    kinds = (context_kind if isinstance(context_kind, (tuple, list))
             else (context_kind,))
    supported = (native.SCALE_CONTEXT_KIND_PARAMETRIC_LENS,
                 native.SCALE_CONTEXT_KIND_PARAMETRIC_PRISM,
                 native.SCALE_CONTEXT_KIND_WAVE_HELMHOLTZ)
    if not kinds or any(kind not in supported for kind in kinds):
        raise ValueError('native photon receiver needs a T2 or T4 path boundary')
    context_bit = np.uint32(sum(1 << kind for kind in set(kinds)))
    non_delta = np.uint32(native.RAY_INTERACTION_NON_DELTA)
    eligible = ((np.asarray(records['kind']) == 0) & (hits >= 0)
                & (hits < len(geom)) & ((flags & context_bit) != 0)
                & ((flags & non_delta) == 0))
    indices = np.flatnonzero(eligible)
    if not len(indices):
        return np.zeros((0, RECORD_FLOATS), np.float32)
    tri = hits[indices]
    tri_flags = np.ascontiguousarray(geom[tri, 15]).view(np.uint32)
    receive = ((tri_flags & np.uint32(MAT_FLAG_SPECTRAL_REFLECTOR)) == 0
               ) & (shade[tri, 7] > .001) & (shade[tri, 1] > 0.)
    indices, tri = indices[receive], tri[receive]
    if not len(indices):
        return np.zeros((0, RECORD_FLOATS), np.float32)
    amplitudes = (np.asarray(records['amp_re'])[indices]
                  + 1j * np.asarray(records['amp_im'])[indices])
    if (amplitudes.ndim != 2 or amplitudes.shape[1] != len(transport)
            or not np.isfinite(amplitudes).all()):
        raise ValueError('native lens photon amplitudes must match finite transport bands')
    active = np.abs(amplitudes) > 1e-12
    if (np.any(np.count_nonzero(active, axis=1) > 1)
            or np.any(np.any(active, axis=1)
                      & ~active[np.arange(len(indices)), root_lane[sources[indices]]])):
        raise ValueError('one native photon root must carry its resolved spectral lane')
    power = np.sum(np.abs(amplitudes) ** 2, axis=1) * math.pi
    good = np.isfinite(power) & (power > 0.)
    indices, tri, power = indices[good], tri[good], power[good]
    rows = np.zeros((len(indices), RECORD_FLOATS), np.float32)
    rows[:, :3] = np.asarray(records['pos'], np.float32)[indices]
    rows[:, 3:6] = np.asarray(records['normal'], np.float32)[indices]
    rows[:, 6:9] = -np.asarray(records['dir'], np.float32)[indices]
    rows[:, 9] = frequencies[sources[indices]]
    rows[:, 10] = power
    material = np.ascontiguousarray(shade[tri, 14]).view(np.uint32)
    rows[:, 11] = material.view(np.float32)
    if not np.isfinite(rows[:, :11]).all():
        raise ValueError('native lens photon rows must be finite')
    return rows


def trace_native_lens_photons(scene, wavelengths_um, spheres, placed_lenses, roots,
                              *, max_bounces, seed, aperture_graph=None,
                              placed_prisms=(), timeout_s=420., diagnostics_out=None,
                              uv_surfaces=(), uv_pages_out=None):
    """Trace one Studio source population through installed native T2/T4.

    The caller owns root sampling and the progressive radius. Each SourceRec12
    row is submitted once, with complex amplitude squared equal to its beta.
    Drain while the pipeline runs so native record storage stays bounded.
    """
    import time
    from .studio_t5_scene import create_native_t5_tracer
    import _spectral_kernels as native

    roots = np.asarray(roots, np.float32)
    wavelengths = np.asarray(wavelengths_um, np.float64).reshape(-1)
    if (roots.ndim != 2 or roots.shape[1] != 12 or not len(roots)
            or not np.isfinite(roots).all() or np.any(roots[:, 10] < 0)
            or (not placed_lenses and not placed_prisms and aperture_graph is None)
            or not len(wavelengths)
            or type(max_bounces) is not int or max_bounces < 1
            or not np.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError('invalid native lens photon population')
    transport = 299792458. / (wavelengths * 1e-6)
    frequency = roots[:, 8].astype(np.float64)
    lane = np.argmin(np.abs(frequency[:, None] - transport[None, :]), axis=1)
    if not np.allclose(frequency, transport[lane], rtol=2e-6, atol=0.):
        raise ValueError('native lens root frequency differs from its refracting T2 lane')
    amplitude = np.zeros((len(roots), len(wavelengths)), np.complex128)
    amplitude[np.arange(len(roots)), lane] = np.sqrt(roots[:, 10].astype(np.float64))
    tracer = create_native_t5_tracer(scene, wavelengths, spheres,
                                     placed_lenses=placed_lenses, placed_prisms=placed_prisms,
                                     aperture_graph=aperture_graph)
    try:
        uv_groups = []
        if uv_pages_out is not None and not isinstance(uv_pages_out, dict):
            raise ValueError('native UV pages need a mutable result dictionary')
        for surface in uv_surfaces:
            if not isinstance(surface, dict) or set(surface) != {
                    'part', 'catalogue', 'triangle_indices', 'uv_coords'}:
                raise ValueError('invalid native UV surface')
            indices = np.asarray(surface['triangle_indices'], np.int32)
            coords = np.asarray(surface['uv_coords'], np.float32)
            if (indices.ndim != 1 or not 1 <= len(indices) <= 4096
                    or np.any(indices < 0) or np.any(indices >= len(scene[3]))
                    or coords.shape != (len(indices) * 6,)
                    or not np.isfinite(coords).all() or np.any(coords < 0)
                    or np.any(coords > 1)):
                raise ValueError('native UV surface differs from the Studio triangles')
            gid = tracer.register_tri_group(
                0, tri_indices=np.ascontiguousarray(indices),
                uv_image={'res': 256, 'uv_coords': np.ascontiguousarray(
                    coords.reshape(len(indices), 3, 2))})
            uv_groups.append((surface['part'], gid))
        tracer.ensure_pipeline(max_children=2, seed=int(seed),
                               min_amplitude=1e-12,
                               wave_cohort_lanes=len(wavelengths))
        from .studio_native_emitters import native_replay_origins
        tracer.submit_rays(native_replay_origins(roots),
                           roots[:, 4:7].astype(np.float64), amplitude,
                           src_ids=np.arange(len(roots), dtype=np.int32),
                           max_bounces=max_bounces, min_amplitude=1e-12,
                           max_children=2, seed=int(seed))
        deadline = time.monotonic() + timeout_s
        chunks = []
        field_records = 0
        screen_paths = {surface['part']: {name: np.zeros(len(wavelengths), np.int64)
                         for name in ('hits', 'prism', 'lens', 'wave',
                                      'prism_lens', 'prism_lens_wave')}
                        for surface in uv_surfaces} if diagnostics_out is not None else {}
        screen_triangles = {surface['part']: np.asarray(surface['triangle_indices'], np.int32)
                            for surface in uv_surfaces} if screen_paths else {}
        while True:
            records = tracer.drain_records(65536)
            if len(records['kind']):
                field_records += int(np.count_nonzero(records['kind'] == 3))
                if screen_paths:
                    hit = np.asarray(records['hit_tri'], np.int32)
                    source = np.asarray(records['src_id'], np.int32)
                    flags = np.asarray(records['interaction_flags'], np.uint32)
                    receiver = np.asarray(records['kind']) == 0
                    prism = (flags & np.uint32(1 << native.SCALE_CONTEXT_KIND_PARAMETRIC_PRISM)) != 0
                    lens = (flags & np.uint32(1 << native.SCALE_CONTEXT_KIND_PARAMETRIC_LENS)) != 0
                    wave = (flags & np.uint32(1 << native.SCALE_CONTEXT_KIND_WAVE_HELMHOLTZ)) != 0
                    for part, triangles in screen_triangles.items():
                        at_screen = receiver & np.isin(hit, triangles)
                        for name, path in (('hits', at_screen),
                                           ('prism', at_screen & prism),
                                           ('lens', at_screen & lens),
                                           ('wave', at_screen & wave),
                                           ('prism_lens', at_screen & prism & lens),
                                           ('prism_lens_wave', at_screen & prism & lens & wave)):
                            screen_paths[part][name] += np.bincount(
                                lane[source[path]], minlength=len(wavelengths))
                rows = native_lens_photon_rows(
                    records, scene[0], scene[1], frequency, transport,
                    context_kind=tuple(
                        kind for present, kind in (
                            (placed_lenses, native.SCALE_CONTEXT_KIND_PARAMETRIC_LENS),
                            (placed_prisms, native.SCALE_CONTEXT_KIND_PARAMETRIC_PRISM),
                            (aperture_graph if not (placed_lenses or placed_prisms) else None,
                             native.SCALE_CONTEXT_KIND_WAVE_HELMHOLTZ))
                        if present))
                if len(rows):
                    chunks.append(rows)
            if not tracer.in_flight_count() and not len(records['kind']):
                break
            if time.monotonic() > deadline:
                raise TimeoutError('native lens photon population exceeded its transport deadline')
            if not len(records['kind']):
                time.sleep(.001)
        if uv_pages_out is not None:
            for part, gid in uv_groups:
                if part in uv_pages_out:
                    raise ValueError('native UV screen part appears twice')
                uv_pages_out[part] = tracer.get_group_uv_image(gid)
        if diagnostics_out is not None:
            arenas = tracer.wave_arena_stats() if aperture_graph is not None else ()
            diagnostics_out.update(
                field_records=field_records,
                active_wave_arenas=sum(int(arena['generation'] > 0) for arena in arenas),
                wave_state_bytes=sum(int(arena['state_float_count'])*4 for arena in arenas),
            )
            if screen_paths:
                diagnostics_out['screen_paths'] = {
                    part: {name: counts.tolist() for name, counts in paths.items()}
                    for part, paths in screen_paths.items()}
        return (np.concatenate(chunks) if chunks
                else np.zeros((0, RECORD_FLOATS), np.float32))
    finally:
        tracer.stop_pipeline()


class CausticPhotonMap:
    """GPU photon store, hash and per-pass radius for one forward field state."""

    def __init__(self, options, bounds):
        from OpenGL.GL import (glGenBuffers, glBindBuffer, glBufferData,
                               GL_SHADER_STORAGE_BUFFER, GL_DYNAMIC_DRAW, GL_COMPUTE_SHADER)
        self.options = dict(options)
        self.capacity = int(options['capacity'])
        self.hash_size = 1 << max(12, int(math.ceil(math.log2(2 * self.capacity))))
        lo, hi = (np.asarray(b, np.float64) for b in bounds)
        diagonal = float(np.linalg.norm(hi - lo))
        if not diagonal > 0:
            raise ValueError('caustic photons need finite scene bounds')
        self.r0 = float(options['radius_fraction']) * diagonal
        self.alpha = float(options['alpha'])
        self.passes = 0
        self.radius = 0.0
        self.last = {}
        words = HEADER_WORDS + self.hash_size + self.capacity * (2 + RECORD_FLOATS)
        self.words = words
        self.buffer = int(glGenBuffers(1))
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        glBufferData(GL_SHADER_STORAGE_BUFFER, words * 4, None, GL_DYNAMIC_DRAW)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        from demo_pluck_gl import _prog
        from OpenGL.GL import glGetProgramiv, GL_LINK_STATUS
        self.build_prog = _prog((BUILD_GLSL, GL_COMPUTE_SHADER))
        if not glGetProgramiv(self.build_prog, GL_LINK_STATUS):
            raise RuntimeError('caustic photon hash build did not link')
        self.root_buffer = int(glGenBuffers(1))

    def emit_from(self, state, rows):
        """Pump context for one photon population: one native root per ray.

        The forward pass reads bdpt_sources[ray % uSourceCount]. The photon
        roots are their own population (own seed, one root per photon), bound
        in the source slot only while the photons are traced; the field's
        NEE/forward population and its count are restored afterwards.
        """
        import contextlib
        from OpenGL.GL import (glBindBuffer, glBufferData, glUseProgram, glUniform1i,
                               glGetUniformLocation, GL_SHADER_STORAGE_BUFFER, GL_STREAM_DRAW)
        rows = np.ascontiguousarray(rows, np.float32)
        if rows.ndim != 2 or rows.shape[1] != 12 or not len(rows):
            raise ValueError('caustic photon roots must be SourceRec12 rows')
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.root_buffer)
        glBufferData(GL_SHADER_STORAGE_BUFFER, rows.nbytes, rows, GL_STREAM_DRAW)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        @contextlib.contextmanager
        def bound():
            original, count = state['ssbo'][5], int(state['n_sources'])
            prog = state['prog']
            state['ssbo'][5] = self.root_buffer
            glUseProgram(prog); glUniform1i(glGetUniformLocation(prog, b'uSourceCount'), len(rows)); glUseProgram(0)
            try:
                yield len(rows)
            finally:
                state['ssbo'][5] = original
                glUseProgram(prog); glUniform1i(glGetUniformLocation(prog, b'uSourceCount'), count); glUseProgram(0)
        return bound()

    def _uniforms(self, prog):
        from OpenGL.GL import glGetUniformLocation, glUniform1ui
        glUniform1ui(glGetUniformLocation(prog, b'uCausticCapacity'), self.capacity)
        glUniform1ui(glGetUniformLocation(prog, b'uCausticHashSize'), self.hash_size)

    def _clear(self):
        from OpenGL.GL import (glBindBuffer, glClearBufferSubData, GL_SHADER_STORAGE_BUFFER,
                               GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, 0, HEADER_WORDS * 4,
                             GL_RED_INTEGER, GL_UNSIGNED_INT, np.zeros(1, np.uint32))
        # heads count photons first (studio_caustic_photons BUILD_GLSL stage 0)
        glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, HEADER_WORDS * 4, self.hash_size * 4,
                             GL_RED_INTEGER, GL_UNSIGNED_INT, np.zeros(1, np.uint32))
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)

    def _build_hash(self):
        from OpenGL.GL import (glUseProgram, glGetUniformLocation, glUniform1f, glUniform1i,
                               glBindBufferBase, glDispatchCompute, glMemoryBarrier,
                               GL_SHADER_STORAGE_BUFFER, GL_SHADER_STORAGE_BARRIER_BIT)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BINDING, self.buffer)
        glUseProgram(self.build_prog)
        self._uniforms(self.build_prog)
        glUniform1f(glGetUniformLocation(self.build_prog, b'uCausticRadius'), self.radius)
        stage = glGetUniformLocation(self.build_prog, b'uCausticBuildStage')
        for build_stage, items in ((0, self.capacity), (1, self.hash_size), (2, self.capacity)):
            glUniform1i(stage, build_stage)
            groups = max(1, (items + 127) // 128)
            gx = min(groups, 65535)
            glDispatchCompute(gx, (groups + gx - 1) // gx, 1)
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT)
        glUseProgram(0)

    def load_native_rows(self, rows, *, rays):
        """Publish native T2 receiver photons into the existing Studio hash."""
        from OpenGL.GL import (glBindBuffer, glBufferSubData,
                               GL_SHADER_STORAGE_BUFFER)
        rows = np.ascontiguousarray(rows, np.float32)
        if (rows.ndim != 2 or rows.shape[1] != RECORD_FLOATS
                or not np.isfinite(rows[:, :11]).all() or len(rows) > self.capacity
                or type(rays) is not int or rays < 0 or (rays == 0 and len(rows) > 0)):
            raise ValueError('invalid native caustic photon population')
        # One launched root may deposit at more than one diffuse hit after T2/T4
        # interactions. Capacity bounds rows; rays counts independent launches.
        self.radius = radius_schedule(self.r0, self.alpha, self.passes + 1)[-1]
        self._clear()
        offset = (HEADER_WORDS + self.hash_size + 2 * self.capacity) * 4
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 8,
                        np.asarray([len(rows), 0], np.uint32))
        if len(rows):
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, offset, rows.nbytes, rows)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        self._build_hash()
        self.passes += 1
        self.last = dict(version=VERSION, pass_index=self.passes, rays=rays,
                         photons=len(rows), dropped=0, radius_m=self.radius,
                         r0_m=self.r0, alpha=self.alpha)
        return self.last

    def rebake(self, state, pump, *, n_sources, after=None, once=False):
        """Expire the map, trace one new photon population, rebuild the hash.

        ``after(rays)``, when given, runs once the population is traced and before the hash is
        built: further populations it traces land in this pass's map (the wave exits of
        ``studio_wave_route``).  ``once`` traces every root exactly once (a coherent population,
        whose identical copies would add as amplitudes)."""
        from OpenGL.GL import (glUseProgram, glGetUniformLocation, glUniform1i, glUniform1f,
                               glBindBufferBase, glMemoryBarrier,
                               GL_SHADER_STORAGE_BUFFER, GL_SHADER_STORAGE_BARRIER_BIT,
                               glBindBuffer, glGetBufferSubData)
        rays = int(self.options['rays'])
        rays = n_sources if once else max(n_sources, rays - rays % n_sources)
        k = self.passes + 1
        self.radius = radius_schedule(self.r0, self.alpha, k)[-1]
        self._clear()
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BINDING, self.buffer)
        prog = state['prog']
        glUseProgram(prog)
        self._uniforms(prog)
        glUniform1i(glGetUniformLocation(prog, b'uCausticCapture'), 1)
        glUniform1f(glGetUniformLocation(prog, b'uCausticFluxScale'), flux_scale(n_sources, rays))
        glUseProgram(0)
        try:
            pump(rays)
            if after is not None:
                after(rays)
        finally:
            glUseProgram(prog)
            glUniform1i(glGetUniformLocation(prog, b'uCausticCapture'), 0)
            glUseProgram(0)
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT)
        self._build_hash()
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        header = np.frombuffer(glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 8), np.uint32)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        self.passes = k
        self.last = dict(version=VERSION, pass_index=k, rays=rays, photons=int(min(header[0], self.capacity)),
                         dropped=int(header[1]), radius_m=self.radius, r0_m=self.r0, alpha=self.alpha)
        return self.last

    def bind_camera(self, prog):
        from OpenGL.GL import glBindBufferBase, glGetUniformLocation, glUniform1f, glUniform1ui, GL_SHADER_STORAGE_BUFFER
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BINDING, self.buffer)
        self._uniforms(prog)
        glUniform1f(glGetUniformLocation(prog, b'uCausticRadius'), self.radius if self.passes else 0.0)
        glUniform1ui(glGetUniformLocation(prog, b'uCausticVisitLimit'), int(self.options['visit_limit']))
        glUniform1ui(glGetUniformLocation(prog, b'uCausticSeed'), int(self.passes) & 0xFFFFFFFF)

    def photons(self):
        """Read back the current photon records (diagnostics and tests)."""
        from OpenGL.GL import glBindBuffer, glGetBufferSubData, GL_SHADER_STORAGE_BUFFER
        count = int(self.last.get('photons', 0))
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        offset = (HEADER_WORDS + self.hash_size + 2 * self.capacity) * 4
        raw = glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, offset, max(count, 1) * RECORD_FLOATS * 4)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        return np.frombuffer(raw, np.float32).reshape(-1, RECORD_FLOATS)[:count].copy()

    def destroy(self):
        from OpenGL.GL import glDeleteBuffers, glDeleteProgram
        if self.buffer:
            glDeleteBuffers(1, [self.buffer])
            self.buffer = 0
        if self.build_prog:
            glDeleteProgram(self.build_prog)
            self.build_prog = 0
        if getattr(self, 'root_buffer', 0):
            glDeleteBuffers(1, [self.root_buffer])
            self.root_buffer = 0
