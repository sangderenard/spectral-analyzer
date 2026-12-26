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
    if not 0 < float(base['alpha']) < 1:
        raise ValueError('caustic alpha must be in (0, 1)')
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

    def rebake(self, state, pump, *, n_sources, after=None, once=False):
        """Expire the map, trace one new photon population, rebuild the hash.

        ``after(rays)``, when given, runs once the population is traced and before the hash is
        built: further populations it traces land in this pass's map (the wave exits of
        ``studio_wave_route``).  ``once`` traces every root exactly once (a coherent population,
        whose identical copies would add as amplitudes)."""
        from OpenGL.GL import (glUseProgram, glGetUniformLocation, glUniform1i, glUniform1f,
                               glBindBufferBase, glDispatchCompute, glMemoryBarrier,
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
