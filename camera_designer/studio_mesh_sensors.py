"""Any mesh as a sensor: declared subject triangles (sensor_back.MeshBack).

A scene may declare that some of its own triangles are a sensor -- a camera back, a film plane,
a card, a glass envelope -- as it declares that some are an iris or an emitter.  The sensor is
those triangles, nothing beside them: an arrival is a forward transport hit on one of them,
wherever the mesh goes and wherever it stops.  What the surface does with the light (absorb,
scatter, refract) is its material's business and is unchanged; the sensor only observes.

Declaration (``config['mesh_sensors']``)::

    {"version": 1, "capacity": 1048576,
     "sensors": camera_software.multisensor.Multisensor.mapping()["sensors"]}

Each sensor names subject triangle ordinals (the ordinals ``boundary_media`` ranges use);
``studio_photo_geometry`` resolves them to packed triangle rows through the same
original-index map the exact spheres and the vector back owner use.

The Studio arrival store and capture (owner, 2026-12-04): arrivals in the ordinary forward pass
at every bounce, as the multisensor's PathVertex / EndpointRecord ABI, never the caustic photon
store or photon passes.

Store: its own block, binding 27 (the forward stage declares 15 of the 96 compute storage blocks
this hardware allows, measured 2026-12-05; binding 27 is free in production).  Words::

    [0] count [1] dropped [2] sensor rows R [3] reserved, rows[R] (sorted packed rows),
    groups[R], vertices[C * 20] (PathVertex), endpoints[C * 16] (EndpointRecord)

A forward ray is one frequency, so one arrival is one PathVertex and one EndpointRecord: band
``studio_band_index`` (the dichroic prism's sensor), amplitude sqrt(P) e^(i 2 pi L f / c) with
P = packet energy x the population's flux scale x ``studio_band_photon_weight`` (the photon
gather's own flux).  ``L`` is the forward pass's path length, which is geometric: flags bit 0
says so (the forward pass does not carry optical path length through media).  Capture runs only
while ``uMeshSensorCapture`` is set, around an ordinary pass the owner dispatches; photon passes
never set it.
"""
from __future__ import annotations

import numpy as np

VERSION = 'studio-mesh-sensors-v1'
BINDING = 27
HEADER_WORDS = 4
VERTEX_WORDS = 20
ENDPOINT_WORDS = 16
FLAG_GEOMETRIC_PATH = 1

ARRIVAL_GLSL = r'''
// Mesh sensor arrivals (studio_mesh_sensors): one PathVertex + EndpointRecord per hit on a
// declared sensor triangle, in the ordinary forward pass only.
layout(std430,binding=27) buffer StudioMeshSensorArrivals {uint studio_msa[];};
uniform int uMeshSensorCapture;
uniform uint uMeshSensorCapacity;
uniform float uMeshSensorFluxScale;
int studio_mesh_sensor_group(int row){
    int lo=0, hi=int(studio_msa[2])-1;
    while(lo<=hi){
        int mid=(lo+hi)>>1; int r=int(studio_msa[4+mid]);
        if(r==row) return int(studio_msa[4+int(studio_msa[2])+mid]);
        if(r<row) lo=mid+1; else hi=mid-1;
    }
    return -1;
}
void studio_mesh_sensor_arrival(uint ray_id,int row,vec3 p,vec3 rd,vec3 geom_n,vec4 packet,float path_m,int bounce){
    if(uMeshSensorCapture==0||!(packet.z>0.0))return;
    int group=studio_mesh_sensor_group(row);
    if(group<0)return;
    float power=packet.z*uMeshSensorFluxScale*studio_band_photon_weight(packet.x);
    if(!(power>0.0))return;
    uint i=atomicAdd(studio_msa[0],1u);
    if(i>=uMeshSensorCapacity){atomicAdd(studio_msa[1],1u);return;}
    uint R=studio_msa[2];
    uint vb=4u+2u*R+i*20u;
    uint eb=4u+2u*R+uMeshSensorCapacity*20u+i*16u;
    float cycles=fract(path_m*(packet.x/2.99792458e8));
    float amp=sqrt(power);
    float re=amp*cos(6.283185307179586*cycles), im=amp*sin(6.283185307179586*cycles);
    int side=dot(rd,geom_n)>0.0?1:0;
    // PathVertex: pos, path_length_m, normal, pdf_fwd, dir_in, pdf_rev, dir_out, tri_id, group_id,
    // bounce_index, side, flags
    studio_msa[vb+0u]=floatBitsToUint(p.x);studio_msa[vb+1u]=floatBitsToUint(p.y);studio_msa[vb+2u]=floatBitsToUint(p.z);
    studio_msa[vb+3u]=floatBitsToUint(path_m);
    studio_msa[vb+4u]=floatBitsToUint(geom_n.x);studio_msa[vb+5u]=floatBitsToUint(geom_n.y);studio_msa[vb+6u]=floatBitsToUint(geom_n.z);
    studio_msa[vb+7u]=0u;
    studio_msa[vb+8u]=floatBitsToUint(rd.x);studio_msa[vb+9u]=floatBitsToUint(rd.y);studio_msa[vb+10u]=floatBitsToUint(rd.z);
    studio_msa[vb+11u]=0u;studio_msa[vb+12u]=0u;studio_msa[vb+13u]=0u;studio_msa[vb+14u]=0u;
    studio_msa[vb+15u]=uint(row);studio_msa[vb+16u]=uint(group);studio_msa[vb+17u]=uint(bounce);
    studio_msa[vb+18u]=uint(side);studio_msa[vb+19u]=1u;
    // EndpointRecord: subpath_id, band_id, group_id, vertex_index, pos, pathlen_m, dir, pdf,
    // amp_re, amp_im, cos_theta, stream_id
    studio_msa[eb+0u]=ray_id;studio_msa[eb+1u]=uint(studio_band_index(packet.x));
    studio_msa[eb+2u]=uint(group);studio_msa[eb+3u]=i;
    studio_msa[eb+4u]=floatBitsToUint(p.x);studio_msa[eb+5u]=floatBitsToUint(p.y);studio_msa[eb+6u]=floatBitsToUint(p.z);
    studio_msa[eb+7u]=floatBitsToUint(path_m);
    studio_msa[eb+8u]=floatBitsToUint(rd.x);studio_msa[eb+9u]=floatBitsToUint(rd.y);studio_msa[eb+10u]=floatBitsToUint(rd.z);
    studio_msa[eb+11u]=0u;
    studio_msa[eb+12u]=floatBitsToUint(re);studio_msa[eb+13u]=floatBitsToUint(im);
    studio_msa[eb+14u]=floatBitsToUint(abs(dot(rd,geom_n)));studio_msa[eb+15u]=0u;
}
'''

_FORWARD_HIT = ("                append_segment(ro, hp, packet.z);\n            }\n        }\n"
                "        Tri tri = studio_hit_tri(hit,hp);\n")


def with_mesh_sensor_arrivals(source):
    """The forward source with arrival capture at every forward hit (before the hit's material
    acts, so a sensor never changes transport)."""
    if 'StudioMeshSensorArrivals' in source:
        raise ValueError('mesh sensor arrivals already installed')
    if source.count('void main() {') != 1 or source.count(_FORWARD_HIT) != 1:
        raise ValueError('mesh sensor arrival seam changed: forward main hit')
    if source.index(_FORWARD_HIT) < source.index('void main() {'):
        raise ValueError('mesh sensor arrival seam changed: hit outside forward main')
    if 'int studio_band_index(' not in source or 'float studio_band_photon_weight(' not in source:
        raise ValueError('mesh sensor arrivals need the dichroic prism bands')
    source = source.replace('void main() {', ARRIVAL_GLSL + '\nvoid main() {', 1)
    return source.replace(_FORWARD_HIT, _FORWARD_HIT +
        "        studio_mesh_sensor_arrival(ray_id,hit,hp,rd,normalize(tri.normal.xyz),packet,path_len+best,bounce);\n", 1)


def settings(config):
    """None (no sensors) or the validated ``config['mesh_sensors']``: capacity and its Multisensor."""
    value = config.get('mesh_sensors')
    if value is None:
        return None
    from camera_software.multisensor import Multisensor
    if (not isinstance(value, dict) or value.get('version') != 1
            or not {'version', 'sensors'} <= set(value) <= {'version', 'sensors', 'capacity'}):
        raise ValueError('invalid mesh_sensors declaration')
    capacity = value.get('capacity', 1 << 20)
    if type(capacity) is not int or not 1 << 10 <= capacity <= 1 << 24:
        raise ValueError('mesh sensor capacity must be 1024..16777216')
    return dict(version=1, capacity=capacity,
                multisensor=Multisensor.from_mapping(dict(version=1, sensors=value['sensors'])))


def resolve_rows(ordinals, original_indices, object_offset, index_map=None):
    """Packed triangle rows of subject ordinals, through the original-index map
    (and the sphere-region compaction, when ``index_map`` is given)."""
    indices = np.asarray(original_indices, np.int64)
    ordinals = np.asarray(ordinals, np.int64)
    order = np.argsort(indices, kind='stable')
    at = np.searchsorted(indices[order], ordinals)
    found = (at < len(indices)) & (indices[order][np.minimum(at, len(indices) - 1)] == ordinals)
    if not np.all(found):
        raise ValueError('mesh sensor triangles are not wholly in the packed subject')
    rows = order[at] + int(object_offset)
    if index_map is not None:
        if np.any(index_map['exact'][rows]):
            raise ValueError('mesh sensor triangles were replaced by an exact sphere region')
        rows = index_map['old_to_new'][rows]
    return rows.astype(np.int64)


def words(capacity, n_rows):
    return HEADER_WORDS + 2 * int(n_rows) + int(capacity) * (VERTEX_WORDS + ENDPOINT_WORDS)


class MeshSensorArrivals:
    """GPU arrival store of one forward field state, and the reduced sensor exposures.

    ``capture`` runs one ordinary forward pass with capture on and reduces its arrivals on the
    sensors' declared cells (Multisensor.reduce); ``add`` weights a reduction (seconds of a
    timed slice, 1 for a pass) into the running exposure."""

    def __init__(self, multisensor, capacity, n_tris):
        from OpenGL.GL import glGenBuffers, glBindBuffer, glBufferData, GL_SHADER_STORAGE_BUFFER, GL_DYNAMIC_DRAW
        groups = multisensor.triangle_groups(n_tris)
        rows = np.flatnonzero(groups >= 0).astype(np.uint32)
        self.multisensor = multisensor
        self.capacity = int(capacity)
        self.rows = rows
        self.header = np.concatenate([np.array([0, 0, len(rows), 0], np.uint32), rows,
                                      groups[rows].astype(np.uint32)])
        self.buffer = glGenBuffers(1)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        glBufferData(GL_SHADER_STORAGE_BUFFER, words(self.capacity, len(rows)) * 4, None, GL_DYNAMIC_DRAW)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        self.exposure = None
        self.weight = 0.0
        self.captures = []
        self.last = None

    def capture_population(self, prog, emit_from, roots, pump, flux_scale, band_hz, population, repeats=1,
                           progress=None):
        """Every root of a population traced ``repeats`` times as an ordinary forward pass (one
        dispatch reads bdpt_sources[ray % roots], so a chunk's pump of count x repeats rays
        traces each of its roots repeats times with independent bounces), its arrivals reduced.  The roots go in chunks sized to the store: after each chunk the next is sized
        from the arrivals per root just measured (half the capacity expected), and a chunk that
        overflows is traced again at half its size, so no arrival is dropped and the population
        can be any size.  ``pump(n, chunk)`` traces n rays of the bound chunk (its own seed);
        ``emit_from(rows)`` binds a chunk's roots.  ``progress(dict)``, when given, hears every
        chunk (traced or retraced) as it completes."""
        roots = np.ascontiguousarray(roots, np.float32)
        total, lo, chunks, arrivals = None, 0, 0, 0
        # The first chunk carries a quarter of the store in rays (one arrival per ray at most
        # expected), so a root traced ``repeats`` times counts repeats times.
        size = max(1, self.capacity // (4 * int(repeats)))
        while lo < len(roots):
            hi = min(len(roots), lo + size)
            with emit_from(roots[lo:hi]) as count:
                reduced, n, dropped = self.capture(prog, lambda k: pump(k, chunks), count * int(repeats),
                                                   flux_scale, band_hz, population)
            if progress is not None:
                progress(dict(population=int(population), chunk=chunks, roots=(lo, hi), of=len(roots),
                              rays=(hi - lo) * int(repeats), arrivals=int(n), overflow=bool(dropped)))
            if dropped:
                if hi - lo == 1:
                    raise RuntimeError('one root overflows the mesh sensor arrival store')
                size = max(1, (hi - lo) // 2)
                continue
            total = reduced if total is None else [
                {**t, "field": t["field"] + r["field"], "intensity": t["intensity"] + r["intensity"],
                 "arrivals": t["arrivals"] + r["arrivals"]} for t, r in zip(total, reduced)]
            arrivals += n
            chunks += 1
            size = max(1, int(0.5 * self.capacity / max(n / (hi - lo), 1e-9)))
            lo = hi
        self.captures.append({"population": int(population), "rays": int(len(roots)) * int(repeats),
                              "roots": int(len(roots)), "arrivals": int(arrivals), "chunks": chunks})
        return total

    def capture(self, prog, pump, rays, flux_scale, band_hz, population):
        """One ordinary forward pass (``pump(rays)``) with arrivals captured: (reduction,
        arrivals, dropped); a store that overflowed reduces nothing (None)."""
        from OpenGL.GL import (glBindBuffer, glBufferSubData, glGetBufferSubData, glBindBufferBase,
                               glUseProgram, glGetUniformLocation, glUniform1i, glUniform1ui,
                               glUniform1f, glMemoryBarrier, glFinish, GL_SHADER_STORAGE_BUFFER,
                               GL_SHADER_STORAGE_BARRIER_BIT, GL_BUFFER_UPDATE_BARRIER_BIT)
        from bdpt_integrator import ENDPOINT_DTYPE
        from camera_software.multisensor import PATH_VERTEX_DTYPE
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, self.header.nbytes, self.header)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BINDING, self.buffer)
        glUseProgram(prog)
        glUniform1ui(glGetUniformLocation(prog, b'uMeshSensorCapacity'), self.capacity)
        glUniform1f(glGetUniformLocation(prog, b'uMeshSensorFluxScale'), float(flux_scale))
        glUniform1i(glGetUniformLocation(prog, b'uMeshSensorCapture'), 1)
        glUseProgram(0)
        try:
            pump(int(rays))
        finally:
            glUseProgram(prog)
            glUniform1i(glGetUniformLocation(prog, b'uMeshSensorCapture'), 0)
            glUseProgram(0)
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT)
        glFinish()
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self.buffer)
        count, dropped = np.frombuffer(glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 8), np.uint32)
        n = int(min(count, self.capacity))
        base = HEADER_WORDS + 2 * len(self.rows)
        vertices = np.frombuffer(glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, base * 4, n * VERTEX_WORDS * 4),
                                 PATH_VERTEX_DTYPE) if n else np.zeros(0, PATH_VERTEX_DTYPE)
        endpoints = np.frombuffer(glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,
                                  (base + self.capacity * VERTEX_WORDS) * 4, n * ENDPOINT_WORDS * 4),
                                  ENDPOINT_DTYPE) if n else np.zeros(0, ENDPOINT_DTYPE)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        if dropped:
            return None, n, int(dropped)
        return self.multisensor.reduce(vertices, endpoints, band_hz, population), n, 0

    def add(self, reduced, weight):
        """Running exposure: sum over captures of weight x intensity (and field), per sensor."""
        weight = float(weight)
        if self.exposure is None:
            self.exposure = [{"intensity": r["intensity"] * weight, "field": r["field"] * weight,
                              "arrivals": r["arrivals"]} for r in reduced]
        else:
            for e, r in zip(self.exposure, reduced):
                e["intensity"] += r["intensity"] * weight
                e["field"] += r["field"] * weight
                e["arrivals"] += r["arrivals"]
        self.weight += weight

    def save(self, path, divisor, normalization):
        """The sensors' exposures divided by ``divisor`` (loops, or passes)."""
        if self.exposure is None:
            return None
        arrays = {}
        for k, e in enumerate(self.exposure):
            arrays[f"sensor{k}_intensity"] = e["intensity"] / divisor
            arrays[f"sensor{k}_field"] = e["field"] / divisor
            arrays[f"sensor{k}_arrivals"] = np.int64(e["arrivals"])
            arrays[f"sensor{k}_axes"] = np.asarray(json_axes(self.multisensor.cells(k)))
        np.savez_compressed(path, normalization=np.asarray(normalization), divisor=np.float64(divisor),
                            captures=np.asarray(len(self.captures)), **arrays)
        return path

    def destroy(self):
        from OpenGL.GL import glDeleteBuffers
        glDeleteBuffers(1, [self.buffer])


def json_axes(cells):
    import json
    return json.dumps([list(c) for c in cells])
