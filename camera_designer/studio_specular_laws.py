"""One smooth-dielectric law and one path-event record for every Studio lane.

The forward packet pass, the reactive pass, the demo sensor pass and the camera
pass used four hand-written copies of Fresnel/Snell. Each copy differed: the
camera used the entering formula on exit, the forward pass multiplied by
(1-F) after already choosing transmission with probability 1-F, and reflected
rays that pointed into the surface were resampled as diffuse. They all call
studio_smooth_dielectric now; explicit boundary media call it too.

Photons (forward) choose reflection with probability F and keep their weight,
so the estimator is analog. Camera radiance gains eta^2 on transmission
(radiance/n^2 is invariant), the existing studio_boundary_step convention.

Path events record which estimator owns a path. A specular (delta) event is
one that changes direction deterministically at an optical interface: a
dielectric reflection/refraction, a mirror, a conductor lobe, a delta PBR lobe,
or a transform-LUT redirect. A diffuse event is a sampled non-delta lobe. With
STUDIO_CAUSTICS on, light that reaches a non-delta surface through at least
one specular event and no diffuse event (L S+ D) is a caustic photon; the
camera gathers it and no longer counts that light by hitting the emitter.
"""
from __future__ import annotations
import numpy as np

VERSION = 'studio-specular-laws-v1'

SPECULAR_LAWS_GLSL = r'''
#ifndef STUDIO_CAUSTICS
#define STUDIO_CAUSTICS 0
#endif
// True after the last dielectric call changed medium optics (ni != nt);
// studio_last_fresnel is that call's reflection probability.
bool studio_boundary_optical=false;
float studio_last_fresnel=0.0;
// Path record: any specular event so far / any diffuse event so far.
bool studio_path_specular=false;
bool studio_path_diffuse=false;
void studio_path_reset(bool diffuse_start){studio_path_specular=false;studio_path_diffuse=diffuse_start;}
void studio_path_event_specular(){studio_path_specular=true;}
void studio_path_event_diffuse(){studio_path_diffuse=true;}
// L S+ D: the hit is a caustic receiver for photons arriving on this path.
bool studio_path_caustic(){return studio_path_specular && !studio_path_diffuse;}

// Exact unpolarized smooth dielectric. n faces the incident ray; ni is the
// incident side's index. Reflection with probability F (TIR: 1). Returns the
// camera radiance factor (eta^2 on transmission, else 1).
float studio_smooth_dielectric(inout vec3 rd,vec3 n,float ni,float nt,float xi,out bool transmitted){
    transmitted=false;
    studio_boundary_optical=(ni!=nt);studio_last_fresnel=0.0;
    if(ni==nt){transmitted=true;return 1.0;}
    float eta=ni/nt,ci=clamp(dot(-rd,n),0.0,1.0);
    float sin2=eta*eta*max(0.0,1.0-ci*ci);
    if(sin2>=1.0){studio_last_fresnel=1.0;rd=normalize(reflect(rd,n));return 1.0;}
    float ct=sqrt(max(0.0,1.0-sin2));
    float rs=(ni*ci-nt*ct)/max(ni*ci+nt*ct,1e-20);
    float rp=(nt*ci-ni*ct)/max(nt*ci+ni*ct,1e-20);
    float F=clamp(0.5*(rs*rs+rp*rp),0.0,1.0);studio_last_fresnel=F;
    if(xi<F){rd=normalize(reflect(rd,n));return 1.0;}
    rd=normalize(refract(rd,n,eta));transmitted=true;
    return eta*eta;
}
// Untagged legacy glass: one scalar index mat_in.w (no dispersion data),
// geometric normal +outside. Beer absorption belongs to the segment inside.
float studio_legacy_glass(inout vec3 rd,vec3 geom_n,float ior,float xi,out bool transmitted){
    bool interior=dot(rd,geom_n)>0.0;
    vec3 n=interior?-geom_n:geom_n;
    return studio_smooth_dielectric(rd,n,interior?ior:1.0,interior?1.0:ior,xi,transmitted);
}
#if STUDIO_CAUSTICS
// Caustic photon store, shared ABI with studio_caustic_photons.py:
// [0] count [1] dropped [2] index cursor [3] reserved, heads[H], index[2C], photons[C*12].
layout(std430,binding=26) buffer StudioCausticPhotons {uint studio_caustic[];};
uniform uint uCausticCapacity;
uniform uint uCausticHashSize;
uniform int uCausticCapture;
uniform float uCausticFluxScale;
uint studio_caustic_photon_base(){return 4u+uCausticHashSize+2u*uCausticCapacity;}
void studio_path_vertex(vec3 p,vec3 n,vec3 rd,vec4 packet,Tri t){
    if(uCausticCapture==0||!studio_path_caustic()||!(packet.z>0.0))return;
    uint i=atomicAdd(studio_caustic[0],1u);
    if(i>=uCausticCapacity){atomicAdd(studio_caustic[1],1u);return;}
    uint b=studio_caustic_photon_base()+i*12u;
    vec3 facing=dot(n,rd)<0.0?n:-n;
    studio_caustic[b+0u]=floatBitsToUint(p.x);studio_caustic[b+1u]=floatBitsToUint(p.y);studio_caustic[b+2u]=floatBitsToUint(p.z);
    studio_caustic[b+3u]=floatBitsToUint(facing.x);studio_caustic[b+4u]=floatBitsToUint(facing.y);studio_caustic[b+5u]=floatBitsToUint(facing.z);
    studio_caustic[b+6u]=floatBitsToUint(-rd.x);studio_caustic[b+7u]=floatBitsToUint(-rd.y);studio_caustic[b+8u]=floatBitsToUint(-rd.z);
    studio_caustic[b+9u]=floatBitsToUint(packet.x);
    studio_caustic[b+10u]=floatBitsToUint(packet.z*uCausticFluxScale);
    studio_caustic[b+11u]=floatBitsToUint(t.emissive.z);
}
// A photon pass owns only L S+ D: after a diffuse event the path is done.
bool studio_photon_path_done(){return uCausticCapture!=0&&studio_path_diffuse;}
#else
void studio_path_vertex(vec3 p,vec3 n,vec3 rd,vec4 packet,Tri t){}
bool studio_photon_path_done(){return false;}
#endif
'''


def smooth_dielectric(direction, normal, ni, nt, xi):
    """Reference of the GLSL law: (direction, camera_factor, transmitted, F)."""
    d=np.asarray(direction,float);n=np.asarray(normal,float)
    if ni==nt:return d,1.0,True,0.0
    eta=ni/nt;ci=float(np.clip(-d@n,0,1));sin2=eta*eta*max(0.,1-ci*ci)
    reflected=d-2*(d@n)*n
    if sin2>=1:return reflected/np.linalg.norm(reflected),1.0,False,1.0
    ct=np.sqrt(1-sin2)
    rs=(ni*ci-nt*ct)/(ni*ci+nt*ct);rp=(nt*ci-ni*ct)/(nt*ci+ni*ct)
    F=float(np.clip(.5*(rs*rs+rp*rp),0,1))
    if xi<F:return reflected/np.linalg.norm(reflected),1.0,False,F
    t=eta*d+(eta*ci-ct)*n
    return t/np.linalg.norm(t),eta*eta,True,F
