"""Explicit Studio interface media, using the native +normal/-normal convention.

Only meshes with an immutable authored boundary map opt in. Material indices
address the existing MatBuf. Air is -1, as in the native tracer. Untagged
legacy meshes/shaders retain their old path; this module has no side effects.
"""
from __future__ import annotations
import numpy as np
from mat_flags import MAX_SPECTRAL_BANDS
from .studio_specular_laws import SPECULAR_LAWS_GLSL

STUDIO_BOUNDARY_GLSL = SPECULAR_LAWS_GLSL + r'''
// TriGeom.v0.w / e1.w encode (positive / negative MatBuf ID + 2).
// Zero means a legacy untagged face, one means air (-1). The scene marker
// e2.w=4097 on its first triangle enables origin classification only.
bool studio_media_enabled() { return geom_tris.length()>0 && geom_tris[0].e2.w==4097.0; }
bool studio_boundary(Tri t) { return t.v0.w>=1.0 && t.e1.w>=1.0 && t.mat_out.w<0.999; }
int nearest_boundary(vec3 ro, vec3 rd, out float best);
int studio_origin_medium(vec3 ro, vec3 rd) {
    if(!studio_media_enabled()) return -1;
    float t; int hit=nearest_boundary(ro,rd,t);
    if(hit<0) return -1;
    Tri b=load_tri(hit);
    return int((dot(rd,b.normal.xyz)<0.0 ? b.v0.w : b.e1.w))-2;
}
// A MatBuf material at a ray's own frequency: linear between the two
// positive-frequency rows that bracket it (transport bands plus, for dispersive
// media, the dispersion knots material_db appends after them), clamped to the
// end rows outside -- the native mat_field_at_frequency rule over unordered
// rows. A row within 1e-4 (log) of the frequency is taken exactly, so a
// band-centre frequency reads its own transport row as before. Media read n
// and k through it; declared band-spectrum surfaces (SURFACE_SPECTRUM_GLSL
// mode 3) read their reflectance through it.
void studio_material_bracket(int material,float frequency,out int lo_row,out int hi_row,out float t) {
    int base=material*__STUDIO_MAX_BANDS__*12;
    int lo=-1,hi=-1,exact=-1; float flo=-1.0,fhi=1e38,best=1e-4;
    for(int band=0;band<__STUDIO_MAX_BANDS__;++band) {
        float f=mat_buf[base+band*12];
        if(f<=0.0) continue;
        float error=abs(log(max(frequency,1.0)/f));
        if(error<best) {best=error;exact=band;}
        if(f<=frequency&&f>flo) {flo=f;lo=band;}
        if(f>=frequency&&f<fhi) {fhi=f;hi=band;}
    }
    t=0.0;
    if(exact>=0) {lo=exact;hi=exact;}
    else if(lo<0&&hi<0) {lo=0;hi=0;}
    else if(lo<0) lo=hi;
    else if(hi<0) hi=lo;
    else t=clamp((frequency-flo)/max(fhi-flo,1.0),0.0,1.0);
    lo_row=base+lo*12; hi_row=base+hi*12;
}
vec2 studio_medium_row(int row){return vec2(max(mat_buf[row+7],1e-6),max(mat_buf[row+8],0.0));}
vec2 studio_medium_optics(int medium, float frequency) {
    if(medium<0) return vec2(1.0,0.0);
    int lo,hi; float t; studio_material_bracket(medium,frequency,lo,hi,t);
    return t==0.0 ? studio_medium_row(lo) : mix(studio_medium_row(lo),studio_medium_row(hi),t);
}
float studio_material_reflectance(int material,float frequency) {
    int lo,hi; float t; studio_material_bracket(material,frequency,lo,hi,t);
    return clamp(t==0.0 ? mat_buf[lo+2] : mix(mat_buf[lo+2],mat_buf[hi+2],t),0.0,1.0);
}
float studio_medium_transmittance(int medium,float frequency,float distance) {
    if(medium<0) return 1.0;
    float k=studio_medium_optics(medium,frequency).y;
    return exp(-4.0*3.14159265358979323846*k*frequency*max(distance,0.0)/299792458.0);
}
// The shared smooth-dielectric law (studio_specular_laws). The oriented
// normal faces the incident ray. Reflection/TIR keep medium; only successful
// transmission changes it. eta^2 is returned for camera-radiance transport.
bool studio_boundary_step(Tri t,inout vec3 rd,float frequency,float xi,
                          inout int medium,out float camera_factor) {
    bool front=dot(rd,t.normal.xyz)<0.0;
    int from=int(front?t.v0.w:t.e1.w)-2;
    int to=int(front?t.e1.w:t.v0.w)-2;
    camera_factor=1.0;
    if(medium!=from) return false; // invalid/overlapping authored topology
    vec3 n=normalize(front?t.normal.xyz:-t.normal.xyz);
    float ni=studio_medium_optics(from,frequency).x;
    float nt=studio_medium_optics(to,frequency).x;
    bool transmitted;
    camera_factor=studio_smooth_dielectric(rd,n,ni,nt,xi,transmitted);
    if(transmitted) medium=to;
    return true;
}
// A medium whose index differs between transport bands refracts each band
// along its own direction; one camera path can then carry only one band.
bool studio_medium_dispersive(int medium,int bands){
    if(medium<0||bands<2) return false;
    float n0=studio_medium_optics(medium,studio_band_frequency(0)).x;
    for(int i=1;i<bands;++i) if(studio_medium_optics(medium,studio_band_frequency(i)).x!=n0) return true;
    return false;
}
// Either side of this crossing disperses. A dynamically resolved (region)
// far side is not known before classification: treat it as dispersive.
bool studio_boundary_dispersive(Tri t,vec3 rd,int medium,int bands){
    if(bands<2) return false;
    if(studio_medium_dispersive(medium,bands)) return true;
    float far_side=dot(rd,t.normal.xyz)<0.0?t.e1.w:t.v0.w;
    if(far_side<1.0) return true;
    return studio_medium_dispersive(int(far_side)-2,bands);
}
'''.replace('__STUDIO_MAX_BANDS__',str(MAX_SPECTRAL_BANDS))


def validate_boundary_ranges(value, triangle_count, material_count):
    """Validate the stored, digest-covered ownership; never infer it from IDs."""
    if not isinstance(value,dict) or set(value)!={'version','ranges'} or value['version']!=1:
        raise ValueError('expected version 1 explicit boundary media')
    ranges=value['ranges']
    if not isinstance(ranges,list) or not ranges or len(ranges)>1024:
        raise ValueError('invalid explicit boundary range count')
    pairs=np.full((triangle_count,2),-2,np.int32)
    for item in ranges:
        if not isinstance(item,dict) or set(item)!={'start','count','positive','negative'}:
            raise ValueError('invalid explicit boundary range')
        if any(not isinstance(x,int) or isinstance(x,bool) for x in item.values()):
            raise ValueError('boundary indices must be integers')
        start,count,positive,negative=(item[k] for k in ('start','count','positive','negative'))
        if start<0 or count<1 or start+count>triangle_count or any(x< -1 or x>=material_count for x in (positive,negative)) :
            raise ValueError('boundary range/index outside saved geometry')
        if np.any(pairs[start:start+count]!=-2):raise ValueError('overlapping boundary membership')
        pairs[start:start+count]=positive,negative
    return pairs


def install_boundary_pairs(geom,pairs,valid,mapped_materials):
    """Retain explicit original membership through degenerate filtering."""
    retained=np.asarray(pairs,np.int32)[valid]
    for side,col in ((0,3),(1,7)):
        tagged=retained[:,side]>=-1
        encoded=np.zeros(len(retained),np.float32)
        encoded[tagged]=[1 if x==-1 else mapped_materials[int(x)]+2 for x in retained[tagged,side]]
        geom[:,col]=encoded
    return geom




def studio_medium_extinction(pbr_row, wavelength_um):
    """Existing authored RGB tint approximation, expressed as physical k.

    The canonical PBR-to-ray converter supplies its absorption coefficient.
    This is not a measured spectrum. k = sigma_a * lambda / (4*pi), so native
    MatBuf Beer propagation applies tint to the segment's actual medium.
    """
    from material_db import PBRBaseRecord, _pbr_to_ray_record
    pbr=np.asarray(pbr_row,np.float32)
    ray=_pbr_to_ray_record(PBRBaseRecord.from_buffer_copy(pbr.tobytes()))
    absorption=float(ray.refl_in[2])
    # The material's one spectrum (spectral_upsampling, colour audit step 5).
    from camera_designer.spectral_upsampling import reflectance_at
    chroma=float(np.clip(reflectance_at(pbr[:3],float(wavelength_um)*1000.),0.,1.))
    return absorption*(1.-chroma)*(float(wavelength_um)*1e-6)/(4.*np.pi)

