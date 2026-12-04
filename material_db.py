"""material_db.py
================
Central material registry with chunked tensor export.

``Material.maxwell_patch`` declarations are intentionally cold metadata.  The
future localized Maxwell compiler resolves them into a separate cache-addressed
artifact table as documented in ``MAXWELL_PATCH_CONTEXT.md``.  They must not be
added to every PBR/spectral row or evaluated in the hot material lookup.

Architecture
------------
Every material in the scene is registered by name once at startup.  At the
end of registration the database renders all materials into **chunked**
(property-group-major) float32 tensors.  These tensors are the ONE source
of truth consulted by the hot graphics loop — they are plain row-indexable
arrays, NOT keyed lookups, NOT runtime profile resolutions.

    pbr_chunk[mat_ids, 8:11]     # ← what a hot loop actually does

All spectral profile resolution (SPD → linear sRGB), all enamel packing,
all derived-shader downsamples are performed once inside build_tensors()
before the first frame.  Nothing in the draw loop ever queries the
EmissionProfileDatabase or any other auxiliary store.

Chunked layout (NOT interleaved / AoS)
---------------------------------------
For N registered materials each tensor is shape (N, stride_floats):

    pbr_chunk         (N, 16)            — full authored PBR record
    texture_stack     (N, 16)            — optional base-shader texture stack
    phong_compat      (N, 16)            — DOWNSTREAM-ONLY Phong sink
    raymat_compat     (N, 16)            — DOWNSTREAM-ONLY raytracer sink
    spectral_chunk    (N, MAX_BANDS, 12) — per-frequency-band properties
    enamel_chunk      (N,  8)            — thin-film enamel coating

The `_compat` chunks are NOT alternative authoring formats; they are
strictly post-conversion prebakes for shader paths that cannot consume the
full PBR record.  Authors never write to them, never consult them, and
never name their fields in YAML.  A shader that only knows Phong samples
phong_compat; a shader that only knows mat11 samples raymat_compat.  Both
were derived from the same PBR + spectral records at startup.

ctypes structures
-----------------
Each chunk row is defined as a ctypes.Structure whose binary layout is
identical whether the buffer is handed to an OpenGL SSBO, a C extension, or
consumed as a numpy view via np.frombuffer.  The corresponding GLSL struct
is documented inline.

GLSL binding sketch (std430)
----------------------------
    // binding = 10
    layout(std430, binding=10) readonly buffer PBRChunk   { float pbr[];      };
    // binding = 11  (phong_compat — downstream-only)
    layout(std430, binding=11) readonly buffer PhongChunk { float phong[];    };
    // binding = 12  (raymat_compat — downstream-only)
    layout(std430, binding=12) readonly buffer RayChunk   { float ray[];      };
    // binding = 13
    layout(std430, binding=13) readonly buffer SpecChunk  { float spectral[]; };
    // binding = 14
    layout(std430, binding=14) readonly buffer EnamChunk  { float enamel[];   };

    // Accessors (PBR example):
    vec3 mat_albedo(int id) {
        int base = id * 16;
        return vec3(pbr[base], pbr[base+1], pbr[base+2]);
    }

Compatibility extraction (post-bake, for legacy callers only)
-------------------------------------------------------------
    db.as_compat_mat11(name)     → 11-float32 array (legacy raytracer feed)
    db.as_compat_phong(name)     → dict with Phong uniform keys
    db.compat_mat11_tensor()     → (N, 11) float32 for all materials
"""
from __future__ import annotations

import ctypes
import hashlib
import struct as _struct
from typing import Any, Callable, Dict, List, Optional, Union
from dataclasses import dataclass, field

import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────────

# Compile-time max spectral bands per material.  Imported from `mat_flags` so
# the GLSL preamble, the C++ generated header, and this Python registry all
# share one source of truth.  Runtime n_bands is honored as a power-of-two
# ≤ MAX_SPECTRAL_BANDS (1, 2, 4, 8, 16, 32).
from mat_flags import MAX_SPECTRAL_BANDS  # noqa: E402  (re-exported below)
MAX_SPECTRAL_BANDS: int = MAX_SPECTRAL_BANDS  # type: ignore[no-redef]

# ─────────────────────────────────────────────────────────────────────────────
# ctypes record structures
# Each field group is vec4-aligned (4×float = 16 bytes) for std430 safety.
# _pack_ = 4 prevents the compiler from inserting platform-specific padding.
# ─────────────────────────────────────────────────────────────────────────────

class PBRBaseRecord(ctypes.Structure):
    """16 floats = 64 bytes (4 × vec4).

    GLSL equivalent:
        struct PBRBase {
            vec4 albedo_rough;     // xyz=albedo, w=roughness
            vec4 metal_trans_ior;  // x=metallic, y=transmission, z=ior, w=opacity
            vec4 emission;         // xyz=emission_rgb, w=_pad
            vec4 _reserved;        // flags / texture ids (future)
        };
    """
    _pack_ = 4
    _fields_ = [
        # vec4 0
        ('albedo',       ctypes.c_float * 3),  # linear sRGB [0,1]
        ('roughness',    ctypes.c_float),       # 0=mirror, 1=Lambertian
        # vec4 1
        ('metallic',     ctypes.c_float),       # 0=dielectric, 1=conductor
        ('transmission', ctypes.c_float),       # bulk transmittance [0,1]
        ('ior',          ctypes.c_float),       # index of refraction
        ('opacity',      ctypes.c_float),       # 1=opaque, 0=fully transparent
        # vec4 2
        ('emission',     ctypes.c_float * 3),  # self-emission RGB
        ('_pad0',        ctypes.c_float),
        # vec4 3  (reserved — shader flags, atlas UVs, etc.)
        ('_reserved',    ctypes.c_float * 4),
    ]

assert ctypes.sizeof(PBRBaseRecord) == 16 * 4, "PBRBaseRecord layout broken"


class PhongRecord(ctypes.Structure):
    """16 floats = 64 bytes (4 × vec4).

    GLSL equivalent:
        struct Phong {
            vec4 params;       // x=ambient, y=spec_strength, z=shininess, w=grain
            vec4 inner_color;  // xyz=back-face tint, w=_pad
            vec4 mtl_specular; // xyz=authored Ks, w=presence flag
            vec4 mtl_ambient;  // xyz=authored Ka, w=presence flag
        };
    """
    _pack_ = 4
    _fields_ = [
        # vec4 0
        ('ambient',       ctypes.c_float),
        ('spec_strength', ctypes.c_float),
        ('shininess',     ctypes.c_float),
        ('grain',         ctypes.c_float),
        # vec4 1
        ('inner_color',   ctypes.c_float * 3),  # back-face / inner surface tint
        ('_pad0',         ctypes.c_float),
        # vec4 2-3: zero for catalogue rows; OBJ imports opt in per term.
        ('mtl_specular',  ctypes.c_float * 3),
        ('mtl_has_ks',    ctypes.c_float),
        ('mtl_ambient',   ctypes.c_float * 3),
        ('mtl_has_ka',    ctypes.c_float),
    ]

assert ctypes.sizeof(PhongRecord) == 16 * 4, "PhongRecord layout broken"


class RayMatRecord(ctypes.Structure):
    """20 floats = 80 bytes (5 × vec4).

    Extends mat11 with full emissive/flag support for the 8×vec4 Tri format.

    GLSL equivalent:
        struct RayMat {
            vec4 refl_in;    // xyz=reflectivity/diffusion/absorption (front), w=_pad
            vec4 refl_out;   // xyz=reflectivity/diffusion/absorption (back),  w=_pad
            vec4 albedo;     // xyz=surface albedo RGB, w=_pad
            vec4 ior_opac;   // x=ior, y=opacity, z=mat_flags(uint as float), w=_pad
            vec4 emissive;   // xyz=emissive_rgb, w=reactive_shift_hz
        };
    Column map for legacy mat11:
        [0,1,2] = refl_in   → mat11[0:3]
        [4,5,6] = refl_out  → mat11[3:6]
        [8,9,10]= albedo    → mat11[6:9]
        [12]    = ior       → mat11[9]
        [13]    = opacity   → mat11[10]
    mat16 extension:
        [14]    = mat_flags (uint bits stored as float)
        [16,17,18] = emissive_rgb
        [19]    = reactive_shift_hz
    """
    _pack_ = 4
    _fields_ = [
        # vec4 0
        ('refl_in',         ctypes.c_float * 3),   # front: reflectivity, diffusion, absorption
        ('_pad0',           ctypes.c_float),
        # vec4 1
        ('refl_out',        ctypes.c_float * 3),   # back:  reflectivity, diffusion, absorption
        ('_pad1',           ctypes.c_float),
        # vec4 2
        ('albedo',          ctypes.c_float * 3),   # surface albedo RGB
        ('_pad2',           ctypes.c_float),
        # vec4 3
        ('ior',             ctypes.c_float),
        ('opacity',         ctypes.c_float),
        ('mat_flags',       ctypes.c_float),        # uint bits stored as float
        ('_pad3',           ctypes.c_float),
        # vec4 4
        ('emit_profile_idx',  ctypes.c_float),     # float(int) index into EmissionProfileDatabase; -1 = none
        ('remit_profile_idx', ctypes.c_float),     # float(int) index into EmissionProfileDatabase for re-emission; -1 = none
        ('_pad4',             ctypes.c_float),
        ('reactive_shift_hz', ctypes.c_float),     # Stokes shift Hz (0=non-reactive)
    ]

assert ctypes.sizeof(RayMatRecord) == 20 * 4, "RayMatRecord layout broken"


class SpectralBandRecord(ctypes.Structure):
    """12 floats = 48 bytes (3 × vec4) — one frequency band.

    GLSL equivalent:
        struct SpectralBand {
            vec4 freq;    // x=center_hz, y=bandwidth_hz, z=reflectance, w=transmittance
            vec4 diff;    // x=diffuse_frac, y=emission, z=reemission, w=ior_real
            vec4 extra;   // x=ior_imag, yzw=_pad
        };
    """
    _pack_ = 4
    _fields_ = [
        # vec4 0
        ('center_hz',     ctypes.c_float),
        ('bandwidth_hz',  ctypes.c_float),
        ('reflectance',   ctypes.c_float),
        ('transmittance', ctypes.c_float),
        # vec4 1
        ('diffuse_frac',  ctypes.c_float),
        ('emission',      ctypes.c_float),
        ('reemission',    ctypes.c_float),
        ('ior_real',      ctypes.c_float),
        # vec4 2
        ('ior_imag',      ctypes.c_float),
        ('_pad',          ctypes.c_float * 3),
    ]

assert ctypes.sizeof(SpectralBandRecord) == 12 * 4, "SpectralBandRecord layout broken"


class SpectralRecord(ctypes.Structure):
    """MAX_SPECTRAL_BANDS × SpectralBandRecord + 4-int header.

    Total: MAX_BANDS * 48 + 16 bytes.  The n_bands field tells shaders how
    many of the MAX_BANDS slots are populated.
    """
    _pack_ = 4
    _fields_ = [
        ('bands',   SpectralBandRecord * MAX_SPECTRAL_BANDS),
        ('n_bands', ctypes.c_int32),
        ('_pad',    ctypes.c_int32 * 3),
    ]

_SPECTRAL_RECORD_FLOATS = ctypes.sizeof(SpectralRecord) // 4   # total float32 slots
_SPECTRAL_BAND_FLOATS   = MAX_SPECTRAL_BANDS * 12              # pure band data slots


class EnamelRecord(ctypes.Structure):
    """8 floats = 32 bytes (2 × vec4) — thin-film enamel coating.

    GLSL equivalent:
        struct Enamel {
            vec4 film;    // x=thickness_nm, y=ior_real, z=ior_imag, w=roughness
            vec4 color;   // xyz=tint RGB, w=_pad
        };
    thickness_nm == 0  → no enamel coating (shader should fast-path skip).
    """
    _pack_ = 4
    _fields_ = [
        # vec4 0
        ('thickness_nm', ctypes.c_float),   # in nanometres; 0 = disabled
        ('ior_real',     ctypes.c_float),
        ('ior_imag',     ctypes.c_float),
        ('roughness',    ctypes.c_float),
        # vec4 1
        ('color',        ctypes.c_float * 3),   # tint colour [0,1]
        ('_pad0',        ctypes.c_float),
    ]

assert ctypes.sizeof(EnamelRecord) == 8 * 4, "EnamelRecord layout broken"


class TextureStackRecord(ctypes.Structure):
    """16 floats = 64 bytes (4 × vec4) — base-shader texture stack.

    Kept parallel to PBR16 so ordinary shading still fetches a single 64-byte
    PBR row. Texture-enabled paths can opt into this second chunk.

    GLSL/C layout:
        vec4 layers;   // x=emit_uv_layer, y=color_uv_layer,
                       // z=depth_uv_layer, w=remit_uv_layer
        vec4 depth;    // x=depth_scale_mm, y=thickness_scale_mm,
                       // z=depth_bias_mm, w=thickness_bias_mm
        vec4 controls; // x=emit_gain, y=color_blend,
                       // z=direct_lobe_power, w=model_flags_or_indices
        vec4 remit;    // x=remit_gain, y=bulb_radius_mm,
                       // z=remit_decay, w=translucence_gain
    """
    _pack_ = 4
    _fields_ = [
        ('emit_uv_layer',      ctypes.c_float),
        ('color_uv_layer',     ctypes.c_float),
        ('depth_uv_layer',     ctypes.c_float),
        ('remit_uv_layer',     ctypes.c_float),
        ('depth_scale_mm',     ctypes.c_float),
        ('thickness_scale_mm', ctypes.c_float),
        ('depth_bias_mm',      ctypes.c_float),
        ('thickness_bias_mm',  ctypes.c_float),
        ('emit_gain',          ctypes.c_float),
        ('color_blend',        ctypes.c_float),
        ('direct_lobe_power',  ctypes.c_float),
        ('model_flags',        ctypes.c_float),
        ('remit_gain',         ctypes.c_float),
        ('bulb_radius_mm',     ctypes.c_float),
        ('remit_decay',        ctypes.c_float),
        ('translucence_gain',  ctypes.c_float),
    ]


assert ctypes.sizeof(TextureStackRecord) == 16 * 4, "TextureStackRecord layout broken"

# ── Chunk strides in floats ───────────────────────────────────────────────────
PBR_FLOATS      = ctypes.sizeof(PBRBaseRecord)  // 4   # 16
PHONG_FLOATS    = ctypes.sizeof(PhongRecord)    // 4   # 16
RAYMAT_FLOATS   = ctypes.sizeof(RayMatRecord)   // 4   # 20
ENAMEL_FLOATS   = ctypes.sizeof(EnamelRecord)   // 4   # 8
TEXSTACK_FLOATS = ctypes.sizeof(TextureStackRecord) // 4 # 16

# ─────────────────────────────────────────────────────────────────────────────
# Fill helpers: Any (Material object or dict) → record
# ─────────────────────────────────────────────────────────────────────────────

def _fill_pbr(rec: PBRBaseRecord, mat: Any) -> None:
    """Fill from a Material object (spectral_material.Material) or a dict."""
    if hasattr(mat, 'albedo'):
        # Material dataclass path
        a = mat.albedo
        rec.albedo[0], rec.albedo[1], rec.albedo[2] = float(a[0]), float(a[1]), float(a[2])
        rec.roughness    = float(mat.roughness)
        rec.metallic     = float(mat.metallic)
        rec.transmission = float(mat.transmission)
        rec.ior          = float(mat.ior)
        rec.opacity      = max(0.0, 1.0 - float(mat.transmission))
        if getattr(mat, 'gl_opacity', None) is not None:
            rec.opacity = float(mat.gl_opacity)
        e = mat.emission_rgb
        rec.emission[0], rec.emission[1], rec.emission[2] = float(e[0]), float(e[1]), float(e[2])
    else:
        # dict path (legacy or inline)
        a = mat.get('albedo', mat.get('albedo_rgb', [0.5, 0.5, 0.5]))
        rec.albedo[0], rec.albedo[1], rec.albedo[2] = float(a[0]), float(a[1]), float(a[2])
        rec.roughness    = float(mat.get('roughness', 0.5))
        rec.metallic     = float(mat.get('metallic',  0.0))
        rec.transmission = float(mat.get('transmission', 0.0))
        rec.ior          = float(mat.get('ior', 1.5))
        rec.opacity      = float(mat.get('opacity', 1.0))
        e = mat.get('emission_rgb', mat.get('emission', [0.0, 0.0, 0.0]))
        rec.emission[0], rec.emission[1], rec.emission[2] = float(e[0]), float(e[1]), float(e[2])


def _fill_pbr_from_mat11_dict(rec: PBRBaseRecord, d: dict) -> None:
    """Fill from a dict that carries mat11-style keys (refl_in, refl_out, albedo_rgb)."""
    alb = d.get('albedo_rgb', [0.5, 0.5, 0.5])
    rec.albedo[0], rec.albedo[1], rec.albedo[2] = float(alb[0]), float(alb[1]), float(alb[2])
    ri = d.get('refl_in', [0.5, 0.0, 0.5])
    # Heuristic back-derivation from mat11:
    # refl=ri[0], diff=ri[1], abso=ri[2] → approximate PBR
    rec.roughness    = float(ri[1])                        # diffusion ≈ roughness
    rec.metallic     = max(0.0, float(ri[0]) - 0.12)       # excess reflectivity → metallic
    rec.transmission = max(0.0, 1.0 - float(d.get('opacity', 1.0)))
    rec.ior          = float(d.get('ior', 1.5))
    rec.opacity      = float(d.get('opacity', 1.0))
    em = d.get('emissive_rgb', [0.0, 0.0, 0.0])
    rec.emission[0], rec.emission[1], rec.emission[2] = float(em[0]), float(em[1]), float(em[2])
    # Canonical YAML can author legacy ray coefficients AND a PBR view.
    # For example construction_glass has diffusion=.004 but PBR roughness=.06;
    # deriving roughness from diffusion discarded the explicit PBR definition.
    # Preserve each adapter's authored fields: raymat keeps refl_in/refl_out;
    # PBR overrides only fields actually present, with nested pbr precedence.
    authored = dict(d)
    nested = d.get('pbr', {}) if isinstance(d.get('pbr'), dict) else {}
    authored.update(nested)
    a = nested.get('albedo', nested.get('albedo_rgb', authored.get('albedo', authored.get('albedo_rgb'))))
    if a is not None:
        rec.albedo[0], rec.albedo[1], rec.albedo[2] = map(float, a[:3])
    for key in ('roughness', 'metallic', 'transmission', 'ior', 'opacity'):
        if key in authored:
            setattr(rec, key, float(authored[key]))
    e = nested.get('emission_rgb', nested.get('emission', authored.get('emission_rgb', authored.get('emission'))))
    if e is not None:
        rec.emission[0], rec.emission[1], rec.emission[2] = map(float, e[:3])


def _pbr_to_phong_record(pbr: PBRBaseRecord, mat: Any = None) -> PhongRecord:
    """Derive PhongRecord from a PBRBaseRecord, with optional dict overrides."""
    rec   = PhongRecord()
    rough = pbr.roughness
    metal = pbr.metallic
    rec.ambient       = 0.15 + (1.0 - rough) * 0.05
    rec.spec_strength = metal * 0.85 + (1.0 - metal) * 0.04 * (1.0 - rough)
    rec.shininess     = max(4.0, 2.0 / max(rough ** 2, 0.01))
    rec.grain         = rough * 0.06
    rec.inner_color[0] = pbr.albedo[0] * 0.55
    rec.inner_color[1] = pbr.albedo[1] * 0.55
    rec.inner_color[2] = pbr.albedo[2] * 0.55
    # Honour explicit Phong overrides carried in a dict
    if mat is not None and isinstance(mat, dict):
        if 'ambient'       in mat: rec.ambient       = float(mat['ambient'])
        if 'spec_strength' in mat: rec.spec_strength = float(mat['spec_strength'])
        if 'shininess'     in mat: rec.shininess     = float(mat['shininess'])
        if 'grain'         in mat: rec.grain         = float(mat['grain'])
        ic = mat.get('inner_color', mat.get('albedo_rgb', None))
        if ic is not None:
            rec.inner_color[0] = float(ic[0]) * 0.55
            rec.inner_color[1] = float(ic[1]) * 0.55
            rec.inner_color[2] = float(ic[2]) * 0.55
    return rec


def _pbr_to_ray_record(pbr: PBRBaseRecord) -> RayMatRecord:
    """Derive RayMatRecord from PBRBaseRecord."""
    rec   = RayMatRecord()
    rough = pbr.roughness
    metal = pbr.metallic
    refl  = metal * 0.85 + (1.0 - metal) * (1.0 - rough) * 0.12
    diff  = (1.0 - metal) * rough
    abso  = max(0.0, 1.0 - refl - diff)
    rec.refl_in[0]  = rec.refl_out[0] = refl
    rec.refl_in[1]  = rec.refl_out[1] = diff
    rec.refl_in[2]  = rec.refl_out[2] = abso
    rec.albedo[0]   = pbr.albedo[0]
    rec.albedo[1]   = pbr.albedo[1]
    rec.albedo[2]   = pbr.albedo[2]
    rec.ior         = pbr.ior
    rec.opacity     = pbr.opacity
    # Propagate emissive from PBR record; set MAT_FLAG_EMISSIVE bit if non-zero
    rec.emit_profile_idx  = -1.0   # no emission profile assigned; caller sets via register
    rec.remit_profile_idx = -1.0
    return rec


def _fill_ray_from_mat11_dict(rec: RayMatRecord, d: dict) -> None:
    """Fill RayMatRecord from a mat11-style dict (has refl_in/refl_out keys)."""
    ri = d.get('refl_in',  [0.5, 0.0, 0.5])
    ro = d.get('refl_out', ri)
    al = d.get('albedo_rgb', [0.5, 0.5, 0.5])
    rec.refl_in[0],  rec.refl_in[1],  rec.refl_in[2]  = float(ri[0]), float(ri[1]), float(ri[2])
    rec.refl_out[0], rec.refl_out[1], rec.refl_out[2] = float(ro[0]), float(ro[1]), float(ro[2])
    rec.albedo[0],   rec.albedo[1],   rec.albedo[2]   = float(al[0]), float(al[1]), float(al[2])
    rec.ior     = float(d.get('ior', 1.5))
    rec.opacity = float(d.get('opacity', 1.0))
    rec.mat_flags         = float(d.get('mat_flags', 0.0))
    rec.emit_profile_idx  = float(d.get('emit_profile_idx',  -1.0))
    rec.remit_profile_idx = float(d.get('remit_profile_idx', -1.0))
    rec.reactive_shift_hz = float(d.get('reactive_shift_hz',  0.0))


def _fill_spectral(rec: SpectralRecord, mat: Any) -> None:
    """Fill SpectralRecord from Material.effective_bands(), a dict 'bands' list, or leave zeroed."""
    if isinstance(mat, dict):
        bands_raw = mat.get('bands', mat.get('spectral_bands', []))
        if not bands_raw:
            rec.n_bands = 0
            return
        from spectral_material import SpectralBand as _SpectralBand
        bands = [
            (_SpectralBand.from_dict(b) if isinstance(b, dict) else b)
            for b in bands_raw[:MAX_SPECTRAL_BANDS]
        ]
    elif hasattr(mat, 'effective_bands'):
        bands = mat.effective_bands(n_synthetic=MAX_SPECTRAL_BANDS)[:MAX_SPECTRAL_BANDS]
    else:
        rec.n_bands = 0
        return
    # Normalize: effective_bands() may return raw dicts if Material.spectral_bands
    # was populated with dicts rather than SpectralBand objects.
    if any(isinstance(b, dict) for b in bands):
        from spectral_material import SpectralBand as _SpectralBand
        bands = [_SpectralBand.from_dict(b) if isinstance(b, dict) else b for b in bands]
    rec.n_bands = len(bands)
    for i, b in enumerate(bands):
        br = rec.bands[i]
        br.center_hz     = float(b.center_hz)
        if hasattr(b, 'resolve_bandwidth'):
            br.bandwidth_hz = float(b.resolve_bandwidth())
        else:
            br.bandwidth_hz = float(b.bandwidth_hz)
        br.reflectance   = float(b.reflectance)
        br.transmittance = float(b.transmittance)
        br.diffuse_frac  = float(b.diffuse_frac)
        br.emission      = float(b.emission)
        br.reemission    = float(b.reemission)
        br.ior_real      = float(b.ior_real)
        br.ior_imag      = float(b.ior_imag)


def _fill_enamel(rec: EnamelRecord, mat: Any) -> None:
    """Fill EnamelRecord from Material.enamel or a dict's 'enamel' key.

    Accepts either:
      * an object with `.enamel` attribute (spectral_material.Material)
      * a dict with an `enamel` sub-dict carrying thickness_nm/thickness_m,
        ior_real, ior_imag, roughness, color_rgb
    Returns a null coating (thickness_nm = 0) when no enamel is declared.
    """
    enamel = None
    if isinstance(mat, dict):
        enamel = mat.get('enamel', None)
    if enamel is None:
        enamel = getattr(mat, 'enamel', None)
    if enamel is None:
        # Null coating — thickness_nm = 0 signals the shader to skip
        rec.thickness_nm = 0.0
        rec.ior_real     = 1.52
        rec.ior_imag     = 0.0
        rec.roughness    = 0.5
        rec.color[0] = rec.color[1] = rec.color[2] = 1.0
        return
    if isinstance(enamel, dict):
        if 'thickness_nm' in enamel:
            rec.thickness_nm = float(enamel['thickness_nm'])
        else:
            rec.thickness_nm = float(enamel.get('thickness_m', 0.0)) * 1.0e9
        rec.ior_real  = float(enamel.get('ior_real', 1.52))
        rec.ior_imag  = float(enamel.get('ior_imag', 0.0))
        rec.roughness = float(enamel.get('roughness', 0.05))
        c = enamel.get('color_rgb', [1.0, 1.0, 1.0])
    else:
        rec.thickness_nm = float(getattr(enamel, 'thickness_m', 0.0)) * 1.0e9
        rec.ior_real     = float(getattr(enamel, 'ior_real', 1.52))
        rec.ior_imag     = float(getattr(enamel, 'ior_imag', 0.0))
        rec.roughness    = float(getattr(enamel, 'roughness', 0.05))
        c = getattr(enamel, 'color_rgb', [1.0, 1.0, 1.0])
    rec.color[0], rec.color[1], rec.color[2] = float(c[0]), float(c[1]), float(c[2])


def _fill_texture_stack(rec: TextureStackRecord, mat: Any) -> None:
    """Fill optional UV texture-stack metadata from dict/object attributes."""
    rec.emit_uv_layer = -1.0
    rec.color_uv_layer = -1.0
    rec.depth_uv_layer = -1.0
    rec.remit_uv_layer = -1.0
    rec.depth_scale_mm = 0.0
    rec.thickness_scale_mm = 0.0
    rec.depth_bias_mm = 0.0
    rec.thickness_bias_mm = 0.0
    rec.emit_gain = 1.0
    rec.color_blend = 1.0
    rec.direct_lobe_power = 32.0
    rec.model_flags = 0.0
    rec.remit_gain = 0.0
    rec.bulb_radius_mm = 0.0
    rec.remit_decay = 0.0
    rec.translucence_gain = 0.0

    if isinstance(mat, dict):
        src = mat.get('texture_stack', mat)
        if not isinstance(src, dict):
            src = mat
        rec.emit_uv_layer = float(src.get('emit_uv_layer', rec.emit_uv_layer))
        rec.color_uv_layer = float(src.get('color_uv_layer', rec.color_uv_layer))
        rec.depth_uv_layer = float(src.get('depth_uv_layer', src.get('depth_layer', rec.depth_uv_layer)))
        rec.remit_uv_layer = float(src.get('remit_uv_layer', src.get('remit_mask_layer', rec.remit_uv_layer)))
        rec.depth_scale_mm = float(src.get('depth_scale_mm', rec.depth_scale_mm))
        rec.thickness_scale_mm = float(src.get('thickness_scale_mm', rec.thickness_scale_mm))
        rec.depth_bias_mm = float(src.get('depth_bias_mm', rec.depth_bias_mm))
        rec.thickness_bias_mm = float(src.get('thickness_bias_mm', rec.thickness_bias_mm))
        rec.emit_gain = float(src.get('emit_gain', rec.emit_gain))
        rec.color_blend = float(src.get('color_blend', rec.color_blend))
        rec.direct_lobe_power = float(src.get('direct_lobe_power', rec.direct_lobe_power))
        rec.model_flags = float(src.get('model_flags', src.get('texture_flags', src.get('flags', rec.model_flags))))
        rec.remit_gain = float(src.get('remit_gain', rec.remit_gain))
        rec.bulb_radius_mm = float(src.get('bulb_radius_mm', rec.bulb_radius_mm))
        rec.remit_decay = float(src.get('remit_decay', rec.remit_decay))
        rec.translucence_gain = float(src.get('translucence_gain', rec.translucence_gain))
        return

    rec.emit_uv_layer = float(getattr(mat, 'emit_uv_layer', rec.emit_uv_layer))
    rec.color_uv_layer = float(getattr(mat, 'color_uv_layer', rec.color_uv_layer))
    rec.depth_uv_layer = float(getattr(mat, 'depth_uv_layer', getattr(mat, 'depth_layer', rec.depth_uv_layer)))
    rec.remit_uv_layer = float(getattr(mat, 'remit_uv_layer', getattr(mat, 'remit_mask_layer', rec.remit_uv_layer)))
    rec.depth_scale_mm = float(getattr(mat, 'depth_scale_mm', rec.depth_scale_mm))
    rec.thickness_scale_mm = float(getattr(mat, 'thickness_scale_mm', rec.thickness_scale_mm))
    rec.depth_bias_mm = float(getattr(mat, 'depth_bias_mm', rec.depth_bias_mm))
    rec.thickness_bias_mm = float(getattr(mat, 'thickness_bias_mm', rec.thickness_bias_mm))
    rec.emit_gain = float(getattr(mat, 'emit_gain', rec.emit_gain))
    rec.color_blend = float(getattr(mat, 'color_blend', rec.color_blend))
    rec.direct_lobe_power = float(getattr(mat, 'direct_lobe_power', rec.direct_lobe_power))
    rec.model_flags = float(getattr(mat, 'model_flags', getattr(mat, 'texture_flags', rec.model_flags)))
    rec.remit_gain = float(getattr(mat, 'remit_gain', rec.remit_gain))
    rec.bulb_radius_mm = float(getattr(mat, 'bulb_radius_mm', rec.bulb_radius_mm))
    rec.remit_decay = float(getattr(mat, 'remit_decay', rec.remit_decay))
    rec.translucence_gain = float(getattr(mat, 'translucence_gain', rec.translucence_gain))


# ─────────────────────────────────────────────────────────────────────────────
# Emission / remission / color profile record types
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ParametricSpread:
    """Resonant peak: amplitude × Lorentzian(center, Q)."""
    amp:    float = 1.0
    center: float = 0.0
    q:      float = 1.0


@dataclass
class HistogramSpread:
    """Discrete bin distribution."""
    edges:  np.ndarray   # shape (N+1,) bin edges or (N,) bin centers
    values: np.ndarray   # shape (N,) amplitudes


@dataclass
class TextureSpread:
    """Pre-sampled spread stored as a texture handle or asset index."""
    texture_id: int = 0


SpreadData = Union[ParametricSpread, HistogramSpread, TextureSpread]


@dataclass
class SpreadProfile:
    """One spread descriptor per physical dimension."""
    angular:   SpreadData = field(default_factory=lambda: ParametricSpread())
    phase:     SpreadData = field(default_factory=lambda: ParametricSpread())
    frequency: SpreadData = field(default_factory=lambda: ParametricSpread())
    amplitude: SpreadData = field(default_factory=lambda: ParametricSpread())


@dataclass
class EmissionProfile:
    """Physical description of what an emissive surface produces.

    All fields are statistical descriptors of the emitted photons — spectrum,
    phase, polarization, coherence, power.  Angular distribution is a property
    of the optical system downstream, not of the emitter.

    SpreadData fields (``spd``, ``phase``, ``amplitude``) accept any of
    ParametricSpread, HistogramSpread, or TextureSpread.

    Emission Model
    ~~~~~~~~~~~~~~
    Keep materials in their natural units (total_power_W, spectral intensity, etc.).
    Render-time calibration (in _derive_gl_lights) converts these to physical radiance
    using the emission_model field:

    - emission_model="blackbody": temperature_K + emissivity define the physics
    - emission_model="parametric": total_power_W is scaled by the SPD shape
    - (default): use total_power_W directly (legacy)
    """
    # ── Spectral ──────────────────────────────────────────────────────────────
    spd:                     SpreadData = field(default_factory=lambda: ParametricSpread(amp=1.0, center=550.0, q=20.0))
    peak_wavelength_nm:      float      = 550.0   # dominant emission wavelength
    fwhm_nm:                 float      = 30.0    # spectral full-width half-maximum

    # ── Radiometric (natural units for the material) ──────────────────────────
    total_power_W:           float      = 1.0     # total radiated power (in natural units)

    # ── Emission Model Selector ────────────────────────────────────────────────
    emission_model:          str        = ""      # "" (default), "blackbody", "parametric"

    # ── Blackbody Physical Parameters ──────────────────────────────────────────
    temperature_K:           float      = 0.0     # Kelvin; if emission_model="blackbody"
    emissivity:              float      = 0.95    # [0–1] emissivity for blackbody

    # ── Temporal / spatial coherence ─────────────────────────────────────────
    temporal_coherence_length_m:  float = 1.0e-6  # λ²/Δλ  (coherence length)
    spatial_coherence_radius_m:   float = 1.0e-3  # van Cittert-Zernike radius

    # ── Polarization (Stokes vector, normalised so S0=1) ─────────────────────
    stokes_s0:               float      = 1.0     # total intensity (always 1.0)
    stokes_s1:               float      = 0.0     # horizontal (+) vs vertical (-) linear
    stokes_s2:               float      = 0.0     # +45° vs −45° linear
    stokes_s3:               float      = 0.0     # right-circular vs left-circular
    degree_of_polarization:  float      = 0.0     # 0=unpolarised, 1=fully polarised

    # ── Phase statistics ──────────────────────────────────────────────────────
    phase:                   SpreadData = field(default_factory=lambda: ParametricSpread(amp=1.0, center=0.0, q=0.0))
    # q≈0 ⟹ broad/uniform; large q ⟹ narrow/coherent

    # ── Amplitude distribution across emitting surface ────────────────────────
    amplitude:               SpreadData = field(default_factory=lambda: ParametricSpread(amp=1.0, center=0.0, q=1.0))


@dataclass
class RemissionResponseEnvelope:
    """Time-domain impulse response for **frame-delayed** re-emission.

    The remission system is intentionally not a self-consistent solve.  When a
    surface is irradiated at frame ``F``, the resulting re-emission appears in
    frames ``F+1, F+2, ..., F+N`` shaped by this envelope — never in frame
    ``F`` itself.  This avoids any feedback loop: the renderer reads the
    previous frame's stimulus, multiplies by the impulse response coefficients,
    and writes the result into next frame's emission slot.

    Shape source
    ────────────
    The envelope is authored as either:

    * a ``parametric_curve.ParametricCurve`` (or any ``Callable[[float],float]``)
      sampled over normalised t ∈ [0, 1] — yields ``decay_frames`` impulse
      coefficients via :py:meth:`bake`, OR

    * ``curve=None`` ⇒ default exponential decay  ``exp(-3·k/N)``  over
      ``decay_frames`` samples (a clean, physically plausible thermal-style
      relaxation that finishes ≈5% by the last frame).

    All coefficients are baked **once** at registration time and uploaded
    alongside the spectral RGB tensor.  The hot loop only does an FIR
    convolution against a small ring buffer of past stimuli — never a
    callable evaluation.

    Coefficient layout
    ──────────────────
    ``_ir`` (shape ``(decay_frames,)`` float32) is the discrete impulse
    response.  ``_ir[k]`` multiplies the stimulus from ``k+1`` frames ago;
    ``_ir[0]`` is the strongest contribution (most recent stimulus).
    """
    curve:        object  = None      # parametric_curve.ParametricCurve | Callable | None
    decay_frames: int     = 8         # length of the impulse response
    gain:         float   = 1.0       # global scalar applied after sampling
    _ir:          "np.ndarray" = field(default=None, repr=False, compare=False)

    def bake(self) -> "np.ndarray":
        """Sample the curve at ``decay_frames`` evenly-spaced normalised
        t-values and store the result as ``self._ir``.  Returns the impulse
        response (shape ``(decay_frames,)`` float32)."""
        n = max(1, int(self.decay_frames))
        if self.curve is None:
            # Default thermal-style exponential decay
            ks = np.arange(n, dtype=np.float32)
            ir = np.exp(-3.0 * ks / float(n)).astype(np.float32)
        else:
            ts = np.linspace(0.0, 1.0, n, dtype=np.float64)
            try:
                # parametric_curve.ParametricCurve callable interface:
                # accepts a tensor / scalar in [0,1], returns tensor.
                import torch as _t
                t_t = _t.from_numpy(ts)
                vals = self.curve(t_t)
                if hasattr(vals, "detach"):
                    vals = vals.detach().cpu().numpy()
                ir = np.asarray(vals, dtype=np.float32).reshape(-1)
            except Exception:
                # Plain Python callable fallback
                ir = np.asarray([float(self.curve(t)) for t in ts],
                                dtype=np.float32)
            if ir.size != n:
                ir = np.resize(ir, n).astype(np.float32)
        ir = ir.astype(np.float32) * float(self.gain)
        self._ir = ir
        return ir

    @property
    def ir(self) -> "np.ndarray":
        """Cached impulse response.  Bakes lazily on first access."""
        if self._ir is None:
            return self.bake()
        return self._ir


@dataclass
class RemissionProfile:
    """Profile for re-emission; carries batch transform lambdas for structural color.

    ``transforms`` is a list of callables, each with signature::

        f(batch: np.ndarray) -> np.ndarray

    where ``batch`` is a 2-D array (N_hits × N_params).  Transforms are **never**
    applied serially per hit; the caller must coalesce all pending indices first,
    then call each transform across the full batch.

    ``manifold`` is an optional :class:`camera_software.LensManifold`.  When set,
    it is registered as the first transform: the batch columns 0-1 are aperture
    (u,v) and columns 4-6 are the incident ray direction; the manifold produces
    the transformed out_dir (cols 7-9) for the whole batch in one vectorised call.
    Setting this field automatically prepends the manifold's batch callable to
    ``transforms`` via :py:meth:`set_manifold`.

    ``response_envelope`` (optional) makes this a *frame-delayed re-emitter*:
    the engine reads previous-frame stimulus per material, convolves with the
    envelope's impulse response, multiplies by ``spread.frequency``-derived
    sRGB, and writes the result into next frame's ``pbr[mat_id, 8:11]``.  See
    :class:`RemissionFeedbackEngine`.
    """
    spread:               SpreadProfile  = field(default_factory=SpreadProfile)
    transforms:           List[Callable] = field(default_factory=list)
    manifold:             object         = field(default=None)   # LensManifold | None
    response_envelope:    "RemissionResponseEnvelope | None" = None

    def set_manifold(self, manifold) -> None:
        def _manifold_transform(batch: "np.ndarray") -> "np.ndarray":
            import numpy as _np
            uv     = batch[:, :2]          # cols 0-1 : aperture (u, v)
            in_dir = batch[:, 4:7]         # cols 4-6 : incident ray direction
            out_dir = manifold.interpolate_with_opl(uv, in_dir=in_dir)[:, :3]  # (N, 3)
            result = batch.copy()
            result[:, 7:10] = out_dir      # cols 7-9 : replace with transformed out_dir
            return result
        if self.transforms and getattr(self.transforms[0], '_is_manifold', False):
            self.transforms[0] = _manifold_transform
        else:
            self.transforms.insert(0, _manifold_transform)
        _manifold_transform._is_manifold = True


@dataclass
class ColorProfile:
    """Absorption-filtering profile; encodes structural color via spread-based filtering."""
    spread: SpreadProfile = field(default_factory=SpreadProfile)


# ─────────────────────────────────────────────────────────────────────────────
# MaterialDatabase
# ─────────────────────────────────────────────────────────────────────────────

class EmissionProfileDatabase:
    """Registry of named emission/reemission profiles.

    Each profile is an opaque object — the caller supplies whatever parametric
    representation is appropriate (transform function, sampled curve, etc.).
    The database assigns it a stable integer index.  That index is what gets
    packed into the mat16 slot and uploaded to the GPU SSBO so the shader can
    fetch the profile by index at hit time.

    Usage::

        ep_db = EmissionProfileDatabase.instance()
        idx = ep_db.register("glass_fluorescence", my_profile_object)
        # idx is an int; store float(idx) in mat16[12] / mat16[13]
    """

    _instance: Optional["EmissionProfileDatabase"] = None

    def __init__(self) -> None:
        self._profiles: Dict[str, Any] = {}
        self._order:    List[str]      = []
        self._source_revisions: Dict[str, dict] = {}
        self._rgb_tensor: np.ndarray   = np.zeros((1, 3), np.float32)
        self._radiance_tensor: np.ndarray = np.zeros((1,), np.float32)

    def _rebake_rgb_tensor(self) -> None:
        """Precompute linear-sRGB and visible radiance for all profiles once.

        This is the only place where profile_to_rgb and profile_to_radiance
        are evaluated — both baked at registration time, never in render loop.
        """
        N = max(1, len(self._order))
        rgb_out = np.zeros((N, 3), np.float32)
        rad_out = np.zeros((N,), np.float32)
        for i, name in enumerate(self._order):
            rgb_out[i] = profile_to_rgb(self._profiles[name])
            rad_out[i] = profile_to_radiance(self._profiles[name])
        self._rgb_tensor = rgb_out
        self._radiance_tensor = rad_out

    @classmethod
    def instance(cls) -> "EmissionProfileDatabase":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._register_builtins()
        return cls._instance

    def _register_builtins(self) -> None:
        """Register standard emission profiles that are available at startup.

        These represent the physical light sources used by built-in materials.
        Indices are assigned in registration order and must stay stable across
        runs — append only, never reorder.  Each entry gets a permanent integer
        index; never reorder, only append.
        """
        # Index 0: basic_led_display
        # Cool monitor backlight, modeled as two additive spectral terms:
        #   1) narrow blue pump around 450 nm,
        #   2) broader cyan phosphor shoulder around 510 nm.
        # This yields a dim blue-tinted output (B > G > R) suitable for
        # non-directional ambient-like screen glow in raster paths.
        self.register("basic_led_display", EmissionProfile(
            spd=[
                ParametricSpread(amp=1.0, center=450.0, q=18.0),
                ParametricSpread(amp=0.30, center=510.0, q=5.0),
            ],
            peak_wavelength_nm=450.0,
            fwhm_nm=25.0,
            total_power_W=0.35,
            emission_model="parametric",
        ))

        # Index 1: missing_material_hazard
        # Warm amber warning glow used by fallback materials when a requested
        # YAML/material registration fails.  Keep this bright so unresolved
        # material plumbing never reads as ordinary grey or empty space.
        self.register("missing_material_hazard", EmissionProfile(
            spd=[
                ParametricSpread(amp=1.0, center=590.0, q=12.0),
                ParametricSpread(amp=0.25, center=620.0, q=10.0),
            ],
            peak_wavelength_nm=590.0,
            fwhm_nm=49.0,
            total_power_W=2.6,
        ))

        # Neon green emergency glow: material database/YAML ingestion failure,
        # distinct from the authored orange/magenta __missing_material__ marker.
        self.register("material_database_failure", EmissionProfile(
            spd=[
                ParametricSpread(amp=1.0, center=532.0, q=18.0),
                ParametricSpread(amp=0.30, center=505.0, q=10.0),
            ],
            peak_wavelength_nm=532.0,
            fwhm_nm=22.0,
            total_power_W=3.2,
        ))

        # Index 3: construction_borosilicate
        # Faint cool-white glow for unfinished room-surface triangles.
        # Blue peak at 480 nm + green shoulder at 540 nm; total power 0.06 W
        # so it reads as ambient inner light rather than a bright source.
        # Fresnel-weighted lobe in the fragment shader (model_flags=1) ensures
        # the edge-glow intensifies at grazing angles, matching lit-glass aesthetics.
        self.register("construction_borosilicate", EmissionProfile(
            spd=[
                ParametricSpread(amp=1.0,  center=480.0, q=10.0),
                ParametricSpread(amp=0.45, center=540.0, q=6.0),
            ],
            peak_wavelength_nm=480.0,
            fwhm_nm=55.0,
            total_power_W=0.06,
        ))

        # Index 4: tungsten_2800k
        # Incandescent tungsten filament at ~2800 K (physical temperature).
        # Wien peak is at 1035 nm (infrared); visible output is strongly red-biased.
        # Modelled as two additive Gaussian terms in the visible range for shape:
        #   dominant red/NIR shoulder (760 nm, q=4 → FWHM≈190 nm, sigma≈81 nm),
        #   orange-yellow secondary (600 nm, q=6 → FWHM≈100 nm).
        # 
        # Emission model: "blackbody" — radiance computed from Planck law at render time.
        # This allows the material to stay in its natural (physical) units while the
        # solid-angle model in _derive_gl_lights() converts to proper illuminance.
        self.register("tungsten_2800k", EmissionProfile(
            spd=[
                ParametricSpread(amp=1.0,  center=760.0, q=4.0),
                ParametricSpread(amp=0.18, center=600.0, q=6.0),
            ],
            peak_wavelength_nm=760.0,
            fwhm_nm=190.0,
            total_power_W=1.0,              # ignored when emission_model="blackbody"
            emission_model="blackbody",     # ← physical calibration
            temperature_K=2800.0,
            emissivity=0.95,
        ))
        self._rebake_rgb_tensor()

    def register(self, name: str, profile: Any, *, source_revision: Optional[dict] = None) -> int:
        """Register a profile object.  Returns its integer index (0-based)."""
        if name not in self._profiles:
            self._order.append(name)
        self._profiles[name] = profile
        if source_revision is None:
            self._source_revisions.pop(name, None)
        else:
            self._source_revisions[name] = dict(source_revision)
        # Eager prebake: profile->RGB conversion happens here, never in draw loop.
        self._rebake_rgb_tensor()
        return self._order.index(name)

    def source_revision(self, name: str) -> Optional[dict]:
        source = self._source_revisions.get(name)
        return dict(source) if source is not None else None

    def index_of(self, name: str) -> int:
        return self._order.index(name)

    def get(self, index: int) -> Any:
        if index < 0 or index >= len(self._order):
            return None
        return self._profiles[self._order[index]]

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, name: str) -> bool:
        return name in self._profiles

    # ── Tensor export ─────────────────────────────────────────────────────────

    def build_rgb_tensor(self) -> np.ndarray:
        """Return prebaked (max(1,N), 3) float32 linear sRGB profile table.

        No profile conversion is performed here; values are baked at
        registration time via _rebake_rgb_tensor().
        """
        return self._rgb_tensor

    def build_radiance_tensor(self) -> np.ndarray:
        """Return prebaked (max(1,N),) float32 visible radiance profile table.

        Values in W/(m²·sr), baked at registration time via _rebake_rgb_tensor().
        For legacy profiles with temperature_K=0, returns 0.0; caller uses fake total_power_W.
        """
        return self._radiance_tensor

    def build_gpu_tensor(self) -> np.ndarray:
        """Return flat float32 array for SSBO upload at binding 7.

        Layout: [N * 20 header floats] followed by [inline noodle data for
        any RemissionProfile whose .manifold is set].

        Per-profile header (stride 20 floats / 5 vec4s):
            [0]  profile_type
                   0 = EmissionProfile
                   1 = RemissionProfile  (spread-based, no manifold)
                   2 = ColorProfile
                   3 = PROFILE_MANIFOLD  (RemissionProfile with .manifold set)
            [1]  noodle_start  — float offset (in floats) from buffer start
                                 where this profile's noodle rows begin.
                                 0 when profile_type != 3.
            [2]  noodle_count  — number of noodle rows (N_rays).
                                 0 when profile_type != 3.
            [3]  _pad
            [4]  angular.spread_type   [5] angular.amp   [6] angular.center  [7] angular.q
            [8]  phase.spread_type     [9] phase.amp    [10] phase.center   [11] phase.q
            [12] frequency.spread_type [13] freq.amp    [14] freq.center    [15] freq.q
            [16] amplitude.spread_type [17] amp.amp     [18] amp.center     [19] amp.q

        Noodle rows (appended after all N headers, stride 12 floats):
            [0,1]     u, v          normalised aperture position [-1,1]
            [2,3]     fu, fv        field-angle factors (tan of deviation)
            [4,5,6]   in_dx/dy/dz   unit input ray direction
            [7,8,9]   out_dx/dy/dz  unit output ray direction
            [10]      opl           optical path length (metres)
            [11]      _pad

        spread_type: 0=ParametricSpread  1=HistogramSpread  2=TextureSpread
        Opaque profiles (not one of the known types) get zeros.
        """
        import numpy as _np
        N = max(1, len(self._order))
        headers = _np.zeros((N, 20), _np.float32)
        noodle_blocks: List[_np.ndarray] = []   # list of (K, 12) float32 arrays
        noodle_float_offset = N * 20            # first noodle row starts here

        for i, name in enumerate(self._order):
            prof = self._profiles[name]
            if isinstance(prof, EmissionProfile):
                headers[i, 0] = 0.0
                _pack_spread_profile(prof.spread, headers[i, 4:])
            elif isinstance(prof, RemissionProfile):
                if prof.manifold is not None:
                    raw = _np.asarray(prof.manifold._data, _np.float32)  # (K, 11)
                    K = len(raw)
                    padded = _np.zeros((K, 12), _np.float32)
                    padded[:, :11] = raw
                    noodle_offset = noodle_float_offset + sum(b.size for b in noodle_blocks)
                    headers[i, 0] = 3.0
                    headers[i, 1] = float(noodle_offset)
                    headers[i, 2] = float(K)
                    headers[i, 3] = 0.0
                    # [4..19] unused for PROFILE_MANIFOLD — noodle rows carry all data
                    noodle_blocks.append(padded.ravel())
                else:
                    headers[i, 0] = 1.0
                    _pack_spread_profile(prof.spread, headers[i, 4:])
            elif isinstance(prof, ColorProfile):
                headers[i, 0] = 2.0
                _pack_spread_profile(prof.spread, headers[i, 4:])

        flat_headers = headers.ravel()
        if noodle_blocks:
            return _np.concatenate([flat_headers] + noodle_blocks).astype(_np.float32)
        return flat_headers

    def build_gl_summary(self) -> np.ndarray:
        """Return (max(1,N), 4) float32: [frequency_center, frequency_amp, _pad, _pad].

        GL path does not use spectral profiles — this provides a minimal
        per-profile float4 stub for any GL shader that needs to index the
        table without consuming full spectral data.
        """
        N = max(1, len(self._order))
        out = np.zeros((N, 4), np.float32)
        for i, name in enumerate(self._order):
            prof = self._profiles[name]
            spread = None
            if isinstance(prof, (EmissionProfile, RemissionProfile, ColorProfile)):
                spread = prof.spread.frequency
            if isinstance(spread, ParametricSpread):
                out[i, 0] = spread.center
                out[i, 1] = spread.amp
            elif isinstance(spread, HistogramSpread):
                vals = np.asarray(spread.values, np.float32)
                out[i, 1] = float(vals.max()) if vals.size else 0.0
        return out


def _pack_spread_to_row(s: "SpreadData", dst: np.ndarray) -> None:
    """Pack one SpreadData into 4 consecutive floats: [type, amp, center, q]."""
    if isinstance(s, ParametricSpread):
        dst[0] = 0.0; dst[1] = s.amp; dst[2] = s.center; dst[3] = s.q
    elif isinstance(s, HistogramSpread):
        vals = np.asarray(s.values, np.float32)
        edges = np.asarray(s.edges, np.float32)
        dst[0] = 1.0
        dst[1] = float(vals.max()) if vals.size else 0.0
        dst[2] = float(edges[len(edges) // 2]) if edges.size else 0.0
        dst[3] = 0.0
    elif isinstance(s, TextureSpread):
        dst[0] = 2.0; dst[1] = float(s.texture_id); dst[2] = 0.0; dst[3] = 0.0


def _pack_spread_profile(spread: "SpreadProfile", dst: np.ndarray) -> None:
    """Pack all 4 SpreadData dimensions into dst[0:16]."""
    _pack_spread_to_row(spread.angular,   dst[0:4])
    _pack_spread_to_row(spread.phase,     dst[4:8])
    _pack_spread_to_row(spread.frequency, dst[8:12])
    _pack_spread_to_row(spread.amplitude, dst[12:16])


# ─────────────────────────────────────────────────────────────────────────────
# Emission-profile → linear sRGB conversion (first principles)
# ─────────────────────────────────────────────────────────────────────────────

# Wavelength grid 380–780 nm, 5 nm steps (81 samples).
_WL_NM: np.ndarray = np.arange(380.0, 785.0, 5.0, dtype=np.float64)

CIE_1931_2DEG_SHA256 = "fa663e3535a7e0763a745993a1f0a192eb0275ac46ad2d1befd7626841e713c1"
_CIE_1931_2DEG_PATH = __import__("pathlib").Path(__file__).resolve().parent / "configs" / "colorimetry" / "CIE_xyz_1931_2deg.csv"


def cie_1931_2deg() -> "tuple[np.ndarray, np.ndarray]":
    """The tabulated CIE 1931 2° observer: (wavelength_nm[471], xyz[471,3]), 360-830 nm, 1 nm.

    The colour-matching authority for every spectrum-to-colour conversion. The file is the
    unmodified CIE 018:2019 dataset (configs/colorimetry/README.md); its hash is checked.
    """
    raw = _CIE_1931_2DEG_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CIE_1931_2DEG_SHA256:
        raise RuntimeError("CIE 1931 2 degree table does not match its recorded SHA-256")
    table = np.loadtxt(raw.decode("ascii").splitlines(), delimiter=",", dtype=np.float64)
    return table[:, 0], table[:, 1:4]


def _cie_cmf() -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """CIE 1931 2° colour-matching functions sampled on _WL_NM (380..780 nm, 5 nm).

    Exact table values at each grid wavelength, not a fitted approximation.

    2026-12-02: this was the Wyman-Sloan-Shirley 2013 multi-lobe fit with ONE width per lobe.
    The published fit is asymmetric (a different width either side of each peak), so x̄(650)
    came out 0.439 against CIE 0.2835, ȳ(650) 0.183 against 0.107 and z̄(450) 1.478 against
    1.772. Every profile_to_rgb result (lamp preview colours, filter matrices, emissive RGB)
    was shifted toward red/yellow; led_cool_white read (0.75, 1, 0.33) instead of
    (0.60, 1, 0.55).
    """
    wavelengths, xyz = cie_1931_2deg()
    index = np.searchsorted(wavelengths, _WL_NM)
    if not np.array_equal(wavelengths[index], _WL_NM):
        raise RuntimeError("CIE table does not cover the 5 nm profile grid")
    return xyz[index, 0].copy(), xyz[index, 1].copy(), xyz[index, 2].copy()


# Pre-compute once at import time.
_CMF_X, _CMF_Y, _CMF_Z = _cie_cmf()

# Normalisation constant: ∫ ȳ(λ) dλ over 380–780 nm (5 nm step).
# A flat equal-energy illuminant with power = 1 W will produce Y = 1.0.
_CMF_Y_NORM: float = float(np.sum(_CMF_Y) * 5.0)

# profile_to_rgb integrates on the observer's own 1 nm samples over the same 380-780 nm span.
_OBSERVER_NM, _OBSERVER_XYZ = (lambda w, xyz: (w[(w >= 380.0) & (w <= 780.0)].copy(),
                                               xyz[(w >= 380.0) & (w <= 780.0)].copy()))(*cie_1931_2deg())
_OBSERVER_Y_NORM: float = float(np.sum(_OBSERVER_XYZ[:, 1]))


def _spd_term_to_array(term: Any, grid: np.ndarray = _WL_NM) -> np.ndarray:
    """Convert one spectral term into an SPD sampled on ``grid`` (default _WL_NM).

    Supported term forms:
      - ParametricSpread
      - HistogramSpread
      - dict with either:
          {"kind": "parametric", "amp", "center", "q"}
          {"kind": "histogram", "edges", "values"}
        Optional field: "weight" (default 1.0)
    """
    weight = 1.0
    spread = term

    if isinstance(term, dict):
        weight = float(term.get("weight", 1.0))
        kind = str(term.get("kind", "parametric")).lower()
        if kind == "histogram":
            spread = HistogramSpread(
                edges=np.asarray(term.get("edges", []), np.float64),
                values=np.asarray(term.get("values", []), np.float64),
            )
        else:
            spread = ParametricSpread(
                amp=float(term.get("amp", 1.0)),
                center=float(term.get("center", 550.0)),
                q=float(term.get("q", 20.0)),
            )

    if isinstance(spread, ParametricSpread):
        if spread.q > 0.0:
            sigma_nm = max(spread.center, 1.0) / (spread.q * 2.3548)
        else:
            sigma_nm = 500.0
        spd = spread.amp * np.exp(-0.5 * ((grid - spread.center) / sigma_nm) ** 2)
    elif isinstance(spread, HistogramSpread):
        edges = np.asarray(spread.edges, np.float64)
        vals = np.asarray(spread.values, np.float64)
        if edges.size == vals.size:
            centres = edges
        elif edges.size == vals.size + 1:
            centres = 0.5 * (edges[:-1] + edges[1:])
        else:
            return np.zeros(len(grid), np.float64)
        spd = np.interp(grid, centres, vals, left=0.0, right=0.0)
    elif isinstance(spread, TextureSpread):
        spd = np.ones(len(grid), np.float64)
    else:
        spd = np.ones(len(grid), np.float64)

    return np.maximum(0.0, spd * weight)


def _spd_from_spread(spread: Any, grid: np.ndarray = _WL_NM) -> np.ndarray:
    """Build SPD on ``grid`` (default _WL_NM) from a spread or a list of spread contributions.

    This accepts:
      - single ParametricSpread / HistogramSpread / TextureSpread
      - list/tuple of those terms (summed additively)
      - list/tuple of dict terms accepted by _spd_term_to_array
    """
    if isinstance(spread, (list, tuple)):
        acc = np.zeros(len(grid), np.float64)
        for term in spread:
            acc += _spd_term_to_array(term, grid)
        return np.maximum(0.0, acc)
    return _spd_term_to_array(spread, grid)


def profile_to_rgb(profile: Any, *, clamp_negative: bool = True) -> np.ndarray:
    """Convert an EmissionProfile (or any registered profile object) to a
    linear sRGB float32 3-vector via CIE 1931 XYZ numerical integration.

        Steps:
            1. Build SPD(λ) from profile.spd (single spread, histogram, or arbitrary
                 additive term list).
      2. Integrate  X = ∫ SPD(λ) x̄(λ) dλ,  Y = ∫ SPD(λ) ȳ(λ) dλ,  etc.
      3. Normalise so that a unit-power equal-energy illuminant gives Y = 1.
      4. Scale by profile.total_power_W.
      5. Apply XYZ → linear sRGB matrix (D65 white point, IEC 61966-2-1).

    The result is HDR-legal (values > 1 for bright emitters) and uses the
    native float32 dtype.  It is NOT gamma-corrected.

    Reflective profile types (RemissionProfile, ColorProfile) are also
    accepted: their ``spread.frequency`` field — which may be a single
    SpreadData or a list of additive contributions — is interpreted as
    the spectral reflectance/transmittance, and integrated against the
    same CMFs with unit total_power.  No HDR scaling is applied; the
    resulting RGB is bounded by what the SPD itself encodes.
    """
    if isinstance(profile, EmissionProfile):
        spd   = _spd_from_spread(profile.spd, _OBSERVER_NM)
        power = float(profile.total_power_W)
    elif isinstance(profile, (RemissionProfile, ColorProfile)):
        # Reflective: the frequency-axis spread (parametric, histogram, or
        # additive list of either) IS the spectral reflectance.  Integrate
        # under unit illuminant — the user authors the amplitudes to match
        # the desired baked sRGB triple.
        spd   = _spd_from_spread(profile.spread.frequency, _OBSERVER_NM)
        power = 1.0
    else:
        # Opaque object → flat white, 1 W
        spd   = np.ones(len(_OBSERVER_NM), np.float64)
        power = 1.0

    # Integrate on the tabulated observer's own 1 nm grid. A 5 nm resampling point-samples the
    # SPD, so a line narrower than 5 nm that falls between grid points vanished: the He-Ne
    # 632.8 nm and 532 nm laser presets read black (2026-12-02, laser emitter tags).
    X, Y, Z = (float(np.sum(spd * _OBSERVER_XYZ[:, k])) for k in range(3))

    # Normalise so equal-energy illuminant at power=1 gives (X,Y,Z) scaled by
    # power.  _OBSERVER_Y_NORM = ∫ ȳ dλ so normalised Y = 1 for flat unit-power SPD.
    if _OBSERVER_Y_NORM > 0.0:
        scale = power / _OBSERVER_Y_NORM
    else:
        scale = 0.0
    X *= scale;  Y *= scale;  Z *= scale

    # XYZ → linear sRGB (D65 primaries, IEC 61966-2-1 / sRGB spec matrix).
    R =  3.2406 * X - 1.5372 * Y - 0.4986 * Z
    G = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    B =  0.0557 * X - 0.2040 * Y + 1.0570 * Z

    # Clamp only negative values — positive HDR is valid for emissives.
    rgb = np.array([R, G, B], dtype=np.float32)
    return np.maximum(rgb, 0) if clamp_negative else rgb


def profile_to_radiance(profile: Any) -> float:
    """Compute physical visible radiance from an EmissionProfile.

    For blackbody profiles, compute raw Planck radiance integrated over visible spectrum.
    This value is used directly in the shader intensity calculation.

    Args:
        profile: EmissionProfile with emission_model="blackbody", temperature_K, emissivity

    Returns:
        Visible radiance in W/(m³·sr) — integrated Planck function (NOT normalized)
    """
    # Physical constants
    PLANCK_H = 6.62607015e-34      # J·s
    LIGHT_C = 299792458.0          # m/s
    BOLTZMANN_K = 1.380649e-23     # J/K

    model = getattr(profile, 'emission_model', "")

    # ── Blackbody model: raw Planck integration ───────────────────────────────
    if model == "blackbody":
        T_K = float(getattr(profile, 'temperature_K', 0.0))
        epsilon = float(getattr(profile, 'emissivity', 0.95))
        
        if T_K <= 0.0:
            return float(np.float32(0.0))
        
        # Planck spectral radiance L_λ(λ,T) = (2hc²/λ⁵) / (exp(hc/λk_BT) - 1)
        wl_m = _WL_NM * 1e-9
        numerator = 2.0 * PLANCK_H * LIGHT_C**2 / (wl_m**5)
        exponent = (PLANCK_H * LIGHT_C) / (wl_m * BOLTZMANN_K * T_K)
        exponent = np.clip(exponent, 0.0, 200.0)
        denominator = np.expm1(exponent)
        denominator = np.maximum(denominator, 1e-30)
        L_lambda = numerator / denominator  # W/(m³·sr)
        
        # Integrate visible spectrum weighted by CIE Y
        # NO normalization: use raw integrated value for shader calibration
        dl = 5.0
        L_vis = float(np.sum(L_lambda * _CMF_Y) * dl) * epsilon
        
        return float(np.float32(L_vis))

    # ── Default: use total_power_W directly ────────────────────────────────────
    else:
        total_power = float(getattr(profile, 'total_power_W', 1.0))
        return float(np.float32(total_power))


# ─────────────────────────────────────────────────────────────────────────────
# RemissionFeedbackEngine — frame-delayed re-emission
# ─────────────────────────────────────────────────────────────────────────────

class RemissionFeedbackEngine:
    """Frame-delayed remission driver.

    The engine implements re-emission as a **pure FIR convolution** against
    a per-material stimulus history.  At each frame ``F``:

    1. The renderer (or test harness) computes a scalar "stimulus" per
       remissive material — typically that material's recent screen
       luminance, integrated incident scene power, or any other physically
       motivated proxy for "how much energy did I just absorb".
    2. The engine pushes that stimulus into a ring buffer of length
       ``decay_frames`` for that material (the buffer length is dictated
       by the material's :class:`RemissionResponseEnvelope`).
    3. The engine convolves history × envelope ⇒ a scalar amplitude for
       frame ``F+1``.
    4. That amplitude is multiplied by the material's prebaked
       ``frequency``-derived sRGB triple (already in
       ``EmissionProfileDatabase._rgb_tensor``) ⇒ next-frame emission RGB.
    5. :py:meth:`apply_to_pbr` overwrites ``pbr[mat_id, 8:11]`` for every
       remissive material before the next render call.

    There is **no recursion** and **no solve** — frame ``F+1``'s emission is a
    deterministic linear function of frames ``F-K+1 .. F``'s stimuli, where
    ``K = decay_frames``.  Frame ``F``'s emission can never depend on its own
    irradiance; the one-frame delay is the explicit physical price for
    avoiding the feedback loop.

    This Python implementation is a reference: it is correct and vectorised
    over materials but is not the long-term hot path.  The eventual GLSL/C
    LUT will compute the same FIR per fragment, batched.
    """

    def __init__(self, mat_db: "MaterialDatabase", ep_db: "EmissionProfileDatabase"):
        self._mat_db: "MaterialDatabase" = mat_db
        self._ep_db:  "EmissionProfileDatabase" = ep_db
        # mat_id → impulse response (K_m,) float32
        self._ir:        Dict[int, np.ndarray] = {}
        # mat_id → ring buffer (K_m,) float32 ; idx 0 = most-recent stimulus
        self._hist:      Dict[int, np.ndarray] = {}
        # mat_id → baked sRGB triple (3,) float32  (from ColorProfile derived
        # from the material's RemissionProfile.spread.frequency)
        self._color_rgb: Dict[int, np.ndarray] = {}
        # mat_id → resolved remit_profile_idx into ep_db
        self._mat_to_remit_idx: Dict[int, int] = {}

    # ── configuration ────────────────────────────────────────────────────────

    def configure(self) -> None:
        """Scan the material DB; pick up every material whose dict carries a
        ``remit_profile_idx >= 0`` AND whose referenced ``RemissionProfile``
        has a non-None ``response_envelope``.

        Bakes each impulse response and zeros the stimulus history.  Safe to
        call again after re-registration (state for materials that disappear
        is dropped; new materials get fresh zero buffers).
        """
        t = self._mat_db.build_tensors()
        index = dict(t.get("index", {}))
        ep_rgb = self._ep_db.build_rgb_tensor()                  # (P, 3) float32

        new_ir:        Dict[int, np.ndarray] = {}
        new_hist:      Dict[int, np.ndarray] = {}
        new_color_rgb: Dict[int, np.ndarray] = {}
        new_mat_remit: Dict[int, int]        = {}

        for _name, mat_id in index.items():
            mat = self._mat_db._materials.get(_name)
            if mat is None:
                continue
            # Resolve remit_profile_idx from the underlying material record.
            raw = -1.0
            if isinstance(mat, dict):
                raw = mat.get("remit_profile_idx", -1.0)
            elif hasattr(mat, "remit_profile_idx"):
                raw = getattr(mat, "remit_profile_idx", -1.0)
            try:
                remit_idx = int(float(raw))
            except (TypeError, ValueError):
                remit_idx = -1
            if remit_idx < 0 or remit_idx >= len(self._ep_db):
                continue
            prof = self._ep_db.get(remit_idx)
            if not isinstance(prof, RemissionProfile):
                continue
            env = prof.response_envelope
            if env is None:
                continue
            ir = np.asarray(env.ir, dtype=np.float32).reshape(-1)
            if ir.size == 0:
                continue
            new_ir[mat_id]        = ir
            # Preserve any existing history if buffer length matches; else fresh.
            old_h = self._hist.get(mat_id)
            if old_h is not None and old_h.size == ir.size:
                new_hist[mat_id] = old_h
            else:
                new_hist[mat_id] = np.zeros(ir.size, dtype=np.float32)
            new_color_rgb[mat_id] = np.asarray(ep_rgb[remit_idx], dtype=np.float32)
            new_mat_remit[mat_id] = remit_idx

        self._ir              = new_ir
        self._hist            = new_hist
        self._color_rgb       = new_color_rgb
        self._mat_to_remit_idx= new_mat_remit

    # ── runtime ──────────────────────────────────────────────────────────────

    def remissive_mat_ids(self) -> List[int]:
        """Materials currently driven by this engine, in arbitrary order."""
        return list(self._ir.keys())

    def push_stimulus(self, stimulus_per_mat: Dict[int, float]) -> None:
        """Advance every history buffer one frame and inject new stimuli.

        Materials not present in ``stimulus_per_mat`` get a 0.0 push.
        Materials present but unknown to the engine are silently ignored
        (they have no envelope configured).
        """
        for mat_id, hist in self._hist.items():
            # Right-shift: drop oldest, prepend new (idx 0 = most recent).
            hist[1:] = hist[:-1]
            hist[0]  = float(stimulus_per_mat.get(mat_id, 0.0))

    def next_frame_emission(self) -> Dict[int, np.ndarray]:
        """Return ``{mat_id: rgb (3,) float32}`` to be written into the next
        frame's pbr emission slot.  Computed as ``Σ_k ir[k] * hist[k]``
        scaled by the material's baked sRGB."""
        out: Dict[int, np.ndarray] = {}
        for mat_id, ir in self._ir.items():
            hist = self._hist[mat_id]
            amp  = float(np.dot(ir, hist))
            if amp <= 0.0:
                # Negative or zero amplitude ⇒ nothing to emit; we still
                # write zero so a previously hot material cools down on time.
                out[mat_id] = np.zeros(3, dtype=np.float32)
            else:
                out[mat_id] = (self._color_rgb[mat_id] * amp).astype(np.float32)
        return out

    def apply_to_pbr(self, pbr_chunk: np.ndarray) -> None:
        """In-place: write next-frame emission into ``pbr_chunk[mat_id, 8:11]``
        for every remissive material currently tracked.

        Caller is responsible for re-uploading the modified chunk to the GPU
        SSBO before the next render."""
        for mat_id, rgb in self.next_frame_emission().items():
            if 0 <= mat_id < len(pbr_chunk):
                pbr_chunk[mat_id, 8:11] = rgb


DISPERSION_KNOT_RANGE_NM = (380.0, 750.0)


def dispersion_knots_hz(grid_hz):
    """Visible knots appended after the transport bands for dispersive media:
    evenly spaced in wavelength over DISPERSION_KNOT_RANGE_NM, as many as fit in
    MAX_SPECTRAL_BANDS (none when the transport grid fills it)."""
    count = MAX_SPECTRAL_BANDS - int(np.asarray(grid_hz).size)
    if count < 2:
        return np.zeros(0)
    lo, hi = DISPERSION_KNOT_RANGE_NM
    return 299792458.0 / (np.linspace(lo, hi, count) * 1e-9)


class MaterialDatabase:
    """Central registry of materials.

    Registration  (authoring entry points)
    ---------------------------------------
        db = MaterialDatabase.instance()
        db.register("steel_panel", material_object_or_dict)  # → int index
        db.register_from_mat16("wood_top", mat16_array)       # mat16 ingest

    Both paths produce the SAME post-bake tensors.  The mat16 path exists
    for the YAML loader, which composes a 16-float record from the YAML
    fields and hands it in for ingest — it is NOT a "smaller / alternative"
    registration form, despite the historical name.

    Tensor export  (the only thing the hot loop ever reads)
    --------------------------------------------------------
        tensors = db.build_tensors()
        # tensors['pbr']            : (N, 16)             float32  authoritative
        # tensors['phong_compat']   : (N, 16)             float32  ← downstream-only
        # tensors['texture_stack']  : (N, 16)             float32  optional/cold
        # tensors['raymat_compat']  : (N, 16)             float32  ← downstream-only
        # tensors['spectral']       : (N, MAX_BANDS, 12)  float32
        # tensors['enamel']         : (N,  8)             float32
        # tensors['n_bands']        : (N,)                int32
        # tensors['index']          : dict[name → int]

    The `*_compat` chunks are tiny speed-improving prebakes for shader
    paths that cannot consume the full PBR record (basic Phong rasteriser,
    legacy mat11 raytracer feed).  They are derivatives, not authoring
    surfaces.  They are computed once at build_tensors() and frozen until
    the next material registration.

    Maxwell patch boundary
    ----------------------
    A registered ``spectral_material.Material`` may carry ``maxwell_patch``
    authoring metadata. ``build_tensors()`` deliberately does not pack it.
    A cold scene compiler will resolve only those declarations into a separate
    immutable scattering-artifact table. This preserves the fixed-memory hot
    rows and gives ray transport and T4 one shared polarized patch contract.
    See ``MAXWELL_PATCH_CONTEXT.md``.

    GPU upload (example)
    --------------------
        t = db.build_tensors()
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, pbr_ssbo)
        glBufferData(GL_SHADER_STORAGE_BUFFER,
                     t['pbr'].nbytes, t['pbr'], GL_STATIC_DRAW)

    Compatibility extraction (legacy callers only — not the hot path)
    -----------------------------------------------------------------
        db.as_compat_mat11(name)     → np.ndarray shape (11,) float32
        db.as_compat_phong(name)     → dict with Phong uniform keys
        db.compat_mat11_tensor()     → np.ndarray shape (N, 11) float32
    """

    _instance: Optional["MaterialDatabase"] = None

    def __init__(self) -> None:
        self._materials: Dict[str, Any] = {}   # name → Material or dict
        self._order:     List[str]      = []   # stable insertion order
        self._source_snapshots: Dict[str, dict] = {}  # cold source identity only
        self._dirty:     bool           = True
        self._tensors:   Optional[dict] = None

    @classmethod
    def instance(cls) -> "MaterialDatabase":
        """Process-global singleton."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── Registration ──────────────────────────────────────────────────────────

    def register(self, name: str, material: Any, *, source_snapshot: Optional[dict] = None) -> int:
        """Register a Material object or dict.  Returns its integer index.

        Registering the same name again updates the material and marks the
        cache dirty.
        """
        medium = material.get('medium') if isinstance(material, dict) else getattr(material, 'medium', None)
        if medium is not None:
            from material_medium import validate_medium_profile
            validated = validate_medium_profile(medium)
            if isinstance(material, dict):
                material = dict(material)
                material['medium'] = validated
            else:
                import copy
                material = copy.copy(material)
                material.medium = validated
        if source_snapshot is not None:
            from canonical_material_documents import restore_material_document
            source = restore_material_document(source_snapshot)
            self._source_snapshots[name] = source.snapshot()
        else:
            self._source_snapshots.pop(name, None)
        if name not in self._materials:
            self._order.append(name)
        self._materials[name] = material
        self._dirty = True
        return self._order.index(name)

    def material_source_snapshot(self, name: str) -> Optional[dict]:
        """Return the exact canonical source, if this row came from one.

        Programmatic Studio materials have no canonical YAML identity.  Their
        compiled tensor row remains valid, but callers must not label it as a
        disk material or infer a profile definition from its display colour.
        """
        source = self._source_snapshots.get(name)
        return dict(source) if source is not None else None

    def medium_profile(self, name: str):
        """Independent cold participating-medium definition from this registry.

        None means undeclared, not zero measured extinction. Consumers must
        resolve an explicit optical law before building a volume field.
        """
        material = self._materials[name]
        medium = material.get('medium') if isinstance(material, dict) else getattr(material, 'medium', None)
        if medium is None:
            return None
        from material_medium import validate_medium_profile
        return validate_medium_profile(medium)

    def register_from_mat16(self, name: str, mat16: np.ndarray) -> int:
        """Register from a 16-float authored material vector.

        Despite the historical association with "mat11", this is the
        canonical YAML→DB ingest path — the YAML loader composes a full
        16-float record (refl/diff/abso, albedo, ior, opacity, mat_flags,
        emit_profile_idx, remit_profile_idx, color_profile_idx,
        reactive_shift_hz) and hands it in here.  Shorter input arrays
        are accepted for legacy callers; missing slots default to safe
        sentinels.

        Slot layout when len(mat16) >= 16:
            [11] = mat_flags          (uint bits as float)
            [12] = emit_profile_idx   (-1 = none)
            [13] = remit_profile_idx  (-1 = none)
            [14] = color_profile_idx  (-1 = none)
            [15] = reactive_shift_hz  (Hz)
        """
        m = np.asarray(mat16, np.float32).ravel()
        d: Dict[str, Any] = {
            '_source':   'mat11',
            'refl_in':   m[0:3].tolist()  if len(m) >= 3  else [0.5, 0.0, 0.5],
            'refl_out':  m[3:6].tolist()  if len(m) >= 6  else [0.5, 0.0, 0.5],
            'albedo_rgb':m[6:9].tolist()  if len(m) >= 9  else [0.5, 0.5, 0.5],
            'ior':       float(m[9])      if len(m) >= 10 else 1.5,
            'opacity':   float(m[10])     if len(m) >= 11 else 1.0,
        }
        if len(m) >= 12:
            d['mat_flags'] = float(m[11])
        if len(m) >= 13:
            d['emit_profile_idx'] = float(m[12])
        if len(m) >= 14:
            d['remit_profile_idx'] = float(m[13])
        if len(m) >= 15:
            d['color_profile_idx'] = float(m[14])
        if len(m) >= 16:
            d['reactive_shift_hz'] = float(m[15])
        return self.register(name, d)

    def ensure_mat16(self, mat16: np.ndarray) -> int:
        """Content-keyed registration of an authored 16-float material row.

        Hashes the canonical bytes of the supplied row (padded to 16f, f32);
        if a material with this exact byte content has already been
        registered (under any name), returns its existing index.  Otherwise
        registers it under an anonymous `_anon_<hash>` name.

        This is the GPU packer's bridge from raw mat16 vectors (which carry
        no name) to MatBuf row indices.  It guarantees that two triangles
        authored with identical optical properties share one MatBuf row,
        and that one mat16 row maps to exactly one MatBuf row regardless
        of how it was originally introduced (named YAML, anon hash, or
        recovery fallback).
        """
        m = np.asarray(mat16, np.float32).ravel()
        if m.size < 16:
            pad = np.zeros(16, np.float32)
            pad[: m.size] = m
            m = pad
        elif m.size > 16:
            m = m[:16].copy()
        m = np.ascontiguousarray(m, dtype=np.float32)
        h = hashlib.sha1(m.tobytes()).hexdigest()[:16]
        if not hasattr(self, '_mat16_hash_index'):
            self._mat16_hash_index = {}
        cached = self._mat16_hash_index.get(h)
        if cached is not None and cached < len(self._order):
            return cached
        name = f"_anon_{h}"
        if name in self._materials:
            idx = self._order.index(name)
            self._mat16_hash_index[h] = idx
            return idx
        idx = self.register_from_mat16(name, m)
        self._mat16_hash_index[h] = idx
        return idx

    def index_of(self, name: str) -> int:
        return self._order.index(name)

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, name: str) -> bool:
        return name in self._materials

    # ── Tensor build ──────────────────────────────────────────────────────────

    def build_tensors(self) -> dict:
        """Build all chunked tensors.  Cached until a new material is registered.

        Returns a dict of numpy arrays (see class docstring for shapes).
        All arrays are float32 except n_bands (int32) and index (dict).
        """
        if not self._dirty and self._tensors is not None:
            return self._tensors

        N = len(self._order)
        if N == 0:
            self._tensors = {
                'pbr':            np.zeros((0, PBR_FLOATS),    np.float32),
                'phong_compat':   np.zeros((0, PHONG_FLOATS),  np.float32),
                'raymat_compat':  np.zeros((0, RAYMAT_FLOATS), np.float32),
                'spectral':       np.zeros((0, MAX_SPECTRAL_BANDS, 12), np.float32),
                'enamel':         np.zeros((0, ENAMEL_FLOATS), np.float32),
                'texture_stack':  np.zeros((0, TEXSTACK_FLOATS), np.float32),
                'n_bands':        np.zeros(0, np.int32),
                'authored_emission': np.zeros((0, 3), np.float32),
                'index':          {},
            }
            self._dirty = False
            return self._tensors

        # Allocate ctypes arrays (one block per chunk, all N rows contiguous)
        pbr_arr  = (PBRBaseRecord    * N)()
        phon_arr = (PhongRecord      * N)()
        ray_arr  = (RayMatRecord     * N)()
        spec_arr = (SpectralRecord   * N)()
        enam_arr = (EnamelRecord     * N)()
        tex_arr  = (TextureStackRecord * N)()

        for i, name in enumerate(self._order):
            mat = self._materials[name]
            is_mat11_dict = isinstance(mat, dict) and mat.get('_source') == 'mat11'

            # ── PBR ──
            if is_mat11_dict:
                _fill_pbr_from_mat11_dict(pbr_arr[i], mat)
            else:
                _fill_pbr(pbr_arr[i], mat)

            # ── Phong (derived + optional dict overrides) ──
            phon_arr[i] = _pbr_to_phong_record(pbr_arr[i], mat if isinstance(mat, dict) else None)

            # ── RayMat ──
            if is_mat11_dict:
                _fill_ray_from_mat11_dict(ray_arr[i], mat)
            else:
                ray_arr[i] = _pbr_to_ray_record(pbr_arr[i])
                # Propagate reactive_shift_hz from Material dataclass if present
                if hasattr(mat, 'reactive_shift_hz') and mat.reactive_shift_hz != 0.0:
                    ray_arr[i].reactive_shift_hz = float(mat.reactive_shift_hz)
                    _fv = _struct.unpack('f', _struct.pack('I',
                          _struct.unpack('I', _struct.pack('f', ray_arr[i].mat_flags))[0]
                          | 2))[0]  # set MAT_FLAG_REACTIVE = 2u
                    ray_arr[i].mat_flags = _fv

            # ── Spectral bands ──
            _fill_spectral(spec_arr[i], mat)

            # ── Enamel ──
            _fill_enamel(enam_arr[i], mat)

            # ── Optional UV texture-stack metadata ──
            _fill_texture_stack(tex_arr[i], mat)

        # ── Extract to numpy via frombuffer (zero-copy for contiguous ctypes) ──
        pbr_np  = np.frombuffer(pbr_arr,  dtype=np.float32).reshape(N, PBR_FLOATS).copy()
        phon_np = np.frombuffer(phon_arr, dtype=np.float32).reshape(N, PHONG_FLOATS).copy()
        ray_np  = np.frombuffer(ray_arr,  dtype=np.float32).reshape(N, RAYMAT_FLOATS).copy()
        enam_np = np.frombuffer(enam_arr, dtype=np.float32).reshape(N, ENAMEL_FLOATS).copy()
        tex_np  = np.frombuffer(tex_arr,  dtype=np.float32).reshape(N, TEXSTACK_FLOATS).copy()

        # ── Resolve emit_profile_idx → PBR emission RGB (vectorized) ──────────
        # Build an integer index vector — one entry per material row — then
        # apply ep_rgb via fancy indexing.  No string operations at runtime.
        # The authored emission before profile resolution: per-band transport reads it
        # through the same emission lines as the camera (build_mat_buf).
        authored_emission = pbr_np[:, 8:11].copy()
        ep_db = EmissionProfileDatabase.instance()
        if len(ep_db) > 0:
            ep_rgb = ep_db.build_rgb_tensor()   # (M, 3) float32
            M = len(ep_rgb)

            # Extract emit_profile_idx as int32 array, shape (N,), default -1.
            ep_idxs = np.full(N, -1, dtype=np.int32)
            for i, mat in enumerate(self._materials[n] for n in self._order):
                raw = -1.0
                if isinstance(mat, dict):
                    raw = mat.get('emit_profile_idx', -1.0)
                elif hasattr(mat, 'emit_profile_idx'):
                    raw = mat.emit_profile_idx
                try:
                    ep_idxs[i] = int(float(raw))
                except (TypeError, ValueError):
                    ep_idxs[i] = -1

            # Boolean mask of rows that have a valid profile index.
            valid = (ep_idxs >= 0) & (ep_idxs < M)
            if valid.any():
                pbr_np[valid, 8:11] = ep_rgb[ep_idxs[valid]]

            # ── Resolve color_profile_idx → PBR albedo RGB (vectorised) ──
            # Same lookup table as emission (EPDB stores all profile types);
            # the integer simply selects which prebaked sRGB triple replaces
            # the authored albedo.  This is the "spectral as the only truth"
            # path: any material that names a color profile has its albedo
            # column overwritten with the spectrally-baked value, regardless
            # of what (if anything) was in the YAML's albedo_rgb field.
            cp_idxs = np.full(N, -1, dtype=np.int32)
            for i, mat in enumerate(self._materials[n] for n in self._order):
                raw = -1.0
                if isinstance(mat, dict):
                    raw = mat.get('color_profile_idx', -1.0)
                elif hasattr(mat, 'color_profile_idx'):
                    raw = mat.color_profile_idx
                try:
                    cp_idxs[i] = int(float(raw))
                except (TypeError, ValueError):
                    cp_idxs[i] = -1
            cvalid = (cp_idxs >= 0) & (cp_idxs < M)
            if cvalid.any():
                pbr_np[cvalid, 0:3] = ep_rgb[cp_idxs[cvalid]]

        # SpectralRecord contains mixed int32/float32 — extract in two steps:
        #   first 8×12 floats = band data; n_bands read directly from struct
        spec_raw     = np.frombuffer(spec_arr, dtype=np.float32)
        spec_np      = np.zeros((N, MAX_SPECTRAL_BANDS, 12), np.float32)
        n_bands_np   = np.zeros(N, np.int32)
        for i in range(N):
            base = i * _SPECTRAL_RECORD_FLOATS
            spec_np[i] = spec_raw[base : base + _SPECTRAL_BAND_FLOATS].reshape(MAX_SPECTRAL_BANDS, 12)
            n_bands_np[i] = spec_arr[i].n_bands

        # Each material's reflectance spectrum (colour audit 2026-12-02, step 5): the
        # sigmoid-polynomial upsampling of its final albedo, packed in the reserved vec4 so
        # every shader evaluates the same spectrum at any wavelength
        # (studio_surface_spectrum): [12:15] coefficients, [15] mode 1 = sigmoid,
        # 2 = constant (value in [14]), 3 = the material's own band reflectance in MatBuf
        # (declared `surface_spectrum: spectral_bands`, e.g. a data-sheet spectrum the
        # three-coefficient sigmoid cannot hold; datasheet_materials.py).
        from camera_designer.spectral_upsampling import fit_reflectance
        for i in range(N):
            mat = self._materials[self._order[i]]
            if (isinstance(mat, dict) and mat.get('surface_spectrum') == 'spectral_bands'
                    and n_bands_np[i] > 0):
                pbr_np[i, 12:16] = (0.0, 0.0, 0.0, 3.0)
                continue
            coefficients, _ = fit_reflectance(pbr_np[i, 0:3])
            if np.isnan(coefficients[0]):
                pbr_np[i, 12:16] = (0.0, 0.0, coefficients[2], 2.0)
            else:
                pbr_np[i, 12:16] = (*coefficients, 1.0)

        self._tensors = {
            'pbr':            pbr_np,
            'phong_compat':   phon_np,   # downstream-only Phong sink
            'raymat_compat':  ray_np,    # downstream-only raytracer sink
            'spectral':       spec_np,
            'enamel':         enam_np,
            'texture_stack':  tex_np,    # optional cold UV/depth/remit metadata
            'n_bands':        n_bands_np,
            'authored_emission': authored_emission,
            'index':          {name: i for i, name in enumerate(self._order)},
        }
        self._dirty = False
        return self._tensors

    # ── Unified MatBuf SSBO helper ─────────────────────────────────────────
    def build_mat_buf(self, freq_hz: Optional[np.ndarray] = None) -> np.ndarray:
        """Return the contiguous float32 byte stream for the unified `MatBuf`
        SSBO consumed by both backends (GLSL `_GPU_RAY_FIELD_CS`/
        `_GPU_SENSOR_CS` at binding=10 and the C++ `_spectral_kernels`
        `RayTracer`).

        Layout: flat `(N_mat * MAX_SPECTRAL_BANDS, 12)` float32.
        Row r = `mat_idx * MAX_SPECTRAL_BANDS + band` carries one
        `SpectralBandRecord` (12 float32):

            slot 0..3 : center_hz, bandwidth_hz, reflectance (power), transmittance
            slot 4..7 : diffuse_frac, emission, reemission, ior_real
            slot 8..11: ior_imag, reactive_shift_hz, ggx_alpha, metallic

        Both tracers compute the per-band complex reflectance from
        (power reflectance, ior_real, ior_imag) at lookup time using identical
        Fresnel/impedance code, eliminating the parallel-derivation drift
        between `build_complex_reflectances_spectral` (CPU) and the GLSL
        approximation that prompted this unification.

        When ``freq_hz`` is supplied, authored Gaussian lobes are resolved onto
        that exact transport grid.  This is the form required by RayTracer:
        transport band ``b`` must address the material response at
        ``freq_hz[b]``.  Without ``freq_hz`` the historical/raw lobe table is
        returned for authoring and compatibility consumers.
        """
        tensors = self.build_tensors()
        spec = tensors['spectral']                         # (N, MAX_BANDS, 12) f32
        if freq_hz is not None:
            grid = np.asarray(freq_hz, dtype=np.float64).reshape(-1)
            if grid.size < 1 or grid.size > MAX_SPECTRAL_BANDS:
                raise ValueError(
                    f"freq_hz must contain 1..{MAX_SPECTRAL_BANDS} bands"
                )
            if not np.all(np.isfinite(grid)) or np.any(grid <= 0.0):
                raise ValueError("freq_hz must contain finite positive frequencies")

            pbr = tensors['pbr']
            from camera_designer.spectral_sensor_basis import studio_emission_weight
            from camera_designer.spectral_upsampling import reflectance_at
            authored_emission = tensors['authored_emission']
            def resolve(grid, materials=None):
                resolved = np.zeros_like(spec)
                for i in (range(spec.shape[0]) if materials is None else materials):
                    n_lobes = int(tensors['n_bands'][i])
                    lobes = spec[i, :n_lobes].astype(np.float64, copy=False)
                    for b, frequency in enumerate(grid):
                        row = resolved[i, b]
                        row[0] = float(frequency)
                        if grid.size == 1:
                            row[1] = float(frequency)
                        else:
                            nearest = np.min(np.abs(np.delete(grid, b) - frequency))
                            row[1] = float(max(nearest, 1.0e-6))

                        if n_lobes:
                            bandwidth = np.maximum(lobes[:, 1], 1.0e-6)
                            weight = np.exp(-0.5 * ((frequency - lobes[:, 0]) / bandwidth) ** 2)
                            reflectance = float(np.sum(lobes[:, 2] * weight))
                            transmittance = float(np.sum(lobes[:, 3] * weight))
                            row[2] = np.clip(reflectance, 0.0, 1.0)
                            row[3] = np.clip(transmittance, 0.0, 1.0 - row[2])
                            reflected_weight = lobes[:, 2] * weight
                            reflected_sum = float(np.sum(reflected_weight))
                            weight_sum = float(np.sum(weight))
                            if reflected_sum > 1.0e-12:
                                row[4] = np.clip(
                                    np.sum(lobes[:, 4] * reflected_weight) / reflected_sum,
                                    0.0, 1.0,
                                )
                            elif weight_sum > 1.0e-12:
                                row[4] = np.clip(
                                    np.sum(lobes[:, 4] * weight) / weight_sum, 0.0, 1.0
                                )
                            row[5] = max(0.0, float(np.sum(lobes[:, 5] * weight)))
                            row[6] = np.clip(
                                float(np.sum(lobes[:, 6] * weight)), 0.0, 1.0
                            )
                            if weight_sum > 1.0e-12:
                                row[7] = max(
                                    1.0e-6, float(np.sum(lobes[:, 7] * weight) / weight_sum)
                                )
                                row[8] = max(
                                    0.0, float(np.sum(lobes[:, 8] * weight) / weight_sum)
                                )
                            else:
                                row[7] = max(1.0e-6, float(pbr[i, 6]))
                        else:
                            # Legacy/PBR-only material: make its scalar properties
                            # explicit at every active transport band instead of
                            # leaving an all-zero material row.
                            # Colour per band by the camera's own rules, so forward rays and
                            # the camera agree. 2026-12-02: this was luminance(albedo) and
                            # luminance(emission) copied into every band: a red (1,0,0) wall
                            # reflected 0.2126 at 450, 550 and 650 nm (bounce light lost every
                            # surface colour) and calibration_cyan (0,30,30) emitted 11.94 in
                            # all three bands (white light into the room, cyan to the camera).
                            # Conductors (k = 3*metallic > 0.1, the native tracer's own test in
                            # mat_refl_complex) never read this reflectance; they keep the
                            # existing law until metal colour has its own step.
                            wavelength_nm = 299792458.0 / float(frequency) * 1e9
                            albedo = pbr[i, 0:3].astype(np.float64, copy=False)
                            row[2] = (float(reflectance_at(albedo, wavelength_nm))
                                      if float(pbr[i, 4]) * 3.0 <= 0.1 else
                                      np.clip(0.2126 * albedo[0] + 0.7152 * albedo[1]
                                              + 0.0722 * albedo[2], 0.0, 1.0))
                            row[3] = np.clip(pbr[i, 5], 0.0, 1.0 - row[2])
                            row[4] = np.clip(pbr[i, 3], 0.0, 1.0)
                            # Authored emission (the camera reads the same values), not the
                            # profile_to_rgb-resolved pbr columns.
                            row[5] = studio_emission_weight(authored_emission[i], wavelength_nm)
                            row[7] = max(1.0e-6, float(pbr[i, 6]))
                            row[8] = max(0.0, float(pbr[i, 4]) * 3.0)
                return resolved

            resolved = resolve(grid)
            # Dispersion knots (2026-12-03, continuous photons): a non-emissive
            # material whose authored lobes carry more than one ior_real gets its
            # projection at visible knots in the rows after the transport bands.
            # Transport rows are unchanged (row b still addresses freq_hz[b]);
            # fixed-band readers never look past the band count, and the Studio
            # medium lookup interpolates n/k by a ray's own frequency over every
            # positive-frequency row (the native mat_field_at_frequency rule).
            # A declared band-spectrum surface (`surface_spectrum: spectral_bands`, Studio
            # mode 3) gets the same knots, so a continuous-frequency ray reads its spectrum
            # through the same bracket rule instead of between the transport rows only.
            knots = dispersion_knots_hz(grid)
            if knots.size:
                def declared_surface(i):
                    mat = self._materials[self._order[i]]
                    return isinstance(mat, dict) and mat.get('surface_spectrum') == 'spectral_bands'
                dispersive = [i for i in range(spec.shape[0])
                              if int(tensors['n_bands'][i]) >= 2
                              and (np.ptp(spec[i, :int(tensors['n_bands'][i]), 7]) > 0.0
                                   or declared_surface(i))
                              and not np.any(spec[i, :int(tensors['n_bands'][i]), 5] > 0.0)]
                if dispersive:
                    extended = resolve(np.r_[grid, knots], dispersive)
                    resolved[dispersive, grid.size:grid.size + knots.size] = extended[dispersive, grid.size:grid.size + knots.size]
            spec = resolved
        # Project per-material surface controls into MatBuf pad slots so the
        # C++ tracer and GLSL T3 can sample the same lobes without adding an
        # SSBO binding. Slot [9] remains the Stokes shift convention; [10]/[11]
        # carry the active GGX alpha and metallic weight for every band row.
        flat = np.ascontiguousarray(spec.copy().reshape(-1, 12), dtype=np.float32)
        N = spec.shape[0]
        if N > 0:
            ray = tensors['raymat_compat']                 # (N, RAYMAT_FLOATS) f32
            pbr = tensors['pbr']                           # (N, PBR_FLOATS) f32
            # RayMatRecord.reactive_shift_hz is at the trailing slot (verified
            # by struct: see _fill_ray_from_mat11_dict in this module).
            # Pull last column safely.
            shift = ray[:, -1].astype(np.float32, copy=False)
            roughness = np.clip(pbr[:, 3].astype(np.float32, copy=False), 0.0, 1.0)
            metallic = np.clip(pbr[:, 4].astype(np.float32, copy=False), 0.0, 1.0)
            row_stride = MAX_SPECTRAL_BANDS
            for i in range(N):
                base = i * row_stride
                flat[base, 9] = shift[i]
                flat[base : base + row_stride, 10] = roughness[i]
                flat[base : base + row_stride, 11] = metallic[i]
        return flat

    def build_nodus_tensor_states(self, freq_hz: np.ndarray) -> dict:
        """Freeze this database's existing native tensors for Nodus state Put.

        The index order and exact transport grid travel with the buffers.  A
        source snapshot exists only for a row registered from canonical YAML;
        scene-local rows are identified by their compiled bytes instead.  The
        profile index names travel as cold references. Profile spectra require
        a separate lowering from their named source; this method does not
        pretend that the legacy 20-float GPU header is a continuous SPD.
        """
        grid = np.asarray(freq_hz, dtype=np.float64).reshape(-1)
        if not 1 <= grid.size <= MAX_SPECTRAL_BANDS or not np.isfinite(grid).all() or np.any(grid <= 0):
            raise ValueError('Nodus material frequencies must be 1..32 positive finite values')
        profile_db = EmissionProfileDatabase.instance()
        from canonical_material_documents import restore_material_document
        for name in self._order:
            snapshot = self._source_snapshots.get(name)
            if snapshot is None:
                continue
            source = restore_material_document(snapshot).definition
            material = self._materials[name]
            for source_key, tensor_key in (
                ('color_profile_name', 'color_profile_idx'),
                ('emit_profile_name', 'emit_profile_idx'),
                ('remit_profile_name', 'remit_profile_idx'),
            ):
                named = source.get(source_key)
                if source_key == 'emit_profile_name' and named is None:
                    named = source.get('emission_profile_name')
                if named is None:
                    continue
                if named not in profile_db:
                    raise ValueError(f'{name}: unresolved source profile {named}')
                index = material.get(tensor_key, -1) if isinstance(material, dict) else getattr(material, tensor_key, -1)
                if float(index) != float(profile_db.index_of(named)):
                    raise ValueError(f'{name}: {tensor_key} disagrees with named source profile {named}')
        chunks = self.build_tensors()
        arrays = {
            'transport_frequency_hz': np.ascontiguousarray(grid, dtype='<f8'),
            'mat_buf': np.ascontiguousarray(self.build_mat_buf(freq_hz=grid), dtype='<f4'),
            'pbr': np.ascontiguousarray(chunks['pbr'], dtype='<f4'),
            'phong_compat': np.ascontiguousarray(chunks['phong_compat'], dtype='<f4'),
            'raymat_compat': np.ascontiguousarray(chunks['raymat_compat'], dtype='<f4'),
            'spectral': np.ascontiguousarray(chunks['spectral'], dtype='<f4'),
            'n_bands': np.ascontiguousarray(chunks['n_bands'], dtype='<i4'),
            'enamel': np.ascontiguousarray(chunks['enamel'], dtype='<f4'),
            'texture_stack': np.ascontiguousarray(chunks['texture_stack'], dtype='<f4'),
        }
        for name, value in arrays.items():
            if not np.isfinite(value).all():
                raise ValueError(f'nonfinite Nodus material tensor: {name}')
            arrays[name] = value.copy(order='C')
            arrays[name].setflags(write=False)
        names = tuple(self._order)
        source = [self.material_source_snapshot(name) for name in names]
        manifest = {
            'version': 1,
            'authority': 'spectral.MaterialDatabase',
            'transport_frequency_hz': grid.tolist(),
            'material_names': list(names),
            'material_sources': source,
            'profile_index_names': list(profile_db._order),
            'profile_sources': [profile_db.source_revision(name) for name in profile_db._order],
            'profile_scope': 'named profile references only; this material snapshot does not lower emission, remission or continuous SPD',
            'tensors': {
                name: {'dtype': value.dtype.str, 'shape': list(value.shape),
                       'sha256': hashlib.sha256(value.tobytes(order='C')).hexdigest()}
                for name, value in arrays.items()
            },
        }
        return {'manifest': manifest, 'tensors': arrays}

    # ── Compatibility extraction helpers (post-bake; not the hot path) ──────

    def as_compat_mat11(self, name: str) -> np.ndarray:
        """Return legacy 11-float32 array for one named material.

        Reads the prebaked raymat_compat chunk — NOT a re-derivation.
        Column mapping:  refl_in[3] | refl_out[3] | albedo[3] | ior | opacity
        """
        t = self.build_tensors()
        idx = t['index'][name]
        r   = t['raymat_compat'][idx]
        # Indices into the 16-float RayMatRecord row (pads are at 3, 7, 11, 14, 15)
        return np.array([
            r[0], r[1], r[2],    # refl_in
            r[4], r[5], r[6],    # refl_out
            r[8], r[9], r[10],   # albedo
            r[12],               # ior
            r[13],               # opacity
        ], np.float32)

    def as_compat_phong(self, name: str) -> dict:
        """Return Phong uniform dict for one named material.

        Reads the prebaked phong_compat chunk — NOT a re-derivation.
        """
        t   = self.build_tensors()
        idx = t['index'][name]
        pbr = t['pbr'][idx]
        ph  = t['phong_compat'][idx]
        return {
            'albedo_rgb':    pbr[0:3].tolist(),
            'ambient':       float(ph[0]),
            'spec_strength': float(ph[1]),
            'shininess':     float(ph[2]),
            'grain':         float(ph[3]),
        }

    def compat_mat11_tensor(self) -> np.ndarray:
        """Return (N, 11) float32 legacy tensor for ALL registered materials.

        Compatible with the existing _normalise_materials() input format.
        Column order:  refl_in[3] | refl_out[3] | albedo[3] | ior | opacity
        """
        t = self.build_tensors()
        r = t['raymat_compat']    # (N, 16)
        return np.ascontiguousarray(np.column_stack([
            r[:, 0:3],    # refl_in
            r[:, 4:7],    # refl_out
            r[:, 8:11],   # albedo
            r[:, 12:13],  # ior
            r[:, 13:14],  # opacity
        ]), dtype=np.float32)

    def names(self) -> List[str]:
        """Ordered list of all registered material names."""
        return list(self._order)


# ── Module-level singletons ───────────────────────────────────────────────────
_EMISSION_DB: EmissionProfileDatabase = EmissionProfileDatabase.instance()
