"""Derived views of existing named emitter definitions, never another registry."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import math
import numpy as np
import yaml
from material_db import EmissionProfile,HistogramSpread,planck_spectral_radiance,profile_to_rgb

ROOT=Path(__file__).resolve().parents[1]
# The three laser lines (one per fixed:3 band: 633 red, 532 green, 405 blue) tag a lamp so every
# packet's origin is known from its band: energy outside the lamp's band is transport leakage.
KEYS=('fluorescent_cool_white','fluorescent_warm_white','led_cool_white','led_warm_white',
      'laser_633nm_HeNe','laser_532nm_green','laser_405nm_violet',
      'laser_450nm_blue','laser_488nm_cyan','laser_594nm_amber','laser_650nm_red',
      'studio_calibration_nir850','sodium_vapor_hps','tungsten_3200k',
      'laser_850nm_design','laser_365nm_design','laser_1064nm_YAG',
      'cps635_635nm_diode','cps532_532nm_dpss','cps450_450nm_diode',
      'cps850_850nm_diode','l375_375nm_uv_diode','jpt_m7_20w_1064nm',
      'fiber_1064nm_20w_cutting','fiber_1064nm_20w_jpt_m2')


def filter_transmission(filter_rgb,wavelengths_nm):
    """A lamp filter's transmission spectrum: the 0.12-octave Gaussian rule, which is LINEAR in
    the filter RGB. Linearity is what makes filter_rgb_matrix (Phong's shop-light colour) exact,
    so filters keep this rule until Phong reads colours from the shared spectra (colour audit
    2026-12-02, step 10); surfaces, reflectors and glass use spectral_upsampling."""
    from .spectral_sensor_basis import studio_material_weight
    return np.array([studio_material_weight(filter_rgb,nm) for nm in np.asarray(wavelengths_nm,float)])


def named_emitter(key, *, temperature_k=None):
    if key not in KEYS:raise ValueError('unknown named Studio emitter profile')
    if temperature_k is not None and (key != 'tungsten_3200k' or isinstance(temperature_k, bool)
            or not isinstance(temperature_k, (int, float)) or not math.isfinite(temperature_k)
            or temperature_k <= 0):
        raise ValueError('filament temperature requires a positive kelvin value on a tungsten emitter')
    wavelengths=np.arange(380.,901. if key=='studio_calibration_nir850' else 751.,1.)
    if key in ('laser_1064nm_YAG','jpt_m7_20w_1064nm','fiber_1064nm_20w_cutting','fiber_1064nm_20w_jpt_m2'):
        wavelengths=np.arange(350.,1101.,1.)
    if key in ('laser_850nm_design','laser_365nm_design','cps850_850nm_diode','l375_375nm_uv_diode'):
        # Retain both sides of the spectral line, including outside the observer.
        wavelengths=np.arange(350.,901.,1.)
    if key.startswith('fluorescent_') or key in ('studio_calibration_nir850','sodium_vapor_hps','tungsten_3200k'):
        path=ROOT/'configs'/'lights'/f'{key}.yaml';raw=path.read_bytes();definition=yaml.safe_load(raw)
        # Same normalized Gaussian-mixture law as original LightSpec sampling.
        spec=definition['spectrum']
        density=np.zeros_like(wavelengths)
        if spec['type']=='planck':
            temperature = spec['color_temperature_k'] if temperature_k is None else temperature_k
            density=planck_spectral_radiance(float(temperature),wavelengths*1e-9)
        elif spec['type']=='gaussian_peaks':
            for peak in spec['peaks']:
                sigma=float(peak['fwhm_nm'])/(2*math.sqrt(2*math.log(2)))
                density+=float(peak['weight'])/sum(float(x['weight']) for x in spec['peaks'])*np.exp(-.5*((wavelengths-float(peak['nm']))/sigma)**2)/(sigma*math.sqrt(2*math.pi))
        elif spec['type']=='lines':
            # Deposit each spectral line in the adjacent wavelength bins,
            # conserving both integrated power and its first moment.
            for line in spec['lines']:
                index=float(line['nm'])-wavelengths[0]
                lower=math.floor(index)
                fraction=index-lower
                density[lower]+=float(line['weight'])*(1-fraction)
                density[lower+1]+=float(line['weight'])*fraction
        else: raise ValueError('unsupported named LightSpec spectrum')
        label=definition.get('description',key)
    else:
        from .emitter_profile import emitter_from_dict
        path=ROOT/'presets'/'emitters'/f'{key}.emitter.yaml';raw=path.read_bytes();definition=yaml.safe_load(raw)
        profile=emitter_from_dict(definition)
        # Calls the original composite evaluator, including weighted components.
        density=np.array([profile.power_at(w/1000.,1.) for w in wavelengths],float)
        label=profile.label or profile.name
    if not np.isfinite(density).all() or np.any(density<0) or not density.sum()>0:raise ValueError('invalid named emitter spectrum')
    density=density/np.trapezoid(density,wavelengths)
    # Original source sampling changes wavelength, not packet energy. The
    # profile RGB API expects dimensionless SPD relative to equal-energy white,
    # so convert PDF [1/nm] to relative SPD; this is not peak normalization.
    native=EmissionProfile(spd=HistogramSpread(wavelengths,density*(750.-380.)),total_power_W=1.)
    rgb=np.asarray(profile_to_rgb(native),float)
    preview=np.maximum(rgb,0);preview/=max(float(preview.max()),1e-30)
    columns=[]
    for channel in range(3):
        row=np.zeros(16);row[channel]=1
        response=filter_transmission(row[:3],wavelengths)
        filtered=EmissionProfile(spd=HistogramSpread(wavelengths,density*370.*response),total_power_W=1.)
        columns.append(profile_to_rgb(filtered,clamp_negative=False))
    matrix=np.column_stack(columns)
    return dict(key=key,label=label,source=path.relative_to(ROOT).as_posix(),revision=hashlib.sha256(raw).hexdigest(),definition=definition,
                wavelengths_nm=wavelengths.tolist(),spectral_power=density.tolist(),preview_rgb=np.maximum(rgb,0).tolist(),preview_chromaticity=preview.tolist(),filter_rgb_matrix=matrix.tolist(),
                projection='original named spectral shape distributes existing fixture gain; PDF converted relative to equal-energy white for native RGB; fixed1/3 integrated-bin approximation; no peak normalization or calibrated-watt claim'),native


def named_ray_bundle(key,wavelengths_um):
    """The named emitter's ray-bundle contract on a transport grid (emitter_ray_bundles).

    EmitterProfile presets declare coherence, polarization and their surface's angular law;
    LightSpec configs (configs/lights) declare none, so their surface is the Lambertian,
    incoherent, unpolarized surface Studio has always launched."""
    return _named_ray_bundle(key,tuple(float(w) for w in np.asarray(wavelengths_um,float).reshape(-1)))


@lru_cache(maxsize=64)
def _named_ray_bundle(key,wavelengths):
    from .emitter_ray_bundles import ray_bundle_contract,surface_default_contract
    definition,_=named_emitter(key)
    if definition['source'].startswith('presets/emitters/'):
        from .emitter_profile import emitter_from_dict
        return ray_bundle_contract(emitter_from_dict(definition['definition']),wavelengths)
    return surface_default_contract(key,wavelengths)


def _phong_angular_preview(record):
    """Energy-preserving cone projection of a named Gaussian beam's polar law."""
    if record['definition'].get('directional', {}).get('model') != 'gaussian_beam':
        return None
    wavelength_um = float(np.average(record['wavelengths_nm'],
                                     weights=record['spectral_power'])) / 1000.
    law = named_ray_bundle(record['key'], (wavelength_um,)).angular
    if law.lambertian:
        return None
    quantiles = np.linspace(0., 1., law.theta.shape[1])
    inner, outer = (float(np.interp(q, quantiles, law.theta[0]))
                    for q in (.5, .999))
    cos_inner, cos_outer = math.cos(inner), math.cos(outer)
    angles = np.linspace(0., outer, 4097)
    t = np.clip((np.cos(angles) - cos_outer) / (cos_inner - cos_outer), 0., 1.)
    cone = t * t * (3. - 2. * t)
    solid_angle = float(2. * math.pi * np.trapezoid(cone * np.sin(angles), angles))
    if not (0. < solid_angle < math.pi):
        raise ValueError('named angular law cannot project to a Phong cone')
    return dict(cos_inner=cos_inner, cos_outer=cos_outer,
                radiance_gain=math.pi / solid_angle,
                source='named RayBundleContract angular quantiles 0.5/0.999')


def export_named_emitters():
    records = []
    for key in KEYS:
        record = named_emitter(key)[0]
        record['preview_phong_angular'] = _phong_angular_preview(record)
        records.append(record)
    return {'version':1,'authority':'existing Spectral LightSpec/EmitterProfile definitions',
            'records':records}


def transport_band_edges(wavelengths_um):
    """(order, edges_nm): the bins fixed transport integrates source power over.
    order sorts the grid by wavelength; bin k spans edges[k]..edges[k+1] and is
    band order[k] (fixed:3: the dichroic prism back's sensors, 380-500, 500-600, 600-750 nm)."""
    grid=np.asarray(wavelengths_um,float)*1000
    if not 1<=len(grid)<=MAX_TRANSPORT_BANDS or len(set(grid))!=len(grid):
        raise ValueError(f'named source transport needs 1..{MAX_TRANSPORT_BANDS} distinct lanes')
    from camera_software.sensor_back import DichroicPrismBack
    if sorted(grid)==sorted(DichroicPrismBack.LINE_NM):
        return np.argsort(grid),DichroicPrismBack.transport_edges()[1]
    order=np.argsort(grid);ordered=grid[order]
    lo,hi=((350.,1000.) if len(grid)==8 else (380.,900.) if len(grid)==4 else (380.,750.))
    if ordered[-1]>1000.:
        hi=max(hi,1100.)
    edges=np.r_[min(lo,ordered[0]),(ordered[:-1]+ordered[1:])*.5,max(hi,ordered[-1])]
    return order,edges


#: Native and GPU MatBuf both carry MAX_SPECTRAL_BANDS lanes (mat_flags_generated.h, ray_bvh_intersect.comp.glsl).
MAX_TRANSPORT_BANDS = 32


def source_band_plan(references, *, broadband_lanes):
    """Transport lanes for the sources in use, read from their named definitions.

    A coherent Gaussian line (a laser) gets one lane at its declared centre.
    Broadband sources share ``broadband_lanes`` lanes at the stratified quantiles
    of their summed, gain-weighted spectral power, so lanes sit where that
    source's rays are drawn. Bin edges are the existing midpoints
    (transport_band_edges); continuous_root_frequencies then draws each root's
    own wavelength inside its bin, so a continuum's power near a line goes out
    on that line's lane at the root's true frequency.
    Returns (wavelengths_um, report).
    """
    if type(broadband_lanes) is not int or broadband_lanes < 0:
        raise ValueError('broadband lane count must be a non-negative integer')
    lines, continuum, grid, used = {}, None, None, []
    for reference in references:
        gain = float(reference['gain'])
        if gain <= 0:
            continue
        definition, _ = named_emitter(reference['profile'], temperature_k=reference.get('temperature_k'))
        spectral = definition['definition'].get('spectral') or {}
        phase = definition['definition'].get('phase') or {}
        if spectral.get('model') == 'gaussian' and phase.get('model') in ('coherent', 'partial'):
            centre = round(float(spectral['center_um']), 7)
            lines.setdefault(centre, []).append(reference['profile'])
            used.append(dict(profile=reference['profile'], kind='line', center_um=centre))
            continue
        w = np.asarray(definition['wavelengths_nm'], np.float64)
        d = np.asarray(definition['spectral_power'], np.float64) * gain
        if grid is None:
            grid, continuum = w, np.zeros_like(w)
        elif not np.array_equal(grid, w):
            raise ValueError('named broadband sources disagree on their spectral grid')
        continuum = continuum + d
        used.append(dict(profile=reference['profile'], kind='broadband'))
    lanes = sorted(lines)
    if continuum is not None and broadband_lanes:
        # The optical graph runs whole lane cohorts (SUPPORTED_LANE_COUNTS):
        # the broadband sources take every lane the lines leave in the
        # smallest cohort that holds both.
        from camera_software.optical_transport_graph import SUPPORTED_LANE_COUNTS
        cohort = next((n for n in SUPPORTED_LANE_COUNTS if n >= len(lanes) + broadband_lanes), None)
        if cohort is None:
            raise ValueError('source band plan exceeds the largest optical lane cohort')
        broadband_lanes = cohort - len(lanes)
        cdf = np.r_[0., np.cumsum(.5 * (continuum[1:] + continuum[:-1]) * np.diff(grid))]
        if not cdf[-1] > 0:
            raise ValueError('broadband sources carry no spectral power')
        u = (np.arange(broadband_lanes) + .5) / broadband_lanes * cdf[-1]
        for nm in np.interp(u, cdf, grid):
            um = round(float(nm) / 1000., 7)
            if um not in lanes:
                lanes.append(um)
    elif continuum is not None:
        raise ValueError('broadband sources are in use but no broadband lanes were given')
    lanes = sorted(lanes)
    from camera_software.optical_transport_graph import SUPPORTED_LANE_COUNTS
    if continuum is None and lanes and len(lanes) not in SUPPORTED_LANE_COUNTS:
        # Native optics works in whole cohorts. Split the widest gaps until
        # the grid fits, keeping every line at its own frequency. Extra bins
        # have no source assigned and do not introduce additional emitters.
        count = next((n for n in SUPPORTED_LANE_COUNTS if n >= len(lanes)), None)
        while count and len(lanes) < count:
            j = int(np.argmax(np.diff(lanes)))
            lanes.insert(j+1, (lanes[j] + lanes[j+1]) * .5)
    if len(lanes) not in SUPPORTED_LANE_COUNTS:
        raise ValueError(f'source band plan has {len(lanes)} lanes; the optical graph runs {SUPPORTED_LANE_COUNTS}')
    if not 1 <= len(lanes) <= MAX_TRANSPORT_BANDS:
        raise ValueError(f'source band plan needs 1..{MAX_TRANSPORT_BANDS} lanes, got {len(lanes)}')
    return tuple(lanes), dict(sources=used, lines_um=sorted(lines), lanes_um=lanes)


def transport_band_power(record,wavelengths_um,filter_rgb=None):
    """Distribute existing fixed-band source power using original spectral PDF.

    Full shape stays in the named source. Fixed1/3 bins integrate its probability
    mass; sum equals band count, preserving the pre-existing unit-white fixture
    power budget per scalar gain. No PDF-height dimming or peak normalization.
    """
    grid=np.asarray(wavelengths_um,float)*1000
    order,edges=transport_band_edges(wavelengths_um)
    w=np.asarray(record['wavelengths_nm']);d=np.asarray(record['spectral_power']);energy=[]
    if filter_rgb is not None:
        d=d*filter_transmission(filter_rgb,w)
    for lo,hi in zip(edges[:-1],edges[1:]):
        x=np.r_[lo,w[(w>lo)&(w<hi)],hi]
        energy.append(np.trapezoid(np.interp(x,w,d,left=0.,right=0.),x))
    result=np.empty(len(grid));result[order]=energy;result*=len(grid)
    return result

def validate_named_emitter_refs(value,material_count):
    if value is None:return {}
    if not isinstance(value,dict) or set(value)!={'version','records'} or type(value['version']) is not int or value['version']!=1 or not isinstance(value['records'],list):raise ValueError('invalid named emitter references')
    if len(value['records'])>material_count:raise ValueError('too many emitter references')
    result={}
    for reference in value['records']:
        fields = {'material','profile','revision','gain','filter'}
        if not isinstance(reference,dict) or set(reference) not in (fields, fields | {'temperature_k'}):
            raise ValueError('invalid named emitter record')
        material=reference['material']
        if type(material) is not int or not 0<=material<material_count or material in result:raise ValueError('invalid or repeated emitter material')
        if 'temperature_k' in reference and reference['temperature_k'] is None:
            raise ValueError('missing filament temperature')
        definition,_=named_emitter(reference['profile'], temperature_k=reference.get('temperature_k'))
        if reference['revision']!=definition['revision']:raise ValueError('named emitter revision changed; refresh authored profile before capture')
        gain=reference['gain']
        if isinstance(gain,bool) or not isinstance(gain,(int,float)) or not 0<=gain<=1e6:raise ValueError('invalid named emitter gain/filter')
        try:f=None if reference['filter'] is None else np.asarray(reference['filter'],float)
        except (OverflowError,TypeError,ValueError):raise ValueError('invalid named emitter gain/filter') from None
        if not math.isfinite(gain) or (f is not None and (f.shape!=(3,) or not np.isfinite(f).all() or np.any((f<0)|(f>1)))):raise ValueError('invalid named emitter gain/filter')
        result[material]=dict(reference,filter=None if f is None else f.tolist(),gain=float(gain))
    return result


def named_source_material(reference,wavelengths_um,profile_database,surface=None):
    """Resolve original named source into shared profile/material native buffers."""
    definition,native=named_emitter(reference['profile'], temperature_k=reference.get('temperature_k'))
    if reference['revision']!=definition['revision']:raise ValueError('named emitter source revision mismatch')
    gain=float(reference['gain']);filter_rgb=None if reference['filter'] is None else np.asarray(reference['filter'],float)
    power=transport_band_power(definition,wavelengths_um,filter_rgb)*gain
    fingerprint=hashlib.sha256(json.dumps(reference,sort_keys=True).encode()+np.asarray(wavelengths_um,np.float64).tobytes()).hexdigest()
    key='studio_named_emitter:'+fingerprint
    # Preserve the original native profile radiance; dimmer is a scalar gain.
    # No new peak/white/energy normalization is inserted here.
    if filter_rgb is None:
        full_filter=np.ones(len(definition['wavelengths_nm']))
    else:
        full_filter=filter_transmission(filter_rgb,np.asarray(definition['wavelengths_nm']))
    native.spd=HistogramSpread(np.asarray(definition['wavelengths_nm']),np.asarray(definition['spectral_power'])*(750.-380.)*full_filter)
    native.total_power_W=gain
    preview=np.asarray(profile_to_rgb(native),float)
    if key not in profile_database:profile_database.register(key,native)
    from material_db import MaterialDatabase
    base=dict(surface or dict(albedo=[1,1,1],roughness=1,metallic=0,transmission=0,ior=1,opacity=1))
    projection=MaterialDatabase();projection.register('surface',base)
    surface_bands=projection.build_mat_buf(freq_hz=299792458./(np.asarray(wavelengths_um)*1e-6))[:len(wavelengths_um)]
    bands=[]
    for i,(wavelength,energy) in enumerate(zip(wavelengths_um,power)):
        frequency=299792458./(wavelength*1e-6)
        bands.append(dict(center_hz=frequency,bandwidth_hz=frequency*1e-4,reflectance=float(surface_bands[i,2]),transmittance=float(surface_bands[i,3]),diffuse_frac=float(surface_bands[i,4]),emission=float(energy),reemission=float(surface_bands[i,6]),ior_real=float(surface_bands[i,7]),ior_imag=float(surface_bands[i,8])))
    # The emitter's ray-bundle contract (coherence, polarization, surface angular law) is a
    # derived view of the named profile: named_ray_bundle(profile, transport grid).
    return key,dict(base,emission_rgb=preview.tolist(),emit_profile_idx=float(profile_database.index_of(key)),spectral_bands=bands,
                    ray_bundle=dict(version=1,profile=reference['profile']))
