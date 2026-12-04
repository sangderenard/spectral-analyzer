"""Lab light-absorbing materials from their manufacturers' data sheets.

The tables in this file are the source. ``write()`` generates the canonical library
documents ``configs/materials/<key>.yaml`` from them; never edit those documents by hand.
Change a table here and run ``python datasheet_materials.py``.

Every value carries a provenance grade:

    tabulated    numbers printed in the data sheet (SCHOTT internal transmittance tables)
    plot-read    read off the manufacturer's published plot, to one plot pixel
    vendor-text  a figure stated in the vendor's text, often a bound ("typically < 1 %")
    secondary    reported by a third party; no data sheet was retrieved

Projection into the library's band list
---------------------------------------
``MaterialDatabase.build_mat_buf`` resolves a band list at any transport frequency f as
    summed fields (reflectance, transmittance):  sum_i a_i g_i(f)
    averaged fields (ior_real, ior_imag):         sum_i a_i g_i(f) / sum_i g_i(f)
with g_i(f) = exp(-(f - c_i)^2 / (2 bandwidth_i^2)). The lobes sit at centres evenly
spaced in frequency, one set per class (``LOBES``): surfaces 24 over 350-860 nm with
bandwidth 0.6 x spacing (the comb's ripple is below 1e-3); glass 32 over 350-820 nm with
bandwidth 1.0 x spacing, the set that holds the steep NG3/NG9 UV edge closest. The
amplitudes are fitted so the resolved value is the data sheet's value at every wavelength:
non-negative least squares for summed fields; least squares for ior_real; and for ior_imag,
non-negative least squares in relative error (k spans the UV edge), weighted 1 over
``CHECK_RANGE_NM`` and 0.1 outside it. A lobe's own number is a coefficient, not
a reading; ``resolved()`` gives the reading, and tests/test_datasheet_materials.py holds
every resolved value to its data sheet within the data's own uncertainty.

Bulk absorbers (SCHOTT NG glass) are volume media: n from the Sellmeier law where the
sheet gives one (NG1), else the sheet's n_d; k = alpha lambda / 4 pi with
alpha = -ln(tau_i) / d at the reference thickness d = 1 mm (Beer-Lambert per unit length).
The surface reflectance is the normal-incidence Fresnel of n + ik. Surface absorbers
(flock, black foil, Metal Velvet, Vantablack) are opaque: total hemispherical
reflectance, no transmission, no Beer-Lambert.

Power, not amplitude: ``reflectance`` is power reflectance (the SpectralBand meaning,
absorption = 1 - R - T). Every consumer reads it so: Studio, T5's endpoint BSDF, and since
2026-12-04 the native tracer's dielectric branch (ray_material.comp.glsl and ray_tracer.cpp
mat_refl_complex, mat_refl_for_ray), whose field amplitude is sqrt(R).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

C_M_S = 299792458.0
# One lobe set per class: (count, range nm, bandwidth / centre spacing).
LOBES = dict(surface=(24, (350.0, 860.0), 0.6), glass=(32, (350.0, 820.0), 1.0))
CHECK_RANGE_NM = (380.0, 780.0)      # where resolved values are held to the data sheet
ABSORPTION_RESOLUTION = 0.009        # band-list resolution of alpha, relative (absorption_tolerance)
OUTSIDE_CHECK_WEIGHT = 0.1           # ior_imag fit weight outside CHECK_RANGE_NM
MATERIAL_DIRECTORY = Path(__file__).resolve().parent / "configs" / "materials"

SCHOTT_SHEETS = ("SCHOTT optical filter glass data sheet collection 11/2019, sheet status "
                 "2018-12-03; https://www.schott.com/en-se/products/optical-filter-glass/-/media/"
                 "project/onex/products/o/optical-filter-glass/downloads/"
                 "schott-datasheet-collection-filter-en_112019.pdf (read 2026-12-03)")
THORLABS_BLACKOUT = ("Thorlabs blackout materials, reflectance plots G4.1 (BFP1) and G5.1 (BKF12), "
                     "8 deg AOI; https://www.thorlabs.com/blackout-and-laser-safety-materials?pn=BFP1 "
                     "(read 2026-12-03)")
ACKTAR = ("Acktar Metal Velvet foil data sheet (June 2014 rev 1), "
          "https://acktar.com/wp-content/uploads/2017/12/Metal-Velvet-foil-data-sheet-June-2014-rev-1.pdf; "
          "product page https://acktar.com/product/metal-velvet-2/ (read 2026-12-03)")
VANTABLACK = ("Surrey NanoSystems technology page https://www.vantablack.co.uk/vantablack-technology "
              "(search-reported 2026-12-03; no data sheet retrieved); independent measurement "
              "arXiv:2002.04606 (reported, not read)")

# SCHOTT internal transmittance tau_i at d = 1.00 mm, every 10 nm, 350-860 nm. A True
# third entry marks the sheet's "< value" (absorption at least this strong).
_NG1_TAU = [
    (350, 1e-05, True), (360, 1e-05, True), (370, 1e-05, True), (380, 1e-05, True),
    (390, 1e-05, True), (400, 1e-05, True), (410, 1e-05, True), (420, 1e-05, True),
    (430, 1e-05, True), (440, 1e-05, True), (450, 1e-05, True), (460, 1.119e-05, False),
    (470, 1.365e-05, False), (480, 1.434e-05, False), (490, 1.409e-05, False),
    (500, 1.34e-05, False), (510, 1.317e-05, False), (520, 1.365e-05, False),
    (530, 1.459e-05, False), (540, 1.559e-05, False), (550, 1.559e-05, False),
    (560, 1.482e-05, False), (570, 1.338e-05, False), (580, 1.272e-05, False),
    (590, 1.315e-05, False), (600, 1.533e-05, False), (610, 1.841e-05, False),
    (620, 2.208e-05, False), (630, 2.692e-05, False), (640, 3.251e-05, False),
    (650, 4.074e-05, False), (660, 5.559e-05, False), (670, 8.318e-05, False),
    (680, 1.321e-04, False), (690, 2.104e-04, False), (700, 3.243e-04, False),
    (710, 4.624e-04, False), (720, 6.152e-04, False), (730, 7.998e-04, False),
    (740, 9.863e-04, False), (750, 1.208e-03, False), (760, 1.469e-03, False),
    (770, 1.738e-03, False), (780, 2.046e-03, False), (790, 2.36e-03, False),
    (800, 2.71e-03, False), (810, 3.039e-03, False), (820, 3.391e-03, False),
    (830, 3.73e-03, False), (840, 4.067e-03, False), (850, 4.328e-03, False),
    (860, 4.614e-03, False),
]
_NG3_TAU = [(lam, tau, False) for lam, tau in (
    (350, 0.00104), (360, 0.0059), (370, 0.01704), (380, 0.02199), (390, 0.04696),
    (400, 0.06691), (410, 0.07402), (420, 0.08105), (430, 0.08703), (440, 0.095),
    (450, 0.1019), (460, 0.111), (470, 0.113), (480, 0.11), (490, 0.107), (500, 0.105),
    (510, 0.1043), (520, 0.105), (530, 0.107), (540, 0.109), (550, 0.11), (560, 0.1095),
    (570, 0.1071), (580, 0.105), (590, 0.1049), (600, 0.107), (610, 0.111), (620, 0.1157),
    (630, 0.1192), (640, 0.1222), (650, 0.126), (660, 0.1319), (670, 0.142), (680, 0.156),
    (690, 0.172), (700, 0.1871), (710, 0.2), (720, 0.2094), (730, 0.217), (740, 0.223),
    (750, 0.227), (760, 0.231), (770, 0.234), (780, 0.236), (790, 0.237), (800, 0.238),
    (810, 0.2375), (820, 0.237), (830, 0.236), (840, 0.235), (850, 0.234), (860, 0.231))]
_NG9_TAU = [(lam, tau, False) for lam, tau in (
    (350, 6.412e-05), (360, 8.472e-04), (370, 0.003404), (380, 0.005284), (390, 0.01464),
    (400, 0.02301), (410, 0.02795), (420, 0.03108), (430, 0.03435), (440, 0.03555),
    (450, 0.03872), (460, 0.04308), (470, 0.04356), (480, 0.04231), (490, 0.04069),
    (500, 0.03959), (510, 0.03908), (520, 0.03933), (530, 0.04021), (540, 0.0412),
    (550, 0.04158), (560, 0.0412), (570, 0.03995), (580, 0.03908), (590, 0.03908),
    (600, 0.04067), (610, 0.04276), (620, 0.045), (630, 0.047), (640, 0.049),
    (650, 0.05159), (660, 0.05537), (670, 0.06155), (680, 0.07039), (690, 0.081),
    (700, 0.09104), (710, 0.1), (720, 0.1074), (730, 0.1134), (740, 0.1186), (750, 0.1228),
    (760, 0.1268), (770, 0.1297), (780, 0.132), (790, 0.134), (800, 0.1359), (810, 0.1369),
    (820, 0.1376), (830, 0.1381), (840, 0.1377), (850, 0.1368), (860, 0.135))]

GLASSES = {
    "schott_ng1": dict(
        label="SCHOTT NG1", glass="NG1", n_d=1.52, n_e=1.53, n_F=1.53, Pd=0.918, density_g_cm3=2.48,
        thickness_m=1.0e-3, tau=_NG1_TAU,
        description="SCHOTT NG1 neutral-density filter glass: the strongest NG absorber, "
                    "Beer-Lambert volume with datasheet n and k"),
    "schott_ng3": dict(
        label="SCHOTT NG3", glass=None, n_d=1.51, Pd=0.921, density_g_cm3=2.44,
        thickness_m=1.0e-3, tau=_NG3_TAU,
        description="SCHOTT NG3 neutral-density filter glass, Beer-Lambert volume with datasheet n and k"),
    "schott_ng9": dict(
        label="SCHOTT NG9", glass=None, n_d=1.51, Pd=0.921, density_g_cm3=2.44,
        thickness_m=1.0e-3, tau=_NG9_TAU,
        description="SCHOTT NG9 neutral-density filter glass, Beer-Lambert volume with datasheet n and k"),
}

# Opaque surface absorbers: total hemispherical reflectance (fraction) by wavelength (nm).
SURFACES = {
    "thorlabs_bfp1_flocked_paper": dict(
        label="Thorlabs BFP1 black flocked paper", grade="plot-read", source=THORLABS_BLACKOUT,
        # Plot G4.1 read to one pixel: 9.6 nm by 0.45 % reflectance.
        reflectance=[(350, .0568), (360, .0545), (370, .0455), (380, .0342), (390, .0274),
                     (400, .0184), (410, .0139), (420, .0139), (430, .0139), (440, .0094),
                     (450, .0094), (500, .0094), (550, .0094), (600, .0094), (640, .0094),
                     (650, .0139), (660, .0139), (670, .0184), (680, .032), (690, .05),
                     (700, .0838), (710, .1244), (720, .1763), (730, .2643), (740, .3117),
                     (750, .3635), (760, .3996), (770, .4335), (780, .4583), (790, .4786),
                     (800, .4944), (810, .5079), (820, .5169), (830, .5327), (840, .5417),
                     (860, .5598)],
        uncertainty=0.0045, wavelength_uncertainty_nm=4.8, aoi_deg=8.0, diffuse_frac=1.0,
        description="Thorlabs BFP1 black flocked paper: about 1 % reflectance 440-640 nm, "
                    "rising to 50 % by 800 nm",
        note="Fibre pile: near-Lambertian (diffuse_frac 1 is the model, the plot gives total "
             "reflectance only). Thorlabs: not for laser safety. 0.305 mm thick without backing. "
             "Its near-infrared rise (46 % at 780 nm) matters to any red/NIR laser."),
    "thorlabs_bkf12_black_foil": dict(
        label="Thorlabs BKF12 matte black aluminium foil", grade="plot-read", source=THORLABS_BLACKOUT,
        # Plot G5.1 read to one pixel: 9.6 nm by 0.064 % reflectance.
        reflectance=[(350, .0481), (360, .0471), (370, .0465), (380, .0459), (390, .0452),
                     (400, .0452), (410, .0446), (430, .0446), (460, .0439), (520, .0439),
                     (530, .0443), (540, .0446), (590, .0446), (600, .0452), (630, .0452),
                     (660, .0459), (670, .0459), (680, .0465), (700, .0465), (710, .0468),
                     (720, .0471), (730, .0471), (740, .0474), (750, .0478), (770, .0478),
                     (780, .0481), (790, .0484), (820, .049), (830, .049), (840, .0494),
                     (850, .05), (860, .051)],
        uncertainty=0.00064, wavelength_uncertainty_nm=4.8, aoi_deg=8.0, diffuse_frac=1.0,
        description="Thorlabs BKF12 matte black aluminium foil: 4.4-4.8 % reflectance across the visible",
        note="50 um aluminium foil with a matte black surface. Thorlabs gives total reflectance "
             "only; diffuse_frac 1 is the model. Acktar's comparison page quotes 3-5 %."),
    "acktar_metal_velvet": dict(
        label="Acktar Metal Velvet", grade="vendor-text", source=ACKTAR,
        reflectance=[(350, .01), (860, .01)], uncertainty=0.01, aoi_deg=None, diffuse_frac=0.9,
        description="Acktar Metal Velvet foil: graded inorganic coating, total visible "
                    "reflectance typically below 1 %",
        note="The data sheet's hemispherical-reflection spectrum is an embedded plot with no "
             "numbers; the vendor text gives total visible reflectance 'typically < 1 %' and "
             "specular absorptance 99.9 %. Modelled flat at the 1 % bound (the conservative "
             "value for stray-light budgets) with the specular 0.1 % as diffuse_frac 0.9. "
             "BRDF data are sold separately."),
    "vantablack": dict(
        label="Vantablack (Surrey NanoSystems)", grade="secondary", source=VANTABLACK,
        reflectance=[(350, .002), (860, .002)], uncertainty=0.002, aoi_deg=None, diffuse_frac=1.0,
        description="Vantablack carbon-nanotube coating: total hemispherical reflectance "
                    "below 0.2 % (vendor), unverified",
        note="No data sheet was retrieved (the S-VIS qualification document is not public). "
             "The vendor states total hemispherical reflectance < 0.2 % over 220-1400 nm; an "
             "independent paper reports about 0.05 %. Modelled flat at the vendor's 0.2 % "
             "bound. Treat as unverified until a data sheet is read."),
}


# --------------------------------------------------------------------------- physics

def _interp(table, wavelength_nm):
    lam = np.array([row[0] for row in table], float)
    val = np.array([row[1] for row in table], float)
    return np.interp(np.asarray(wavelength_nm, float), lam, val)


def absorption_coefficient(key, wavelength_nm):
    """Beer-Lambert alpha (1/m) of a SCHOTT glass: -ln(tau_i)/d, linear in wavelength
    between tabulated points (a '<' entry gives its bound: absorption at least this)."""
    g = GLASSES[key]
    table = [(lam, -math.log(tau) / g["thickness_m"]) for lam, tau, _ in g["tau"]]
    return _interp(table, wavelength_nm)


def extinction(key, wavelength_nm):
    """k = alpha lambda / (4 pi)."""
    lam_m = np.asarray(wavelength_nm, float) * 1e-9
    return absorption_coefficient(key, wavelength_nm) * lam_m / (4.0 * math.pi)


def refractive_index(key, wavelength_nm):
    g = GLASSES[key]
    if g["glass"]:
        from camera_designer.glass_catalog import glass
        return np.asarray(glass(g["glass"]).n(np.asarray(wavelength_nm, float) * 1e-3), float)
    return np.full(np.shape(wavelength_nm), float(g["n_d"]))


def fresnel_normal(n, k):
    n = np.asarray(n, float); k = np.asarray(k, float)
    return ((n - 1.0) ** 2 + k * k) / ((n + 1.0) ** 2 + k * k)


def reflectance(key, wavelength_nm):
    """The data sheet's power reflectance at wavelength(s): surface table, or Fresnel."""
    if key in SURFACES:
        return _interp(SURFACES[key]["reflectance"], wavelength_nm)
    return fresnel_normal(refractive_index(key, wavelength_nm), extinction(key, wavelength_nm))


# --------------------------------------------------------------------------- projection

def _lobe_set(key):
    return LOBES["glass" if key in GLASSES else "surface"]


def lobe_centres_hz(key):
    count, (lo_nm, hi_nm), _ = _lobe_set(key)
    return np.linspace(C_M_S / (hi_nm * 1e-9), C_M_S / (lo_nm * 1e-9), count)


def lobe_bandwidth_hz(key):
    c = lobe_centres_hz(key)
    return _lobe_set(key)[2] * (c[1] - c[0])


def _fit_grid_hz(key):
    _, (lo_nm, hi_nm), _ = _lobe_set(key)
    return np.linspace(C_M_S / (hi_nm * 1e-9), C_M_S / (lo_nm * 1e-9), 4 * 512)


def _gauss(key, f_hz):
    c = lobe_centres_hz(key); s = lobe_bandwidth_hz(key)
    return np.exp(-0.5 * ((np.asarray(f_hz, float)[:, None] - c[None, :]) / s) ** 2)


def _fit_summed(key, values):
    from scipy.optimize import nnls
    G = _gauss(key, _fit_grid_hz(key))
    scale = float(np.max(np.abs(values))) or 1.0
    a, _ = nnls(G, np.asarray(values, float) / scale)
    return a * scale


def _fit_averaged(key, values):
    G = _gauss(key, _fit_grid_hz(key)); W = G / G.sum(1, keepdims=True)
    a, *_ = np.linalg.lstsq(W, np.asarray(values, float), rcond=None)
    return a


def _fit_extinction(key, k):
    """ior_imag: non-negative, least squares in relative error, weighted to CHECK_RANGE_NM."""
    from scipy.optimize import lsq_linear
    f = _fit_grid_hz(key); lam = C_M_S / f * 1e9
    G = _gauss(key, f); W = G / G.sum(1, keepdims=True)
    w = np.where((lam >= CHECK_RANGE_NM[0]) & (lam <= CHECK_RANGE_NM[1]), 1.0, OUTSIDE_CHECK_WEIGHT)
    return lsq_linear(W * (w / k)[:, None], w, bounds=(0.0, np.inf)).x


def resolved(bands, wavelength_nm, field):
    """A band list's value at wavelength(s), by the MaterialDatabase.build_mat_buf rule."""
    f = C_M_S / (np.asarray(wavelength_nm, float) * 1e-9)
    c = np.array([b["center_hz"] for b in bands]); s = np.array([b["bandwidth_hz"] for b in bands])
    a = np.array([b[field] for b in bands])
    w = np.exp(-0.5 * ((f[..., None] - c) / np.maximum(s, 1e-6)) ** 2)
    if field in ("ior_real", "ior_imag"):
        return (w * a).sum(-1) / w.sum(-1)
    return (w * a).sum(-1)


def _round(x, digits=6):
    return float(f"{float(x):.{digits}g}")


def bands(key):
    lam = C_M_S / _fit_grid_hz(key) * 1e9
    centres, width = lobe_centres_hz(key), lobe_bandwidth_hz(key)
    count = len(centres)
    if key in GLASSES:
        n = refractive_index(key, lam); k = extinction(key, lam); R = fresnel_normal(n, k)
        fields = dict(reflectance=_fit_summed(key, R), transmittance=_fit_summed(key, 1.0 - R),
                      ior_real=_fit_averaged(key, n), ior_imag=_fit_extinction(key, k))
        diffuse = 0.0
    else:
        R = reflectance(key, lam)
        fields = dict(reflectance=_fit_summed(key, R), transmittance=np.zeros(count),
                      ior_real=np.full(count, 1.5), ior_imag=np.zeros(count))
        diffuse = SURFACES[key]["diffuse_frac"]
    out = []
    for i, c in enumerate(centres):
        out.append(dict(center_hz=_round(c, 9), bandwidth_hz=_round(width, 9),
                        reflectance=_round(fields["reflectance"][i]),
                        transmittance=_round(fields["transmittance"][i]),
                        diffuse_frac=diffuse,
                        ior_real=_round(fields["ior_real"][i], 7),
                        ior_imag=_round(fields["ior_imag"][i])))
    return out


def projection_error(key, field="reflectance"):
    """max |resolved - data sheet| over CHECK_RANGE_NM (1 nm steps)."""
    lam = np.arange(CHECK_RANGE_NM[0], CHECK_RANGE_NM[1] + 0.5, 1.0)
    b = bands(key)
    if field == "reflectance":
        truth = reflectance(key, lam)
    elif field == "ior_real":
        truth = refractive_index(key, lam)
    else:
        truth = extinction(key, lam)
    return float(np.max(np.abs(resolved(b, lam, field) - truth)))


def reflectance_tolerance(key, wavelength_nm):
    """The data's own uncertainty in power reflectance at wavelength(s): the read in
    reflectance plus, for a plot, the read in wavelength times the local slope."""
    lam = np.asarray(wavelength_nm, float)
    if key in GLASSES:
        return np.full(lam.shape, 1e-3)    # n to the sheet's 2 decimals moves R by < 1e-3
    s = SURFACES[key]
    h = s.get("wavelength_uncertainty_nm", 0.0)
    slope = np.abs(reflectance(key, lam + h) - reflectance(key, lam - h)) if h else 0.0
    return s["uncertainty"] + slope


def absorption_tolerance(key, wavelength_nm):
    """How closely the band list holds alpha: ``ABSORPTION_RESOLUTION`` of alpha. Averaged
    Gaussian lobes are smooth; the sheet's alpha bends by up to 40 % per 10 nm row on NG3's
    and NG9's 380-400 nm UV edge, and the closest a well-conditioned non-negative lobe set
    comes there is 0.88 % (glass ``LOBES``; 24 lobes held 1.26 %; unconstrained fits reach
    0.5 % only with coefficients 1e6 x k that cancel, measured 2026-12-04). Elsewhere the
    lobes hold alpha to 0.2 %. The sheet itself gives tau_i to 4 digits as 'reference values'."""
    return ABSORPTION_RESOLUTION * absorption_coefficient(key, wavelength_nm)


def surface_albedo(key):
    """Linear sRGB of the data sheet spectrum under D65 (the colour rule spectral_upsampling
    inverts), and its luminous reflectance Y."""
    from camera_designer import spectral_upsampling as su
    wavelengths, weight = su._basis()
    xyz = np.trapezoid(weight * reflectance(key, wavelengths)[:, None], wavelengths, axis=0)
    return np.linalg.solve(su.SRGB_TO_XYZ, xyz), float(xyz[1])


# --------------------------------------------------------------------------- documents

_HEADER = ("# Generated by datasheet_materials.py from manufacturer data sheet tables.\n"
           "# Do not edit: change the tables there and run `python datasheet_materials.py`.\n")

_POWER_NOTE = ("Band reflectance is power reflectance; the native tracer's field amplitude "
               "is its square root.")


def document(key):
    if key in GLASSES:
        g = GLASSES[key]
        n_d = float(refractive_index(key, 587.5618)); k_d = float(extinction(key, 587.5618))
        R_d = float(fresnel_normal(n_d, k_d))
        bounded = [lam for lam, _, lt in g["tau"] if lt]
        provenance = [
            dict(property="ior_imag", grade="tabulated", source=SCHOTT_SHEETS,
                 note=f"band list holds alpha to {ABSORPTION_RESOLUTION:.1%}; "
                      f"k = alpha lambda / 4 pi, alpha = -ln(tau_i) / d, tau_i every 10 nm at "
                      f"d = {g['thickness_m'] * 1e3:g} mm, linear in wavelength between rows"
                      + (f"; tau_i < 1e-5 below {max(bounded) + 10} nm is taken at the bound "
                         f"(the glass absorbs at least that much)" if bounded else "")),
            dict(property="ior_real", grade="tabulated", source=SCHOTT_SHEETS,
                 note=("Sellmeier B = (0.8361, 0.4344, 0.8624), C = (1.081e-2, 1.1185e-2, 100) um^2, "
                       "valid 440-1550 nm (camera_designer.glass_catalog 'NG1'). The sheet prints "
                       "n_F 1.53, n_e 1.53, n_d 1.52; its own Sellmeier law gives 1.526, 1.522, 1.520, "
                       "so the printed n_e disagrees with it by 0.008. The law is used" if g["glass"] else
                       f"the sheet gives n_d = {g['n_d']} only (no Sellmeier): constant, undispersed")),
            dict(property="reflectance", grade="tabulated", source=SCHOTT_SHEETS,
                 note=f"normal-incidence Fresnel of n + ik per surface; sheet reflection factor "
                      f"P_d = {g['Pd']} = (1 - R)^2"),
        ]
        doc = dict(
            name=key, description=g["description"], domain="em_optical",
            pbr=dict(albedo=[_round(R_d, 4)] * 3, roughness=0.0, metallic=0.0,
                     transmission=_round(1.0 - R_d, 4), ior=_round(n_d, 5), opacity=0.0,
                     emission_rgb=[0.0, 0.0, 0.0]),
            spectral_bands=bands(key), provenance=provenance,
            notes=(f"{g['label']} absorbing glass, density {g['density_g_cm3']} g/cm3. A volume medium: "
                   f"tag its mesh with boundary media so Studio applies Beer-Lambert from k "
                   f"(studio_medium_transmittance). At 550 nm alpha = "
                   f"{float(absorption_coefficient(key, 550)) / 100:.3g} /cm. pbr albedo is the "
                   f"neutral surface Fresnel {R_d:.4f}. {_POWER_NOTE}"),
        )
    else:
        s = SURFACES[key]
        albedo, Y = surface_albedo(key)
        doc = dict(
            name=key, description=s["description"], domain="em_optical",
            reflectivity=_round(Y, 4), diffusion=s["diffuse_frac"], absorption=_round(1.0 - Y, 4),
            opacity=1.0,
            pbr=dict(albedo=[_round(v, 4) for v in np.clip(albedo, 0.0, 1.0)], roughness=1.0,
                     metallic=0.0, transmission=0.0, opacity=1.0, emission_rgb=[0.0, 0.0, 0.0]),
            spectral_bands=bands(key),
            # Studio reads this band reflectance itself (SURFACE_SPECTRUM_GLSL mode 3), not a
            # three-coefficient sigmoid of the albedo, which cannot hold BFP1's blue/NIR rises.
            surface_spectrum="spectral_bands",
            provenance=[
                dict(property="reflectance", grade=s["grade"], source=s["source"],
                     note=(f"total reflectance at {s['aoi_deg']:g} deg AOI, read to "
                           f"+/- {s['uncertainty'] * 100:.2g} % absolute and "
                           f"+/- {s['wavelength_uncertainty_nm']:g} nm" if s["aoi_deg"] else
                           f"no spectrum published; uncertainty {s['uncertainty'] * 100:.2g} % absolute")),
                dict(property="ior_real", grade="placeholder",
                     note="not published; 1.5 sets only the native tracer's reflection phase"),
            ],
            notes=(f"{s['note']} reflectivity is the D65 luminous reflectance Y; pbr albedo is "
                   f"the spectrum's linear sRGB. {_POWER_NOTE}"),
        )
    return doc


def render(key):
    import yaml
    return _HEADER + yaml.safe_dump(document(key), sort_keys=False, width=100, allow_unicode=False)


def keys():
    return tuple(GLASSES) + tuple(SURFACES)


def write(directory=MATERIAL_DIRECTORY):
    for key in keys():
        Path(directory, f"{key}.yaml").write_text(render(key), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write()
    for key in keys():
        print(f"{key:30s} reflectance projection error {projection_error(key):.2e}"
              + (f"  k error {projection_error(key, 'ior_imag'):.2e}"
                 f"  n error {projection_error(key, 'ior_real'):.2e}" if key in GLASSES else ""))
