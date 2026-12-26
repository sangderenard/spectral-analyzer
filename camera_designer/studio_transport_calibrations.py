"""Closed-form light-transport calibrations for the Studio photo renderer.

Each calibration names the parity scenes it renders (camera_designer.studio_parity_scenes),
renders them as transport-parity work orders (camera_designer.studio_transport_parity) and
compares the products with a law that does not come from the renderer under test:

  mirror        reflected caustic / image lamp = the mirror's reflectance (per floor zone).
  glass         glass-sphere caustic / open floor, by radius, vs an independent numpy tracer.
  furnace       inside a uniformly emitting, non-reflecting box: lossless glass vanishes (1),
                an albedo-a diffuse sphere reads a, the mirror reads its reflectance.
  reciprocity   power received by patch B from A equals power received by A from B
                (the two patches see each other only through a mirror).
  superposition LED + laser together = LED alone + laser alone; the laser stays in its band.
  prism         three laser lines through an n=1.5 prism: spot positions vs single-index Snell
                (what is authored) and vs BK7 dispersion (what a scientific glass needs).
  convergence   the mirror ratio's error and its error bar against sample count.
  painted_iris  the Studio -> T4 route: a laser through a painted iris, its far field read from
                the screen's vector back against the native calibration's rows.

Error bars are delete-one-tile jackknife standard errors over contiguous 32-pixel image tiles
(pixels inside one photon gather radius are correlated; tiles are not).  Every result row carries
``measured``, ``expected``, ``se``, ``passed``, ``verdict`` and ``samples_factor``; what makes an
image good enough for a row is STUDIO_CALIBRATION_IMAGE_STANDARD.md (repository root).
"""
from __future__ import annotations

import io
import math

import numpy as np

from . import studio_parity_scenes as scenes
from . import studio_transport_parity as tp



# --------------------------------------------------------------------------- geometry helpers

def pixel_rays(scene, shape):
    eye, D = tp.studio_pixel_rays(scene["config"]["camera"], shape)
    camera = scene["config"]["camera"]
    f = np.asarray(camera["target_m"], float) - eye; f /= np.linalg.norm(f)
    s = 2 * math.tan(math.radians(camera["fov_degrees"]) / 2) / shape[1]
    d_omega = s * s * np.clip(D @ f, 0, 1) ** 3          # pinhole pixel solid angle
    return eye, D, d_omega


def plane_hit(eye, D, axis, value):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (value - eye[axis]) / D[..., axis]
    return np.where(t > 0, t, np.inf), eye + np.where(np.isfinite(t), t, 0)[..., None] * D


def sphere_hit(eye, D, center, radius):
    oc = eye - np.asarray(center, float); b = D @ oc; c = oc @ oc - radius * radius
    disc = b * b - c
    t = -b - np.sqrt(np.clip(disc, 0, None))
    t = np.where((disc > 0) & (t > 0), t, np.inf)
    p = eye + np.where(np.isfinite(t), t, 0)[..., None] * D
    n = (p - np.asarray(center, float)) / radius
    return t, np.abs(np.einsum("...i,...i->...", n, D))


def footprint(D, d_omega, t, axis):
    """Area on an axis-aligned plane seen by each pixel."""
    return d_omega * t * t / np.maximum(np.abs(D[..., axis]), 1e-9)


TILE = 32


def tile_groups(mask, tile=TILE):
    """Flat pixel indices of the mask, grouped by contiguous image tiles.  Neighbouring pixels
    share photons inside a gather radius, so independence holds between tiles, not pixels."""
    H, W = mask.shape
    label = (np.arange(H)[:, None] // tile) * ((W + tile - 1) // tile) + np.arange(W)[None, :] // tile
    idx = np.flatnonzero(mask); lab = label.reshape(-1)[idx]
    return [idx[lab == v] for v in np.unique(lab)]


def ratio_se(num, den, mask, weight=None, tile=TILE):
    """sum(num*w)/sum(den*w) over mask, per band, with a delete-one-tile jackknife standard error
    (NaN when the mask covers fewer than 4 tiles)."""
    w = np.ones(mask.shape) if weight is None else weight
    nf, df, wf = num.reshape(-1, num.shape[-1]), den.reshape(-1, den.shape[-1]), w.reshape(-1)
    groups = tile_groups(mask, tile)
    sn = np.array([(nf[g] * wf[g, None]).sum(0) for g in groups]).reshape(-1, nf.shape[-1])
    sd = np.array([(df[g] * wf[g, None]).sum(0) for g in groups]).reshape(-1, df.shape[-1])
    total = sn.sum(0) / sd.sum(0)
    k = len(groups)
    if k < 4:
        return total, np.full_like(total, np.nan)
    jack = (sn.sum(0) - sn) / (sd.sum(0) - sd)
    return total, np.sqrt((k - 1) / k * ((jack - jack.mean(0)) ** 2).sum(0))


# STUDIO_CALIBRATION_IMAGE_STANDARD.md: an image is good enough for a row when the row's
# standard error is at most a third of its tolerance, so three standard errors fit inside it.
CONCLUSIVE_SE_FRACTION = 1 / 3


def _row(name, measured, expected, se, tol, relative=True, **extra):
    """One calibration row and its verdict (STUDIO_CALIBRATION_IMAGE_STANDARD.md):

    PASS          every band within the tolerance (relative to the expectation unless
                  relative=False) and se <= tolerance / 3: the image was good enough.
    PASS-TOL      within the tolerance; the row carries no error bar (se NaN), so only the
                  tolerance decides.
    INCONCLUSIVE  not outside both the tolerance and 3 se, but se > tolerance / 3: the image was
                  too noisy to decide.  ``samples_factor`` is how many times more samples the
                  error-bar law (se ~ 1/sqrt(N)) needs to make it conclusive.
    FAIL          outside both the tolerance and 3 se.

    ``passed`` is True for PASS and PASS-TOL, False for FAIL, None otherwise."""
    measured, expected, se = (np.atleast_1d(np.asarray(x, float)) for x in (measured, expected, se))
    bound = np.broadcast_to(tol * np.abs(expected) if relative else np.full(expected.shape, float(tol)), expected.shape)
    err = np.abs(measured - expected)
    has_se = bool(np.all(np.isfinite(se)))
    if np.any(err > np.maximum(bound, 3 * np.nan_to_num(se))):
        verdict = "FAIL"
    elif not has_se:
        verdict = "PASS-TOL"
    elif np.all((err <= bound) & (se <= CONCLUSIVE_SE_FRACTION * bound)):
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    factor = None
    if has_se and np.all(bound > 0):
        factor = round(float(np.max((se / (CONCLUSIVE_SE_FRACTION * bound)) ** 2)), 3)
    passed = {"PASS": True, "PASS-TOL": True, "FAIL": False}.get(verdict)
    return {"name": name, "measured": measured.round(5).tolist(), "expected": expected.round(5).tolist(),
            "se": se.round(5).tolist(), "tolerance": tol, "passed": passed, "verdict": verdict,
            "samples_factor": factor, **extra}


def _info(row, **extra):
    """Report a row without a verdict (a comparison that is not the gate)."""
    row.update(passed=None, verdict="INFO", **extra)
    return row


def studio_specular_reflectance(scene, center, half):
    """Studio's lowered mirror law: Tri.mat_in.x of the triangles inside an authored quad."""
    from .studio_photo_geometry import prepare_photo_geometry
    payload = tp.scene_payload(scene)
    built = prepare_photo_geometry(scene["config"], payload["vertices"], payload["material_ids"],
                                   payload["pbr"], prepare_sources=False)[0]
    c = np.asarray(built[3], float).mean(1)
    hit = np.all(np.abs(c - np.asarray(center)) <= half + 1e-6, axis=1)
    return float(np.asarray(built[1])[np.flatnonzero(hit)[0], 0])


# --------------------------------------------------------------------------- references

def glass_sphere_reference(n_rays=8_000_000, seed=2, generations=4):
    """Independent numpy tracer for the glass-sphere scene: lamp 8 cm square at 1.6 m (cosine),
    n=1.5 sphere R=5 cm centred 7.5 cm up, 0.8 floor of half-size 0.6 m with up to three diffuse
    re-bounces.  Returns 1 mm radial floor histograms (glass, open)."""
    rng = np.random.default_rng(seed)
    R, n_glass, C, ALB, HALF = .05, 1.5, np.array([0., .075, 0.]), .8, .6
    edges = np.linspace(0, .15, 151)
    glass, open_ = np.zeros(150), np.zeros(150)

    def fresnel(ci, ni, nt):
        eta = ni / nt; s2 = eta * eta * (1 - ci * ci); tir = s2 >= 1
        ct = np.sqrt(np.clip(1 - s2, 0, 1))
        rs = (ni * ci - nt * ct) / (ni * ci + nt * ct); rp = (nt * ci - ni * ct) / (nt * ci + ni * ct)
        return np.where(tir, 1., .5 * (rs * rs + rp * rp)), ct, eta

    def trace(o, d, sphere):
        o = o.copy(); d = d.copy(); out = []
        inside = np.zeros(len(o), bool); alive = np.ones(len(o), bool)
        for _ in range(40 if sphere else 1):
            if sphere:
                oc = o - C; b = (oc * d).sum(1); c = (oc * oc).sum(1) - R * R; disc = b * b - c
                sq = np.sqrt(np.clip(disc, 0, None)); t = np.where(inside, -b + sq, -b - sq)
                hit = alive & (disc > 0) & (t > 1e-9)
            else:
                hit = np.zeros(len(o), bool)
            esc = alive & ~hit & (d[:, 1] < 0)
            if esc.any():
                tt = -o[esc, 1] / d[esc, 1]; p = o[esc] + tt[:, None] * d[esc]
                out.append(p[(abs(p[:, 0]) < HALF) & (abs(p[:, 2]) < HALF)])
            alive &= hit
            if not alive.any():
                break
            i = np.flatnonzero(alive); p = o[i] + t[i, None] * d[i]
            nout = (p - C) / R; nf = np.where(inside[i, None], -nout, nout)
            ni = np.where(inside[i], n_glass, 1.); nt = np.where(inside[i], 1., n_glass)
            ci = np.clip(-(d[i] * nf).sum(1), 0, 1); F, ct, eta = fresnel(ci, ni, nt)
            refl = rng.random(len(i)) < F
            dr = d[i] + 2 * ci[:, None] * nf; dt = eta[:, None] * d[i] + (eta * ci - ct)[:, None] * nf
            dn = np.where(refl[:, None], dr, dt); dn /= np.linalg.norm(dn, axis=1)[:, None]
            d[i] = dn; o[i] = p + dn * 1e-9; inside[i] = np.where(refl, inside[i], ~inside[i])
        return np.concatenate(out) if out else np.zeros((0, 3))

    def cosine_up(n):
        u1, u2 = rng.random(n), rng.random(n); s = np.sqrt(u1); ph = 2 * np.pi * u2
        return np.column_stack([s * np.cos(ph), np.sqrt(1 - u1), s * np.sin(ph)])

    B = 1_000_000
    for _ in range(max(1, n_rays // B)):
        o = np.column_stack([rng.uniform(-.04, .04, B), np.full(B, 1.6), rng.uniform(-.04, .04, B)])
        u1, u2 = rng.random(B), rng.random(B); s = np.sqrt(u1); ph = 2 * np.pi * u2
        d = np.column_stack([s * np.cos(ph), -np.sqrt(1 - u1), s * np.sin(ph)])
        open_ += np.histogram(np.hypot(*trace(o, d, False)[:, [0, 2]].T), edges)[0]
        p = trace(o, d, True)
        for g in range(generations):
            glass += np.histogram(np.hypot(p[:, 0], p[:, 2]), edges)[0]
            if g + 1 == generations:
                break
            p = p[rng.random(len(p)) < ALB]
            p = trace(p + [0, 1e-9, 0], cosine_up(len(p)), True)
    return edges, glass, open_


def prism_spot_x(geometry, n, rays=400_000, seed=5):
    """Expected floor x-centroid of the slit beam through the prism for refractive index n.
    Lamp cosine emission, slit aperture, Fresnel transmission at both faces (unpolarized)."""
    rng = np.random.default_rng(seed)
    lamp, slit, prism = geometry["lamp"], geometry["slit"], geometry["prism"]
    lc, h = np.asarray(lamp["center"]), lamp["half"]
    o = lc + np.column_stack([np.zeros(rays), rng.uniform(-h, h, rays), rng.uniform(-h, h, rays)])
    u1, u2 = rng.random(rays), rng.random(rays); s = np.sqrt(u1); ph = 2 * np.pi * u2
    d = np.column_stack([np.sqrt(1 - u1), s * np.cos(ph), s * np.sin(ph)])
    t = (slit["x"] - o[:, 0]) / d[:, 0]; p = o + t[:, None] * d
    keep = (abs(p[:, 1] - slit["y"]) < slit["half_y"]) & (abs(p[:, 2]) < slit["half_z"])
    o, d, w = p[keep], d[keep], np.ones(keep.sum())
    c = [np.asarray(q, float) for q in prism["corners_xy"]]
    edges = [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])]
    centroid = (c[0] + c[1] + c[2]) / 3

    def hit_edges(o, d, inside):
        best_t, best_e = np.full(len(o), np.inf), np.full(len(o), -1)
        for k, (a, b) in enumerate(edges):
            e = b - a; m = np.stack([d[:, :2], -np.tile(e, (len(o), 1))], -1)
            det = np.linalg.det(m); ok = abs(det) > 1e-12
            rhs = a - o[:, :2]
            sol = np.zeros((len(o), 2)); sol[ok] = np.linalg.solve(m[ok], rhs[ok][..., None])[..., 0]
            tt, uu = sol[:, 0], sol[:, 1]
            good = ok & (tt > 1e-9) & (uu >= 0) & (uu <= 1) & (tt < best_t)
            best_t[good], best_e[good] = tt[good], k
        return best_t, best_e

    inside = False
    for _ in range(2):
        tt, ee = hit_edges(o, d, inside)
        live = np.isfinite(tt); o, d, w, tt, ee = o[live], d[live], w[live], tt[live], ee[live]
        p = o + tt[:, None] * d
        live = abs(p[:, 2]) < prism["half_z"]; o, d, w, p, ee = o[live], d[live], w[live], p[live], ee[live]
        a = np.array([edges[k][0] for k in ee]); b = np.array([edges[k][1] for k in ee])
        e = b - a; nrm = np.column_stack([e[:, 1], -e[:, 0], np.zeros(len(e))])
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        out = np.einsum("ij,ij->i", nrm[:, :2], (a + b) / 2 - centroid) > 0
        nrm[~out] *= -1                                    # outward
        nf = -nrm if inside else nrm                       # facing the incoming ray
        ni, nt = (n, 1.0) if inside else (1.0, n)
        ci = np.clip(-(d * nf).sum(1), 0, 1); eta = ni / nt; s2 = eta * eta * (1 - ci * ci)
        live = s2 < 1                                       # drop TIR
        ct = np.sqrt(1 - s2[live]); ci_l = ci[live]
        rs = (ni * ci_l - nt * ct) / (ni * ci_l + nt * ct); rp = (nt * ci_l - ni * ct) / (nt * ci_l + ni * ct)
        w = w[live] * (1 - .5 * (rs * rs + rp * rp))
        d = eta * d[live] + (eta * ci_l - ct)[:, None] * nf[live]
        o = p[live] + d * 1e-9; inside = not inside
    t = (geometry["floor_y"] - o[:, 1]) / d[:, 1]; ok = (t > 0); f = o[ok] + t[ok, None] * d[ok]
    return float((f[:, 0] * w[ok]).sum() / w[ok].sum())


# --------------------------------------------------------------------------- checks

def check_mirror(img, packets, engine="studio-glsl"):
    m, v, d = img["mirror"], img["virtual"], img["direct"]
    zones, cos_i = tp.mirror_floor_zones(packets["mirror"], m.shape)
    law = tp.mirror_expectation(packets["mirror"], engine)(cos_i)
    rows = []
    for (lo, hi), sel in zip(tp.MIRROR_ZONES, zones):
        r, se = ratio_se(m - d, v - d, sel)
        expected, _ = ratio_se(law * (v - d), v - d, sel)
        rows.append(_row(f"floor x {lo:+.2f}..{hi:+.2f} m: reflected / image lamp", r, expected, se, .02,
                         pixels=int(sel.sum())))
    return rows


def check_furnace(img, packets, engine="studio-glsl"):
    im, sc = img["furnace"], packets["furnace"]; g = sc["geometry"]
    eye, D, _ = pixel_rays(sc, im.shape)
    tg, cg = sphere_hit(eye, D, g["glass"]["center"], g["glass"]["radius"])
    td, cd = sphere_hit(eye, D, g["diffuse"]["center"], g["diffuse"]["radius"])
    mc, mh = np.asarray(g["mirror"]["center"]), g["mirror"]["half"]
    tm, pm = plane_hit(eye, D, 2, mc[2])
    on_mirror = (np.abs(pm[..., 0] - mc[0]) < mh) & (np.abs(pm[..., 1] - mc[1]) < mh)
    tm = np.where(on_mirror, tm, np.inf)
    near = np.minimum(np.minimum(tg, td), tm)
    inner = lambda t, c: (t == near) & np.isfinite(t) & (c > .4)
    _, cg2 = sphere_hit(eye, D, g["glass"]["center"], g["glass"]["radius"] * 1.15)
    _, cd2 = sphere_hit(eye, D, g["diffuse"]["center"], g["diffuse"]["radius"] * 1.15)
    tg2, _ = sphere_hit(eye, D, g["glass"]["center"], g["glass"]["radius"] * 1.15)
    td2, _ = sphere_hit(eye, D, g["diffuse"]["center"], g["diffuse"]["radius"] * 1.15)
    on_mirror2 = (np.abs(pm[..., 0] - mc[0]) < 1.2 * mh) & (np.abs(pm[..., 1] - mc[1]) < 1.2 * mh) & np.isfinite(tm + 0)
    background = ~np.isfinite(tg2) & ~np.isfinite(td2) & ~on_mirror2
    bg = im[background].mean(0)
    ref = np.broadcast_to(bg, im.shape)
    rows = []
    mirror_law = studio_specular_reflectance(sc, mc, mh) if engine == "studio-glsl" else np.nan
    for label, sel, expected, tol in (
            ("lossless glass sphere / furnace wall", inner(tg, cg), 1.0, .02),
            ("albedo-0.5 diffuse sphere / furnace wall", inner(td, cd), g["diffuse"]["albedo"], .02),
            ("mirror / furnace wall", (tm == near) & on_mirror & (np.abs(pm[..., 0] - mc[0]) < .8 * mh)
             & (np.abs(pm[..., 1] - mc[1]) < .8 * mh), mirror_law, .02)):
        r, se = ratio_se(im, ref, sel)
        rows.append(_row(label, r, np.full(3, expected), se, tol, pixels=int(sel.sum())))
    return rows


def check_reciprocity(img, packets, engine="studio-glsl"):
    power = {}
    for scene_name in ("recip_a", "recip_b"):
        im, sc = img[scene_name], packets[scene_name]; g = sc["geometry"]
        eye, D, dw = pixel_rays(sc, im.shape)
        patch = g[g["receiver"]]
        t, p = plane_hit(eye, D, 0, g["patch_x"])
        sel = np.isfinite(t) & (np.abs(p[..., 1] - patch["center"][1]) < patch["half"]) \
            & (np.abs(p[..., 2] - patch["center"][2]) < patch["half"])
        power[scene_name] = (im, sel, footprint(D, dw, np.where(sel, t, 0), 0))
    (ia, sa, wa), (ib, sb, wb) = power["recip_a"], power["recip_b"]
    pa = (ia[sa] * wa[sa, None]).sum(0); pb = (ib[sb] * wb[sb, None]).sum(0)
    # error bar: K-block relative errors of each side, combined
    _, sea = ratio_se(ia, np.ones_like(ia), sa, wa); _, seb = ratio_se(ib, np.ones_like(ib), sb, wb)
    ma = (ia[sa] * wa[sa, None]).sum(0) / wa[sa].sum(); mb = (ib[sb] * wb[sb, None]).sum(0) / wb[sb].sum()
    se = (pa / pb) * np.sqrt((sea / ma) ** 2 + (seb / mb) ** 2)
    return [_row("power into B with A lit / power into A with B lit", pa / pb, np.ones(3), se, .03,
                 pixels=[int(sa.sum()), int(sb.sum())])]


def check_superposition(img, packets, engine="studio-glsl"):
    both, led, laser = img["superpose_both"], img["superpose_led"], img["superpose_laser"]
    lit = (both.sum(-1) > np.quantile(both.sum(-1), .5))
    r, se = ratio_se(led + laser, both, lit)
    share = laser.reshape(-1, 3).sum(0) / laser.sum()
    return [_row("(LED alone + laser alone) / both on", r, np.ones(3), se, .02, pixels=int(lit.sum())),
            {"name": "532 nm laser band shares (R,G,B)", "measured": share.round(5).tolist(),
             "expected": [0.0, 1.0, 0.0], "se": [], "tolerance": .01,
             "passed": bool(share[1] >= .99), "verdict": "PASS-TOL" if share[1] >= .99 else "FAIL",
             "samples_factor": None, "pixels": int(laser.shape[0] * laser.shape[1])}]


GLASS_RINGS_MM = ((0, 2), (2, 5), (5, 10), (10, 20), (20, 35), (35, 48), (55, 70))
GATHER_INFORMATIONAL_MM = 10.0     # rings this small sit inside the photon gather kernel: blurred by design


def check_glass(img, packets, engine="studio-glsl", reference=None):
    """Ring by ring: the render's glass/open ratio (visible floor pixels, area weighted; the scene is
    azimuthally symmetric) against the reference's ring totals.  Energy within 48 mm combines the
    render's ring ratios with each full ring's open-floor energy, so the sphere hiding part of the
    floor from the camera does not reweight the rings."""
    edges, ref_glass, ref_open = reference if reference is not None else glass_sphere_reference()
    rows = []
    sc = packets["glass_facet"]; g = sc["geometry"]
    mm = np.round(edges * 1000).astype(int)
    ring_ref = lambda lo, hi: (ref_glass[(mm[:-1] >= lo) & (mm[1:] <= hi)].sum(),
                               ref_open[(mm[:-1] >= lo) & (mm[1:] <= hi)].sum())
    for key in ("glass_facet", "glass_exact"):
        if key not in img:
            continue
        gl, op = img[key], img["glass_open"]
        eye, D, dw = pixel_rays(sc, gl.shape)
        t, p = plane_hit(eye, D, 1, 0.0)
        ts, _ = sphere_hit(eye, D, g["sphere"]["center"], g["sphere"]["radius"])
        vis = np.isfinite(t) & (t < ts)
        r = np.hypot(p[..., 0], p[..., 2]) * 1000
        w = footprint(D, dw, np.where(vis, t, 0), 1)
        inner = []
        for lo, hi in GLASS_RINGS_MM:
            sel = vis & (r >= lo) & (r < hi)
            m, se = ratio_se(gl, op, sel, w)
            rg, ro = ring_ref(lo, hi)
            row = _row(f"{key}: floor r {lo}-{hi} mm, glass / open", m, np.full(3, rg / ro), se, .03,
                       pixels=int(sel.sum()))
            if hi <= GATHER_INFORMATIONAL_MM:
                _info(row, note="inside the photon gather kernel: informational")
            rows.append(row)
            if hi <= 48:
                inner.append((m, se, ro))
        ro = np.array([x[2] for x in inner])
        energy = sum(x[0] * x[2] for x in inner) / ro.sum()
        se = np.sqrt(sum((np.nan_to_num(x[1]) * x[2]) ** 2 for x in inner)) / ro.sum()
        rg, ro_all = ring_ref(0, 48)
        rows.append(_row(f"{key}: energy within 48 mm, glass / open", energy, np.full(3, rg / ro_all), se, .02))
    return rows


def prism_centroid(im, sc):
    """Floor-plane centroid x (m) of the light that crossed the prism.  The slit passes a
    diverging beam (~0.4 m wide on the floor); the centroid of the whole lit floor moves with
    the index.  A tile jackknife has no meaning for a centroid (tiles are fixed positions, not
    samples), so positions carry no standard error and the 3 mm tolerance alone decides."""
    g = sc["geometry"]
    eye, D, dw = pixel_rays(sc, im.shape)
    t, p = plane_hit(eye, D, 1, g["floor_y"])
    sel = np.isfinite(t) & (p[..., 0] > -0.05) & (np.abs(p[..., 2]) < .35)
    w = footprint(D, dw, np.where(sel, t, 0), 1) * im.sum(-1)
    return float((p[..., 0][sel] * w[sel]).sum() / w[sel].sum())


def transport_band_nm(sc, line_nm):
    """The fixed transport band a line's photons are carried in (nearest film centre)."""
    centres = np.asarray(sc["config"]["film_response"]["centers_nm"], float)
    return float(centres[np.argmin(np.abs(centres - line_nm))])


def check_prism(img, packets, engine="studio-glsl"):
    """Untagged (legacy) glass: one authored index for every band."""
    from .optical_material import MATERIAL_CATALOG
    bk7 = MATERIAL_CATALOG["BK7"]
    rows, measured = [], {}
    for key in ("prism_633", "prism_532", "prism_405"):
        sc = packets[key]; g = sc["geometry"]; nan = float("nan")
        x = measured[key] = prism_centroid(img[key], sc); lam = g["line_nm"]
        single = prism_spot_x(g, g["prism"]["ior"]); disp = prism_spot_x(g, float(bk7.n_at(lam / 1000)))
        rows.append(_row(f"{lam:.0f} nm spot x (m) vs authored single index n=1.5", x, single, nan, .003, relative=False))
        rows.append(_row(f"{lam:.0f} nm spot x (m) vs BK7 n={float(bk7.n_at(lam / 1000)):.4f}", x, disp, nan, .003, relative=False))
    spread = measured["prism_405"] - measured["prism_633"]
    g = packets["prism_633"]["geometry"]
    bk_spread = prism_spot_x(g, float(bk7.n_at(.405))) - prism_spot_x(g, float(bk7.n_at(.633)))
    rows.append(_row("405-633 nm spot separation (m) vs BK7 dispersion", spread, bk_spread, float("nan"), .003, relative=False))
    return rows


def _prism_dispersion(img, packets, family, gate):
    """Tagged N-BK7 prism: spot centroids against BK7's Snell positions at the transport band
    centre ('band') and at the line itself ('line').  `gate` names which one passes or fails;
    the other is reported (INFO)."""
    from .optical_material import MATERIAL_CATALOG
    bk7 = MATERIAL_CATALOG["BK7"]
    keys = [f"prism_{family}_{nm}" for nm in (633, 532, 405)]
    rows, measured, at = [], {}, {"band": {}, "line": {}}
    for key in keys:
        sc = packets[key]; g = sc["geometry"]; nan = float("nan")
        x = measured[key] = prism_centroid(img[key], sc); lam = g["line_nm"]; band = transport_band_nm(sc, lam)
        for kind, nm in (("band", band), ("line", lam)):
            n = float(bk7.n_at(nm / 1000)); at[kind][key] = prism_spot_x(g, n)
            label = f"its {band:.0f} nm band" if kind == "band" else "the line itself"
            row = _row(f"{lam:.0f} nm spot x (m) vs BK7 at {label}, n={n:.4f}", x, at[kind][key], nan, .003, relative=False)
            if kind != gate: _info(row)
            rows.append(row)
    spread = measured[keys[2]] - measured[keys[0]]
    for kind in ("band", "line"):
        row = _row(f"405-633 nm spot separation (m) vs BK7 at the {'band centres' if kind == 'band' else 'lines'}",
                   spread, at[kind][keys[2]] - at[kind][keys[0]], float("nan"), .003, relative=False)
        if kind != gate: _info(row)
        rows.append(row)
    return rows


def check_prism_bk7(img, packets, engine="studio-glsl"):
    """Band-line photons: each line refracts at its band centre's index (the discrete rung)."""
    return _prism_dispersion(img, packets, "bk7", "band")


def check_prism_line(img, packets, engine="studio-glsl"):
    """Continuous photons: each line refracts at its own index (the continuous rung)."""
    return _prism_dispersion(img, packets, "line", "line")


def newton_card_positions(sc, wavelengths_nm, elevation_rad=0.0):
    """Where a beam ray lands across the Newton card (m along the card tangent, 0 = card centre)
    per wavelength: the SF5 Snell trace (studio_parity_scenes).  elevation_rad = 0 is the central
    ray; a skew ray (raised out of the x-z plane) is deviated further."""
    from . import studio_parity_scenes as scenes
    g = sc["geometry"]; card = g["card"]
    ref = scenes.newton_spectrum_reference(g["newton"], wavelengths_nm, elevation_rad)
    c = np.asarray(card["center"], float)[[0, 2]]; n = np.asarray(card["normal"], float)[[0, 2]]
    t_axis = np.asarray(card["tangent"], float)[[0, 2]]
    o, d = ref["exit"], ref["direction"]
    t = ((c - o) @ n) / (d @ n)
    return ((o + t[:, None] * d - c) @ t_axis)


def newton_card_centroids(im, sc, bin_m=.001, window_m=.035):
    """Per transport band (image channel): centroid and rms width across the card of the light
    above the card's fill level.  Each channel is integrated over the card's height into a
    profile along the card tangent (1 mm bins); the profile's median is the fill level; the
    moments are taken within +-window_m of the profile's centroid, so pixel noise far from the
    spectrum does not inflate the width."""
    g = sc["geometry"]; card = g["card"]
    eye, D, dw = pixel_rays(sc, im.shape)
    c = np.asarray(card["center"], float); n = np.asarray(card["normal"], float)
    tg = np.asarray(card["tangent"], float); height = g["newton"]["card"]["height"]
    den = D @ n; t = np.where(den < -1e-9, ((c - eye) @ n) / np.where(den < -1e-9, den, -1), np.nan)
    p = eye + np.nan_to_num(t)[..., None] * D
    s = (p - c) @ tg; y = p[..., 1]; half = card["half_width"] * .97
    on = np.isfinite(t) & (t > 0) & (np.abs(s) < half) & (y > .03 * height) & (y < .97 * height)
    area = np.where(on, np.nan_to_num(t) ** 2 * dw / np.maximum(np.abs(den), 1e-9), 0.0)
    edges = np.arange(-half, half + bin_m, bin_m); mid = .5 * (edges[:-1] + edges[1:])
    cover = np.histogram(s[on], edges, weights=area[on])[0]
    mean, std = [], []
    for ch in range(3):
        prof = np.histogram(s[on], edges, weights=(im[..., ch] * area)[on])[0] / np.maximum(cover, 1e-300)
        prof = np.clip(prof - np.median(prof), 0, None)
        m = float((mid * prof).sum() / max(prof.sum(), 1e-300))
        for _ in range(3):
            w = prof * (np.abs(mid - m) <= window_m); m = float((mid * w).sum() / max(w.sum(), 1e-300))
        mean.append(m); std.append(float(np.sqrt((w * (mid - m) ** 2).sum() / max(w.sum(), 1e-300))))
    return np.asarray(mean), np.asarray(std)


def newton_slit_image_variance(sc):
    """Variance (m^2) across the card of one wavelength's slit image: lamp strip and slit both
    uniform, projected over the slit-to-card path (prism magnification ~1 at minimum deviation)."""
    from . import studio_parity_scenes as scenes
    N = sc["geometry"]["newton"]; L_lamp, S = N["lamp"], N["slit"]
    d = S["x"] - L_lamp["center"][0]
    exit_xz, _ = scenes.newton_spectrum_reference(N, [550.0])["central_exit"]
    path = float(np.hypot(exit_xz[0] - S["x"], exit_xz[1])) + N["card"]["distance"]
    return ((1 + path / d) * S["half_z"]) ** 2 / 3 + ((path / d) * L_lamp["half_z"]) ** 2 / 3


def newton_kernel_variance(sc):
    """Per-axis variance (m^2) of the photon gather disc at its first-pass radius
    (radius_fraction x scene diagonal; later passes are narrower, so this bounds it)."""
    from .studio_caustic_photons import settings
    cfg = sc["config"]; opts = settings(cfg, default_on=True)
    v = [np.asarray(tp.scene_payload(sc)["vertices"], float).reshape(-1, 3),
         np.asarray(cfg["fixtures"]["vertices"], float).reshape(-1, 3)]
    v = np.concatenate(v); r0 = float(opts["radius_fraction"]) * float(np.linalg.norm(v.max(0) - v.min(0)))
    return r0 * r0 / 4


def check_newton(img, packets, engine="studio-glsl"):
    """White light through the SF5 prism: each band's centroid across the card against the
    SF5 trace weighted by the number of the lamp's photons the dichroic prism back sends to
    that band's sensor (camera_software.sensor_back.DichroicPrismBack: spectral power x
    wavelength inside the sensor's range; continuous photons).
    Each band's rms width across the card must match the in-range spread plus the slit image and
    the gather disc (15 %); the discrete rung (every photon at its band centre) would leave only
    the slit image and disc.  Discrete positions and widths are reported (INFO)."""
    from camera_software.sensor_back import DichroicPrismBack
    from .studio_named_emitters import named_emitter
    sc = packets["newton_sf5_card"]
    measured, width = newton_card_centroids(img["newton_sf5_card"], sc)
    slit_var = newton_slit_image_variance(sc) + newton_kernel_variance(sc)
    record = named_emitter("led_cool_white")[0]
    lam = np.asarray(record["wavelengths_nm"], float); spd = np.asarray(record["spectral_power"], float)
    s = newton_card_positions(sc, lam)
    photons = DichroicPrismBack.photons(spd, lam)    # per nm; image channel k = sensor k
    sensor = DichroicPrismBack.sensor_of(lam)
    centre_nm = DichroicPrismBack.LINE_NM
    rows, cont, disc, spread = [], np.zeros(3), np.zeros(3), np.zeros(3)
    for ch, nm in enumerate(centre_nm):
        sel = sensor == ch
        cont[ch] = float((s[sel] * photons[sel]).sum() / photons[sel].sum())
        spread[ch] = float((photons[sel] * (s[sel] - cont[ch]) ** 2).sum() / photons[sel].sum())
        disc[ch] = float(newton_card_positions(sc, [nm])[0])
    nan = float("nan")
    for ch, nm in enumerate(centre_nm):
        lo, hi = (f"{v:.0f}" for v in DichroicPrismBack.sensor_range_nm(ch))
        rows.append(_row(f"{lo}-{hi} nm band centroid across the card (m) vs SF5, lamp photons on the sensor",
                         measured[ch], cont[ch], nan, .003, relative=False))
        info = _row(f"{lo}-{hi} nm band centroid across the card (m) vs SF5 at {nm:.0f} nm (discrete)",
                    measured[ch], disc[ch], nan, .003, relative=False); _info(info)
        rows.append(info)
        for kind, var in (("lamp photons on the sensor", spread[ch] + slit_var), (f"{nm:.0f} nm alone (discrete)", slit_var)):
            w = _row(f"{lo}-{hi} nm band width (rms, m) across the card vs SF5, {kind}, plus the slit image and gather disc",
                     width[ch], float(np.sqrt(var)), nan, .15)
            if "discrete" in kind: _info(w)
            rows.append(w)
    rows.append(_row("blue-red band centroid spread across the card (m) vs SF5",
                     measured[2] - measured[0], cont[2] - cont[0], nan, .003, relative=False))
    return rows


NEWTON_ELEVATIONS = np.arange(0.0, 0.2001, 0.005)


def newton_reference_curves(sc):
    """SF5 landing position across the card (m) and in-plane exit direction angle (rad) on a
    grid of wavelength (380-750 nm, 2 nm) x elevation out of the x-z plane (0-0.2 rad), for
    bilinear interpolation at each photon's own wavelength and elevation.  Elevation is kept
    through the upright prism, so a photon's arrival elevation is its entry elevation."""
    from . import studio_parity_scenes as scenes
    grid = np.arange(380.0, 751.0, 2.0)
    s_tab, a_tab = [], []
    for el in NEWTON_ELEVATIONS:
        ref = scenes.newton_spectrum_reference(sc["geometry"]["newton"], grid, el)
        s_tab.append(newton_card_positions(sc, grid, el))
        a_tab.append(np.arctan2(ref["direction"][:, 1], ref["direction"][:, 0]))
    return grid, NEWTON_ELEVATIONS, np.asarray(s_tab), np.asarray(a_tab)


def _bilinear(x_grid, y_grid, table, x, y):
    """table[j, i] at (y_grid[j], x_grid[i]); clamped at the edges."""
    x = np.clip(x, x_grid[0], x_grid[-1]); y = np.clip(y, y_grid[0], y_grid[-1])
    i = np.clip(np.searchsorted(x_grid, x) - 1, 0, len(x_grid) - 2)
    j = np.clip(np.searchsorted(y_grid, y) - 1, 0, len(y_grid) - 2)
    fx = (x - x_grid[i]) / (x_grid[i + 1] - x_grid[i]); fy = (y - y_grid[j]) / (y_grid[j + 1] - y_grid[j])
    return ((1 - fy) * ((1 - fx) * table[j, i] + fx * table[j, i + 1])
            + fy * ((1 - fx) * table[j + 1, i] + fx * table[j + 1, i + 1]))


def check_newton_vector(img, packets, engine="studio-glsl", vector=None):
    """The Newton card as a vector back (camera_software.sensor_back.VectorBack): every photon
    arrival with its own position, direction and wavelength, one independent population per
    photon pass.  Error bars are population replicates (STUDIO_CALIBRATION_IMAGE_STANDARD.md
    section 2), so positions carry a standard error here.  No gather kernel enters: events are
    the arrivals themselves.

    Per dichroic-prism sensor (DichroicPrismBack partition of the same arrivals):
      centroid       photon-weighted centroid vs the SF5 trace weighted by the lamp's photons;
      law residual   each photon's position minus SF5's position for its own wavelength and its
                     own elevation (a skew ray through a prism deviates further): mean 0;
      law spread     rms of that residual, against the slit image (no in-band spread, no kernel);
      direction      each photon's direction minus SF5's exit direction for its wavelength and
                     elevation: mean 0.
    Over all photons: the slope of position against the SF5 position at each photon's own
    wavelength (1: the prism disperses exactly as SF5 does, photon by photon)."""
    from camera_software.sensor_back import DichroicPrismBack, VectorBack
    from .studio_named_emitters import named_emitter
    if vector is None:
        raise ValueError("newton_vector needs the vector back's events")
    sc = packets["newton_sf5_vector"]
    ev = np.asarray(vector["newton_sf5_vector"]["events"])
    if tuple(vector["newton_sf5_vector"]["fields"]) != VectorBack.EVENT_FIELDS:
        raise ValueError("vector back event fields changed")
    nm, s = VectorBack.field(ev, "wavelength_nm"), VectorBack.field(ev, "s_m")
    elevation = np.abs(np.arcsin(np.clip(VectorBack.field(ev, "dy"), -1, 1)))
    grid, el_grid, s_ref, a_ref = newton_reference_curves(sc)
    law = _bilinear(grid, el_grid, s_ref, nm, elevation)
    angle = (np.arctan2(VectorBack.field(ev, "dz"), VectorBack.field(ev, "dx"))
             - _bilinear(grid, el_grid, a_ref, nm, elevation))
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    slit_rms = float(np.sqrt(newton_slit_image_variance(sc)))
    record = named_emitter("led_cool_white")[0]
    lam = np.asarray(record["wavelengths_nm"], float); spd = np.asarray(record["spectral_power"], float)
    s_lamp = newton_card_positions(sc, lam); ph_lamp = DichroicPrismBack.photons(spd, lam)
    sensor = DichroicPrismBack.sensor_of(nm); sensor_lamp = DichroicPrismBack.sensor_of(lam)
    weight = VectorBack.photon_weight(ev)
    rms = lambda v, w: float(np.sqrt((w * v * v).sum() / w.sum()))
    rows = []
    for ch, line in enumerate(DichroicPrismBack.LINE_NM):
        lo, hi = (f"{v:.0f}" for v in DichroicPrismBack.sensor_range_nm(ch))
        sel = sensor == ch
        if not sel.any():
            rows.append(_row(f"{lo}-{hi} nm: photons on the sensor", 0.0, 1.0, float("nan"), 0.0)); continue
        e = ev[sel]; ls = sensor_lamp == ch
        expect = float((s_lamp[ls] * ph_lamp[ls]).sum() / ph_lamp[ls].sum())
        m, se, k = VectorBack.population_mean(e, s[sel])
        rows.append(_row(f"{lo}-{hi} nm: photon centroid across the card (m) vs SF5, lamp photons on the sensor",
                         m, expect, se, .003, relative=False, populations=k, events=int(sel.sum())))
        m, se, k = VectorBack.population_mean(e, s[sel] - law[sel])
        rows.append(_row(f"{lo}-{hi} nm: each photon minus SF5 at its own wavelength and elevation, mean (m)",
                         m, 0.0, se, .0005, relative=False, populations=k))
        m, se, k = VectorBack.population_mean(e, s[sel] - law[sel], reduce=rms)
        rows.append(_row(f"{lo}-{hi} nm: each photon minus SF5 at its own wavelength and elevation, rms (m) vs the slit image",
                         m, slit_rms, se, .15, populations=k))
        m, se, k = VectorBack.population_mean(e, angle[sel])
        rows.append(_row(f"{lo}-{hi} nm: photon direction minus SF5 exit direction at its own wavelength and elevation (rad)",
                         m, 0.0, se, .001, relative=False, populations=k))
        rows.append(_info(_row(f"{lo}-{hi} nm: photons per population on the sensor (transport units)",
                               float(weight[sel].sum()) / max(k, 1), float("nan"), float("nan"), 0.0)))
    def slope(v, w):
        x = law_all[v.astype(int)]; y = s_all[v.astype(int)]
        xm, ym = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
        return float((w * (x - xm) * (y - ym)).sum() / (w * (x - xm) ** 2).sum())
    law_all, s_all = law, s
    m, se, k = VectorBack.population_mean(ev, np.arange(len(ev)), reduce=slope)
    rows.append(_row("position against SF5 position at each photon's own wavelength and elevation: slope",
                     m, 1.0, se, .02, populations=k))
    return rows


def check_painted_iris(img, packets, engine="studio-glsl", vector=None, route=None):
    """The Studio -> T4 route (camera_designer.studio_wave_route) on painted_iris's iris.

    A Studio laser lights the iris; the rays entering its painted regions (patches along the
    blade edges, the join's opening) are solved by native T4 and return as caustic photons; the
    screen behind is a vector back.  The far field is the arrivals' directions in the iris frame,
    read by the native calibration's own reader (wave_t4_calibrations.iris_far_field) and held to
    the same rows: the spike count, each spike's azimuth against its edge normal, and the spike
    envelope's exponent and between-spike contrast against the full-aperture Fourier pattern.
    Energy: the power arriving on the screen against the power the route's exits carried (the
    screen spans +-0.46 rad; the far field beyond it carries a part of the diffracted share).
    Each photon population is counted once (tiles retrace populations; the route records
    each solve with its population)."""
    from camera_software.sensor_back import VectorBack
    from .studio_wave_route import ApertureFrame, aperture_from_parameters
    from .wave_t4_calibrations import iris_far_field
    if vector is None or route is None:
        raise ValueError("painted_iris needs the vector back's events and the route's ledger")
    rows = []
    for name in sorted(packets):
        g = packets[name]["geometry"]["painted_iris"]
        iris = aperture_from_parameters(g["aperture"]); n = int(iris.element_count)
        if tuple(vector[name]["fields"]) != VectorBack.EVENT_FIELDS:
            raise ValueError("vector back event fields changed")
        ev = np.asarray(vector[name]["events"])
        frame = ApertureFrame(g["center"], g["axis"])
        d = frame.to_local(np.column_stack([VectorBack.field(ev, k) for k in ("dx", "dy", "dz")]), direction=True)
        power = VectorBack.field(ev, "power").astype(np.float64)
        lam = float(np.average(VectorBack.field(ev, "wavelength_nm"), weights=power)) * 1e-9
        ff = iris_far_field(iris, lam, d, power, join=True, seed=1)
        del d
        peaks, normals, env, w = ff["peaks"], ff["normals"], ff["env"], ff["w"]
        passes = {}
        for record in route[name]["passes"]:
            passes.setdefault(record.get("pass_index"), record)
        solves = [s for record in passes.values() for s in record["solves"]]
        exit_power = float(sum(s["exit_power"] for s in solves))
        submitted = float(sum(s["submitted_power"] for s in solves))
        prefix = f"{n} blades (Studio route)"
        rows.append(_row(f"{prefix}: far-field spikes (count)", len(peaks), len(normals), float("nan"), 0,
                         relative=False, events=int(len(ev)), populations=len(passes)))
        rows.append(_row(f"{prefix}: spike azimuth - edge normal (deg), each spike", ff["offsets"],
                         np.zeros(len(normals)), ff["ses"], 2.0, relative=False))
        rows.append(_info(_row(f"{prefix}: spike azimuth by density peak - edge normal (deg), each spike",
                               ff["peak_offsets"], np.zeros(len(normals)), ff["peak_ses"], 2.0, relative=False)))
        rows.append(_row(f"{prefix}: spike envelope exponent (power per unit angle ~ theta^p) vs full-aperture Fourier",
                         env["p_w2"], env["p_fourier"], env["p_w2_se"], .05))
        rows.append(_row(f"{prefix}: between-spike / on-spike power, 20-100 mrad, vs full-aperture Fourier",
                         env["contrast_w2"], env["contrast_fourier"], env["contrast_w2_se"], .05))
        rows.append(_row(f"{prefix}: power on the screen / power of the route's exits", float(power.sum()) / exit_power,
                         1.0, float("nan"), .02))
        rows.append(_info(_row(f"{prefix}: edge-diffracted share of power on the screen",
                               float(w.sum() / max(power.sum(), 1e-300)), float("nan"), float("nan"), 0.0)))
        rows.append(_info(_row(f"{prefix}: route exits / route crossings (power)", exit_power / max(submitted, 1e-300),
                               float("nan"), float("nan"), 0.0,
                               crossings=int(sum(s["crossings"] for s in solves)),
                               exit_rays=int(sum(s["exit_rays"] for s in solves)),
                               solve_seconds=round(float(sum(s["seconds"] for s in solves)), 1))))
    return rows


CALIBRATIONS = {
    "mirror": (("mirror", "virtual", "direct"), check_mirror),
    "furnace": (("furnace",), check_furnace),
    "reciprocity": (("recip_a", "recip_b"), check_reciprocity),
    "superposition": (("superpose_both", "superpose_led", "superpose_laser"), check_superposition),
    "glass": (("glass_facet", "glass_exact", "glass_open"), check_glass),
    "prism": (("prism_633", "prism_532", "prism_405"), check_prism),
    "prism_bk7": (("prism_bk7_633", "prism_bk7_532", "prism_bk7_405"), check_prism_bk7),
    "prism_line": (("prism_line_633", "prism_line_532", "prism_line_405"), check_prism_line),
    "newton": (("newton_sf5", "newton_sf5_card"), check_newton),
    "newton_vector": (("newton_sf5_vector",), check_newton_vector),
    "painted_iris": (("painted_iris_6", "painted_iris_5"), check_painted_iris),
}
CONVERGENCE_SPP = (16, 64, 256, 1024)


def check_convergence(by_spp, packets_by_spp, engine="studio-glsl"):
    """Mirror ratio (all floor zones together) against the reflectance at each sample count."""
    rows = []
    for spp in sorted(by_spp):
        img, packets = by_spp[spp], packets_by_spp[spp]
        m, v, d = img["mirror"], img["virtual"], img["direct"]
        zones, _ = tp.mirror_floor_zones(packets["mirror"], m.shape)
        sel = zones[0] | zones[1] | zones[2]
        r, se = ratio_se(m - d, v - d, sel)
        rows.append(_row(f"{spp:5d} samples/pixel: reflected / image lamp", r, np.full(3, .85), se, .02,
                         spp=spp, abs_error=np.abs(r - .85).round(5).tolist()))
    # Convergence protocol (STUDIO_CALIBRATION_IMAGE_STANDARD.md): the error bar falls as
    # 1/sqrt(samples), log-log slope -0.5 +- 0.15 per band; a flatter slope means a bias floor
    # (gather kernel, frozen population) that more samples will not remove.
    spp = np.asarray(sorted(by_spp), float)
    se = np.asarray([r["se"] for r in rows], float)
    if len(spp) >= 3 and np.all(np.isfinite(se)) and np.all(se > 0):
        slope = np.polyfit(np.log(spp), np.log(se), 1)[0]
        rows.append(_row("error bar against samples/pixel: log-log slope", slope, np.full(slope.shape, -.5),
                         np.full(slope.shape, np.nan), .15, relative=False))
    return rows


def picture(images, path):
    """Tone-mapped strip of the calibration's images, for eyes."""
    from PIL import Image
    tiles = []
    for im in images:
        w = max(float(np.quantile(im.sum(-1), .99)) / 3, 1e-30)
        tiles.append((np.clip(1 - np.exp(-2 * np.clip(im, 0, None) / w), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 4), (0, 0))) for t in tiles]
    Image.fromarray(np.concatenate(tiles, 1)).save(path)
