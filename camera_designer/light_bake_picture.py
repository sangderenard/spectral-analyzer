"""Develop a light bake's film into a picture.

The traced light is two layers: haze glowing along the beams, and light landed on surfaces times their albedo. A
faint room fill, a grazing sheen, the glass's outlines and a small bloom are added so the bench can be read; they are
drawn, not traced. Each source has its own exposure, kept beside the picture.
"""
from __future__ import annotations

import json

import numpy as np

FILL_TINT, KEY_LIGHT = np.array([.62, .78, 1.]), np.array([-.35, .8, .48]) / np.linalg.norm([-.35, .8, .48])


def srgb(linear):
    v = np.clip(linear, 0., 1.)
    return np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)


def _shoulder(image):
    """Bright light saturates in brightness, not in hue."""
    top = image.max(2, keepdims=True)
    return image / np.maximum(top, 1e-30) * (1. - np.exp(-top))


def _smoothed(image, seen, sigma_px):
    """Average landed light only across one surface: pixels of one material facing one way."""
    from scipy.ndimage import gaussian_filter
    label = np.concatenate([seen["material"][..., None], np.round(seen["normal"] * 3).astype(int)], -1)
    label = np.unique(label.reshape(-1, 4), axis=0, return_inverse=True)[1].reshape(image.shape[:2])
    out, count, pad = image.copy(), np.bincount(label.ravel()), int(4 * sigma_px) + 1
    for which in np.flatnonzero(count > 200):
        on = label == which
        rows, cols = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
        box = np.s_[max(rows[0] - pad, 0):rows[-1] + pad + 1, max(cols[0] - pad, 0):cols[-1] + pad + 1]
        inside = on[box]
        share = np.maximum(gaussian_filter(inside.astype(float), sigma_px), 1e-9)
        for band in range(3):
            soft = gaussian_filter(image[box][..., band] * inside, sigma_px) / share
            out[box][..., band][inside] = soft[inside]
    return out


def glass_outlines(bake, view):
    """(height, width, 3) edges and a faint body of the bench's glass where nothing stands before it. A volume body has
    only its silhouette: its light is drawn inside it."""
    from scipy.ndimage import gaussian_filter
    from camera_designer.light_bake import _raster
    from camera_designer.light_bake_export import bench_bodies

    seen, source = bake.surfaces(view), bake.folder / "bench/document.json"
    # The geometry is fixed for the lifetime of this cached surface raster.
    # Keep its glass pass too, so live frames only develop the changing light.
    cached = getattr(bake,"_glass_pass",None)
    if cached is not None and cached[0] is seen:
        return cached[1]
    _, triangles, volume, clear = bake.fixtures()
    solid = [triangles[volume], triangles[clear & ~volume]] if clear.any() else []
    if source.exists() and not bake.meta["notes"].get("document_is_fixture"):
        bodies, surfaces = bench_bodies(json.loads(source.read_text(encoding="utf-8")))
        solid += [body.points[body.faces] for body in bodies if surfaces[body.surface].transmission > 0]
    if not solid:
        return 0.
    drawn = _raster(bake.view(view), np.concatenate(solid))
    on = np.isfinite(drawn["depth_m"]) & (drawn["depth_m"] < seen["depth_m"])
    drawn["normal"][(drawn["triangle"] >= 0) & (drawn["triangle"] < volume.sum())] = 0.
    edge = np.zeros(on.shape)
    for axis in (0, 1):
        change = (np.abs(np.diff(drawn["normal"], axis=axis)).sum(-1) > .25) | np.diff(on, axis=axis)
        for side in (slice(1, None), slice(None, -1)):
            part = [slice(None)] * 2
            part[axis] = side
            edge[tuple(part)] = np.maximum(edge[tuple(part)], change)
    edge = gaussian_filter(edge * (gaussian_filter(on.astype(float), 1.) > 0), .7)
    outlines = (edge * .55 + on * .035)[..., None] * np.array([.75, .9, 1.])
    # Retain the same visibility test for the desk's glass picker.
    indices = np.flatnonzero(volume)
    pick = np.full(on.shape,-1,np.int32)
    mask = on & (drawn["triangle"]>=0) & (drawn["triangle"]<len(indices))
    pick[mask] = indices[drawn["triangle"][mask]]
    bake._glass_pass = (seen,outlines,pick)
    return outlines


def glass_triangles(bake, view):
    """Index into the original fixture mesh at a visible glass pixel, or -1."""
    if np.isscalar(glass_outlines(bake,view)):
        return np.full(bake.surfaces(view)["depth_m"].shape,-1,np.int32)
    return bake._glass_pass[2]


def exposures(bake, film, brightness):
    """{source: gain} that puts each source's beams, their 90th percentile, at a wanted brightness; 0 turns one off."""
    gains = {}
    for source, image in bake.light(film).items():
        top = image.max(2)
        level = top[top > .02 * top.max()]
        if level.size:
            gains[source] = float(brightness.get(source, 0.) / np.percentile(level, 90))
    return gains


def exposed(bake, film, gains, layer="air", *, lane_rgb=None):
    """(height, width, 3) linear sRGB of a film's layer, each source at its gain: LightBake.light, summed, in one
    product over the channels."""
    from camera_designer.beam_diagram import lane_colours
    colours, weights, rows, sums, shape = lane_colours(bake.meta["lanes_um"]), bake.lane_weight(), [], [], None
    if lane_rgb is not None:
        # Diagram display only. Neither transport wavelengths nor the saved
        # film are remapped when labelling nonvisible sensor channels.
        rgb = np.asarray(lane_rgb, np.float64)
        if rgb.shape != colours.shape or not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1)):
            raise ValueError("Supply one finite linear RGB triple per diagram lane")
        colours = rgb
    for key, value in film.items():
        if isinstance(value, np.ndarray) and value.ndim == 2:
            shape = value.shape
            name, source, lane = key.split("/")
            gain = gains.get(bake.meta["sources"][int(source)], 0.)
            if name == layer and gain:
                rows.append(colours[int(lane)] * weights[int(source), int(lane)] * gain / float(film["roots"]))
                sums.append(value.reshape(-1))
    if not rows:
        return np.zeros((*shape, 3), np.float32)
    return (np.asarray(rows, np.float32).T @ np.stack(sums)).T.reshape(*shape, 3)


def picture(bake, view, film, gains, *, fill=.1, surface=.03, smooth_px=2., bloom=.12, outlines=True):
    """(height, width, 3) linear sRGB. `gains` is each source's exposure of the haze; `surface` is the exposure of
    landed light beside it."""
    from scipy.ndimage import gaussian_filter

    seen, camera = bake.surfaces(view), bake.view(view)
    height, width = seen["depth_m"].shape
    right, up, forward = camera.axes()
    x = (np.arange(width) + .5 - .5 * width) / camera.focal_px
    y = (.5 * height - np.arange(height) - .5) / camera.focal_px
    look = x[None, :, None] * right + y[:, None, None] * up + forward
    look /= np.linalg.norm(look, axis=-1, keepdims=True)
    facing = np.clip(-(look * seen["normal"]).sum(-1), 0., 1.)

    light = exposed(bake, film, gains) + (_smoothed(exposed(bake, film, gains, "surface"), seen, smooth_px)
                                          * facing[..., None] * seen["albedo"] * surface)
    room = fill * seen["albedo"] * (.25 + .75 * np.clip(seen["normal"] @ KEY_LIGHT, 0., 1.))[..., None] * FILL_TINT
    room = room + (fill * .35 * (1. - facing) ** 3 * np.isfinite(seen["depth_m"]))[..., None] * FILL_TINT
    if outlines and fill:
        room = room + glass_outlines(bake, view) * fill * 7.
    glow = _shoulder(light)
    halo = np.stack([gaussian_filter(glow[..., band], width / 220.) for band in range(3)], -1)
    return np.clip(_shoulder(light + room) + bloom * halo, 0., 1.)


def overhead_picture(bake, view, film, gains, *, bloom=.06, parts=0., outlines=0., lane_rgb=None):
    """(height, width, 3) linear sRGB of an overhead film: the beams alone, or over the bench's parts drawn from
    straight above at `parts` times their usual faint brightness."""
    from scipy.ndimage import gaussian_filter

    plane = bake.view(view)
    light = exposed(bake, film, gains, lane_rgb=lane_rgb) if any(k.startswith("air/") for k in film) else np.zeros((plane.height,plane.width,3),np.float32)
    beams = _shoulder(light)
    halo = np.stack([gaussian_filter(beams[..., band], plane.width / 256.) for band in range(3)], -1)
    beams = np.clip(beams + bloom * halo, 0., 1.)
    if outlines:
        glass = np.clip(outlines*glass_outlines(bake,view),0.,1.)
        beams = 1. - (1. - beams)*(1. - glass)
    if not parts:
        return beams
    seen = bake.surfaces(view)
    there, height = np.isfinite(seen["depth_m"]), -seen["depth_m"]
    if not there.any():
        return beams
    table, top = np.median(height[there]), height[there].max()
    lifted = np.clip((np.where(there, height, table) - table) / max(top - table, 1e-9), 0., 1.)
    edge = np.zeros(there.shape)
    for axis in (0, 1):
        # a step of 6 mm between neighbouring pixels is drawn as a full edge
        step = np.clip(np.abs(np.diff(np.where(there, height, table), axis=axis)) / .006, 0., 1.)
        part = [slice(None)] * 2
        part[axis] = slice(1, None)
        edge[tuple(part)] = np.maximum(edge[tuple(part)], step)
    lit = np.clip(seen["normal"] @ KEY_LIGHT, 0., 1.)
    bench = ((.006 + .022 * lit * (.5 + lifted))[..., None] * np.array([.75, .85, 1.])
             + (.035 * edge)[..., None] * np.array([.7, .85, 1.])) * there[..., None]
    return 1. - (1. - beams) * (1. - np.clip(parts * bench, 0., 1.))


def drawn(bake, view, film, gains, **look):
    """(height, width, 3) of 8 bit sRGB: the view's film at these gains, by its camera's own picture."""
    from camera_designer.beam_diagram import OverheadPlane

    draw = overhead_picture if isinstance(bake.view(view), OverheadPlane) else picture
    return (srgb(draw(bake, view, film, gains, **look)) * 255 + .5).astype(np.uint8)


def save_picture(bake, view, name, *, brightness, workers=1, **look):
    """Develop `view`, expose it and write pictures/<name>.png with its exposures in pictures/<name>.json."""
    from PIL import Image

    film = bake.develop(view, workers=workers)
    gains = exposures(bake, film, brightness)
    folder = bake.folder / "pictures"
    folder.mkdir(exist_ok=True)
    Image.fromarray(drawn(bake, view, film, gains, **look)).save(folder / f"{name}.png")
    (folder / f"{name}.json").write_text(json.dumps(
        {"view": view, "rays": int(film["roots"]), "gains": gains, "look": look}, indent=1), encoding="utf-8")
    return folder / f"{name}.png"
