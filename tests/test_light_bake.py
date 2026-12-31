"""A light bake keeps every ray: its pictures add up, redraw the same, and leave for other programs intact."""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from camera_designer import light_bake as lb
from camera_designer import light_bake_export as out
from camera_designer.beam_diagram import OverheadPlane, PerspectiveView, view_deposit

LANES = [.488, .532, .633]


def _bake(folder, chunks=2, rays=40):
    """A bake folder with hand-made rays inside a one-metre box: no tracer."""
    triangle = [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]]
    lb._write_json(folder / "job/config.json", {"fixtures": {
        "vertices": np.ravel(triangle).tolist(), "material_ids": [0, 0], "pbr": [.5] * 5 + [0.] + [.5] * 10}})
    lb._write_json(folder / "bake.json", {
        "schema": lb.SCHEMA, "sources": ["lamp:a", "laser-b"], "lanes_um": LANES,
        "contract": {"distance_fade": "divided-out", "thinning": None}, "sha256": {}})
    draw = np.random.default_rng(3)
    for i in range(chunks):
        end = draw.random((rays, 3)) * (1, 0, 1)
        lb._write_arrays(folder / f"rays/rays-{i * 10:012d}-00010.npz", roots=100, ray_budget=100,
                         start_m=(draw.random((rays, 3)) * .5 + .3).astype(np.float32), end_m=end.astype(np.float32),
                         power=draw.random(rays).astype(np.float32), lane=draw.integers(0, 3, rays).astype(np.uint8),
                         source=draw.integers(0, 2, rays).astype(np.uint8), bounce=np.zeros(rays, np.uint8),
                         hit_triangle=np.zeros(rays, np.int32), unlinked=0,
                         phase_rad=draw.uniform(-3., 3., rays).astype(np.float32), path_m=np.ones(rays, np.float32))
    bake = lb.LightBake(folder)
    bake.add_view("top", OverheadPlane((0., 1.), (0., 1.), 60))
    bake.add_view("eye", PerspectiveView((.5, 1.4, 2.2), (.5, .2, .5), 50., 90, 70))
    return bake


def test_haze_seen_along_a_beam_is_the_line_integral_of_the_inverse_square():
    view = PerspectiveView((0., 0., 0.), (0., 0., -1.), 60., 400, 300)
    a, b = np.array([[-.3, .1, -1.]]), np.array([[.4, -.05, -2.5]])
    _, _, weight = view_deposit(view, np.full((300, 400), np.inf), a, b, np.array([2.]))
    d = (b - a)[0] / np.linalg.norm(b - a)
    near = a[0] - (a[0] @ d) * d
    h = np.linalg.norm(near)
    exact = 2. / h * (math.atan(b[0] @ d / h) - math.atan(a[0] @ d / h))
    assert weight.sum() == pytest.approx(exact, rel=1e-5)


def test_a_beam_behind_a_surface_is_not_seen():
    view = PerspectiveView((0., 0., 0.), (0., 0., -1.), 60., 40, 30)
    a, b = np.array([[-.2, 0., -2.]]), np.array([[.2, 0., -2.]])
    assert len(view_deposit(view, np.full((30, 40), 1.9), a, b, np.ones(1))[2]) == 0
    assert len(view_deposit(view, np.full((30, 40), 2.1), a, b, np.ones(1))[2]) > 0


@pytest.mark.parametrize("view", ["top", "eye"])
def test_a_film_brought_up_to_date_is_the_film_of_all_the_rays(tmp_path, view):
    bake = _bake(tmp_path, chunks=3)
    late = bake.chunks()[2][2]
    held = late.read_bytes()
    late.unlink()
    assert int(bake.develop(view)["roots"]) == 200
    late.write_bytes(held)
    film, whole = bake.develop(view), bake.draw(view)
    assert int(film["roots"]) == whole["roots"] == bake.rays_traced() == 300
    assert sorted(film["chunks"]) == sorted(whole["chunks"])
    assert set(film) == set(whole)
    layers = {key.split("/")[0] for key in whole} - {"roots", "chunks"}
    assert layers == ({"air"} if view == "top" else {"air", "surface"})
    for key in set(whole) - {"roots", "chunks"}:
        assert whole[key].sum() > 0
        np.testing.assert_allclose(film[key], whole[key], rtol=1e-4, atol=1e-6 * whole[key].max())


def test_a_view_given_another_camera_is_drawn_again(tmp_path):
    bake = _bake(tmp_path)
    bake.develop("top")
    bake.add_view("top", OverheadPlane((0., 1.), (0., 1.), 60))
    assert (tmp_path / "views/top/film.npz").exists()
    bake.add_view("top", OverheadPlane((0., 1.), (0., 1.), 30))
    assert not (tmp_path / "views/top/film.npz").exists()


def test_from_straight_above_the_highest_surface_is_seen_the_right_way_round():
    plane = OverheadPlane((0., 2.), (0., 1.), 40)
    low = np.array([[0., .1, 0], [2, .1, 0], [0, .1, 1]]), np.array([[2., .1, 0], [2, .1, 1], [0, .1, 1]])
    high = np.array([[1.5, .4, 0], [2, .6, 0], [2, .6, .5]])        # over the picture's top right corner, sloping
    seen = lb._raster(plane, np.array([*low, high]))
    assert (seen["triangle"][-1] < 2).all() and seen["triangle"][0, -1] == 2 and seen["triangle"][0, 0] == 0
    # height is .4 at x = 1.5 and rises .4 a metre
    assert -seen["depth_m"][0, -1] == pytest.approx(.4 + .4 * (1.975 - 1.5))
    assert (seen["normal"][..., 1] > 0).all()


def test_a_source_can_be_switched_off_after_the_trace(tmp_path):
    from camera_designer import light_bake_picture as pic
    bake = _bake(tmp_path)
    film = bake.develop("eye")
    dark = dict(fill=0., bloom=0.)
    lamp = pic.exposures(bake, film, {"lamp:a": 1.})
    assert lamp["laser-b"] == 0. and lamp["lamp:a"] > 0.
    alone = {key: value for key, value in film.items() if not key.split("/")[1:2] == ["1"]}
    np.testing.assert_allclose(pic.picture(bake, "eye", film, lamp, **dark),
                               pic.picture(bake, "eye", alone, lamp, **dark))
    assert pic.picture(bake, "eye", film, {}, **dark).max() == 0.


def test_ribbons_carry_the_light_of_all_the_rays_to_the_export_and_the_phong_view(tmp_path):
    from pxr import Usd, UsdGeom
    bake = _bake(tmp_path, chunks=1, rays=30)
    with np.load(bake.chunks()[0][2]) as chunk:
        rays = dict(chunk)
    length = lambda r: np.linalg.norm(r["end_m"] - r["start_m"], axis=1)
    ribbons = bake.ribbons(per_source=500)
    for source in (0, 1):
        whole, drawn = rays["source"] == source, ribbons["source"] == source
        assert (ribbons["strength"] * length(ribbons))[drawn].sum() == pytest.approx(
            (rays["power"] * length(rays))[whole].sum() / 100, rel=1e-5)
    rows = json.loads(out.write_ribbons(tmp_path / "r.json", bake, segments=500).read_text())["segments"]
    np.testing.assert_allclose([r["strength"] for r in rows], ribbons["strength"])
    np.testing.assert_allclose([r["phase_rad"] for r in rows], ribbons["phase_rad"])
    bodies, surfaces = out.beam_bodies(bake, segments=500)
    stage = Usd.Stage.Open(out.write_usd(tmp_path / "beams.usdc", bodies, surfaces).as_posix())
    phase = [np.asarray(UsdGeom.PrimvarsAPI(p).GetPrimvar("phase_rad").Get()) for p in stage.Traverse()
             if p.IsA(UsdGeom.Mesh)]
    np.testing.assert_allclose(np.sort(np.concatenate(phase)[::6]), np.sort(ribbons["phase_rad"]))


def test_distance_fade_comes_out_of_every_strike():
    paths = np.array([1., 3., 4.])
    faded = np.cumprod(1. / (1. + paths))
    rays = {"ray_tag": np.zeros(3, np.int64), "bounce": np.arange(3), "path_len_m": paths,
            "hit_triangle": np.array([5, 6, 7])}
    np.testing.assert_allclose(faded * lb._without_distance_fade(rays), 1.)


def test_two_rays_on_one_tag_are_told_apart_by_their_paths():
    # two chains, 1 -> 3 and 2 -> 5, interleaved under one tag
    ends, starts = np.array([1., 2., 5., 3.]), np.array([.5, .5, 2., 1.])
    rays = {"ray_tag": np.zeros(4, np.int64), "bounce": np.array([0, 0, 1, 1]), "path_len_m": ends,
            "path_at_seg_m": starts, "hit_triangle": np.arange(4)}
    np.testing.assert_allclose(lb._without_distance_fade(rays), [2., 3., 3. * 6., 2. * 4.])
    # two strikes at one path are alike: either parent gives the same answer
    rays["path_len_m"], rays["path_at_seg_m"] = np.array([2., 2., 5., 3.]), np.array([.5, .5, 2., 2.])
    np.testing.assert_allclose(lb._without_distance_fade(rays), [3., 3., 18., 12.])
    # an optic lengthened the second ray's path on the way: its history is not known
    rays["path_at_seg_m"] = np.array([.5, .5, 2., 2.1])
    np.testing.assert_allclose(lb._without_distance_fade(rays), [3., 3., 18., 0.])


def _volume(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.


def _closed(faces):
    edges = {}
    for a, b, c in faces.tolist():
        for edge in ((a, b), (b, c), (c, a)):
            edges[edge] = edges.get(edge, 0) + 1
    return all(count == 1 and (b, a) in edges for (a, b), count in edges.items())


def test_glass_is_drawn_as_closed_solids_of_the_declared_size():
    side, height = .05, .05
    h = side * math.sqrt(3) / 2
    prism = {"form": "equilateral-prism", "glass": "SF5", "height_m": height, "axis": [0, 1, 0],
             "vertices_m": [[-side / 2, 0, h / 3], [side / 2, 0, h / 3], [0, 0, -2 * h / 3]]}
    cube = {"form": "beamsplitter-cube", "glass": "N-BK7", "side_m": .0254, "center_m": [1, 1, 1],
            "diagonal_normal": [math.sqrt(.5), 0, -math.sqrt(.5)]}
    lens = {"form": "plano-convex", "glass": "N-BK7", "radius_of_curvature_m": .02584, "diameter_m": .0254,
            "vertex_m": [0, 0, 0], "flat_m": [0, 0, .004708], "conic_constant": -2.30068}
    doublet = {"form": "achromat-doublet", "crown_glass": "N-BK7", "flint_glass": "SF5", "diameter_m": .0254,
               "radii_m": [.0772, -.0772, -.3376], "crown_thickness_m": .0055, "flint_thickness_m": .0028,
               "center_m": [0, 0, 0], "axis": [0, 0, 1]}
    solids = {name: out.optic_bodies(optic) for name, optic in
              (("prism", prism), ("cube", cube), ("lens", lens), ("doublet", doublet))}
    for bodies in solids.values():
        for _, _, points, faces in bodies:
            assert _closed(faces)
    total = {name: sum(abs(_volume(p, f)) for _, _, p, f in bodies) for name, bodies in solids.items()}
    assert total["prism"] == pytest.approx(math.sqrt(3) / 4 * side ** 2 * height, rel=1e-12)
    assert total["cube"] == pytest.approx(.0254 ** 3, rel=1e-12)
    # the doublet's two glasses meet on one surface
    crown, flint = (points for _, _, points, _ in solids["doublet"])
    assert crown[:, 2].max() == pytest.approx(flint[:, 2].max() - .0028, abs=1e-12)
    rim = np.linalg.norm(solids["lens"][0][2][:, :2], axis=1) > .0127 - 1e-9
    edge = solids["lens"][0][2][rim, 2]
    assert np.ptp(edge) == pytest.approx(.0018, abs=1e-6)


def test_usd_and_gltf_carry_the_same_bodies_and_camera(tmp_path):
    from pxr import Gf, Usd, UsdGeom
    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    bodies = [out.Body(("rig", "part"), points, faces, "steel", "rig/part"),
              out.Body(("rig", "part"), points + 2, faces, "glow", "rig/part")]
    surfaces = {"steel": out.Surface("steel", (.5, .5, .5), metal=1.),
                "glow": out.Surface("glow", (0, 0, 0), opacity=.4, emission=(0, 1, 0))}
    view = PerspectiveView((3., 2., 4.), (0., .5, 0.), 40., 640, 360)
    stage = Usd.Stage.Open(out.write_usd(tmp_path / "rig.usdc", bodies, surfaces, [("eye", view)]).as_posix())
    meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    assert [m.GetPrim().GetName() for m in meshes] == ["part", "part_2"]
    data = out.write_glb(tmp_path / "rig.glb", bodies, surfaces).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data)
    size, = struct.unpack_from("<I", data, 12)
    head, blob = json.loads(data[20:20 + size]), data[28 + size:]
    assert (magic, version, length) == (b"glTF", 2, len(data)) and len(blob) == head["buffers"][0]["byteLength"]
    for body, mesh, row in zip(bodies, meshes, head["meshes"]):
        primitive = row["primitives"][0]
        read = lambda i, kind: np.frombuffer(blob, kind, offset=head["bufferViews"][i]["byteOffset"],
                                             count=head["bufferViews"][i]["byteLength"] // 4)
        np.testing.assert_allclose(np.asarray(mesh.GetPointsAttr().Get()), body.points)
        np.testing.assert_allclose(read(primitive["attributes"]["POSITION"], "<f4").reshape(-1, 3), body.points)
        assert (read(primitive["indices"], "<u4").reshape(-1, 3) == body.faces).all()
        assert (np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3) == body.faces).all()
    # a point lands on the same place in the exported camera's picture as in the bake's own
    camera = next(UsdGeom.Camera(p) for p in stage.Traverse() if p.IsA(UsdGeom.Camera)).GetCamera()
    clip = camera.frustum.ComputeViewMatrix() * camera.frustum.ComputeProjectionMatrix()
    for point in points:
        x, y, _ = clip.Transform(Gf.Vec3d(*point.tolist()))
        a, b, c = view.camera_space(point)
        assert (x, y) == pytest.approx((a / c * view.focal_px / 320, b / c * view.focal_px / 180), abs=1e-5)


def test_a_view_skips_only_triangles_that_cover_no_pixel():
    """The nearest-triangle picture agrees with a plain search over every pixel's ray, triangles behind the eye too."""
    draw = np.random.default_rng(8)
    corner = draw.uniform(-2., 2., (400, 1, 3)) + draw.normal(0., .15, (400, 3, 3))
    view = PerspectiveView((0., 0., 0.), (0., .2, -1.), 70., 48, 36)
    seen = lb._raster(view, corner)
    right, up, ahead = view.axes()
    x, y = np.arange(48) + .5 - 24., 18. - (np.arange(36) + .5)
    ray = x[None, :, None] * right / view.focal_px + y[:, None, None] * up / view.focal_px + ahead
    a, b, c = np.moveaxis(corner, 1, 0)
    normal = np.cross(b - a, c - a)
    along = (a * normal).sum(1) / np.einsum("hwk,nk->hwn", ray, normal)
    at = along[..., None] * ray[:, :, None]
    inside = np.ones(along.shape, bool)
    for p, q in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(q - p, at - p) * normal).sum(-1) >= 0
    depth = np.where(inside & (along >= .01), along, np.inf).min(-1)
    assert np.isfinite(depth).any()
    agree = np.isclose(seen["depth_m"], depth, rtol=1e-4) | (np.isinf(depth) & np.isinf(seen["depth_m"]))
    assert agree.all()
