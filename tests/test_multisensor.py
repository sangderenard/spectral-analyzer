"""The multisensor table (camera_software.multisensor): declaration, packed rows, arrival ABI, reduction."""
import math
import pathlib
import re

import numpy as np
import pytest

from bdpt_integrator import ENDPOINT_DTYPE
from camera_software import multisensor as msx
from camera_software.sensor_back import LIGHT_SPEED_M_S, MeshBack, VectorBack

HW, HH = 0.04, 0.06
CENTER = np.array([0.01, 0.02, 0.30])
N, T = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
B = np.cross(N, T)
BANDS = LIGHT_SPEED_M_S / np.array([450e-9, 550e-9, 650e-9])
ROWS = [40, 12]                  # packed rows of the card's two triangles


def _card():
    """A rectangle facing -z (toward light travelling +z): planar UVs, winding e1 x e2 = n."""
    corners = {(su, sv): CENTER + su * HW * T + sv * HH * B for su in (-1, 1) for sv in (-1, 1)}
    tris = [((-1, -1), (1, 1), (-1, 1)), ((-1, -1), (1, -1), (1, 1))]
    verts = np.array([[corners[k] for k in tri] for tri in tris])
    uvs = np.array([[((k[0] + 1) / 2, (k[1] + 1) / 2) for k in tri] for tri in tris])
    return verts, uvs


def _bind(sensors, k=0):
    verts, _ = _card()
    sensors.bind(k, ROWS, verts[:, 0], verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])


def _mesh(bins=None, ordinals=(7, 9)):
    _, uvs = _card()
    s = msx.Multisensor([MeshBack(list(ordinals), uvs, bins or {"u": 32, "v": 48})])
    _bind(s)
    return s


def _vector(res=(32, 48)):
    s = msx.Multisensor([VectorBack(CENTER, N, T, (HW, HH), res_w=res[0], res_h=res[1], integrate=True,
                                    owner={"start": 7, "count": 2})])
    _bind(s)
    return s


def _row_of(p):
    verts, _ = _card()
    for row, tri in zip(ROWS, verts):
        e1, e2, d = tri[1] - tri[0], tri[2] - tri[0], p - tri[0]
        a, b, c = e1 @ e1, e1 @ e2, e2 @ e2
        den = a * c - b * b
        b1, b2 = (c * (d @ e1) - b * (d @ e2)) / den, (a * (d @ e2) - b * (d @ e1)) / den
        if b1 >= -1e-12 and b2 >= -1e-12 and b1 + b2 <= 1 + 1e-12:
            return row
    raise AssertionError("point is not on the card")


def _arrivals(points, directions, bands, amps, path=None, group=0):
    """One PathVertex and one EndpointRecord per arrival, as both backends write them."""
    n = len(points)
    vt = np.zeros(n, msx.PATH_VERTEX_DTYPE)
    ep = np.zeros(n, ENDPOINT_DTYPE)
    vt["pos"], vt["dir_in"], vt["group_id"] = points, directions, group
    vt["tri_id"] = [_row_of(p) for p in points]
    vt["path_length_m"] = 1.0 if path is None else path
    ep["vertex_index"], ep["group_id"], ep["band_id"] = np.arange(n), group, bands
    ep["pos"], ep["dir"], ep["pathlen_m"] = points, directions, vt["path_length_m"]
    ep["amp_re"], ep["amp_im"] = np.real(amps), np.imag(amps)
    return vt, ep


def test_record_layouts_follow_bdpt_record_h():
    header = (pathlib.Path(__file__).resolve().parents[1] / "csrc" / "include" / "bdpt_record.h").read_text()
    for struct, dtype in (("PathVertex", msx.PATH_VERTEX_DTYPE), ("EndpointRecord", ENDPOINT_DTYPE)):
        body = re.search(r"typedef struct \{([^{}]*)\}\s*" + struct + ";", header).group(1)
        names = re.findall(r"^\s*\w+\s+(\w+)(?:\[\d\])?;", body, re.M)
        assert names == list(dtype.names)
    assert msx.PATH_VERTEX_DTYPE.itemsize == 80 and ENDPOINT_DTYPE.itemsize == 64


def test_declaration_table_and_refusals():
    _, uvs = _card()
    mesh = MeshBack([7, 9], uvs, {"u": 4, "v": 4, "direction": [2, 4], "path_m": [0, 2, 2]})
    vec = VectorBack(CENTER, N, T, (HW, HH), res_w=8, res_h=8, integrate=True, owner={"start": 20, "count": 3})
    s = msx.Multisensor([mesh, vec])
    again = msx.Multisensor.from_mapping(s.mapping())
    assert again.mapping() == s.mapping()
    assert s.ordinals(1).tolist() == [20, 21, 22]
    _bind(s, 0)
    s.bind(1, [3, 4, 5], np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)))
    table = s.triangle_groups(50)
    assert table.dtype == np.int32 and table[ROWS].tolist() == [0, 0] and table[[3, 4, 5]].tolist() == [1, 1, 1]
    assert np.count_nonzero(table != msx.NO_GROUP) == 5
    assert table.view(np.uint32)[0] == 0xFFFFFFFF                     # the shader's "no sensor"
    for bad in ([mesh, MeshBack([9, 11], uvs, {"u": 4, "v": 4})],                       # shared triangle
                [MeshBack([1, 2], uvs, {"u": 4, "v": 4, "wavelength_nm": [400, 700, 3]})],
                [VectorBack(CENTER, N, T, (HW, HH), integrate=True)],                      # no owner
                [VectorBack(CENTER, N, T, (HW, HH), owner={"start": 0, "count": 1})],      # not integrating
                []):
        with pytest.raises(ValueError):
            msx.Multisensor(bad)
    with pytest.raises(ValueError):
        msx.Multisensor.from_mapping({"version": 1, "sensors": [mesh.mapping()]})          # no kind
    with pytest.raises(ValueError):
        msx.Multisensor([mesh]).triangle_groups(50)                                         # unbound


def test_mesh_and_vector_back_reduce_alike_on_a_flat_card():
    rng = np.random.default_rng(3)
    s, t = rng.uniform(-HW, HW, 500), rng.uniform(-HH, HH, 500)
    points = CENTER + s[:, None] * T + t[:, None] * B
    dirs = rng.normal(size=(500, 3)) * 0.2 + [0, 0, 1]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    bands = rng.integers(0, 3, 500)
    amps = rng.uniform(0.5, 2.0, 500) * np.exp(1j * rng.uniform(0, 2 * math.pi, 500))
    vt, ep = _arrivals(points, dirs, bands, amps)
    (m,) = _mesh().reduce(vt, ep, BANDS, 1)
    (v,) = _vector().reduce(vt, ep, BANDS, 1)
    assert m["field"].shape == v["field"].shape == (48, 32, 3) and m["arrivals"] == v["arrivals"] == 500
    np.testing.assert_allclose(m["intensity"], v["intensity"], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(m["field"], v["field"], rtol=1e-6, atol=1e-6)
    assert m["intensity"].sum() == pytest.approx(np.sum(np.abs(amps.astype(np.complex64)) ** 2), rel=1e-6)


def test_field_is_coherent_within_a_band_and_bands_do_not_mix():
    p = CENTER + 0.6 * HW * T + 0.3 * HH * B                      # u = 0.8, v = 0.65
    d = [0.0, 0.0, 1.0]
    # equal and opposite amplitudes in band 1 cancel; the same amplitude in band 2 stays
    vt, ep = _arrivals([p, p, p], [d, d, d], [1, 1, 2], [1.0, -1.0, 1.0])
    (r,) = _mesh({"u": 4, "v": 4}).reduce(vt, ep, BANDS, 2)
    cell = (1, 3)                                                # row 0 at v = 1
    assert r["field"][cell + (1,)] == 0 and r["intensity"][cell + (1,)] == pytest.approx(2.0)
    assert r["field"][cell + (2,)] == 1 and r["intensity"][cell + (2,)] == pytest.approx(1.0)
    assert np.count_nonzero(r["intensity"]) == 2 and r["population"] == 2


def test_direction_and_path_axes():
    p = CENTER + 0.6 * HW * T + 0.3 * HH * B
    d = np.array([math.sin(0.3), 0.0, math.cos(0.3)])           # +z, tilted toward +x
    vt, ep = _arrivals([p], [d], [0], [1.0], path=[1.25])
    (r,) = _mesh({"u": 4, "v": 4, "direction": [2, 4], "path_m": [0, 2, 2]}).reduce(vt, ep, BANDS, 1)
    assert r["intensity"].shape == (4, 4, 2, 4, 2, 3)
    # cos_theta = wi . n = cos 0.3 (front half), phi = pi (wi toward -t): last phi bin; path bin 1
    assert np.argwhere(r["intensity"]).tolist() == [[1, 3, 1, 3, 1, 0]]


def test_records_must_be_their_sensors():
    p, d = CENTER, [0.0, 0.0, 1.0]
    vt, ep = _arrivals([p], [d], [0], [1.0])
    vt["tri_id"] = 41                                           # a triangle that is not the card's
    for s in (_mesh(), _vector()):
        with pytest.raises(ValueError):
            s.reduce(vt, ep, BANDS, 1)
    vt, ep = _arrivals([p], [d], [0], [1.0])
    vt["group_id"] = 1
    with pytest.raises(ValueError):
        _mesh().reduce(vt, ep, BANDS, 1)
    vt, ep = _arrivals([p], [d], [3], [1.0])                    # band outside the job's bands
    with pytest.raises(ValueError):
        _mesh().reduce(vt, ep, BANDS, 1)
    # another sensor's records are not this one's (group 1 in a one-sensor table: ignored)
    vt, ep = _arrivals([p], [d], [0], [1.0], group=1)
    (r,) = _mesh().reduce(vt, ep, BANDS, 1)
    assert r["arrivals"] == 0 and not r["intensity"].any()
