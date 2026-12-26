"""A bare sensor (camera_designer.studio_bare_sensor): seam, storage, payload and mosaic."""
import json

import numpy as np
import pytest

from camera_designer import studio_bare_sensor as bs
from camera_designer.studio_compound_sensor import with_compound_sensor
from camera_designer.studio_forward_responses import shader_storage_requirements
from camera_software.sensor_back import MeshBack
from tests.test_studio_specular_laws import raw_source

HW, HH = 0.04, 0.06
CENTER = np.array([0.01, 0.02, 0.30])
N, T = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
B = np.cross(N, T)


def _card(bins):
    corners = {(su, sv): CENTER + su * HW * T + sv * HH * B for su in (-1, 1) for sv in (-1, 1)}
    tris = [((-1, -1), (1, 1), (-1, 1)), ((-1, -1), (1, -1), (1, 1))]
    verts = np.array([[corners[k] for k in tri] for tri in tris])
    uvs = np.array([[((k[0] + 1) / 2, (k[1] + 1) / 2) for k in tri] for tri in tris])
    back = MeshBack([7, 9], uvs, bins)
    back.bind_packed([40, 12], verts[:, 0], verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    return back, verts, uvs


def _camera_source():
    return with_compound_sensor(raw_source('_GPU_SENSOR_CS'))


def test_launch_seam_adds_no_storage_block():
    source = _camera_source()
    installed = bs.with_bare_sensor(source)
    assert installed.count('bool studio_bare_sensor_ray(') == 1
    assert installed.count('if (!studio_bare_sensor_ray(sensor_px, rng, ro, rd)) continue;') == 1
    assert '} else if (uUseManifold == 2) {' in installed
    # the triangle table rides on the camera pass's CompoundLensBuf: no new block
    assert (shader_storage_requirements(installed)['block_names']
            == shader_storage_requirements(source)['block_names'])
    assert installed.index('bool studio_bare_sensor_ray(') < installed.index('\nvoid main() {')
    with pytest.raises(ValueError):
        bs.with_bare_sensor(installed)


def test_payload_is_the_bound_triangle_table():
    back, verts, uvs = _card({"u": 16, "v": 24, "direction": [4, 8]})
    p = bs.payload(back)
    assert p.dtype == np.float32 and p.size == bs.HEADER_FLOATS + 2 * bs.TRIANGLE_FLOATS
    assert p[:8].tolist() == [bs.MAGIC, 2, 16, 24, 4, 8, 1, 0]
    rows = p[8:].reshape(2, 24)
    np.testing.assert_allclose(rows[:, 0:3], verts[:, 0], atol=1e-7)
    np.testing.assert_allclose(rows[:, 3:6], verts[:, 1] - verts[:, 0], atol=1e-7)
    np.testing.assert_allclose(rows[:, 9:15], uvs.reshape(2, 6), atol=1e-7)
    np.testing.assert_allclose(rows[:, 21:24], [N, N], atol=1e-7)             # n = e1 x e2
    np.testing.assert_allclose(rows[:, 15:18], [T, T], atol=1e-7)             # t along dP/du
    lay = bs.layout(back)
    assert (lay["width"], lay["height"]) == (16 * 8, 24 * 4) and lay["direction"]
    # no direction bins: one cell, the cosine-weighted front hemisphere
    flat, *_ = _card({"u": 16, "v": 24})
    assert bs.payload(flat)[4:7].tolist() == [1, 1, 0]
    for bad in ({"u": 4, "v": 4, "path_m": [0, 1, 2]}, {"u": 4, "v": 4, "wavelength_nm": [400, 700, 3]}):
        with pytest.raises(ValueError):
            bs.payload(_card(bad)[0])
    with pytest.raises(ValueError):
        bs.payload(MeshBack([7, 9], uvs, {"u": 4, "v": 4}))                    # unbound


def test_mosaic_reads_back_as_the_light_field():
    back, *_ = _card({"u": 5, "v": 3, "direction": [2, 4]})
    lay = bs.layout(back)
    # encode each pixel by the (v_row, u, cos, phi) the launch assigns it
    y, x = np.mgrid[0:lay["height"], 0:lay["width"]]
    code = (y // 2) * 1000 + (x // 4) * 100 + (y % 2) * 10 + (x % 4)
    exposure = np.stack([code, code + 0.5, code + 0.25], axis=2).astype(np.float32)
    stats = {"bare_sensor": {"sensor": 0, "layout": lay}}
    field = bs.light_field(exposure, json.dumps(stats))
    assert field.shape == (3, 5, 2, 4, 3)
    v, u, c, f = np.meshgrid(range(3), range(5), range(2), range(4), indexing="ij")
    np.testing.assert_array_equal(field[..., 0], v * 1000 + u * 100 + c * 10 + f)
    with pytest.raises(ValueError):
        bs.light_field(exposure[:-1], stats)
