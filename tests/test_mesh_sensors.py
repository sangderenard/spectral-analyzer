"""Any mesh as a sensor (studio_mesh_sensors, sensor_back.MeshBack): declaration and packed rows."""
import math

import numpy as np
import pytest

from camera_designer import studio_mesh_sensors as ms
from camera_software.sensor_back import MeshBack

HW, HH = 0.04, 0.06
CENTER = np.array([0.01, 0.02, 0.30])


def _card():
    """A rectangle facing -z (toward light travelling +z): tangent +x, bitangent n x t."""
    n, t = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
    b = np.cross(n, t)
    corners = {(su, sv): CENTER + su * HW * t + sv * HH * b for su in (-1, 1) for sv in (-1, 1)}
    uv = {k: ((k[0] + 1) / 2, (k[1] + 1) / 2) for k in corners}
    # winding so that e1 x e2 is n
    tris = [((-1, -1), (1, 1), (-1, 1)), ((-1, -1), (1, -1), (1, 1))]
    verts = np.array([[corners[k] for k in tri] for tri in tris])
    assert np.all(np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0]) @ n > 0)
    uvs = np.array([[uv[k] for k in tri] for tri in tris])
    return verts, uvs, n, t


def _bound(bins=None):
    verts, uvs, n, t = _card()
    back = MeshBack([7, 9], uvs, bins or {"u": 32, "v": 48})
    back.bind_packed([40, 12], verts[:, 0], verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    return back, verts, n, t


def test_declaration_round_trip_and_refusals():
    back, *_ = _bound({"u": 8, "v": 4, "direction": [4, 8], "wavelength_nm": [400, 700, 3], "path_m": [0, 1, 5]})
    again = MeshBack.from_mapping(back.mapping())
    assert again.mapping() == back.mapping()
    _, uvs, *_ = _card()
    for bad in (dict(triangles=[1, 1], uv=uvs, bins={"u": 4, "v": 4}),
                dict(triangles=[1, 2], uv=uvs + 1, bins={"u": 4, "v": 4}),
                dict(triangles=[1, 2], uv=uvs, bins={"u": 4}),
                dict(triangles=[1, 2], uv=uvs, bins={"u": 4096, "v": 4096, "direction": [64, 64]})):
        with pytest.raises(ValueError):
            MeshBack(**bad)
    with pytest.raises(ValueError):
        MeshBack([1, 2], uvs, {"u": 4, "v": 4}).events([1], np.zeros((1, 3)), [[0, 0, 1]], [500.0], [1.0], [1.0], 1)


def test_rows_resolve_through_the_original_index_map():
    # packed subject rows 0..4 hold ordinals 3, 4, 6, 7, 8 (5 was degenerate and dropped)
    original = [3, 4, 6, 7, 8]
    assert ms.resolve_rows([7, 3], original, 10).tolist() == [13, 10]
    with pytest.raises(ValueError):
        ms.resolve_rows([5], original, 10)
    exact = np.zeros(15, bool)
    exact[[12, 13]] = True
    index_map = dict(exact=exact, old_to_new=np.cumsum(~exact) - 1)
    assert ms.resolve_rows([8], original, 10, index_map).tolist() == [12]
    with pytest.raises(ValueError):
        ms.resolve_rows([7], original, 10, index_map)


def test_settings():
    _, uvs, *_ = _card()
    item = {"kind": "mesh", "back": MeshBack([7, 9], uvs, {"u": 4, "v": 4}).mapping()}
    opts = ms.settings({"mesh_sensors": {"version": 1, "sensors": [item]}})
    assert opts["capacity"] == 1 << 20 and len(opts["multisensor"].sensors) == 1
    assert opts["multisensor"].ordinals(0).tolist() == [7, 9]
    with pytest.raises(ValueError):
        ms.settings({"mesh_sensors": {"version": 1, "sensors": [item, item]}})
    with pytest.raises(ValueError):
        ms.settings({"mesh_sensors": {"version": 1, "sensors": [item["back"]]}})


def test_arrival_store_words_are_the_multisensor_abi():
    from bdpt_integrator import ENDPOINT_DTYPE
    from camera_software.multisensor import PATH_VERTEX_DTYPE
    from camera_designer import studio_mesh_sensors as m
    assert m.VERTEX_WORDS * 4 == PATH_VERTEX_DTYPE.itemsize
    assert m.ENDPOINT_WORDS * 4 == ENDPOINT_DTYPE.itemsize
    assert m.words(10, 3) == 4 + 6 + 10 * 36
    # the GLSL writes every PathVertex / EndpointRecord word in ABI order
    for name in PATH_VERTEX_DTYPE.names:
        assert name in "pos path_length_m normal pdf_fwd dir_in pdf_rev dir_out tri_id group_id bounce_index side flags"
    assert 'studio_msa[vb+19u]' in m.ARRIVAL_GLSL and 'studio_msa[vb+20u]' not in m.ARRIVAL_GLSL
    assert 'studio_msa[eb+15u]' in m.ARRIVAL_GLSL and 'studio_msa[eb+16u]' not in m.ARRIVAL_GLSL


def test_arrivals_install_once_at_the_forward_hit():
    # The forward source's own seam (demo_pluck_gl._GPU_RAY_FIELD_CS after the sphere regions;
    # the real source is checked when the prebuilt program links).
    from camera_designer import studio_mesh_sensors as m
    nl = chr(10)
    src = ('#version 430 core' + nl + 'int studio_band_index(float f){return 0;}' + nl
           + 'float studio_band_photon_weight(float f){return 1.0;}' + nl + 'void main() {' + nl
           + m._FORWARD_HIT + '        if(studio_boundary(tri)) {' + nl + '        }' + nl + '}' + nl)
    out = m.with_mesh_sensor_arrivals(src)
    assert out.count('studio_mesh_sensor_arrival(ray_id,hit,') == 1
    # before the hit's material acts: the boundary step follows the capture
    call = out.index('studio_mesh_sensor_arrival(ray_id,hit,')
    assert call < out.index('if(studio_boundary(tri))', call)
    assert out.index('binding=27) buffer StudioMeshSensorArrivals') < out.index('void main() {')
    with pytest.raises(ValueError):
        m.with_mesh_sensor_arrivals(out)


def test_a_population_is_captured_in_chunks_sized_to_the_store():
    import contextlib
    from camera_designer.studio_mesh_sensors import MeshSensorArrivals
    owner = MeshSensorArrivals.__new__(MeshSensorArrivals)
    owner.capacity, owner.captures = 100, []
    per_root = 3                                   # every root lands 3 arrivals
    traced = []

    def capture(prog, pump, count, flux, band_hz, population):
        pump(count)
        n = per_root * count
        if n > owner.capacity:
            return None, owner.capacity, n - owner.capacity
        return [{"field": np.full(2, count + 0j), "intensity": np.full(2, float(count)),
                 "arrivals": n, "population": population}], n, 0
    owner.capture = capture
    bound = []

    @contextlib.contextmanager
    def emit(rows):
        bound.append(len(rows))
        yield len(rows)
    roots = np.zeros((500, 12), np.float32)
    total = owner.capture_population(0, emit, roots, lambda n, chunk: traced.append((n, chunk)), 3.14,
                                     [1.0], 7)
    # first chunk capacity/4 = 25 roots (75 arrivals), then 0.5 * 100 / 3 = 16 roots per chunk
    assert bound[:3] == [25, 16, 16] and sum(bound) == 500
    assert total[0]["intensity"][0] == 500.0 and total[0]["arrivals"] == 1500
    assert [c for _, c in traced] == list(range(len(bound)))       # each chunk its own seed
    assert owner.captures == [{"population": 7, "rays": 500, "roots": 500, "arrivals": 1500, "chunks": len(bound)}]
    # a chunk that overflows is traced again at half its size
    owner.capacity, owner.captures, bound[:], traced[:] = 100, [], [], []
    per_root = 30
    total = owner.capture_population(0, emit, roots[:10], lambda n, chunk: traced.append((n, chunk)), 1.0, [1.0], 1)
    assert bound[:3] == [10, 5, 2] and total[0]["intensity"][0] == 10.0
    # roots traced 5 times: the first chunk is a quarter of the store in rays (100 // 20 = 5
    # roots, 25 arrivals), so it does not overflow; then 0.5 * 100 / 5 per root = 10 roots
    owner.capacity, owner.captures, bound[:], traced[:] = 100, [], [], []
    per_root = 1
    owner.capture_population(0, emit, roots[:40], lambda n, chunk: traced.append((n, chunk)), 1.0, [1.0], 2,
                             repeats=5)
    assert bound[:2] == [5, 10] and sum(bound) == 40 and owner.captures[0]["rays"] == 200
