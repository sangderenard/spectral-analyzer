"""VectorBack: photon arrivals with position, direction and wavelength; population replicates."""
import numpy as np
import pytest

from camera_software.sensor_back import DichroicPrismBack, VectorBack

C = 299792458.0


def _records(points, facing, wi, nm, power):
    n = len(points)
    r = np.zeros((n, 12), np.float32)
    r[:, 0:3], r[:, 3:6], r[:, 6:9] = points, facing, wi
    r[:, 9] = C / (np.asarray(nm) * 1e-9); r[:, 10] = power; r[:, 11] = 7
    return r


def test_detects_only_front_face_arrivals_on_the_sensor():
    back = VectorBack((0, 0.07, 0.6), (0, 0, -1), (1, 0, 0), (0.1, 0.07))
    pts = [(0.02, 0.08, 0.6), (0.02, 0.08, 0.6), (0.2, 0.08, 0.6), (0.02, 0.08, 0.61), (0.02, 0.08, 0.6)]
    facing = [(0, 0, -1), (0, 0, 1), (0, 0, -1), (0, 0, -1), (0, 0, -1)]
    wi = [(0, 0, -1)] * 5
    ev = back.accept(_records(pts, facing, wi, [600, 600, 600, 600, 450], [2, 2, 2, 2, 1]), population=3)
    assert len(ev) == 2                          # back face, off the rectangle and off the plane rejected
    assert np.allclose(VectorBack.field(ev, "s_m"), 0.02) and np.allclose(VectorBack.field(ev, "t_m"), -0.01, atol=1e-6)  # t along normal x tangent = -y here
    assert np.allclose(ev[:, 5:8], (0, 0, 1))    # propagation direction = -wi
    assert np.allclose(VectorBack.field(ev, "wavelength_nm"), [600, 450], rtol=1e-6)
    assert np.allclose(VectorBack.photon_weight(ev), DichroicPrismBack.photons([2, 1], [600, 450]), rtol=1e-6)
    assert (VectorBack.field(ev, "population") == 3).all()


def test_population_replicates_and_mapping():
    back = VectorBack.from_mapping(VectorBack((0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 1)).mapping())
    rng = np.random.default_rng(1)
    rows = []
    for k in range(1, 9):
        pts = np.column_stack([rng.normal(0.1, 0.01, 500), rng.uniform(-.5, .5, 500), np.zeros(500)])
        rows.append(back.accept(_records(pts, [(0, 0, 1)] * 500, [(0, 0, 1)] * 500, [550] * 500, [1] * 500), k))
    ev = np.concatenate(rows)
    m, se, k = VectorBack.population_mean(ev, VectorBack.field(ev, "s_m"))
    assert k == 8 and abs(m - 0.1) < 4 * se and 0 < se < 0.002
    img = back.image(ev, res_w=20, res_h=2)
    assert img.shape == (2, 20, 1) and np.isclose(img.sum(), VectorBack.photon_weight(ev).sum() / 8)
    with pytest.raises(ValueError):
        VectorBack.from_mapping({**back.mapping(), "version": 2})


def test_an_owned_back_reads_only_the_light_on_its_owner():
    """A back that names its owner triangles accepts a photon only when the
    record's material word (the packed id, as uint bits) is the material
    the photograph resolved for those triangles."""
    back = VectorBack((0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 1), owner={"start": 4, "count": 12})
    pts = [(0.1, 0.0, 0.0)] * 3
    r = _records(pts, [(0, 0, 1)] * 3, [(0, 0, 1)] * 3, [550] * 3, [1] * 3)
    r[:, 11] = np.array([5, 9, 5], np.uint32).view(np.float32)
    with pytest.raises(ValueError):
        back.accept(r, population=1)                 # not yet bound
    back.bind_owner_material(5)
    assert len(back.accept(r, population=1)) == 2
    again = VectorBack.from_mapping(back.mapping())
    assert again.owner == {"start": 4, "count": 12} and again.owner_material is None
    with pytest.raises(ValueError):
        VectorBack((0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 1), owner={"start": 0})
