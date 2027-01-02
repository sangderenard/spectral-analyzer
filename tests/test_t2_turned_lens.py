"""A placed turned lens: a T2 region on any axis, read from its declared faces."""
import numpy as np
import pytest

pytest.importorskip("_spectral_kernels")
from camera_designer.studio_optical_elements import placed_plano_convex_lenses


def _rows(name, center, radius=.4e-3, frame=None):
    frame = frame or dict(origin_m=[.1, 0., 0.], rotation=np.eye(3).tolist())
    common = dict(part=name, body="glass", catalogue="turned-lens", frame=frame)
    a = .3e-3
    return [dict(common, kind="optic", declaration=dict(
                form="turned-lens", glass="N-BK7", bare=True, axis=[1., 0., 0.], center_m=center,
                faces=[dict(x_m=0., curvature_per_m=1000., conic=-1., aperture_m=a),
                       dict(x_m=2e-4, curvature_per_m=0., aperture_m=a, breakpoints_m=[0., a],
                            ordinates_m=[[0., 0., 1e-6, 1e-6]])])),
            dict(common, kind="context_spheres", declaration=[dict(
                kind="geometric", role="lens", center_m=center, radius_m=radius)])]


def test_region_follows_the_axis_and_the_bezier_face():
    lens, = placed_plano_convex_lenses(_rows("a", [0., 1e-3, 0.]), [.45, .55])
    proxies = lens.proxy_triangles_m()
    assert proxies.shape == (48, 3, 3)
    assert np.allclose(lens.axes_world[0], (1., 0., 0.))
    # front trigger at the convex rim, back trigger inside the 1 um land
    x = proxies[..., 0] - .1
    assert np.allclose(x[:24], .5 * 1000 * .09e-6)
    assert np.allclose(x[24:], 2e-4)
    assert int(lens.payload_f32[14]) == 4 and int(lens.payload_f32[22]) == 6


def test_overlapping_regions_are_refused():
    rows = _rows("a", [0., 0., 0.]) + _rows("b", [0., .5e-3, 0.])
    with pytest.raises(ValueError, match="overlap"):
        placed_plano_convex_lenses(rows, [.55])
