import numpy as np
import pytest

from camera_designer.studio_direct_mis import light_area_pdf_rows
from camera_designer.studio_manifold_nee import validate_parallel_medium


def test_reverse_light_pdf_uses_native_allocation_and_triangle_area():
    records = np.zeros((5, 12), np.float32)
    records[:, 9] = [1, 1, 4, 4, 4]
    records[:, 10] = [2.0, 2.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    density = light_area_pdf_rows(records, 4).ravel()
    np.testing.assert_allclose(density[:4], [0.1, 0.0, 0.0, 0.6])
    assert density[0] * 4.0 + density[3] == pytest.approx(1.0)


def test_manifold_admission_requires_parallel_opposing_boundaries():
    triangles = np.array([
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        [[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]],
    ])
    media = {"version": 1, "ranges": [{"start": 0, "count": 2, "positive": -1, "negative": 0}]}
    validate_parallel_medium(triangles, media)
    triangles[1, 1, 2] += 0.5
    with pytest.raises(ValueError, match="opposing parallel faces"):
        validate_parallel_medium(triangles, media)
