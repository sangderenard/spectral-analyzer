"""One boundary input retains its associated array of native exit points."""
import json
import numpy as np
import pytest

from camera_designer.studio_transform_rows import TransformRows


def _crossings(tag, orientation, points, directions):
    return {"tag": np.full(len(orientation), tag, np.uint64),
            "orientation": np.asarray(orientation, np.int8),
            "point_m": np.asarray(points, np.float64),
            "direction": np.asarray(directions, np.float64)}


def test_one_entrance_has_multiple_exit_points(tmp_path):
    roots = np.zeros((1, 12), np.float32)
    roots[0, :3] = [-2., 0., 0.]
    roots[0, 8] = 299792458. / 532e-9
    boundary = {"center_m": [0, 0, 0], "radius_m": 1.,
                "object_rotation": np.eye(3).tolist()}
    writer = TransformRows(tmp_path, roots, boundary)
    writer.add(_crossings(0, [-1, 1, 1],
                          [[-1, 0, 0], [1, 0, 0], [-1, 0, 0]],
                          [[1, 0, 0], [1, 0, 0], [-1, 0, 0]]))
    result = writer.publish()
    assert result["rows"] == 1
    assert result["exit_points"] == 2
    rows = [json.loads(line) for line in (tmp_path / result["file"]).read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["wavelength_nm"] == pytest.approx(532.)
    assert rows[0]["entrance_point"] == [-1., 0., 0.]
    assert rows[0]["exit_points"] == [[1., 0., 0.], [-1., 0., 0.]]
    assert set(rows[0]) == {"entrance_angles_rad", "incidence_angles_rad",
                            "wavelength_nm", "entrance_point", "exit_points", "source_root"}


def test_fixture_hit_inside_shell_excludes_the_root(tmp_path):
    roots = np.zeros((1, 12), np.float32)
    roots[0, :3] = [-2., 0., 0.]
    roots[0, 8] = 299792458. / 532e-9
    writer = TransformRows(tmp_path, roots, {"center_m": [0, 0, 0],
                           "radius_m": 1., "object_rotation": np.eye(3).tolist(),
                           "non_object_triangle_start": 12})
    writer.add(_crossings(0, [-1, 1], [[-1, 0, 0], [1, 0, 0]],
                          [[1, 0, 0]] * 2))
    writer.exclude_native_fixture_hits({"kind": np.array([0], np.uint8),
                                         "hit_tri": np.array([12], np.int32),
                                         "pos": np.array([[.5, 0, 0]], np.float32),
                                         "tag": np.array([0], np.uint64)})
    result = writer.publish()
    assert result["rows"] == 0
    assert result["occluded_roots"] == 1


def test_reentry_is_excluded_until_it_can_be_associated(tmp_path):
    roots = np.zeros((1, 12), np.float32)
    roots[0, :3] = [-2., 0., 0.]
    roots[0, 8] = 299792458. / 532e-9
    writer = TransformRows(tmp_path, roots, {"center_m": [0, 0, 0],
                           "radius_m": 1., "object_rotation": np.eye(3).tolist()})
    writer.add(_crossings(0, [-1, 1, -1, 1],
                          [[-1, 0, 0], [1, 0, 0], [-1, 0, 0], [1, 0, 0]],
                          [[1, 0, 0]] * 4))
    result = writer.publish()
    assert result["rows"] == 0
    assert result["ambiguous_roots"] == 1
