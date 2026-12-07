"""Native lineage associates entrance points with their own exit points."""
import json
import numpy as np
import pytest

from camera_designer.studio_transform_rows import TransformRows


def _writer(tmp_path):
    roots = np.zeros((1, 12), np.float32)
    roots[0, :3] = [-2., 0., 0.]
    roots[0, 8] = 299792458. / 532e-9
    return TransformRows(tmp_path, roots, {
        "center_m": [0, 0, 0], "radius_m": 1.,
        "object_rotation": np.eye(3).tolist(),
        "non_object_triangle_start": 12})


def _paths(writer, ids, parents):
    writer.add_paths({
        "tag": np.zeros(len(ids), np.uint64),
        "path_id": np.asarray(ids, np.uint64),
        "parent_path_id": np.asarray(parents, np.uint64)})


def _crossings(ids, orientation, points):
    n = len(ids)
    return {
        "tag": np.zeros(n, np.uint64),
        "path_id": np.asarray(ids, np.uint64),
        "parent_path_id": np.zeros(n, np.uint64),
        "record_index": np.arange(n, dtype=np.uint64),
        "distance_from_seg_start_m": np.ones(n, np.float64),
        "orientation": np.asarray(orientation, np.int8),
        "point_m": np.asarray(points, np.float64),
        "direction": np.tile([1., 0., 0.], (n, 1))}


def _row(tmp_path, result):
    lines = (tmp_path / result["file"]).read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_one_entrance_branches_to_multiple_exit_points(tmp_path):
    writer = _writer(tmp_path)
    _paths(writer, [1, 2, 3], [0, 1, 1])
    writer.add(_crossings([1, 2, 3], [-1, 1, 1],
                          [[-1, 0, 0], [1, 0, 0], [0, 1, 0]]))
    result = writer.publish()
    assert result["rows"] == 1
    assert result["entrance_points"] == 1
    assert result["exit_points"] == result["edges"] == 2
    row, = _row(tmp_path, result)
    assert row["wavelength_nm"] == pytest.approx(532.)
    assert row["entrance_points"] == [[-1., 0., 0.]]
    assert row["entrance_observations"] == [0]
    assert row["exit_points"] == [[1., 0., 0.], [0., 1., 0.]]
    assert row["exit_observations"] == [1, 2]
    assert row["edges"] == [[0, 0], [0, 1]]
    assert set(row) == {"entrance_angles_rad", "incidence_angles_rad",
                        "wavelength_nm", "entrance_points", "exit_points",
                        "entrance_observations", "exit_observations",
                        "edges", "source_root"}


def test_reentry_has_two_entrance_points_and_two_graph_edges(tmp_path):
    writer = _writer(tmp_path)
    _paths(writer, [1, 2, 3, 4], [0, 1, 2, 3])
    writer.add(_crossings([1, 2, 3, 4], [-1, 1, -1, 1],
                          [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]]))
    result = writer.publish()
    assert result["rows"] == 1
    assert result["entrance_points"] == 2
    row, = _row(tmp_path, result)
    assert row["entrance_points"] == [[-1., 0., 0.], [0., -1., 0.]]
    assert row["entrance_observations"] == [0, 2]
    assert row["exit_points"] == [[1., 0., 0.], [0., 1., 0.]]
    assert row["exit_observations"] == [1, 3]
    assert row["edges"] == [[0, 0], [1, 1]]


def test_fixture_hit_blocks_only_its_descendant_exit(tmp_path):
    writer = _writer(tmp_path)
    _paths(writer, [1, 2, 3, 4], [0, 1, 2, 1])
    writer.add(_crossings([1, 3, 4], [-1, 1, 1],
                          [[-1, 0, 0], [1, 0, 0], [0, 1, 0]]))
    writer.exclude_native_fixture_hits({
        "kind": np.array([0], np.uint8), "hit_tri": np.array([12], np.int32),
        "seg_start": np.array([[-1., 0, 0]], np.float32),
        "pos": np.array([[.5, 0, 0]], np.float32),
        "tag": np.array([0], np.uint64), "path_id": np.array([2], np.uint64)})
    result = writer.publish()
    assert result["rows"] == 1
    assert result["occluded_roots"] == 1
    row, = _row(tmp_path, result)
    assert row["entrance_points"] == [[-1., 0., 0.]]
    assert row["exit_points"] == [[0., 1., 0.]]
    assert row["edges"] == [[0, 0]]


def test_fixture_before_shell_counts_unobserved_root_without_inventing_points(tmp_path):
    writer = _writer(tmp_path)
    _paths(writer, [1, 2], [0, 0])
    writer.exclude_native_fixture_hits({
        "kind": np.array([0, 0], np.uint8),
        "hit_tri": np.array([12, 12], np.int32),
        "seg_start": np.array([[-2., 0, 0], [-2., 2., 0]], np.float32),
        "pos": np.array([[-1.5, 0, 0], [-1.5, 2., 0]], np.float32),
        "tag": np.array([0, 0], np.uint64),
        "path_id": np.array([1, 2], np.uint64)})
    result = writer.publish()
    assert result["preentry_occluded_roots"] == 1
    assert result["rows"] == result["entrance_points"] == result["exit_points"] == 0
    assert _row(tmp_path, result) == []


def test_absorbed_root_keeps_entrance_point_without_an_exit(tmp_path):
    writer = _writer(tmp_path)
    _paths(writer, [1], [0])
    writer.add(_crossings([1], [-1], [[-1, 0, 0]]))
    result = writer.publish()
    row, = _row(tmp_path, result)
    assert result["no_exit_roots"] == 1
    assert row["entrance_points"] == [[-1., 0., 0.]]
    assert row["entrance_observations"] == [0]
    assert row["exit_points"] == []
    assert row["exit_observations"] == []
    assert row["edges"] == []


def test_unpaired_exit_point_is_kept_without_inventing_an_edge(tmp_path):
    writer = _writer(tmp_path)
    _paths(writer, [1], [0])
    writer.add(_crossings([1], [1], [[1, 0, 0]]))
    result = writer.publish()
    row, = _row(tmp_path, result)
    assert result["unpaired_exit_points"] == 1
    assert row["entrance_points"] == []
    assert row["entrance_observations"] == []
    assert row["exit_points"] == [[1., 0., 0.]]
    assert row["exit_observations"] == [0]
    assert row["edges"] == []
