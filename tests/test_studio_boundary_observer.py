"""Passive shell crossings preserve native segment identity without affecting transport."""
import numpy as np
import pytest

from camera_designer.studio_boundary_observer import PassiveSphereObserver, object_boundary


def _records(start, end, *, kind=0, direction=None):
    return {
        "kind": np.array([kind], np.uint8),
        "tag": np.array([37], np.uint64),
        "path_id": np.array([91], np.uint64),
        "parent_path_id": np.array([73], np.uint64),
        "src_id": np.array([2], np.int32),
        "bounce": np.array([3], np.int32),
        "seg_start": np.array([start], np.float32),
        "pos": np.array([end], np.float32),
        "dir": np.array([direction if direction is not None else np.subtract(end, start)], np.float32),
        "segment_medium_mat_idx": np.array([-1], np.int32),
    }


def test_passive_sphere_observes_entry_exit_without_changing_segment():
    native = _records([-2, 0, 0], [2, 0, 0])
    before = {key: value.copy() for key, value in native.items()}
    observer = PassiveSphereObserver({"kind": "passive-sphere-observer-v1",
                                      "center_m": [0, 0, 0], "radius_m": 1.})
    crossing = observer.crossings(native, 10)
    assert crossing["record_index"].tolist() == [10, 10]
    assert crossing["tag"].tolist() == [37, 37]
    assert crossing["path_id"].tolist() == [91, 91]
    assert crossing["parent_path_id"].tolist() == [73, 73]
    assert crossing["orientation"].tolist() == [-1, 1]
    np.testing.assert_allclose(crossing["point_m"], [[-1, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(crossing["distance_from_seg_start_m"], [1, 3])
    for key, value in before.items():
        np.testing.assert_array_equal(native[key], value)


def test_unbounded_native_miss_exits_and_tangent_is_not_counted():
    observer = PassiveSphereObserver({"kind": "passive-sphere-observer-v1",
                                      "center_m": [0, 0, 0], "radius_m": 1.})
    miss = _records([0, 0, 0], [0, 0, 0], kind=2, direction=[0, 0, 1])
    crossing = observer.crossings(miss)
    assert crossing["orientation"].tolist() == [1]
    np.testing.assert_allclose(crossing["point_m"], [[0, 0, 1]])
    tangent = _records([-2, 1, 0], [2, 1, 0])
    assert len(observer.crossings(tangent)["record_index"]) == 0


def test_wave_field_line_is_not_treated_as_a_ray_through_the_shell():
    observer = PassiveSphereObserver({"kind": "passive-sphere-observer-v1",
                                      "center_m": [0, 0, 0], "radius_m": 1.})
    with pytest.raises(ValueError, match="T4 field crosses"):
        observer.crossings(_records([-2, 0, 0], [2, 0, 0], kind=3))
    assert len(observer.crossings(_records([-.5, 0, 0], [.5, 0, 0], kind=3))["record_index"]) == 0


def test_object_boundary_encloses_rotated_saved_mesh():
    mesh = np.array([[[1, 0, 0], [0, 2, 0], [0, 0, 1]]], np.float32)
    rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    boundary = object_boundary(mesh, scale_m=.01, center_m=[1, 2, 3],
                               rotation=rotation)
    assert boundary["radius_m"] == pytest.approx(.0203)
    assert boundary["padding_m"] > 2e-4
    assert boundary["center_m"] == [1., 2., 3.]
    assert boundary["object_rotation"] == rotation
