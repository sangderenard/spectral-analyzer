import numpy as np
import pytest

from camera_designer.studio_scattering_segments import exterior_history_segments
from camera_designer.studio_volume_extinction import ExtinctionGrid, ParticipatingMedium


def test_native_history_clips_surface_miss_and_excludes_glass():
    medium = ParticipatingMedium(ExtinctionGrid([[[.2]]], [[0, 0, 0], [1, 1, 1]]), .7, .4)
    records = dict(kind=np.array([0, 2, 0], np.uint8),
                   seg_start=np.array([[-1, .5, .5], [.5, .5, .5], [0, .5, .5]]),
                   pos=np.array([[.4, .5, .5], [.5, .5, .5], [1, .5, .5]]),
                   dir=np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]]),
                   segment_medium_mat_idx=np.array([-1, -1, 4], np.int32),
                   amp_re=np.array([[2., 0, 0], [3., 0, 0], [9., 0, 0]]),
                   amp_im=np.zeros((3, 3)), color_flag=np.array([0, 1, 0], np.uint8),
                   sensor_origin_y=np.array([0, .1, 0]),
                   sensor_origin_z=np.array([0, -.1, 0]))
    pieces = exterior_history_segments(records, medium)
    assert len(pieces) == 2
    assert pieces[0]['start_m'] == pytest.approx([0, .5, .5])
    assert pieces[0]['end_m'] == pytest.approx([.4, .5, .5])
    assert pieces[0]['amplitude'][0] == 2+0j
    assert pieces[0]['amplitude_at'] == 'hit'
    assert pieces[1]['start_m'] == pytest.approx([.5, .5, .5])
    assert pieces[1]['end_m'] == pytest.approx([.5, 1, .5])
    assert pieces[1]['side'] == 1
    assert pieces[1]['sensor_origin_y'] == pytest.approx(.1)
    records['dir'][1] = [0, 2, 0]
    with pytest.raises(ValueError, match='unit ray'):
        exterior_history_segments(records, medium)
