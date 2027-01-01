"""Saved Studio geometry enters the existing spectral GPU scene and material ABI."""

import numpy as np

from camera_designer.scene_builder import append_saved_studio_mesh_to_gpu_scene
from mat_flags import MAT_FLAG_TRANSMISSIVE


def test_saved_mesh_keeps_distinct_optical_and_opaque_materials():
    scene = (
        np.zeros((0, 16), np.float32), np.zeros((0, 16), np.float32),
        np.zeros((0, 12), np.float32), np.zeros((0, 3, 3), np.float32),
        np.zeros((0, 8), np.float32), {},
        (np.array([-.1, -.1, -.1], np.float32),
         np.array([.1, .1, .1], np.float32)),
        np.zeros((0, 12), np.float32),
    )
    vertices = np.array([
        [[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
        [[-1, -1, 1], [1, -1, 1], [0, 1, 1]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],  # tessellated pole cap
    ], np.float32)
    pbr = np.zeros((2, 16), np.float32)
    pbr[:, 0:3] = .8
    pbr[:, 6] = 1.52
    pbr[0, 3], pbr[0, 5], pbr[0, 7] = .05, 1.0, 0.0
    pbr[1, 3], pbr[1, 5], pbr[1, 7] = .8, 0.0, 1.0

    geom, shade, mat_buf, tris, *_ = append_saved_studio_mesh_to_gpu_scene(
        scene, vertices, np.array([0, 1, 0]), pbr,
        scale_m=.025, center_m=(0, 0, .18), wavelengths_um=[.5875618],
    )

    assert len(tris) == len(geom) == len(shade) == 2
    np.testing.assert_allclose(tris[0, 0], [-.025, -.025, .18])
    np.testing.assert_allclose(shade[:, 3], [1.52, 1.52], rtol=1e-6)
    np.testing.assert_allclose(shade[:, 7], [0.0, 1.0])
    assert geom[0, 15:16].view(np.uint32)[0] & MAT_FLAG_TRANSMISSIVE
    assert not (geom[1, 15:16].view(np.uint32)[0] & MAT_FLAG_TRANSMISSIVE)
    assert shade[0, 14:15].view(np.uint32)[0] != shade[1, 14:15].view(np.uint32)[0]
    assert len(mat_buf) >= 2 * 32  # fixed-stride spectral rows remain present
    rotated = append_saved_studio_mesh_to_gpu_scene(
        scene, vertices, np.array([0, 1, 0]), pbr,
        scale_m=.025, center_m=(0, 0, .18), wavelengths_um=[.5875618],
        rotation=[[0,-1,0],[1,0,0],[0,0,1]])
    np.testing.assert_allclose(rotated[3][0, 0], [.025, -.025, .18], atol=1e-7)
    np.testing.assert_array_equal(rotated[1][:, 3], shade[:, 3])

def test_packed_volume_preserves_submicron_faces_and_rejects_holes():
    from camera_designer.volume_march_native import placed_volume_bodies
    import pytest
    scene = (np.zeros((0,16),np.float32),np.zeros((0,16),np.float32),
             np.zeros((0,12),np.float32),np.zeros((0,3,3),np.float32),
             np.zeros((0,8),np.float32),{},(np.full(3,-.1),np.full(3,.1)),
             np.zeros((0,12),np.float32))
    v = np.vstack([np.zeros(3),np.eye(3)])*2.5e-7
    faces = v[[[0,2,1],[0,1,3],[0,3,2],[1,2,3]]]
    mesh = np.concatenate([faces,faces[0:1],np.zeros((1,3,3))])
    body = dict(part="micro",start=0,count=4,medium=dict(glass="FUSED-SILICA"))
    pbr = np.zeros((1,16),np.float32)
    pbr[0,3],pbr[0,5] = .25,1.46
    def pack():
        return append_saved_studio_mesh_to_gpu_scene(
            scene,mesh,np.zeros(len(mesh),int),pbr,scale_m=1.,center_m=[0.,0.,0.],
            volume_bodies=[body],return_index_map=True)
    packed,kept = pack()
    np.testing.assert_array_equal(kept,np.arange(4))
    np.testing.assert_allclose(np.linalg.norm(packed[0][:,12:15],axis=1),1.)
    placed_volume_bodies(dict(volume_bodies=[body]),kept,0,packed[3])
    mesh[0] = 0.
    broken,kept = pack()
    with pytest.raises(ValueError,match="not closed"):
        placed_volume_bodies(dict(volume_bodies=[body]),kept,0,broken[3])
