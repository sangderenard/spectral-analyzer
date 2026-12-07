import numpy as np
import pytest

from camera_designer.studio_scattering_segments import (exterior_history_segments,
    BeamIndex, single_scatter_at, single_scatter_along_camera_segment,
    single_scatter_sensor_image, native_single_scatter_sensor_image,
    pack_exterior_history)
from camera_designer.studio_volume_extinction import ExtinctionGrid, ParticipatingMedium


def test_real_native_t5_slice_adds_only_authored_scattering():
    pytest.importorskip('_spectral_kernels')
    from tests.test_studio_native_emitters import fixture
    from camera_designer.studio_native_emitters import native_emissive_sources
    from camera_designer.studio_t5_scene import render_native_t5_sensor

    base = fixture((0., 5., 0.))
    scene = (*base, None, None, (np.array([0., 0., 0.], np.float32),
                                  np.array([2., 3., 3.], np.float32)), None)
    wavelengths = [.45, .55, .65]
    roots = native_emissive_sources(scene, wavelengths, ray_budget=120)
    camera = dict(eye_m=[2., 1., 1.], target_m=[0., 1., 1.],
                  up_m=[0., 1., 0.], fov_degrees=50.,
                  focal_length_m=.05, aperture_radius_m=.001)
    kwargs = dict(camera=camera, sensor_resolution=8, film_response=None,
                  max_bounces=1, exposure_weight=.1, seed=42, timeout_s=30.)
    grid = ExtinctionGrid(np.array([[[.2]]], np.float32),
                          [[0, 0, 0], [2, 3, 3]])
    plain, _ = render_native_t5_sensor(scene, wavelengths, None, roots, **kwargs)
    zero, _ = render_native_t5_sensor(
        scene, wavelengths, None, roots,
        participating_medium=ParticipatingMedium(
            ExtinctionGrid(np.zeros((1, 1, 1), np.float32),
                           [[0, 0, 0], [2, 3, 3]]), .9, 0.),
        scatter_kernel_radius_m=.05, **kwargs)
    dark_scatter, _ = render_native_t5_sensor(
        scene, wavelengths, None, roots,
        participating_medium=ParticipatingMedium(grid, 0., 0.),
        scatter_kernel_radius_m=.05, **kwargs)
    scattered, receipt, scatter_only = render_native_t5_sensor(
        scene, wavelengths, None, roots,
        participating_medium=ParticipatingMedium(grid, .9, 0.),
        scatter_kernel_radius_m=.05, return_scatter=True, **kwargs)
    np.testing.assert_array_equal(zero, plain)
    assert scatter_only.shape == scattered.shape
    assert np.max(scatter_only) > 0
    np.testing.assert_allclose(scattered - scatter_only, dark_scatter, atol=1e-6)
    assert np.max(plain - dark_scatter) > 0
    assert np.all(dark_scatter <= plain + 1e-7)
    assert np.max(scattered - dark_scatter) > 0
    assert receipt['single_scatter']['light_segments'] > 0
    assert receipt['single_scatter']['camera_segments'] > 0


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
    lg, lb, cg, cb, sensor = pack_exterior_history(records, medium, 3)
    assert lg.shape == (1, 6) and cg.shape == (1, 6)
    assert lb[0, 0] == 2 and cb[0, 0] == 3
    np.testing.assert_allclose(sensor, [[.1, -.1]])
    records['dir'][1] = [0, 2, 0]
    with pytest.raises(ValueError, match='unit ray'):
        exterior_history_segments(records, medium)


def test_single_scatter_uses_traced_beam_energy_optical_depth_and_phase():
    grid = ExtinctionGrid([[[.2]]], [[-1, -1, -1], [1, 1, 1]])
    medium = ParticipatingMedium(grid, .75, 0.)
    beam = dict(start_m=[-.5, 0, 0], end_m=[.5, 0, 0],
                amplitude=[2+0j, 0j, 0j], side=0)
    radius = .1
    actual = single_scatter_at([0, 0, 0], [0, 1, 0], [beam], medium,
                               kernel_radius_m=radius)
    expected = (2 * (2*radius) * 3/(4*np.pi*radius**3)
                * np.exp(-.2*.5) * .2*.75 / (4*np.pi))
    assert actual == pytest.approx([expected, 0, 0], rel=1e-6)
    assert single_scatter_at([0, .2, 0], [0, 1, 0], [beam], medium,
                             kernel_radius_m=radius).sum() == 0
    assert single_scatter_at([0, 0, 0], [0, 1, 0], [beam],
                             ParticipatingMedium(grid, 0, 0), kernel_radius_m=radius).sum() == 0
    beam['amplitude'][0] *= 3
    assert single_scatter_at([0, 0, 0], [0, 1, 0], [beam], medium,
                             kernel_radius_m=radius)[0] == pytest.approx(3*expected)
    indexed = BeamIndex([beam], radius)
    for point in ([0, 0, 0], [.48, .05, 0], [.2, .2, 0]):
        np.testing.assert_allclose(single_scatter_at(point, [0, 1, 0], indexed,
            medium, kernel_radius_m=radius), single_scatter_at(point, [0, 1, 0],
            [beam], medium, kernel_radius_m=radius))
    forward = ParticipatingMedium(grid, .75, .6)
    assert single_scatter_at([0, 0, 0], [1, 0, 0], [beam], forward,
                             kernel_radius_m=radius)[0] > single_scatter_at(
                                 [0, 0, 0], [-1, 0, 0], [beam], forward,
                                 kernel_radius_m=radius)[0]


def test_traced_camera_path_integrates_only_its_visible_air_segment():
    grid = ExtinctionGrid([[[.2]]], [[-1, -1, -1], [1, 1, 1]])
    medium = ParticipatingMedium(grid, .75, 0)
    beam = dict(start_m=[-.5, 0, 0], end_m=[.5, 0, 0],
                amplitude=[2+0j, 0j, 0j], side=0)
    camera = dict(start_m=[0, -.5, 0], end_m=[0, .5, 0],
                  amplitude=[1+0j, 0j, 0j], side=1)
    value = single_scatter_along_camera_segment(camera, [beam], medium,
                                                kernel_radius_m=.1)
    assert value[0] > 0 and value[1:].sum() == 0
    camera['amplitude'][0] *= 2
    np.testing.assert_allclose(single_scatter_along_camera_segment(
        camera, [beam], medium, kernel_radius_m=.1), value*2)
    camera['start_m'][2] = camera['end_m'][2] = .2
    assert single_scatter_along_camera_segment(camera, [beam], medium,
                                               kernel_radius_m=.1).sum() == 0
    with pytest.raises(ValueError, match='positive metres'):
        single_scatter_along_camera_segment(camera, [beam], medium,
                                            kernel_radius_m=0)


def test_single_scatter_sensor_uses_t5_pixel_tent_and_film_response():
    medium = ParticipatingMedium(ExtinctionGrid([[[.2]]],
        [[-1, -1, -1], [1, 1, 1]]), .75, 0)
    beam = dict(start_m=[-.5, 0, 0], end_m=[.5, 0, 0],
                amplitude=[2+0j, 0j, 0j], side=0)
    camera = dict(start_m=[0, -.5, 0], end_m=[0, .5, 0],
                  amplitude=[1+0j, 0j, 0j], side=1,
                  sensor_origin_y=0., sensor_origin_z=0.)
    weights = [[.25, .5, .75], [0, 1, 0], [0, 0, 1]]
    image = single_scatter_sensor_image([camera], [beam], medium, weights,
        resolution=5, sensor_half_width_m=.5, sensor_half_height_m=.5,
        kernel_radius_m=.1)
    assert image.shape == (5, 5, 3)
    assert np.count_nonzero(image) == 3
    np.testing.assert_allclose(image[2, 2]/image[2, 2, 0], [1, 2, 3])
    assert single_scatter_sensor_image([camera], [beam],
        ParticipatingMedium(medium.extinction, 0, 0), weights,
        resolution=5, sensor_half_width_m=.5, sensor_half_height_m=.5,
        kernel_radius_m=.1).sum() == 0


def test_compiled_scattering_matches_reference_across_grid_cells():
    pytest.importorskip('_spectral_kernels')
    medium = ParticipatingMedium(ExtinctionGrid([[[.1, .3]]],
        [[-1, -1, -1], [1, 1, 1]]), .6, .4)
    beams = [dict(start_m=[-.5, .01, 0], end_m=[.5, .01, 0],
                  amplitude=[2+0j, 0j, 0j], side=0),
             dict(start_m=[-.3, -.1, .15], end_m=[.7, .1, .15],
                  amplitude=[0j, 3+0j, 0j], side=0)]
    cameras = [dict(start_m=[0, -.5, 0], end_m=[0, .5, 0],
                    amplitude=[1+0j, 1+0j, 0j], side=1,
                    sensor_origin_y=0., sensor_origin_z=0.),
               dict(start_m=[.2, -.5, .15], end_m=[.2, .5, .15],
                    amplitude=[1+0j, 1+0j, 0j], side=1,
                    sensor_origin_y=.1, sensor_origin_z=.1)]
    film = np.eye(3)
    kwargs = dict(resolution=5, sensor_half_width_m=.5,
                  sensor_half_height_m=.5, kernel_radius_m=.1)
    reference = single_scatter_sensor_image(cameras, beams, medium, film, **kwargs)
    compiled = native_single_scatter_sensor_image(cameras, beams, medium, film, **kwargs)
    np.testing.assert_allclose(compiled, reference, rtol=2e-6, atol=2e-7)
