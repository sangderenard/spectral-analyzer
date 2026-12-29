"""Real native source-component tests; CPU only, no service or GPU."""
import numpy as np
import pytest
pytest.importorskip('_spectral_kernels')
from camera_designer.studio_native_emitters import native_emissive_sources, area_nee_records, reweight_native_sources, install_timed_light_frame, timed_light_buffers
from ray_tracer_bridge import per_tri_spectral_to_mat_buf
from mat_flags import MAT_FLAG_EMISSIVE


def fixture(emission=(1.,2.,3.)):
    triangles=np.array([[[0,0,0],[0,1,0],[0,0,1]],[[1,0,0],[1,3,0],[1,0,3]]],float)
    frequencies=299792458./np.array([450e-9,550e-9,650e-9])
    zeros=np.zeros((2,3))
    mids,materials,_=per_tri_spectral_to_mat_buf(zeros,zeros,zeros,frequencies,
        emission_bands=np.tile(emission,(2,1)))
    geom=np.zeros((2,16),np.float32);geom[:,:3]=triangles[:,0]
    geom[:,4:7]=triangles[:,1]-triangles[:,0];geom[:,8:11]=triangles[:,2]-triangles[:,0]
    geom[:,12]=1;geom[:,15]=np.array([MAT_FLAG_EMISSIVE]*2,np.uint32).view(np.float32)
    shade=np.zeros((2,16),np.float32);shade[:,14]=mids.astype(np.uint32).view(np.float32)
    return (geom,shade,materials,triangles)


@pytest.mark.parametrize('emission',[(1,2,3),(0,2,0)])
def test_native_roots_keep_unequal_triangle_power_and_frequencies(emission):
    scene=fixture(emission);rows=native_emissive_sources(scene,[.45,.55,.65],ray_budget=600)
    assert len(np.unique(rows[:,:3],axis=0))==len(rows)
    np.testing.assert_allclose(np.linalg.norm(rows[:,4:7],axis=1),1,atol=2e-7)
    assert np.all(rows[:,4]>0)
    for tri,area in [(0,.5),(1,4.5)]:
        for band,wl in enumerate([450,550,650]):
            sel=(rows[:,7]==tri+1)&np.isclose(rows[:,8],299792458./(wl*1e-9))
            assert rows[sel,10].sum()==pytest.approx(area*emission[band],rel=3e-6,abs=1e-8)
    camera=area_nee_records(rows,*scene[:4])
    for tri,area in [(0,.5),(1,4.5)]:
        sel=rows[:,7]==tri+1
        np.testing.assert_allclose(camera[sel,4:7],np.tile(emission[::-1],(sel.sum(),1)))
        assert camera[sel,10].sum()==pytest.approx(area,rel=2e-6)
        np.testing.assert_array_equal(camera[sel][:,[3,7,11]],np.tile([1,0,0],(sel.sum(),1)))


def test_dark_geometry_has_no_invented_source():
    assert native_emissive_sources(fixture((0,0,0)),[.45,.55,.65]).shape==(0,12)


def test_replayed_native_roots_clear_their_emitting_faces():
    import time
    import _spectral_kernels as native
    from bdpt_records import BDPT_VERTEX_RECORD_DTYPE
    from camera_designer.studio_native_emitters import native_replay_origins

    scene = fixture((1., 1., 1.))
    roots = native_emissive_sources(scene, [.45, .55, .65], ray_budget=60)
    frequencies = 299792458. / (np.array([.45, .55, .65]) * 1e-6)
    lane = np.argmin(abs(roots[:, 8, None] - frequencies[None, :]), axis=1)
    amplitudes = np.zeros((len(roots), 3), np.complex128)
    amplitudes[np.arange(len(roots)), lane] = np.sqrt(roots[:, 10])
    shade = np.ascontiguousarray(scene[1][:, 14]).view(np.uint32).astype(np.int32)
    tracer = native.RayTracer(
        len(scene[3]), scene[3].reshape(-1, 9), scene[0][:, 12:15],
        shade, scene[2], len(scene[2]) // 32, frequencies,
        299792458., np.zeros(3),
    )
    try:
        tracer.set_tri_ior(0, len(scene[3]), int(native.MAT_FLAG_EMISSIVE))
        tracer.submit_rays(native_replay_origins(roots),
                           roots[:, 4:7].astype(np.float64), amplitudes,
                           max_bounces=1, min_amplitude=1e-12,
                           max_children=1, seed=42)
        deadline = time.monotonic() + 10.
        while tracer.in_flight_count() and time.monotonic() < deadline:
            time.sleep(.001)
        assert not tracer.in_flight_count()
        vertices = np.asarray(tracer.drain_bdpt_vertices(1000))
        hits = np.frombuffer(vertices.tobytes(), dtype=BDPT_VERTEX_RECORD_DTYPE)
        assert len(hits) > 0
        source_tri = roots[hits['subpath_id'] - 1, 7].astype(int) - 1
        assert np.all(hits['tri_id'] != source_tri)
    finally:
        tracer.stop_pipeline()


def test_t5_replay_uses_linear_root_beta_and_native_launch_point(monkeypatch):
    from camera_designer import studio_t5_scene

    root = np.zeros((1, 12), np.float32)
    root[0, 4] = 1.
    root[0, 8] = 299792458. / 650e-9
    root[0, 10] = 1e-8
    captured = {}

    class Tracer:
        def set_force_cpu_t5(self, value):
            assert value is True

        def ensure_pipeline(self, **kwargs):
            pass

        def submit_rays(self, origins, directions, amplitudes, **kwargs):
            captured['origins'] = origins
            captured['amplitudes'] = amplitudes

        def submit_sensor_sweep(self, **kwargs):
            return 3

        def in_flight_count(self):
            return 0

        def signal_flash_dispatched(self):
            pass

        def signal_sensor_dispatched(self):
            pass

        def join_t5(self):
            pass

        def get_bdpt_latch_state(self):
            return {'t5_fired': 1}

        def get_bdpt_overflow(self):
            return {'connections': 17}

        def get_sensor_image_linear(self):
            return np.zeros((1, 1, 3), np.float32)

        def stop_pipeline(self):
            pass

    monkeypatch.setattr(studio_t5_scene, 'create_native_t5_tracer',
                        lambda *args, **kwargs: Tracer())
    _, receipt = studio_t5_scene.render_native_t5_sensor(
        (), [.65, .55, .45], None, root,
        camera={}, sensor_resolution=1, film_response={}, max_bounces=1,
        exposure_weight=1., seed=42)
    assert receipt['emitter_roots'] == 1 and receipt['t5_fired'] == 1
    assert receipt['overflow'] == {'connections': 17}
    np.testing.assert_allclose(captured['origins'][0], [2e-7, 0., 0.], atol=1e-15)
    np.testing.assert_allclose(captured['amplitudes'][0], [root[0, 10], 0., 0.], atol=0.)


@pytest.fixture
def shutter_scene():
    wavelengths = [.45, .55, .65]
    bounds = (np.array([-.1, -1., -1.]), np.array([3., 3., 3.]))
    scene = (*fixture((0., 5., 0.)), (), {}, bounds, ())
    roots = native_emissive_sources(scene, wavelengths, ray_budget=120)
    cameras = [dict(eye_m=[2., y, 1.], target_m=[0., y, 1.],
                    fov_degrees=50., aperture_radius_m=.001) for y in (1., 1.4)]
    settings = dict(sensor_resolution=8, film_response=None, max_bounces=1,
                    exposure_weight=.1, seed=42)
    return scene, wavelengths, roots, cameras, settings


def test_host_ticks_each_native_shutter_slice_to_its_own_film(shutter_scene):
    from contextlib import ExitStack, closing

    from camera_designer.studio_t5_scene import begin_native_t5_sensor, render_native_t5_sensor

    scene, wavelengths, roots, cameras, settings = shutter_scene
    references = [render_native_t5_sensor(scene, wavelengths, None, roots, camera=camera, **settings)
                  for camera in cameras]
    assert not np.array_equal(references[0][0], references[1][0])
    with ExitStack() as stack:
        exposures = [stack.enter_context(closing(begin_native_t5_sensor(
            scene, wavelengths, None, roots, camera=camera, **settings))) for camera in cameras]
        for exposure in exposures:
            assert next(exposure) == ((1, 2, 3, 4), 0)
        ready = set()
        completed = [set() for _ in exposures]
        for tick in range(100):
            stage = 1 + tick % 4
            for index, exposure in enumerate(exposures):
                if index not in ready:
                    eligible, work = exposure.send(stage)
                    if work:
                        completed[index].add(stage)
                    if eligible == (5,):
                        ready.add(index)
            if len(ready) == len(exposures):
                break
        assert len(ready) == len(exposures)
        for exposure, stages, (expected_image, expected_receipt) in zip(exposures, completed, references):
            assert {1, 2, 3} <= stages
            with pytest.raises(StopIteration) as finished:
                exposure.send(5)
            image, receipt = finished.value.value
            assert image.sum() > 0
            np.testing.assert_allclose(image, expected_image, rtol=1e-6, atol=0.)
            assert receipt == expected_receipt


@pytest.mark.parametrize('action', ['cancel_transport', 'cancel_t5', 'close_t5'])
def test_interrupted_native_shutter(monkeypatch, shutter_scene, action):
    from contextlib import closing
    from unittest.mock import Mock, call

    from camera_designer import studio_t5_scene

    scene, wavelengths, roots, cameras, settings = shutter_scene
    create = studio_t5_scene.create_native_t5_tracer
    tracers = []

    def record_tracer(*args, **kwargs):
        tracer = Mock(wraps=create(*args, **kwargs))
        tracers.append(tracer)
        return tracer

    monkeypatch.setattr(studio_t5_scene, 'create_native_t5_tracer', record_tracer)

    def begin():
        return studio_t5_scene.begin_native_t5_sensor(
            scene, wavelengths, None, roots, camera=cameras[0],
            cancel_requested=lambda: cancelled, **settings)

    def advance_to_t5(exposure):
        for tick in range(100):
            eligible, _ = exposure.send(1 + tick % 4)
            if eligible == (5,):
                return
        pytest.fail('transport did not reach T5 within 100 ticks')

    cancelled = False
    with closing(begin()) as exposure:
        assert next(exposure) == ((1, 2, 3, 4), 0)
        if action != 'cancel_transport':
            advance_to_t5(exposure)
        tracer = tracers[0]
        steps = tracer.step_pipeline_stage.call_count
        tracer.stop_pipeline.assert_not_called()
        if action == 'close_t5':
            exposure.close()
        else:
            cancelled = True
            with pytest.raises(InterruptedError):
                exposure.send(1 if action == 'cancel_transport' else 5)
        tracer.stop_pipeline.assert_called_once_with()

    assert tracer.step_pipeline_stage.call_count == steps
    assert call(5) not in tracer.step_pipeline_stage.call_args_list
    tracer.stop_pipeline.assert_called_once_with()

    cancelled = False
    with closing(begin()) as fresh:
        assert next(fresh) == ((1, 2, 3, 4), 0)
        advance_to_t5(fresh)
        with pytest.raises(StopIteration) as finished:
            fresh.send(5)
        image, receipt = finished.value.value
        assert image.sum() > 0 and receipt['t5_fired'] >= 1
    tracers[1].stop_pipeline.assert_called_once_with()


def test_slice_light_change_keeps_native_roots_and_reweights_each_band_once():
    scene=fixture((1.,2.,3.))
    roots=native_emissive_sources(scene,[.45,.55,.65],ray_budget=120)
    current=fixture((0.,1.,6.))[2]
    changed=reweight_native_sources(roots,scene[1],scene[2],current)
    np.testing.assert_array_equal(changed[:,:10],roots[:,:10])
    np.testing.assert_array_equal(changed[:,11],roots[:,11])
    np.testing.assert_array_equal(roots[:,10],native_emissive_sources(scene,[.45,.55,.65],ray_budget=120)[:,10])
    for tri,area in ((0,.5),(1,4.5)):
        for band,wl in enumerate((450,550,650)):
            selected=(changed[:,7]==tri+1)&np.isclose(changed[:,8],299792458./(wl*1e-9))
            assert changed[selected,10].sum()==pytest.approx(area*(0.,1.,6.)[band],rel=3e-6,abs=1e-8)
    camera=area_nee_records(changed,scene[0],scene[1],current,scene[3])
    np.testing.assert_allclose(camera[:,4:7],np.tile((6.,1.,0.),(len(camera),1)))


def test_slice_cannot_turn_on_unprepared_spectral_band():
    scene=fixture((0.,2.,0.))
    roots=native_emissive_sources(scene,[.45,.55,.65],ray_budget=60)
    with pytest.raises(ValueError,match='unprepared emitting band'):
        reweight_native_sources(roots,scene[1],scene[2],fixture((1.,2.,0.))[2])


def test_camera_and_slice_refuse_a_nearest_but_wrong_wavelength():
    scene=fixture((1.,2.,3.))
    roots=native_emissive_sources(scene,[.45,.55,.65],ray_budget=60)
    wrong_roots=roots.copy()
    wrong_roots[0,8]*=1.05
    with pytest.raises(ValueError,match='wavelength does not match'):
        reweight_native_sources(wrong_roots,scene[1],scene[2],scene[2])
    wrong_materials=scene[2].copy().reshape(-1,32,12)
    red=np.argmin(abs(wrong_materials[0,:,0]-299792458./650e-9))
    wrong_materials[0,red,0]*=1.05
    with pytest.raises(ValueError,match='lacks the requested wavelength'):
        area_nee_records(roots,scene[0],scene[1],wrong_materials.reshape(-1,12),scene[3])


def test_timed_geometry_slice_moves_prepared_roots_without_changing_exposure_energy():
    scene=fixture((1.,2.,3.))
    roots=native_emissive_sources(scene,[.45,.55,.65],ray_budget=120)
    baseline=(*scene,None,None,None,roots)
    moved_geom=scene[0].copy()
    moved_geom[:,:3]+=[.25,-.5,.75]
    moved_triangles=scene[3]+[.25,-.5,.75]
    current=(moved_geom,scene[1],scene[2],moved_triangles)
    _,_,moved=timed_light_buffers(baseline,current)
    np.testing.assert_allclose(moved[:,:3]-roots[:,:3],
        np.tile([.25,-.5,.75],(len(roots),1)),atol=2e-7)
    np.testing.assert_allclose(moved[:,4:7],roots[:,4:7],atol=2e-7)
    np.testing.assert_array_equal(moved[:,10],roots[:,10])


def test_timed_light_frame_installs_same_sources_for_forward_and_camera_without_sensor_clear(monkeypatch):
    from OpenGL import GL
    scene=fixture((1.,2.,3.))
    roots=native_emissive_sources(scene,[.45,.55,.65],ray_budget=120)
    baseline=(*scene,None,None,None,roots)
    current=(*scene[:2],fixture((0.,1.,6.))[2],*scene[3:])
    uploads=[];bound=[None]
    monkeypatch.setattr(GL,'GL_SHADER_STORAGE_BUFFER',1,raising=False)
    monkeypatch.setattr(GL,'GL_STATIC_DRAW',2,raising=False)
    monkeypatch.setattr(GL,'glFinish',lambda:uploads.append(('finish',)),raising=False)
    monkeypatch.setattr(GL,'glBindBuffer',lambda target,handle:bound.__setitem__(0,handle),raising=False)
    monkeypatch.setattr(GL,'glBufferData',lambda target,size,data,usage:uploads.append((bound[0],np.array(data,copy=True))),raising=False)
    class Sensor:
        _row_off=0
        _nee_source_count=len(roots)
        def set_nee_spectral_sources(self,rows,original_buffer,*,area_scene):
            uploads.append(('camera',rows.copy(),original_buffer,area_nee_records(rows,*area_scene)))
        def clear(self):raise AssertionError('timed interval cleared the exposure')
    field={'ssbo':list(range(100,113)),'n_sources':len(roots),'source_buf':roots.copy()}
    installed=install_timed_light_frame(field,Sensor(),baseline,current)
    assert [entry[0] for entry in uploads]==['finish',109,110,105,'camera']
    np.testing.assert_array_equal(field['source_buf'],installed)
    np.testing.assert_array_equal(uploads[-1][1],installed)
    assert uploads[-1][2]==105


def test_real_studio_scene_prepares_dark_light_for_later_timed_emission():
    from camera_designer.studio_photo_geometry import prepare_photo_geometry
    subject=np.array([[[0,0,.18],[.01,0,.18],[0,.01,.18]]],np.float32)
    subject_pbr=np.zeros((1,16),np.float32);subject_pbr[0,:3]=.5;subject_pbr[0,6:8]=[1.5,1]
    fixture_pbr=np.zeros(16,np.float32);fixture_pbr[3]=fixture_pbr[7]=1
    fixture={"vertices":[-.1,-.1,.2,.1,-.1,.2,0,.1,.2],"material_ids":[0],
             "pbr":fixture_pbr.tolist(),"emissive_material_ids":[0]}
    config={"transport":"fixed:3","sphere_coverage":"mesh","fixtures":fixture,
            "camera":{"eye_m":[0,0,.07],"target_m":[0,0,.18],"fov_degrees":18,
                      "aperture_radius_m":.002,"focus_distance_m":.11}}
    prepared=fixture_pbr.copy();prepared[8:11]=1
    baseline,_,_,_=prepare_photo_geometry({**config,"fixtures":{**fixture,"pbr":prepared.tolist()}},
        subject,np.array([0],np.int32),subject_pbr)
    actual=fixture_pbr.copy()
    current,_,_,_=prepare_photo_geometry({**config,"fixtures":{**fixture,"pbr":actual.tolist()}},
        subject,np.array([0],np.int32),subject_pbr,prepare_sources=False)
    assert len(baseline[7])>0
    assert np.array_equal(baseline[0][:,:15],current[0][:,:15])
    _,mapped,weighted=timed_light_buffers(baseline,current)
    assert mapped.shape==baseline[2].shape
    assert np.count_nonzero(weighted[:,10])==0
    actual[8:11]=[0,2,0]
    lit,_,_,_=prepare_photo_geometry({**config,"fixtures":{**fixture,"pbr":actual.tolist()}},
        subject,np.array([0],np.int32),subject_pbr,prepare_sources=False)
    assert np.count_nonzero(timed_light_buffers(baseline,lit)[2][:,10])>0
    displaced={**fixture,"vertices":[v+(.01 if i%3==0 else 0.)
                                     for i,v in enumerate(fixture['vertices'])],
               "pbr":actual.tolist()}
    moving,_,_,_=prepare_photo_geometry({**config,"fixtures":displaced},
        subject,np.array([0],np.int32),subject_pbr,prepare_sources=False)
    moved_roots=timed_light_buffers(baseline,moving)[2]
    np.testing.assert_allclose(moved_roots[:,0]-baseline[7][:,0],
                               np.full(len(moved_roots),.01),atol=2e-6)


def test_two_fixture_materials_retain_distinct_native_ownership_across_light_changes():
    from camera_designer.studio_photo_geometry import prepare_photo_geometry
    subject=np.array([[[0,0,.18],[.01,0,.18],[0,.01,.18]]],np.float32)
    subject_pbr=np.zeros((1,16),np.float32);subject_pbr[0,6:8]=[1.5,1]
    fixture_pbr=np.zeros((2,16),np.float32);fixture_pbr[:,3]=fixture_pbr[:,7]=1
    vertices=[-.1,-.1,.2,0,-.1,.2,-.1,0,.2,.01,-.1,.2,.11,-.1,.2,.01,0,.2]
    fixture={"vertices":vertices,"material_ids":[0,1],"pbr":fixture_pbr.ravel().tolist(),
             "emissive_material_ids":[0,1]}
    config={"transport":"fixed:3","sphere_coverage":"mesh","fixtures":fixture}
    baseline_pbr=fixture_pbr.copy();baseline_pbr[0,8:11]=1.01;baseline_pbr[1,8:11]=1.02
    baseline,_,_,_=prepare_photo_geometry({**config,"fixtures":{**fixture,"pbr":baseline_pbr.ravel().tolist()}},
        subject,np.array([0],np.int32),subject_pbr)
    current_pbr=fixture_pbr.copy();current_pbr[1,8:11]=[0,3,0]
    current,_,_,_=prepare_photo_geometry({**config,"fixtures":{**fixture,"pbr":current_pbr.ravel().tolist()}},
        subject,np.array([0],np.int32),subject_pbr,prepare_sources=False)
    _,_,roots=timed_light_buffers(baseline,current)
    active={int(tri):float(roots[roots[:,7]==tri,10].sum()) for tri in np.unique(roots[:,7])}
    assert len(active)==2 and sorted(value>0 for value in active.values())==[False,True]


def test_sensor_interval_weight_preserves_open_exposure_and_requires_sweep_boundary():
    import ast
    import math
    from pathlib import Path
    source=(Path(__file__).resolve().parents[1]/'demo_pluck_gl.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='SensorAccumulator')
    method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='set_exposure_interval_weight')
    namespace={'math':math}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'demo_pluck_gl.py','exec'),namespace)
    sensor=type('Sensor',(),{})()
    sensor._row_off=0;sensor._history_samples=0;sensor._pass=7
    namespace[method.name](sensor,.25)
    assert sensor._exposure_interval_weight==.25 and sensor._pass==7
    assert 'lum *= uExposureIntervalWeight;' in source
    sensor._row_off=16
    with pytest.raises(RuntimeError,match='complete sensor sweep'):
        namespace[method.name](sensor,.5)


def test_named_shop_flash_reuses_prepared_native_roots_at_trigger_gain():
    from camera_designer.studio_photo_geometry import prepare_photo_geometry
    from camera_designer.studio_named_emitters import named_emitter
    definition,_=named_emitter('fluorescent_cool_white')
    subject=np.array([[[0,0,.18],[.01,0,.18],[0,.01,.18]]],np.float32)
    subject_pbr=np.zeros((1,16),np.float32);subject_pbr[0,6:8]=[1.5,1]
    pbr=np.zeros(16,np.float32);pbr[3]=pbr[7]=1
    ref={'material':0,'profile':'fluorescent_cool_white','revision':definition['revision'],
         'gain':1.01,'filter':[1,1,1]}
    fixture={'vertices':[-.1,-.1,.2,.1,-.1,.2,0,.1,.2],'material_ids':[0],
             'pbr':pbr.tolist(),'emitter_profiles':{'version':1,'records':[ref]}}
    config={'transport':'fixed:3','sphere_coverage':'mesh','fixtures':fixture}
    baseline,_,_,_=prepare_photo_geometry(config,subject,np.array([0],np.int32),subject_pbr)
    flash_ref={**ref,'gain':40.0}
    flash,_,_,_=prepare_photo_geometry({**config,'fixtures':{**fixture,
        'emitter_profiles':{'version':1,'records':[flash_ref]}}},
        subject,np.array([0],np.int32),subject_pbr,prepare_sources=False)
    _,_,roots=timed_light_buffers(baseline,flash)
    assert len(roots)==len(baseline[7]) and roots[:,10].sum()>baseline[7][:,10].sum()


def test_native_sample_count_changes_precision_not_total_power():
    scene=fixture()
    sums=[]
    for budget in (60,600):
        rows=native_emissive_sources(scene,[.45,.55,.65],ray_budget=budget)
        sums.append(rows[:,10].sum())
    np.testing.assert_allclose(sums,[30,30],rtol=3e-6)


def test_skinny_triangle_guard_uses_native_coordinate_precision():
    geom,shade,materials,triangles=fixture()
    triangles[0]=[[0,0,0],[.865,.65,.18],[.692001,.520002,.144001]]
    geom[0,:3]=triangles[0,0];geom[0,4:7]=triangles[0,1]-triangles[0,0]
    geom[0,8:11]=triangles[0,2]-triangles[0,0]
    normal=np.cross(triangles[0,1]-triangles[0,0],triangles[0,2]-triangles[0,0])
    geom[0,12:15]=normal/np.linalg.norm(normal)
    scene=(geom,shade,materials,triangles)
    rows=native_emissive_sources(scene,[.45,.55,.65],ray_budget=60)
    camera=area_nee_records(rows,*scene)
    area=np.linalg.norm(normal)/2
    assert camera[rows[:,7]==1,10].sum()==pytest.approx(area,rel=2e-6)


def test_continuous_roots_sample_their_source_inside_the_band_bin():
    # Continuous photons (2026-12-03): each root keeps its band's beta and takes a
    # wavelength from its source's spectrum inside that band's transport bin.
    from camera_designer import studio_parity_scenes as sc
    from camera_designer.studio_photo_geometry import prepare_photo_geometry
    from camera_designer.studio_native_emitters import native_emissive_sources, continuous_root_frequencies
    wavelengths = (.45, .55, .65)
    c = 299792458.
    for name, line in (("prism_line_405", 405.), ("prism_line_633", 633.)):
        cfg, payload, _ = sc.build(name)
        scene = prepare_photo_geometry(cfg, payload["vertices"], payload["material_ids"], payload["pbr"],
                                       prepare_sources=False)[0]
        roots = native_emissive_sources(scene, wavelengths, ray_budget=2048, seed=5)
        sampled, pdf = continuous_root_frequencies(roots, scene, wavelengths, seed=5, return_pdf=True)
        assert np.isfinite(pdf).all() and np.all(pdf > 0.)
        np.testing.assert_array_equal(np.delete(sampled, 8, axis=1), np.delete(roots, 8, axis=1))
        nm = c / sampled[:, 8].astype(float) * 1e9
        assert abs(nm.mean() - line) < 0.05 and np.all(abs(nm - line) < 2.5)
        again = continuous_root_frequencies(roots, scene, wavelengths, seed=5)
        np.testing.assert_array_equal(again, sampled)
    cfg, payload, _ = sc.build("superpose_led")
    scene = prepare_photo_geometry(cfg, payload["vertices"], payload["material_ids"], payload["pbr"],
                                   prepare_sources=False)[0]
    roots = native_emissive_sources(scene, wavelengths, ray_budget=4096, seed=5)
    sampled, pdf = continuous_root_frequencies(roots, scene, wavelengths, seed=5, return_pdf=True)
    assert np.isfinite(pdf).all() and np.all(pdf > 0.)
    centre = c / roots[:, 8].astype(float) * 1e9
    nm = c / sampled[:, 8].astype(float) * 1e9
    for band, (lo, hi) in ((450., (380., 500.)), (550., (500., 600.)), (650., (600., 750.))):
        pick = np.isclose(centre, band, atol=.01)
        assert pick.any() and np.all((nm[pick] >= lo) & (nm[pick] <= hi))
        assert nm[pick].std() > 15.0


def test_reseeded_population_keeps_root_identity_and_moves_the_points():
    from camera_designer.studio_native_emitters import reseeded_population
    scene = fixture((1., 2., 3.))
    roots = native_emissive_sources(scene, [.45, .55, .65], ray_budget=120, seed=42)
    prepared = (*scene, None, None, None, roots)
    settings = {'seed': 42, 'ray_budget': 120}
    first, second = (reseeded_population(prepared, [.45, .55, .65], settings, i) for i in (0, 1))
    for rows in (first, second):
        assert rows.shape == roots.shape
        np.testing.assert_array_equal(rows[:, [7, 8]], roots[:, [7, 8]])     # triangle and band identity
        np.testing.assert_allclose(rows[:, 10], roots[:, 10], rtol=1e-6)     # beta = area / count
        assert not np.array_equal(rows[:, :3], roots[:, :3])                 # new points
    assert not np.array_equal(first[:, :3], second[:, :3])
    # a slice reweights the reseeded points exactly as it would the prepared ones
    current = (*scene[:2], fixture((0., 1., 6.))[2], *scene[3:])
    _, _, slice_roots = timed_light_buffers(prepared, current, first)
    np.testing.assert_array_equal(slice_roots[:, :10], first[:, :10])
    np.testing.assert_array_equal(slice_roots[:, 10], reweight_native_sources(first, scene[1], scene[2], current[2])[:, 10])
    with pytest.raises(ValueError, match='root count'):
        timed_light_buffers(prepared, current, first[:-3])


def test_timed_light_frame_refuses_the_point_source_nee(monkeypatch):
    from OpenGL import GL
    scene = fixture((1., 2., 3.))
    roots = native_emissive_sources(scene, [.45, .55, .65], ray_budget=120)
    baseline = (*scene, None, None, None, roots)
    for name, value in (('GL_SHADER_STORAGE_BUFFER', 1), ('GL_STATIC_DRAW', 2)):
        monkeypatch.setattr(GL, name, value, raising=False)
    for name in ('glFinish', 'glBindBuffer', 'glBufferData'):
        monkeypatch.setattr(GL, name, lambda *args: None, raising=False)
    class PointSensor:
        _row_off = 0
        _nee_source_count = len(roots)
        def set_nee_spectral_sources(self, rows, original_buffer, *, area_scene):
            self._nee_area_sources = False
    field = {'ssbo': list(range(100, 113)), 'n_sources': len(roots), 'source_buf': roots.copy()}
    with pytest.raises(ValueError, match='area NEE only'):
        install_timed_light_frame(field, PointSensor(), baseline, baseline)
