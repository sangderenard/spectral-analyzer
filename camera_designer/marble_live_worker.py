"""Persistent rolling sensor view on the existing Spectral scene and tracer."""
import json
import time


def _ray_batch_size(live):
    # Total primary forward rays per sweep, not rays per source or the
    # renderer's smaller dispatch chunk. Bound queued work for interactive
    # use; this does not guarantee a frame rate for expensive scenes.
    value = live.get("ray_batch_size", 8192)
    if type(value) is not int or not 128 <= value <= 65536:
        raise ValueError("live ray_batch_size must be an integer between 128 and 65536")
    return value


def _scheduler_control(control, generation, state):
    """Server-authored cooperative scheduling, independent of camera edits."""
    if not control or 'scheduler_generation' not in control:
        return generation, state
    next_generation=control['scheduler_generation']
    next_state=control.get('scheduler_state')
    if type(next_generation) is not int or next_generation<0 or next_state not in ('paused','running'):
        raise ValueError('invalid live scheduler command')
    if next_generation<=generation:return generation,state
    return next_generation,next_state


def run_live_sensor(accumulator, renderer, field, output, digest, config,
                    preparation, snapshot, atomic_json, *, max_epochs=None,
                    update_camera_geometry=None, dynamic_scene_reader=None, refresh_sources=None,
                    rebake_photons=None, native_scattering=None):
    live = config["live"]
    from camera_designer.studio_forward_field import ForwardFieldPublisher, validate_receive_light_field
    field_publisher = ForwardFieldPublisher(output, digest) if validate_receive_light_field(config) else None
    field_sweep = 0
    population_index = 0
    from camera_designer.studio_native_emitters import sampling_settings
    source_settings=sampling_settings(config)
    ray_batch_size = _ray_batch_size(live)
    from OpenGL.GL import glFinish
    if field.get('forward_response_owner') is not None:
        from camera_designer.studio_response_factory import admit_response_history_change
        admit_response_history_change(accumulator,field,live['history_samples'],live.get('checkpoint',False))
    accumulator.set_history(live["history_samples"], checkpoint=live.get("checkpoint", False))
    accumulator._aspect = live["aspect"]
    camera = config.get("camera")
    if native_scattering is not None:
        native_scattering.request(camera)
    started = time.monotonic()
    last_control = last_snapshot = started - 1
    epoch = 0
    rays = sensor_sites = 0
    sweep_rays = 0
    photon_pass = None
    revision = 0
    pending_control = None
    scheduler_generation=-1
    scheduler_state='running'
    retained_pause=False
    pause_ack=None
    expires = time.time() + live["lease_seconds"]
    status = {"digest": digest, "state": "preparing", "image": None}
    cooperative_pump=None
    if config.get('client_intersections',False):
        from camera_designer.studio_cooperative_sensor import CooperativeSensorPump
        def cooperative_status(state,profile):
            atomic_json(output/'status.json',{**status,'state':'live','client_work_state':state,'client_work_profile':profile})
        cooperative_pump=CooperativeSensorPump(renderer,digest,on_state=cooperative_status)
    path = output / "live-control.json"
    while True:
        now = time.monotonic()
        if now - last_control >= .05:
            last_control = now
            try:
                control = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                control = None
            if control:
                scheduler_generation,scheduler_state=_scheduler_control(control,scheduler_generation,scheduler_state)
                expires = float(control["expires_at"])
                if control["revision"] > max(revision, pending_control["revision"] if pending_control else -1):
                    next_camera, next_live = control["camera"], control["live"]
                    if dynamic_scene_reader is not None and next_camera != camera:
                        raise ValueError("dynamic subject reader requires a new candidate for camera changes")
                    next_ray_batch_size = _ray_batch_size(next_live)
                    reset = (next_camera != camera or any(next_live.get(key) != live.get(key)
                        for key in ("history_samples", "aspect", "checkpoint"))
                        or next_ray_batch_size != ray_batch_size)
                    if reset:
                        # Finish the current sweep using its original field.
                        # The newest complete control replaces any queued edit.
                        pending_control = control
                    else:
                        # Tint/normalization is display-only. It updates the
                        # next frame without discarding linear history. A newer
                        # edit returning to active settings cancels a queued reset.
                        camera, live = next_camera, next_live
                        revision = control["revision"]
                        if field_publisher is not None:
                            field_publisher.invalidate()
                            status.pop('light_field', None)
                        pending_control = None
        if ((time.time() >= expires and cooperative_pump is None and not retained_pause and scheduler_state!='paused')
                or (max_epochs is not None and epoch >= max_epochs)):
            glFinish()
            status = {**status, "state": "canceled", "reason": "live client lease expired" if time.time() >= expires else "test epoch limit"}
            atomic_json(output / "status.json", status)
            if cooperative_pump is not None:cooperative_pump.close()
            return status
        if accumulator._row_off==0 and (scheduler_state=='paused' or ((retained_pause or cooperative_pump is not None) and time.time()>=expires)):
            # Finish already-submitted GL work before the scheduler may admit
            # another dispatching job. This releases compute ownership, NOT VRAM.
            retained_pause=True
            ack=(scheduler_generation,time.time()>=expires)
            if pause_ack!=ack:
                glFinish()
                status={**status,'state':'yielded','scheduler_generation':scheduler_generation,
                        'scheduler_state':scheduler_state,'gpu_dispatch_yielded':True,
                        'gpu_memory_released':False,'client_lease_expired':ack[1],
                        'retained_pass':accumulator._pass,'retained_row':accumulator._row_off,
                        'retained_history_bytes':accumulator._history_bytes,
                        'forward_ray_jobs':rays,'sensor_sites':sensor_sites,
                        'live_revision':revision}
                atomic_json(output/'status.json',status);pause_ack=ack
            time.sleep(.05)
            continue
        if retained_pause:
            # Same accumulator, field, seed and ring. Pending authored camera
            # changes still use their existing explicit sweep-boundary reset.
            retained_pause=False;pause_ack=None
        # One fresh, fixed-budget forward field per complete sensor sweep.
        # Every pixel in that sweep sees the same field. Retaining a finite
        # camera ring over an ever-growing field would leave old photons in
        # new samples indefinitely. Here no forward energy predates its
        # sweep: only the resulting N sensor contributions persist. Check
        # boundaries per strip, including non-square/partial-last-row films.
        for _ in range(4):
            if scheduler_state=='paused' and accumulator._row_off==0:
                break
            if accumulator._row_off == 0:
                if pending_control is not None:
                    camera, live = pending_control["camera"], pending_control["live"]
                    ray_batch_size = _ray_batch_size(live)
                    # The physical housing and both tracer BVHs must accept
                    # the same revision before any ray uses the new view.
                    if update_camera_geometry is not None:
                        update_camera_geometry(camera, accumulator)
                    if native_scattering is not None:
                        native_scattering.request(camera)
                    accumulator.set_camera(camera["eye_m"], camera["target_m"],
                                           fov_deg=camera["fov_degrees"])
                    accumulator.set_lens(aperture_radius=camera["aperture_radius_m"],
                                         focus_dist=camera["focus_distance_m"],
                                         tilt_shift=camera.get("tilt_shift", (0.0, 0.0)),
                                         lens_tilt=camera.get("lens_tilt", (0.0, 0.0)),
                                         n_blades=camera.get("aperture_blades", 0),
                                         aperture_rot=camera.get("aperture_rotation_radians", 0),
                                         projection=camera.get("lens_projection", "rectilinear"))
                    optical_mode = camera.get('optical_mode', 'analytical')
                    if optical_mode in ('compound-four-group', 'compound-manifest-four-group'):
                        if config.get('transport') != 'fixed:3':
                            raise ValueError('live compound camera requires fixed:3 transport')
                        if optical_mode == 'compound-manifest-four-group':
                            from camera_designer.studio_compound_sensor import manifest_four_group_camera
                            lens = manifest_four_group_camera(
                                (.650, .550, .450), camera['focus_distance_m'],
                                camera['aperture_radius_m'], camera['compound_zoom'],
                                camera['compound_glass'])
                        else:
                            from camera_designer.studio_compound_sensor import four_group_camera
                            lens = four_group_camera(
                                (.650, .550, .450), camera['focus_distance_m'],
                                camera['aperture_radius_m'],
                                camera.get('compound_focal_length_m', .0493781064))
                        accumulator.set_compound_lens(lens)
                    elif optical_mode == 'analytical':
                        if getattr(accumulator, '_compound_lens_spec', None) is not None:
                            accumulator.set_compound_lens(None)
                    else:
                        raise ValueError('unsupported live optical_mode')
                    if field.get('forward_response_owner') is not None:
                        from camera_designer.studio_response_factory import admit_response_history_change
                        admit_response_history_change(accumulator,field,live['history_samples'],live.get('checkpoint',False))
                    accumulator.set_history(live["history_samples"], checkpoint=live.get("checkpoint", False))
                    accumulator._aspect = live["aspect"]
                    # Forward energy is additive, not normalized by batch
                    # size. Never average the old field estimate into the new
                    # ring/checkpoint, even when its capacity is unchanged.
                    accumulator.clear()
                    if refresh_sources is not None:
                        field.get('directional_record',{}).pop('progressive',None)
                    revision = pending_control["revision"]
                    if config.get("light_field_information")=="evaluated-responses-v1":field["response_live_revision"]=revision
                    if field_publisher is not None:
                        field_publisher.invalidate()
                        status.pop('light_field', None)
                    pending_control = None
                if dynamic_scene_reader is not None:
                    # The existing complete-sweep boundary owns both readers.
                    # Failed installation raises before another forward ray.
                    acknowledgment = dynamic_scene_reader.commit_boundary(accumulator)
                    if acknowledgment is not None:
                        if field_publisher is not None:
                            field_publisher.invalidate()
                            status.pop('light_field', None)
                        atomic_json(output / "scene-ack.json", acknowledgment)
                if rebake_photons is not None:
                    photon_pass=rebake_photons(accumulator,ray_budget=max(1024,ray_batch_size),
                                                population_index=field_sweep)
                    sweep_rays=photon_pass['rays']
                else:
                    seed = field["_pump_seed"]
                    if refresh_sources is not None:
                        refresh_sources(population_index,ray_batch_size)
                        renderer._clear_prebuilt(field,preserve_directional_history=True)
                    else:renderer._clear_prebuilt(field)
                    field["_pump_seed"] = seed
                    if field.get('forward_response_owner') is not None:
                        field['response_live_revision']=int(revision)
                        from camera_designer.studio_response_factory import rebind_response_owner
                        rebind_response_owner(accumulator,field,camera)
                    renderer._gpu_pump_prebuilt(field, n_rays=ray_batch_size)
                    if refresh_sources is not None:
                        from camera_designer.studio_directional_field import commit_source_population
                        commit_source_population(field['directional_record'],field['source_buf'],source_settings,population_index)
                        population_index+=1
                    sweep_rays=ray_batch_size
                field_sweep += 1
                rays += sweep_rays
            completed_sites=min(accumulator._rows_per_frame,
                                accumulator._h-accumulator._row_off)*accumulator._w
            if cooperative_pump is not None:
                # Same retained history dispatch; no forward-field/camera edits while on loan.
                cooperative_pump.revision=f'{digest}:live:{revision}:pass:{accumulator._pass}'
                cooperative_pump.step(accumulator)
            else:
                if config.get("light_field_information")=="evaluated-responses-v1":
                    from camera_designer.studio_response_factory import rebind_response_owner
                    field['response_live_revision']=int(revision)
                    rebind_response_owner(accumulator,field,camera)
                accumulator.tick(strips=1)
            sensor_sites += completed_sites
        epoch += 1
        if epoch % 8 == 0:
            glFinish()
        # The snapshot's sensor alpha distinguishes unvisited pixels from
        # sampled black. Publish partial sweeps so new coverage can grow over
        # the UI; clear() prevents pixels from the old camera surviving reset.
        if now - last_snapshot >= .25:
            scatter_image, scatter_status = (native_scattering.poll() if native_scattering is not None
                                             else (None, None))
            status = snapshot(accumulator, output, digest, epoch % 900000, now-started,
                              preparation, rays, sensor_sites,
                              transport="fixed:3", gamma=config.get("gamma",1),
                              film_response=config.get("film_response"),
                              display_params=live.get("display"), publish_status=False,
                              native_scatter_image=scatter_image)
            status.update(state="live", epoch=epoch, live_revision=revision,
                          device_limits=getattr(accumulator,"_device_limits",None),
                          scheduler_generation=scheduler_generation,scheduler_state=scheduler_state,
                          gpu_dispatch_yielded=False,gpu_memory_released=False,
                          camera_settings=dict(camera),
                          camera_focus_semantics=config.get("camera_focus_semantics"),
                          history_samples=live["history_samples"],
                          history_filled=min(accumulator._pass,live["history_samples"]),
                          history_bytes=accumulator._history_bytes,
                          history_kind="checkpoint plus finite ring" if live.get("checkpoint") else "finite per-pixel sensor ray contributions",
                          checkpoint_enabled=live.get("checkpoint", False),
                          checkpoint_samples=max(0, accumulator._pass-live["history_samples"]) if live.get("checkpoint") else 0,
                          total_samples=accumulator._pass if live.get("checkpoint") else min(accumulator._pass, live["history_samples"]),
                          history_block_limit=getattr(accumulator, "_history_block_limit", None),
                          ray_batch_size=ray_batch_size,
                          forward_history=(f"fresh {sweep_rays}-root caustic photon map per sensor sweep" if rebake_photons is not None else
                                           f"fresh {ray_batch_size}-ray scalar per sensor sweep; directional mean over complete refreshed source populations" if refresh_sources is not None else
                                           f"fresh {ray_batch_size}-ray field per sensor sweep"),
                          width=accumulator._w,height=accumulator._h)
            if config.get('surface_transport') is not None:status['surface_transport']=config['surface_transport']
            if photon_pass is not None:status['caustic_photons']=dict(photon_pass)
            if scatter_status is not None:status['native_scattering']=scatter_status
            if field.get("response_components") is not None:status["response_components"]=field["response_components"]
            if cooperative_pump is not None:status.update(client_work_profile=dict(cooperative_pump.profile),client_work_state='committed')
            if dynamic_scene_reader is not None and dynamic_scene_reader.ack is not None:
                status["scene_ack"] = dict(dynamic_scene_reader.ack)
            if field_publisher is not None:
                exported = field_publisher.snapshot(renderer, field, live_revision=revision,
                    sweep=field_sweep, sensor_samples=accumulator._pass,
                    ray_jobs=ray_batch_size if field.get('n_sources') else 0,
                    accumulation=('scalar fresh per sweep; directional cumulative mean of complete refreshed source populations' if refresh_sources is not None else 'fresh fixed-budget additive field per sensor sweep; no forward temporal accumulation'),
                    scene_ack=status.get('scene_ack'))
                if exported is not None:
                    status['light_field'] = exported
            if field.get('scene_response_publisher') is not None:
                recorded=field['scene_response_publisher'].publish(field['scene_response_consumer'],live_revision=revision)
                if recorded is not None:status['scene_responses']=recorded
            atomic_json(output / "status.json", status)
            last_snapshot = time.monotonic()
