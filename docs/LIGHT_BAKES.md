# Light bakes

A light bake is a folder that keeps every ray traced through a bench, so a picture can be resumed, redrawn from
another camera, recoloured or handed to another program without tracing again. Code: `camera_designer/light_bake.py`
(save, resume, draw), `camera_designer/light_bake_picture.py` (finished pictures), `camera_designer/light_bake_export.py` (USD, glTF, TIFF), `camera_designer/beam_diagram.py`
(the drawing laws). Schema name: `light-bake-v2`. A `light-bake-v1` folder can still be
drawn and exported, but not added to; its lanes are reweighted to what each source really emits.

```
<name>.lightbake/
  bake.json                 schema, units, sources, wavelength lanes, contract, notes, digests of the job files
  job/subject.npz           the exact tracer input
  job/config.json
  bench/document.json       the machine graph the job was built from
  rays/rays-<seed>-<n>.npz  n bursts of ray segments; written once, never changed
  fields/<window>.npz       the complex wave leaving each T4 window: (wave, component, y, x), one wave per lane and mode
  views/<view>/view.json    a camera: OverheadPlane or PerspectiveView
  views/<view>/surfaces.npz what the camera sees of the bench: depth, normal, albedo, material
  views/<view>/film.npz     light sums per source and lane, and the chunks already in them
  pictures/                 finished pictures, each beside the exposures that made it
  export/                   scene.usda, bench.usdc, beams.usdc, cameras.usda, scene.glb, ribbons.json, <view>-<source>.tif
```

`bake.json`, `job/`, `bench/` and `rays/` are the save. `views/`, `pictures/` and `export/` can be deleted and made
again (keep the `view.json` files, which hold the cameras).

| To | Do |
|---|---|
| start | `LightBake.create(folder, arrays, config, document=...)` |
| trace, or resume later | `LightBake(folder).trace(seconds=...)` or `trace(rays=...)`; parallel workers each pass their own `first_seed` |
| merge two bakes of one job | copy the `rays/` chunks together; their seed ranges must not overlap |
| draw | `add_view(name, camera)`, then `develop(name, workers=...)`, which adds only chunks not drawn yet |
| make a picture | `light_bake_picture.save_picture(bake, view, name, brightness={source: 1.6, ...})`; 0 turns a source off. An overhead view takes `parts=1.` to show the bench under the beams |
| draw the wave itself | `wave_figure.wave_figure(bake)`: phase and strength behind each T4 window, and its screen |
| film a moving window | `light_window.live_frames(...)` traces new bursts and forgets old ones under a still camera; `moving_frames(...)` moves the camera over the saved rays; `write_clip(path, frames, fps=..., kind='avi' or 'apng' or 'gif')` |
| run it as live video | `LiveLight(bake, view, history=..., ray_budget=...).stream(fps)`; its bursts are never saved in the bake |
| order any of these over REST | engine_toy's `dark_photo_server.py`: named angles, bake settings, an order queue and one worker |
| change colours yourself | `light(film)` gives each source's picture; weigh and add them |
| export | `light_bake_export.export(bake)` |
| keep the waves | `save_wave_fields()`, then `wave_film.screen_exposure(record, points)` and `wave_film.respond(exposure, wavelengths, film)` |
| get the shared beam sample | `ribbons(per_source=...)`: what the USD tubes, the glTF tubes and the Phong ribbons all draw |

A ray chunk has one row per segment: `start_m`, `end_m`, `power` (share of its root's emitted power), `lane`,
`source`, `bounce`, `hit_triangle` (-1 for a miss), `phase_rad` (the wave's phase at `end_m`), `path_m` (optical path
there), plus the chunk's `roots` count and `unlinked`, the segments dropped because their history was unknown. Metres, right-handed, +Y up.

What a bake changes from the raw trace is in `bake.json` under `contract`:

- `distance_fade`: `divided-out` removes the native T1 law's 1/(1 + path) at every strike; `kept` leaves it.
- `thinning`: inside a source's own housing one segment in `one_in` is kept, at that many times the power.

Waves:

- Light through a phase slide is marched by T4 as a complex field, one lane and one polarization mode at a time.
- A detector integrates that field (Rayleigh-Sommerfeld) and adds the waves' powers, which never interfere. The film's
  Gaussian channels come last, so a different film needs no new trace.
- The rays leaving a window are drawn by power, so they show where light goes; use the field for interference.

Limits:

- A resumed bake continues with new seeds. It is not bit-identical to a longer single run, because the tracer's
  scattering is random from run to run.
- Beams in `scene.usda` and `scene.glb` are glowing tubes showing where light went. Another renderer will not trace
  the lasers from them.
- UsdPreviewSurface has no transmission, so glass is exported as a mostly open surface with its index of refraction.
- `job/` is tied to this tracer. The parts to rely on elsewhere are the USD, glTF and TIFF files and the ray columns.
