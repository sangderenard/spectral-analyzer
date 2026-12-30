# Light bakes

A light bake is a folder that keeps every ray traced through a bench, so a picture can be resumed, redrawn from
another camera, recoloured or handed to another program without tracing again. Code: `camera_designer/light_bake.py`
(save, resume, draw), `camera_designer/light_bake_picture.py` (finished pictures), `camera_designer/light_bake_export.py` (USD, glTF, TIFF), `camera_designer/beam_diagram.py`
(the drawing laws). Schema name: `light-bake-v1`.

```
<name>.lightbake/
  bake.json                 schema, units, sources, wavelength lanes, contract, notes, digests of the job files
  job/subject.npz           the exact tracer input
  job/config.json
  bench/document.json       the machine graph the job was built from
  rays/rays-<seed>-<n>.npz  n bursts of ray segments; written once, never changed
  views/<view>/view.json    a camera: OverheadPlane or PerspectiveView
  views/<view>/surfaces.npz what the camera sees of the bench: depth, normal, albedo, material
  views/<view>/film.npz     light sums per source and lane, and the chunks already in them
  pictures/                 finished pictures, each beside the exposures that made it
  export/                   scene.usda, bench.usdc, beams.usdc, cameras.usda, scene.glb, <view>-<source>.tif
```

`bake.json`, `job/`, `bench/` and `rays/` are the save. `views/`, `pictures/` and `export/` can be deleted and made
again (keep the `view.json` files, which hold the cameras).

| To | Do |
|---|---|
| start | `LightBake.create(folder, arrays, config, document=...)` |
| trace, or resume later | `LightBake(folder).trace(seconds=...)`; parallel workers each pass their own `first_seed` |
| merge two bakes of one job | copy the `rays/` chunks together; their seed ranges must not overlap |
| draw | `add_view(name, camera)`, then `develop(name, workers=...)`, which adds only chunks not drawn yet |
| make a picture | `light_bake_picture.save_picture(bake, view, name, brightness={source: 1.6, ...})`; 0 turns a source off |
| change colours yourself | `light(film)` gives each source's picture; weigh and add them |
| export | `light_bake_export.export(bake)` |

A ray chunk has one row per segment: `start_m`, `end_m`, `power` (share of its root's emitted power), `lane`,
`source`, `bounce`, `hit_triangle` (-1 for a miss), plus the chunk's `roots` count. Metres, right-handed, +Y up.

What a bake changes from the raw trace is in `bake.json` under `contract`:

- `distance_fade`: `divided-out` removes the native T1 law's 1/(1 + path) at every strike; `kept` leaves it.
- `thinning`: inside a source's own housing one segment in `one_in` is kept, at that many times the power.

Limits:

- A resumed bake continues with new seeds. It is not bit-identical to a longer single run, because the tracer's
  scattering is random from run to run.
- Beams in `scene.usda` and `scene.glb` are glowing tubes showing where light went. Another renderer will not trace
  the lasers from them.
- UsdPreviewSurface has no transmission, so glass is exported as a mostly open surface with its index of refraction.
- `job/` is tied to this tracer. The parts to rely on elsewhere are the USD, glTF and TIFF files and the ray columns.
