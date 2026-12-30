# The volume march: solver stage T1.2

Light through any closed body, event by event: the analytical reference, and what a network learns it from.

| File | Holds |
|---|---|
| `camera_designer/volume_march.py` | the laws in SymPy, `Medium`, `Body` (a mesh and its nearest-face search), `march` |
| `camera_designer/volume_stage.py` | a body on some ground under lamps, lit forward and photographed backward |
| `camera_designer/bench_stage.py` | a whole light bake's bench as the ground, and its recorded beams sent on into the body |
| `camera_designer/volume_transport.py` | training records, the network's encoding, the flow it learns, and how to sample it |
| `camera_designer/volume_march_native.py` | the same laws written out as C++, and a scene's bodies handed to the native tracer |
| `configs/materials/opal_glass.yaml` | a cloudy glass, stated by its host glass and its voids |

## What the march does

A ray meets a face and reflects or refracts (Fresnel, Snell), flies a chord, scatters inside where the medium
scatters, loses power where it absorbs, and leaves with its place, direction, optical path and power. Each ray has its
own wavelength, drawn from a continuous range. Whether it reflects or refracts is drawn by chance, so a ray's power
falls only by absorption.

Checked in `tests/test_volume_march.py` against results known exactly: what a slab's two faces pass and its optical
path; the mean path inside a lossless body in even light, 4 n^2 V / S whatever its shape, for the cloudy rabbit; the
phase functions' moments; the fourth power law.

Not in it: polarization (each face's reflectance is the mean of the two), and interference between a ray's ways
through the body. The optical path is kept, so the second can be added where the light lands.

## In the native tracer

T1 finds the next surface. T1.2 is what happens when that surface is the face of a body light goes into: it takes the
ray through the inside and hands back the ray that comes out, and T1, T2 and T4 carry on with it. It finds each next
face with the same search T1 uses.

| Stage | Takes |
|---|---|
| T1 | a straight flight to the next surface |
| T1.2 | any closed body: clear, tinted or cloudy |
| T2 | lenses and prisms given by their exact faces |
| T4 | wave regions: slits, stops, edges |

A light bake's job declares bodies as `fixtures.volume_bodies`: rows of `part`, `start` and `count` (a run of the
fixtures' own triangles, closed and wound outward) and `medium`, `{"glass": name}` or `{"material": library key}`.
Index, scattering and absorption are tabulated every 2 nm and at every lane, and read at each ray's own wavelength.
One meeting with a body is one bounce, however many flights it takes inside. Each flight is a record of kind 4; a bake
keeps it with `hit_triangle` -2.

Amplitude keeps its phase over the whole optical path, and a reflection its sign. A ray that carries several lanes goes
on in one of them, drawn by power, with all of the power.

Limits: air outside the body; CPU stages only (GPU stages refuse a scene with a body); T5 makes no connection to a point
inside; the mean reflectance of the two polarizations. A ray that finds no way out in `max_events` flights ends, and
`get_manifold_gid_stats` counts it.

The tracer's 1/(1 + path) fade is undone from the strikes a bake sees. A ray that crosses a placed lens or prism's
trigger face without a strike there keeps that fade. On the bench it costs about 1% of the light that left a glass
rabbit.

`tests/test_volume_march_native.py` holds it to the exact ray through a tilted slab (place, direction, path and phase),
to the Python march for a cloudy slab, and to Beer's law. After a change to the laws, run
`python -m camera_designer.volume_march_native` to write the C++ again.

## A material's volume

A library entry states `volume` with `schema: rayleigh-inclusions-v1`: the host glass, and the index, radius and
volume fraction of small spheres in it. The scattering coefficient at each wavelength follows from those by Rayleigh's
law. Each value has its provenance; `declared` means a design choice, not a measurement.

## The network

For a cloudy body one way in has many ways out, so the network learns the distribution of exits, not a mean. It is
trained by conditional flow matching: given the entry (point, normal, direction, wavelength) it moves noise to an exit
point, direction and optical path. The reflection at the entry is Fresnel's law and stays with the ray tracer.
