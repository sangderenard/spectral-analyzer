# The volume march

Light through any closed body, event by event: the analytical reference, and what a network learns it from.

| File | Holds |
|---|---|
| `camera_designer/volume_march.py` | the laws in SymPy, `Medium`, `Body` (a mesh and its nearest-face search), `march` |
| `camera_designer/volume_stage.py` | a body on some ground under lamps, lit forward and photographed backward |
| `camera_designer/bench_stage.py` | a whole light bake's bench as the ground, and its recorded beams sent on into the body |
| `camera_designer/volume_transport.py` | training records, the network's encoding, the flow it learns, and how to sample it |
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

## A material's volume

A library entry states `volume` with `schema: rayleigh-inclusions-v1`: the host glass, and the index, radius and
volume fraction of small spheres in it. The scattering coefficient at each wavelength follows from those by Rayleigh's
law. Each value has its provenance; `declared` means a design choice, not a measurement.

## The network

For a cloudy body one way in has many ways out, so the network learns the distribution of exits, not a mean. It is
trained by conditional flow matching: given the entry (point, normal, direction, wavelength) it moves noise to an exit
point, direction and optical path. The reflection at the entry is Fresnel's law and stays with the ray tracer.
