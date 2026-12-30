# The photo systems

What each one traces, how it adds light up, and what turns light into colour. Written 2026-12-30.

## Colour responses

| | Response | Where |
|---|---|---|
| A | Lane colours: each wavelength lane has the CIE 1931 colour of its wavelength, scaled so its strongest channel is 1. Good to look at, not colorimetric | `beam_diagram.lane_colours` |
| B | Studio film: three Gaussian channels at 650, 550 and 450 nm, 0.06 octave wide. Editable; not a real film stock | `film_response.py` |
| C | CIE 1931 observer to linear sRGB | `spectral_upsampling.cie_linear_srgb_observer` |

Pictures made with different responses can't be compared for colour.

## Systems

| System | Light is added up by | Response | Started from |
|---|---|---|---|
| **Light table bakes**: stills, clips, live feed | rays forward from the sources through T1, T1.2, T2 and T4; every segment kept | A | `light_bake.py`, `light_window.py`; ordered from the photo server |
| **Slit waves** | the complex field integrated over the screen, per wavelength and polarization; response last | B, so far used only by its test; the phase figure has colours of its own | `wave_film.py`, `wave_figure.py` |
| **Rabbit photos** | random light paths forward, stored where they land; then camera paths backward that read them | C | `volume_stage.py`, `bench_stage.py` |
| **Studio ray photo** | camera paths backward, with a map of light carried forward | B | `marble_preview_worker.py`; the house shutter uses it too |
| **Studio native T5** | paths from both ends, joined | B | `studio_t5_scene.py`; the house can use it too |
| **Phong** | no light paths: direct shading for the live view | plain RGB | browser and house, drawn separately |
| **Thick lens lab** and other older demos | their own | their own | kept for reference |

## Same thing done more than once

- Light focused by glass is worked out three ways: the Studio's light map, T5, and the volume march.
- Phong is written twice, once for the browser and once for the house.
