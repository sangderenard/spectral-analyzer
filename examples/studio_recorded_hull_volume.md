# Recorded hull volume proof

This proof uses the existing native `RayTracer` observation sphere, the archived
entrance-to-exit graph, and `BoundaryPointKernel.predict`. It does not paint a
glass image or synthesize exit paths in the browser. It builds two WebGL2
`RGBA32F` 3D textures from supported point-model queries: exit point and exit
direction with branch power. The browser rasterizes the shell and projects a
known checker plane along each stored exit. Dark shell pixels have no supported
query. The branch layers retain up to four exits per input; the bake fails if a
query exceeds that capacity.

From the Spectral repository root with a current native module:

```powershell
python -m examples.studio_recorded_hull_volume build/recorded-hull-poc
python -m http.server 8769 --bind 127.0.0.1
```

Open `http://127.0.0.1:8769/examples/studio_recorded_hull_volume.html`.
The page reports WebGL draw times using `EXT_disjoint_timer_query_webgl2`
when supported. The timer covers shell rasterization, 3D texture fetches,
branch summation, and checker-plane sampling. It excludes the native bake,
network transfer, the rest of Studio, and display presentation.

To inspect the actual transport as a distortion field:

```powershell
python -m examples.studio_recorded_hull_distortion build/recorded-hull-poc build/recorded-hull-distortion.png
```

The chart fixes the central camera pose and 550 nm light, chooses the strongest
transmitted branch at each supported entrance site, and compares its intercept
on a plane 40 mm behind the shell with the same ray traveling straight through
air. It plots displacement in millimetres. This is a simulated clear sphere
of radius 10 mm and refractive index 1.5 inside a passive 11 mm observation
shell, not a physical marble measurement.

The volume is deliberately restricted to a 32×32 entrance disk, 17 nearby
camera positions, one measured wavelength and four exit layers. The actual
transport model remains continuous in point and direction inside its support.
The GPU volume is a sampled cache along that camera path. A general live
renderer needs both entrance surface coordinates, both incident direction
coordinates and wavelength, with adaptive support and variable exit counts.
A three-dimensional texture alone cannot hold all of those axes. The current
point kernel also requires recorded wavelengths exactly; it has no validated
continuous-wavelength interpolation yet.
