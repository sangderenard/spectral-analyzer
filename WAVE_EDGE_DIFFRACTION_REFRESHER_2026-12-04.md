# Edge diffraction: the mathematics, the engineering, and what errors look like (2026-12-04)

A refresher written while the painted_iris calibration is open
(`WAVE_T4_CALIBRATION_FAILURES_2026-12-04.md`). Part 1 is the exact and asymptotic
theory of a lit edge. Part 2 is what a sampled wave engine does to that theory. Part 3
lists the signature each error leaves in the observables the calibration reads. Part 4
places what we measured against those signatures.

The textbook results in parts 1-2 (Fresnel's knife edge, Sommerfeld, Keller, Goodman's
angular spectrum) are standard: Born & Wolf, *Principles of Optics*, ch. 8 and 11;
Goodman, *Introduction to Fourier Optics*, ch. 3-4. The literature read today is listed
in Sources.

## 1. The mathematics of an edge

### 1.1 Fresnel's knife edge (thin, black, paraxial)

A plane wave of intensity I0 is cut by a straight edge and observed at distance z. With
v = x sqrt(2 / (lambda z)) (x measured from the geometric shadow line, + into the light):

    U(v) / U0 = (1 + i)/2 * [ (C(v) + 1/2) - i (S(v) + 1/2) ]

where C and S are the Fresnel integrals. Facts to check a field against:

- At the geometric shadow line, I = I0 / 4 exactly, for any z. This holds for the thin
  screen. It is how "where is the edge in E" was measured.
- The first bright fringe is 1.37 I0, at v = 1.22. Measured in E: 1.35-1.42.
- Deep in the shadow, I / I0 ~ 1 / (2 pi^2 v^2).

### 1.2 Sommerfeld's exact half-plane and Keller's split

Sommerfeld (1896) solved the perfectly conducting half-plane exactly. Written for a
field point (r, phi) and incidence phi', the solution separates into two parts:

    u = u_GO + u_d
    u_d ~ D(phi, phi') e^{ikr} / sqrt(kr)
    D = - e^{i pi/4} / (2 sqrt(2 pi k)) * [ sec((phi - phi')/2) -+ sec((phi + phi')/2) ]

- u_GO is geometric optics: the incident field cut by the shadow boundary.
- u_d is a cylindrical wave from the edge.
- D is Keller's diffraction coefficient. Keller's geometrical theory of diffraction (GTD)
  takes it from this canonical problem.

Two properties matter for the engine.

- u_GO jumps at the shadow boundary, and u_d jumps by the opposite amount there. Neither
  part is physical alone; only their sum is continuous. D diverges at the shadow and
  reflection boundaries (sec -> infinity). The uniform theories (Kouyoumjian-Pathak UTD,
  Ahluwalia-Lewis-Boersma) replace the divergence with a Fresnel transition function,
  and that function is exactly the knife edge of 1.1.
- Away from the boundaries, |D|^2 ~ 1 / (phi - phi')^2 on both sides of the shadow
  boundary. A thin black edge diffracts symmetrically at small angles. Kirchhoff's thin
  screen and Macdonald's black half-plane agree on that.

**For the engine:** the Keller split is a statement about the *sum*. G and S may each be
discontinuous, but where G's cut sits must be exactly where the field the split is
applied to has its jump. Otherwise S carries the mismatch, and S's rays carry it away
without the interference that would cancel it.

### 1.3 The Fraunhofer field of a polygon

The 2-D Fourier transform of a polygon's indicator is, by Stokes' theorem, a sum over
its edges, and that sum reduces to a sum over its vertices. A standard form is Lee &
Mittra (1983):

    F(k) = (i / |k|^2) * sum over edges e of  (z . (k x t_e)) * L_e * sinc(k.t_e L_e / 2) * e^{-i k.c_e}

where t_e is the edge's tangent, L_e its length and c_e its midpoint. This gives:

- Along an edge's normal (k . t_e = 0), that edge's sinc is 1: |F|^2 ~ L_e^2 / |k|^2.
  This is the spike.
- In a generic direction, each edge's sinc decays as 1/|k| and only the vertex terms
  remain: |F|^2 ~ 1 / |k|^4. This is the floor between spikes.
- Each spike has both senses, k and -k (|F(k)| = |F(-k)| for a real aperture). N
  blades give N spikes for N even and 2N for N odd.

Read as power per unit polar angle theta, summed over azimuth (k = 2 pi theta / lambda):

| structure | 2-D spectrum | power per unit polar angle | exponent p |
|---|---|---|---|
| straight edge (spike) | 1/k^2 on a line | 1/theta^2 | **-2** (the calibration's -1.97) |
| vertices / corners | 1/k^4, all directions | 1/theta^3 | -3 |
| a line defect along an edge, white along it | flat on the spike line | theta^0 | 0 |
| point-like defects, uncorrelated, pixel scale | flat in 2-D | theta^+1 | **+1** |
| smooth beam envelope / large-scale ripple | concentrated at small k | falls fast | << -2 |

### 1.4 A thick edge

A real blade has thickness T. The light grazing its wall is absorbed or scattered, and
the edge's wave behaviour no longer matches a line.

- Kashyap & Hamid (1971, Wiener-Hopf, thick slit): the far field of each thick edge is
  that of a thin edge at the thick edge's *midpoint*, times a factor. Edge-to-edge
  interaction terms vanish as T -> 0.
- Starshade laboratory work (Harness et al., 2011.04432, 2011.01187) uses edges up to
  7 um thick. Kirchhoff's thin screen fails there. They model the edge as a boundary
  layer that blocks light, about lambda wide per side: delta = 0.45 um at 638 nm from
  FDTD. That is an **inward shift of the effective opening** by about 0.7 lambda.
  Measured light leaking past the edge was an order of magnitude above scalar theory.
  Their seam model replaces the Kirchhoff boundary values in a strip about 10 um wide
  with a computed complex field (FDTD, or Sommerfeld for a conductor): Braunbek's
  method.

## 2. The engineering of a sampled wave engine

### 2.1 Angular spectrum propagation

Exact free propagation over z multiplies each plane-wave component by
exp(i z sqrt(k^2 - kx^2 - ky^2)). Evanescent components decay. On a grid:

- **Wrap-around.** The FFT is periodic. Light leaving the window re-enters it unless the
  window is padded and an absorber surrounds it. The arena pads and grades its absorber.
  The boundary calibration measured -77 dB at 60 deg after the 1a019de8 fix.
- **Transfer-function aliasing** (Matsushima & Shimobaba, Opt. Express 17, 19662, 2009).
  The phase of H changes faster in k as z grows. Past a band limit set by the window
  size and z, H is undersampled and aliases. The band-limited angular spectrum method
  zeroes H beyond that limit. Here z is 1-4 um and the window is 50 um, so the limit is
  far above the band in use. Not a concern at these arena sizes; it would be one for
  long arenas.
- The open-patch probe showed the stepper and the exact propagator agree to 1e-8 of the
  marched power. Propagation is not where our errors are.

### 2.2 Putting an aperture on the grid

- **Binary (point-sampled) mask:** error no better than O(1/n) in the pixel count
  (Barnett, 2010.05978). The edge is a staircase.
- **Area-weighted (cell-fraction) mask:** at best O(1/n^2). This is the march's own
  blade (`aperture_material_exact`: open fraction on an 8 x 8 sub-cell lattice).
- **Exact areal quadrature / vertex sums:** spectral accuracy (Barnett; the Stokes sum
  of 1.3). Not used here.
- **Orientation.** A boundary along a grid axis is represented exactly by cell
  fractions. An oblique boundary is not: its cells cut at varying sub-cell offsets
  along the edge, in a pattern that repeats with the slope's rational approximation.
  The finite-difference analysis (Häggblad & Runborg, staircase approximations in Yee
  schemes) finds two error terms. One is first order: an error in the boundary's
  effective reflection coefficient, which shows up as a phase or position error. The
  other is O(1) evanescent waves localized along the boundary. Both depend on the
  boundary's angle; 45 deg is the usual reference case. Cells along a grid-aligned
  boundary all err identically; along an oblique one the error varies.

### 2.3 A thick blade in a split-step march

The march applies the blade's complex transmission at the centre of each slice it
occupies, with free propagation between slices (Lie splitting, first order in dz).

- A blade straddling slices is cut at every slice centre it covers, whatever its
  declared thickness. A 2 um blade centred on a slice boundary with dz = 1 um is cut at
  z = -0.5 and +0.5 um.
- As dz -> 0, the cuts converge to a continuous absorbing slab, and the effective edge
  converges to the thick slab's own. That edge is inside the geometric line (1.4).

## 3. Error signatures: what each error does to the observables

The observables are the painted_iris rows:
- spike count and spike azimuth;
- between-spike / on-spike power (20-100 mrad);
- the envelope exponent p;
- the side balance along each normal (the probe's diagnostic);
- the diffracted share.

| error | where it lives | spike azimuth | spike count / heights | side balance | floor / contrast | exponent p | diffracted share |
|---|---|---|---|---|---|---|---|
| G's line offset from E's edge, uniform along the edge (sliver) | coherent strip along the edge | on the normal | spikes inflated equally | **one-sided**: the strip leaves without cancelling against G | small | ~ -2 on the spike (a strip radiates like an edge pair) | inflated (the sliver's power) |
| binary vs area mask mismatch on oblique edges (staircase) | pixel-scale steps, periodic along the edge | on the normal plus grid-harmonic directions | oblique spikes inflated vs aligned | roughly two-sided | raised | toward +1 | inflated |
| cell-fraction mismatch between E's blade and G's mask, oblique only | pixel-scale, varying along the edge | on the normal | oblique edges lose spike power to the floor | two-sided | raised | **toward +1** | moderate |
| one shift fitted for the whole edge, but the mismatch differs along it | strip whose width varies along the edge | broadened | lowered | weak | raised | between -2 and +1 | - |
| propagator mismatch E vs G | whole window | none | none | none | uniform floor | +1 | ~1e-8 measured: absent |
| sampling ripple of the received field (no declared tube) | whole lit area | none | none | none | speckle floor | +1 | was 0.33% before the tube |
| diffracted rays starved (power-share budget) | sampling | noisy | random counts | noisy | noisy | noisy | - |
| patches leave incoherently (each patch is a separate source) | segment length L along the edge | on the normal, widened ~ lambda/(L theta) | heights unchanged in total, peaks lower | none | raised at small theta | unchanged when summed over azimuth | none |
| thick-edge physics (real) | wall boundary layer | on the normal | real | real, nearly symmetric | real corner terms | -2 on spikes | real |

A positive exponent therefore says that the diffracted field is dominated by
**pixel-scale, spatially uncorrelated** structure. A real edge's spike falls as theta^-2,
so the positive exponent rules out the edge itself.

## 4. What we have measured, placed on that table

1. **Propagator mismatch: absent.** The open patch gives S ~ 1e-8 of the marched
   power.
2. **The sliver was the one-sided error, and it is physical in origin.** With two
   blade planes, E's edge sits 0.15 um inside G's line. Refining the slices moves it to
   0.29 um, then 0.36 um, converging toward a thick slab's own edge. That is the same
   order as the starshade boundary layer, 0.45 um at 638 nm for 7 um. E is right; G
   must follow it. The projection-fitted line does that: the balance goes from -0.49 to
   about +0.03 in the full spectrum, and the diffracted rays are two-sided in the
   kernel tests.
3. **What the fitted line exposed: an orientation dependence.**
   - At rotation 0, the grid-aligned edge's spike carries 2.9x the power of an oblique
     edge's.
   - At rotation 15 deg, with no edge aligned, all three orientations agree: spike power
     452k-455k, 86% of each edge's band power in its spike, RMS width 3.6-3.7 deg.
   - Before the fit, the binary G mask's staircase gave the oblique edges extra spike
     power (table row 2). That brought them up to the aligned ones, and that is why the
     spike count read 6.
   - After the fit, the 6-blade exponent is +0.99, the pixel-scale signature: the
     diffracted field is now dominated by cell-scale mismatch between E's blade and G's
     mask (table row 3). This is the next target.
4. **Which orientation is right is not yet known.** Aligned edges are exactly
   representable by cell fractions, oblique ones only on average. The aligned value is
   therefore the better candidate, but it has not been checked against a reference.

## 5. Measurements this points to

1. **A reference for a thick edge's spike power per unit length.** Use a 1-D march with
   the same two planes, at fine dx and as dx -> 0 (no staircase in 1-D). Compare its
   spike power per unit edge length with the aligned and oblique edges in the arena.
   That decides which orientation is right.
2. **Convergence in dx of the oblique edges.** At dx = 0.25 and 0.125 um, the oblique
   spike should move toward the reference. If it does, the residual is the cell-scale
   mismatch of 2.2.
3. **S's spatial structure along an oblique edge.** Compute |S|^2 along the edge after
   the fit. A pattern that repeats with the slope's step period confirms 2.2; a smooth
   variation would point elsewhere.
4. **What G's mask should be.** If 1-3 confirm, the remaining mismatch is that E's edge
   is a diffracted, multi-plane, cell-fraction object, while G is a single cell-fraction
   cut. Candidates, each to be measured before any change:
   - G's mask as the product of the march's own per-plane transmissions, carried along
     the rays; for normal incidence, the cell fractions of each plane, multiplied;
   - a finer lattice for G only (measured: does not help);
   - an exact cell fraction (areal quadrature) for G and the blade both.

## Sources

- Sommerfeld half-plane and Keller's coefficient: [path-integral exact solution](https://experts.arizona.edu/en/publications/exact-solution-of-the-sommerfeld-half-plane-problem-a-path-integr/), [exact series near the shadow boundary](https://aj.tubitak.gov.tr/elektrik/issues/elk-15-23-5/elk-23-5-8-1306-163.pdf), [uniform asymptotic theory of edge diffraction](https://typeset.io/pdf/uniform-asymptotic-theory-of-edge-diffraction-4brokg08du.pdf), [GTD sidelobes and the caustic at phi ± alpha = pi](https://arxiv.org/pdf/2012.07613).
- Band-limited angular spectrum: Matsushima & Shimobaba, Opt. Express 17(22) 19662 (2009); [repository copy](https://kansai-u.repo.nii.ac.jp/record/11127/files/KU-1100-20091015-50.pdf).
- Polygon transforms: Lee & Mittra (IEEE, 1983); [starshade vertex sum](https://arxiv.org/abs/2411.03254) (not read: the fetch failed); [Fresnel diffraction from polygonal apertures](https://salford-repository.worktribe.com/output/1443355/fresnel-diffraction-from-polygonal-apertures).
- Masks on grids: [Barnett, areal quadrature and the NUFFT](https://arxiv.org/abs/2010.05978) (O(1/n) binary, O(1/n^2) area-weighted); [exact pixel integrals for a circular aperture](https://labsites.rochester.edu/fienup/wp-content/uploads/2020/03/SDW_ExactCirc_JOSAA2020-1.pdf); [Häggblad & Runborg, staircase errors](https://www.csc.kth.se/~olofr/Publications/staircase.pdf) (abstract only; the body did not extract).
- Thick edges: [Harness, Braunbek method](https://arxiv.org/abs/2011.01187); [Harness et al., sub-scale starshades](https://arxiv.org/abs/2011.04432); Kashyap & Hamid (IEEE Trans., 1971), via the search summary.
