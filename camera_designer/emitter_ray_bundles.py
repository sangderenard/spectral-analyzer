"""The ray-bundle contract an emitter declares for the rays it launches across its mesh.

An emitting surface (a Studio light panel, a Phong shop light, any emissive mesh) launches
rays that are samples of one physical source. The contract says what those samples are:

- coherence: COHERENT (one field: rays of one polarization mode add as amplitudes at a
  coherent reception) or INCOHERENT (every ray its own field: rays add in power). From the
  EmitterProfile's PhaseState: COHERENT and SPATIAL_COHERENT are coherent; INCOHERENT and
  PARTIAL are incoherent across the surface (distinct surface points of a thermal, LED or
  phosphor source are mutually incoherent; a finite temporal coherence length does not
  correlate them). Temporal coherence inside one coherent class is not modelled.
- polarization: the profile's coherent_mode_decomposition (power fractions of mutually
  incoherent Jones modes), with the profile's phase offset applied to the Jones vectors.
- angular law: the surface's emission (scattering) pattern, I(theta) from
  AngularDistribution.radiance_weight, about the face normal, restricted to the front
  hemisphere (a face emits from its face), per transport band for composite profiles (each
  component weighted by its share of the band's power). Launch samples it exactly through
  quantile tables (submit_emissive_triangles launch_mode 2); an all-Lambertian profile keeps
  the native cosine sampler (launch_mode 0).
- tube: each ray stands for the emitting area / N and the law's solid angle / N, the
  solid angle being the law's participation solid angle 1 / integral(p^2 d omega) (pi
  theta_d^2 for a Gaussian beam, 3 pi / 2 for Lambertian). A coherent reception uses it
  for the field each ray carries (free-space law (a0 + L^2 w) / |cos|).

Refused, never substituted: MEASURED and PROJECTIVE angular laws (the first needs the
histogram path, the second is not a physical source), RADIAL / AZIMUTHAL polarization
(spatially varying Jones vectors need per-ray modes), composites that mix coherent and
incoherent components, and coherent composites (one coherent field needs one law).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .emitter_profile import (CoherenceModel, DirectionalModel, EmitterProfile,
                              PolarizationMode)

VERSION = 'ray-bundle-contract-v1'
LAW_NODES = 1025
_THETA_MAX = 0.5 * math.pi


class BundleCoherence(str, Enum):
    COHERENT = 'coherent'
    INCOHERENT = 'incoherent'


_COHERENCE = {CoherenceModel.COHERENT: BundleCoherence.COHERENT,
              CoherenceModel.SPATIAL_COHERENT: BundleCoherence.COHERENT,
              CoherenceModel.INCOHERENT: BundleCoherence.INCOHERENT,
              CoherenceModel.PARTIAL: BundleCoherence.INCOHERENT}


@dataclass(frozen=True)
class AngularLaw:
    """Per-band polar law about the face normal: quantile tables and participation solid angle."""
    theta: np.ndarray          # [bands, LAW_NODES] polar angle at quantile k/(LAW_NODES-1)
    pdf: np.ndarray            # [bands, LAW_NODES] probability density per steradian there
    solid_angle_sr: np.ndarray  # [bands] 1 / integral(p^2 d omega)
    lambertian: bool


@dataclass(frozen=True)
class RayBundleContract:
    profile: str
    coherence: BundleCoherence
    polarization_modes: tuple  # ((power fraction, complex Jones [2]), ...)
    angular: AngularLaw
    wavelengths_um: tuple

    def launch_kwargs(self):
        """submit_emissive_triangles keywords that launch this bundle's angular law."""
        if self.angular.lambertian:
            return dict(launch_mode=0)
        return dict(launch_mode=2, angular_law_theta=self.angular.theta,
                    angular_law_pdf=self.angular.pdf)

    def tube(self, emitting_area_m2, ray_count):
        """(area per ray m^2, solid angle per ray sr): the band-mean participation solid angle."""
        if not emitting_area_m2 > 0 or int(ray_count) < 1:
            raise ValueError('a ray bundle tube needs a positive area and ray count')
        return (float(emitting_area_m2) / int(ray_count),
                float(np.mean(self.angular.solid_angle_sr)) / int(ray_count))

    def summary(self):
        return dict(version=VERSION, profile=self.profile, coherence=self.coherence.value,
                    polarization_modes=[[float(w), [float(v) for c in j for v in (c.real, c.imag)]]
                                        for w, j in self.polarization_modes],
                    angular_law='lambertian' if self.angular.lambertian else 'declared-polar-table',
                    solid_angle_sr=[float(v) for v in self.angular.solid_angle_sr],
                    wavelengths_um=list(self.wavelengths_um))


def _leaves(profile):
    return [(float(w), sub) for w, sub in profile.components] if profile.components else [(1.0, profile)]


def _intensity(directional, theta):
    return np.array([directional.radiance_weight(math.cos(t)) for t in theta], np.float64)


def _theta_grid(leaves):
    grids = [np.linspace(0.0, _THETA_MAX, 4097)]
    for _, leaf in leaves:
        law = leaf.directional
        if law.model == DirectionalModel.GAUSSIAN_BEAM:
            width = law.effective_divergence_rad
            grids.append(np.linspace(0.0, min(_THETA_MAX, 8.0 * width), 4097))
        elif law.model == DirectionalModel.ETENDUE_LIMITED:
            edge = math.asin(min(1.0, max(0.0, law.numerical_aperture)))
            grids.append(np.linspace(0.0, edge, 2049))
            grids.append(np.array([edge, min(_THETA_MAX, edge * (1 + 1e-9) + 1e-12)]))
    return np.unique(np.concatenate(grids))


def _law_table(theta, intensity):
    """Quantile table, PDF at the quantiles and participation solid angle of one law."""
    sin = np.sin(theta)
    norm = 2 * math.pi * np.trapezoid(intensity * sin, theta)
    if not norm > 0 or not np.isfinite(norm):
        raise ValueError('emitter angular law has no power in the front hemisphere')
    pdf = intensity / norm
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (pdf[1:] * sin[1:] + pdf[:-1] * sin[:-1])
                                            * np.diff(theta)))) * 2 * math.pi
    cdf /= cdf[-1]
    keep = np.concatenate(([True], np.diff(cdf) > 0))
    u = np.linspace(0.0, 1.0, LAW_NODES)
    q_theta = np.interp(u, cdf[keep], theta[keep])
    q_pdf = np.interp(q_theta, theta, pdf)
    solid = 1.0 / (2 * math.pi * np.trapezoid(pdf * pdf * sin, theta))
    return q_theta, q_pdf, solid


def ray_bundle_contract(profile: EmitterProfile, wavelengths_um) -> RayBundleContract:
    """The contract of an EmitterProfile on a transport band grid."""
    wavelengths = tuple(float(w) for w in np.asarray(wavelengths_um, np.float64).reshape(-1))
    if not wavelengths:
        raise ValueError('a ray bundle needs at least one transport band')
    leaves = _leaves(profile)
    coherence = {_COHERENCE[leaf.phase.model] for _, leaf in leaves}
    if len(coherence) != 1:
        raise ValueError(f'{profile.name}: composite mixes coherent and incoherent components')
    coherence = coherence.pop()
    if coherence is BundleCoherence.COHERENT and len(leaves) != 1:
        raise ValueError(f'{profile.name}: a coherent bundle must have one component')
    for _, leaf in leaves:
        if leaf.directional.model in (DirectionalModel.MEASURED, DirectionalModel.PROJECTIVE):
            raise ValueError(f'{leaf.name}: {leaf.directional.model.value} angular law is not a '
                             'declarable surface emission law')
        if leaf.polarization.mode in (PolarizationMode.RADIAL, PolarizationMode.AZIMUTHAL):
            raise ValueError(f'{leaf.name}: spatially varying polarization needs per-ray modes')
    lead = leaves[0][1]
    phase = complex(math.cos(lead.phase.phase_offset_rad), math.sin(lead.phase.phase_offset_rad))
    modes = tuple((float(w), np.asarray(j, np.complex128) * phase)
                  for w, j in lead.polarization.coherent_mode_decomposition())
    lambertian = all(leaf.directional.model == DirectionalModel.LAMBERTIAN for _, leaf in leaves)
    theta = _theta_grid(leaves)
    laws = [_intensity(leaf.directional, theta) for _, leaf in leaves]
    tables, pdfs, solids = [], [], []
    for wavelength in wavelengths:
        shares = np.array([w * max(0.0, leaf.spectral.power_at(wavelength)) for w, leaf in leaves])
        if not shares.sum() > 0:
            shares = np.array([w for w, _ in leaves], np.float64)
        shares = shares / shares.sum()
        # Mixture of normalized per-component laws: each component's power share sets its weight.
        mixture = np.zeros_like(theta)
        for share, law in zip(shares, laws):
            if share > 0:
                mixture += share * law / (2 * math.pi * np.trapezoid(law * np.sin(theta), theta))
        q_theta, q_pdf, solid = _law_table(theta, mixture)
        tables.append(q_theta); pdfs.append(q_pdf); solids.append(solid)
    angular = AngularLaw(theta=np.ascontiguousarray(tables), pdf=np.ascontiguousarray(pdfs),
                         solid_angle_sr=np.asarray(solids), lambertian=lambertian)
    return RayBundleContract(profile=profile.name, coherence=coherence, polarization_modes=modes,
                             angular=angular, wavelengths_um=wavelengths)


def surface_default_contract(name, wavelengths_um) -> RayBundleContract:
    """A LightSpec surface (configs/lights) declares no angular, coherence or polarization law:
    its surface is what Studio has always launched -- Lambertian, incoherent, unpolarized."""
    return ray_bundle_contract(EmitterProfile(name=name), wavelengths_um)


def bundle_source_block(contract, ray_count, *, coherence_id, axis, tube):
    """(ComplexOperatorStateBlock, mode index per ray) for a coherent bundle of ray_count rays.

    Rays are assigned to polarization modes in contiguous runs proportional to the mode power
    fractions; each mode's power weight is its fraction * N / (its ray count), so the bundle
    carries exactly its power. Mode m has coherence id coherence_id + m."""
    from camera_software.complex_optical_operators import (
        ComplexOperatorStateBlock, ComplexOpticalOperator, ComplexSourceMode, TransverseBasis)
    if contract.coherence is not BundleCoherence.COHERENT:
        raise ValueError('only a coherent bundle binds source modes; incoherent rays keep the '
                         'per-ray path')
    n = int(ray_count)
    weights = np.array([w for w, _ in contract.polarization_modes], np.float64)
    edges = np.rint(np.concatenate(([0.0], np.cumsum(weights) / weights.sum())) * n).astype(int)
    block = ComplexOperatorStateBlock()
    block.add_basis(TransverseBasis.from_direction(axis))
    block.add_operator(ComplexOpticalOperator())
    index = np.zeros(n, np.uint32)
    added = 0
    for m, (weight, jones) in enumerate(contract.polarization_modes):
        count = edges[m + 1] - edges[m]
        if count <= 0:
            continue
        block.add_source_mode(ComplexSourceMode(
            jones=jones, power_weight=weight * n / count, coherence_id=int(coherence_id) + m,
            basis_id=0, tube_area_m2=tube[0], tube_solid_angle_sr=tube[1]))
        index[edges[m]:edges[m + 1]] = added
        added += 1
    return block, index


def submit_ray_bundle(tracer, triangles, tri_ids, contract, ray_budget, *, coherence_id,
                      seed=42, max_bounces=8, min_amplitude=1e-6, max_children=2):
    """Launch one bundle across the given emissive triangles of `tracer`.

    Ray counts follow triangle area, so every ray stands for the same emitting area. A coherent
    bundle binds every ray's unique tag (tri_id << 32 | j) to its polarization mode, coherence
    id and tube before launch; an incoherent bundle binds nothing (rays add in power). The
    tracer's source-mode block is replaced. Returns (submitted rays, tube)."""
    from camera_software.complex_optical_operators import install_source_mode_block
    tris = np.asarray(triangles, np.float64).reshape(-1, 3, 3)
    ids = np.asarray(tri_ids, np.int64).reshape(-1)
    area = 0.5 * np.linalg.norm(np.cross(tris[ids, 1] - tris[ids, 0], tris[ids, 2] - tris[ids, 0]), axis=1)
    if not np.all(area > 0):
        raise ValueError('ray bundle triangles must have positive area')
    counts = np.maximum(1, np.rint(int(ray_budget) * area / area.sum())).astype(int)
    tube = contract.tube(area.sum(), int(counts.sum()))
    if contract.coherence is BundleCoherence.COHERENT:
        normals = np.cross(tris[ids, 1] - tris[ids, 0], tris[ids, 2] - tris[ids, 0])
        axis = normals.sum(axis=0)
        if not np.linalg.norm(axis) > 0:
            raise ValueError('a coherent bundle needs a common emitting direction')
        tags = np.concatenate([(np.uint64(t) << np.uint64(32)) + np.arange(c, dtype=np.uint64)
                               for t, c in zip(ids, counts)])
        block, index = bundle_source_block(contract, len(tags), coherence_id=coherence_id,
                                           axis=axis, tube=tube)
        order = np.argsort(tags)
        install_source_mode_block(tracer, tags[order], block, mode_indices=index[order])
    submitted = 0
    for t, c in zip(ids, counts):
        submitted += int(tracer.submit_emissive_triangles(
            np.array([t], np.int32), int(c), max_bounces=max_bounces, min_amplitude=min_amplitude,
            max_children=max_children, seed=int(seed), unique_tags=True, **contract.launch_kwargs()))
    return submitted, tube
