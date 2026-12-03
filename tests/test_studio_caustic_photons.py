import math
import pytest

from camera_designer import studio_caustic_photons as cp


def test_radius_schedule_is_the_knaus_zwicker_recurrence():
    alpha = 2 / 3
    radii = cp.radius_schedule(.01, alpha, 4000)
    assert radii[0] == .01
    for k in (1, 7, 100):
        assert math.isclose(radii[k] ** 2, radii[k - 1] ** 2 * (k + alpha) / (k + 1), rel_tol=1e-12)
    # Closed form of the native law: r ~ R0 (k+1)^((alpha-1)/2) up to a constant.
    ratio = [radii[k] / (k + 1) ** ((alpha - 1) / 2) for k in (1000, 2000, 3999)]
    assert max(ratio) / min(ratio) < 1.001
    assert all(b < a for a, b in zip(radii, radii[1:]))


def test_flux_scale_carries_area_radiance_roots_to_watts():
    # beta = area * L / count with cosine directions: total flux pi * area * L.
    assert math.isclose(cp.flux_scale(4096, 65536), math.pi / 16)
    with pytest.raises(ValueError):
        cp.flux_scale(4096, 65537)


def test_settings_default_and_escape():
    assert cp.settings({}, default_on=False) is None
    assert cp.settings({'caustic_photons': False}, default_on=True) is None
    on = cp.settings({}, default_on=True)
    assert on['rays'] == 65536 and on['version'] == 1
    assert cp.settings({'caustic_photons': {'rays': 4096}}, default_on=True)['rays'] == 4096
    for bad in ({'rays': 10}, {'radius_fraction': 0}, {'alpha': 1}, {'unknown': 1}):
        with pytest.raises(ValueError):
            cp.settings({'caustic_photons': bad}, default_on=True)


def test_shader_composition_requires_laws_and_pbr_and_is_single():
    from tests.test_studio_specular_laws import raw_source
    from camera_designer.studio_opaque_pbr import with_opaque_pbr
    forward = cp.with_caustic_photons(with_opaque_pbr(raw_source('_GPU_RAY_FIELD_CS')), camera=False)
    assert forward.count('#define STUDIO_CAUSTICS 1') == 1
    assert forward.index('#define STUDIO_CAUSTICS 1') < forward.index('#define STUDIO_CAUSTICS 0')
    with pytest.raises(ValueError):
        cp.with_caustic_photons(forward, camera=False)
    with pytest.raises(ValueError):
        cp.with_caustic_photons(raw_source('_GPU_SENSOR_CS'), camera=True)
    camera = cp.with_caustic_photons(with_opaque_pbr(raw_source('_GPU_SENSOR_CS'), camera=True), camera=True)
    assert camera.index('bool studio_pbr_opaque(') < camera.index('void studio_caustic_visit(') < camera.index('void main() {')
    # The grid read and the air glow are compiled out, not weighted to zero.
    assert '#if STUDIO_CAUSTICS' in camera and 'STUDIO_CAUSTICS == 0 && in_box' in camera


def test_photon_and_gather_vertices_see_exact_spheres():
    # Exact (parametric) spheres are patched in at the geometry seam before the
    # photon layers are composed. Every hit the photon pass tags, and every
    # camera vertex that gathers, must take the analytic normal; a raw
    # load_tri read at a hit would put photons on the degenerate owner record.
    from tests.test_studio_specular_laws import raw_source
    from camera_designer.studio_opaque_pbr import with_opaque_pbr
    from camera_designer.studio_sphere_regions import with_sphere_regions
    forward = cp.with_caustic_photons(with_opaque_pbr(with_sphere_regions(raw_source('_GPU_RAY_FIELD_CS'))), camera=False)
    camera = cp.with_caustic_photons(with_opaque_pbr(with_sphere_regions(raw_source('_GPU_SENSOR_CS')), camera=True), camera=True)
    for source in (forward, camera):
        assert source.count('if(studio_sphere_hit(si,ro,rd,ht) && ht<best)') == 1
        helper = source.index('Tri studio_hit_tri(')
        reads = [i for i in range(len(source)) if source.startswith('load_tri(', i)
                 and not source.startswith('Tri load_tri(', i - 4)]
        stray = [source[source.rfind('\n', 0, i) + 1:source.find('\n', i)].strip() for i in reads
                 if not helper < i < source.index('\n}\n', helper)]
        # The only other read is the area emitter's radiance; emitters are never exact spheres.
        assert all('studio_emitter_radiance(load_tri(area_tri)' in s or s.startswith('//') for s in stray), stray
    assert 'studio_path_vertex(hp, n, rd, packet, tri);' in forward
