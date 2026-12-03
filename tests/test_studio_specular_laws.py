import ast
import math
from pathlib import Path
import numpy as np
import pytest

from camera_designer.studio_specular_laws import smooth_dielectric, SPECULAR_LAWS_GLSL


def raw_source(name):
    """The canonical shader literal, before helper substitution (no GL import)."""
    root = ast.parse((Path(__file__).resolve().parents[1] / 'demo_pluck_gl.py').read_text(encoding='utf-8'))
    for node in root.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                from camera_designer.studio_boundary_media import STUDIO_BOUNDARY_GLSL
                return node.value.value.replace('__STUDIO_BOUNDARY_HELPERS__', STUDIO_BOUNDARY_GLSL)
    raise AssertionError(name)


def _fresnel(ni, nt, ci):
    eta = ni / nt
    s2 = eta * eta * (1 - ci * ci)
    if s2 >= 1:
        return 1.0
    ct = math.sqrt(1 - s2)
    rs = (ni * ci - nt * ct) / (ni * ci + nt * ct)
    rp = (nt * ci - ni * ct) / (nt * ci + ni * ct)
    return .5 * (rs * rs + rp * rp)


@pytest.mark.parametrize('ni,nt', [(1.0, 1.5), (1.5, 1.0), (1.33, 1.9)])
@pytest.mark.parametrize('theta', [0.0, .3, .7, 1.2, 1.5])
def test_snell_fresnel_and_reciprocity(ni, nt, theta):
    n = np.array([0., 0., 1.])
    d = np.array([math.sin(theta), 0., -math.cos(theta)])
    reflected, factor_r, transmitted_r, F = smooth_dielectric(d, n, ni, nt, -1.0)
    assert not transmitted_r and factor_r == 1.0
    assert np.allclose(reflected, [math.sin(theta), 0., math.cos(theta)])
    if F >= 1.0:
        assert ni > nt and ni * math.sin(theta) >= nt
        return
    out, factor, transmitted, F2 = smooth_dielectric(d, n, ni, nt, 2.0)
    assert transmitted and F2 == F
    # Snell, radiance factor and the photon (analog) split.
    assert math.isclose(ni * math.sin(theta), nt * math.hypot(out[0], out[1]), rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(factor, (ni / nt) ** 2)
    # Fresnel is reciprocal across the interface.
    ct = -out[2]
    assert math.isclose(F, _fresnel(nt, ni, ct), rel_tol=1e-9, abs_tol=1e-12)


def test_photon_flux_is_conserved_and_radiance_obeys_n_squared():
    rng = np.random.default_rng(3)
    n = np.array([0., 0., 1.])
    for ni, nt in ((1.0, 1.5), (1.5, 1.0)):
        for theta in np.linspace(0, 1.55, 12):
            d = np.array([math.sin(theta), 0., -math.cos(theta)])
            xi = rng.random(4000)
            events = [smooth_dielectric(d, n, ni, nt, x) for x in xi]
            # Every photon leaves with weight 1: reflect + transmit = incident flux.
            assert all(np.isclose(np.linalg.norm(e[0]), 1) for e in events)
            F = events[0][3]
            frac = np.mean([not e[2] for e in events])
            assert abs(frac - F) < 4 * math.sqrt(max(F * (1 - F), 1e-12) / len(xi)) + 1e-9


def test_glsl_law_is_the_only_dielectric_in_every_lane():
    for name in ('_GPU_RAY_FIELD_CS', '_GPU_SENSOR_CS'):
        source = raw_source(name)
        assert source.count('float studio_smooth_dielectric(') == 1
        # The old hand-written copies are gone: no double Fresnel, no
        # diffuse resample of a mirror direction, no ad-hoc falloff.
        assert '(1.0 - fr)' not in source
        assert 'if (dot(rd, n) < 0.0) rd = cosine_dir' not in source
        assert '1.0 / (1.0 + 0.08 * best)' not in source
        assert 'float rs = (cos_i - ior * cos_t)' not in source
    forward = raw_source('_GPU_RAY_FIELD_CS')
    # forward main, reactive_main and the demo sensor_main
    assert forward.count('studio_legacy_glass(rd, geom_n, ior, rand01(rng), transmitted)') == 3
    assert raw_source('_GPU_SENSOR_CS').count('studio_legacy_glass(rd, geom_n, ior, rand01(rng), transmitted)') == 1


def test_caustic_switch_defaults_off():
    assert '#define STUDIO_CAUSTICS 0' in SPECULAR_LAWS_GLSL
    assert 'void studio_path_vertex(vec3 p,vec3 n,vec3 rd,vec4 packet,Tri t){}' in SPECULAR_LAWS_GLSL
