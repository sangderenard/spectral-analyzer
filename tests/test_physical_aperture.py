import math
import numpy as np
import pytest

from camera_software.optical_transport_graph import (
    OpticalExecutionDomain,
    wave_context_nodes,
)
from camera_software.physical_aperture import (
    APERTURE_PAYLOAD_MAGIC,
    APERTURE_PAYLOAD_VALUES,
    AperturePattern,
    LivePhysicalAperture,
)


def _iris():
    return LivePhysicalAperture.iris(
        "bench.iris",
        blade_count=8,
        opening_radius_m=2.0e-3,
        assembly_radius_m=8.0e-3,
        thickness_m=0.5e-3,
        rotation_rad=0.125,
    )


def test_live_aperture_has_one_geometry_and_wave_authority():
    aperture = _iris()
    vertices, normals = aperture.triangle_mesh(z_center_m=0.015)
    payload = aperture.wave_payload((0.0, 0.0, 2.0))

    assert vertices.shape == (8 * 12, 9)
    assert normals.shape == (8 * 12, 3)
    assert np.ptp(vertices.reshape(-1, 3)[:, 2]) == pytest.approx(
        aperture.thickness_m
    )
    assert payload.shape == (APERTURE_PAYLOAD_VALUES,)
    assert payload[6] == APERTURE_PAYLOAD_MAGIC
    assert int(payload[8]) == int(AperturePattern.IRIS_POLYGON)
    assert payload[16] == pytest.approx(aperture.thickness_m)
    assert aperture.graph_parameters()["ideal_mask"] is False


def test_wave_graph_retains_live_aperture_contract_and_fixed_payload():
    aperture = _iris()
    nodes, _ = wave_context_nodes(
        "blade-interaction",
        1,
        center_m=(0.0, 0.0, 0.0),
        radius_m=0.01,
        longitudinal_step_m=0.5e-3,
        longitudinal_steps=8,
        aperture_material=aperture,
    )
    arena = next(
        node for node in nodes
        if node.domain is OpticalExecutionDomain.T4_WAVE_ARENA
    )
    assert arena.parameters["aperture_material"]["key"] == "bench.iris"
    assert arena.parameters["aperture_material"]["ideal_mask"] is False
    assert len(arena.parameters["aperture_payload"]) == APERTURE_PAYLOAD_VALUES


def test_repeated_crt_patterns_share_the_live_wave_abi():
    for pattern in (
        AperturePattern.SHADOW_MASK,
        AperturePattern.SLOT_MASK,
        AperturePattern.APERTURE_GRILLE,
    ):
        aperture = LivePhysicalAperture(
            key=f"crt.{pattern.name.lower()}",
            pattern=pattern,
            opening_x_m=0.08e-3,
            opening_y_m=0.16e-3,
            pitch_x_m=0.28e-3,
            pitch_y_m=0.42e-3,
            assembly_radius_m=0.01,
            thickness_m=0.12e-3,
            material_name="invar",
            material_n_real=2.5,
            material_n_imag=3.5,
        )
        payload = aperture.wave_payload()
        assert len(payload) == APERTURE_PAYLOAD_VALUES
        assert int(payload[8]) == int(pattern)


def test_canonical_scientific_aperture_factories_share_material_contract():
    circular = LivePhysicalAperture.circular_hole(
        "bench.circular",
        opening_radius_m=2.0e-3,
        assembly_radius_m=8.0e-3,
        thickness_m=0.5e-3,
        display_segments=48,
    )
    holes = LivePhysicalAperture.circular_hole_array(
        "bench.holes",
        hole_radius_m=0.08e-3,
        pitch_x_m=0.28e-3,
        pitch_y_m=0.32e-3,
        assembly_radius_m=8.0e-3,
        thickness_m=0.1e-3,
    )
    slots = LivePhysicalAperture.slot_array(
        "bench.slots",
        slot_width_m=0.10e-3,
        slot_height_m=0.22e-3,
        pitch_x_m=0.30e-3,
        pitch_y_m=0.40e-3,
        assembly_radius_m=8.0e-3,
        thickness_m=0.1e-3,
    )
    grating = LivePhysicalAperture.grating(
        "bench.grating",
        slit_width_m=0.10e-3,
        pitch_m=0.30e-3,
        assembly_radius_m=8.0e-3,
        thickness_m=0.1e-3,
    )

    vertices, normals = circular.triangle_mesh()
    assert vertices.shape == (48*12, 9)
    assert normals.shape == (48*12, 3)
    for aperture in (circular, holes, slots, grating):
        assert bool(aperture.open_mask(0.0, 0.0))
        assert aperture.graph_parameters()["ideal_mask"] is False
    assert not bool(circular.open_mask(3.0e-3, 0.0))
    assert not bool(holes.open_mask(0.14e-3, 0.16e-3))
    assert not bool(slots.open_mask(0.15e-3, 0.20e-3))
    assert not bool(grating.open_mask(0.15e-3, 0.0))


def test_repeated_factory_rejects_zero_material_web():
    with pytest.raises(ValueError, match="finite material"):
        LivePhysicalAperture.grating(
            "bad.grating",
            slit_width_m=0.30e-3,
            pitch_m=0.30e-3,
            assembly_radius_m=8.0e-3,
            thickness_m=0.1e-3,
        )


def test_native_material_operator_is_reciprocal_and_not_an_ideal_mask():
    kernels = pytest.importorskip("_spectral_kernels")
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf

    wavelength = np.asarray([550.0e-9], np.float64)
    frequency = 299_792_458.0 / wavelength
    zero = np.zeros((1, 1), np.float64)
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(
        zero, zero, zero, frequency
    )
    tracer = kernels.RayTracer(
        1,
        np.asarray([[0., 0., 0., 1., 0., 0., 1., 1., 0.]], np.float64),
        np.asarray([[0., 0., 1.]], np.float64),
        mat_idx, mat_buf, int(mat_count), frequency,
        299_792_458.0, np.zeros(1, np.float64),
    )
    aperture = LivePhysicalAperture.iris(
        "reciprocal.iris",
        blade_count=8,
        opening_radius_m=4.0e-6,
        assembly_radius_m=14.0e-6,
        thickness_m=0.2e-6,
        material_n_real=1.45,
        material_n_imag=0.02,
    )
    payload = aperture.wave_payload()
    forward_re = np.ones((1, 32, 32), np.float32)
    forward_im = np.zeros_like(forward_re)
    reverse_re, reverse_im = forward_re.copy(), forward_im.copy()
    forward = tracer.t4_apply_aperture_material(
        1, 32, 32, 1.0e-6, aperture.thickness_m, 1,
        wavelength, payload, forward_re, forward_im,
    )
    tracer.t4_apply_aperture_material(
        1, 32, 32, 1.0e-6, aperture.thickness_m, -1,
        wavelength, payload, reverse_re, reverse_im,
    )

    # The clear center remains untouched. A blade sample has finite,
    # non-binary complex transmission and reciprocal phase.
    assert forward_re[0, 16, 16] == pytest.approx(1.0)
    blade = (16, 26)
    forward_value = complex(
        forward_re[(0, *blade)], forward_im[(0, *blade)]
    )
    reverse_value = complex(
        reverse_re[(0, *blade)], reverse_im[(0, *blade)]
    )
    assert 0.0 < abs(forward_value) < 1.0
    assert reverse_value == pytest.approx(forward_value.conjugate(), rel=1.0e-5)
    assert forward["absorbed_power"] > 0.0
    assert forward["ideal_mask"] is False


@pytest.mark.parametrize("factory", ["circular", "holes", "slots", "grating"])
def test_native_scientific_scrims_have_open_and_finite_material_sites(factory):
    kernels = pytest.importorskip("_spectral_kernels")
    from ray_tracer_bridge import per_tri_spectral_to_mat_buf

    wavelength = np.asarray([550.0e-9], np.float64)
    frequency = 299_792_458.0/wavelength
    zero = np.zeros((1, 1), np.float64)
    mat_idx, mat_buf, mat_count = per_tri_spectral_to_mat_buf(
        zero, zero, zero, frequency,
    )
    tracer = kernels.RayTracer(
        1,
        np.asarray([[0., 0., 0., 1., 0., 0., 1., 1., 0.]], np.float64),
        np.asarray([[0., 0., 1.]], np.float64),
        mat_idx, mat_buf, int(mat_count), frequency,
        299_792_458.0, np.zeros(1, np.float64),
    )
    common = dict(
        assembly_radius_m=15.0e-6,
        thickness_m=0.2e-6,
        material_n_real=1.45,
        material_n_imag=0.02,
    )
    if factory == "circular":
        aperture = LivePhysicalAperture.circular_hole(
            "native.circular", opening_radius_m=3.0e-6, **common,
        )
        material_site = (16, 24)
    elif factory == "holes":
        aperture = LivePhysicalAperture.circular_hole_array(
            "native.holes", hole_radius_m=1.0e-6,
            pitch_x_m=6.0e-6, pitch_y_m=6.0e-6, **common,
        )
        material_site = (16, 18)
    elif factory == "slots":
        aperture = LivePhysicalAperture.slot_array(
            "native.slots", slot_width_m=2.0e-6, slot_height_m=3.0e-6,
            pitch_x_m=6.0e-6, pitch_y_m=6.0e-6, **common,
        )
        material_site = (16, 18)
    else:
        aperture = LivePhysicalAperture.grating(
            "native.grating", slit_width_m=2.0e-6, pitch_m=6.0e-6,
            **common,
        )
        material_site = (16, 18)
    re = np.ones((1, 32, 32), np.float32)
    im = np.zeros_like(re)
    result = tracer.t4_apply_aperture_material(
        1, 32, 32, 1.0e-6, aperture.thickness_m, 1,
        wavelength, aperture.wave_payload(), re, im,
    )

    # The painter averages each pixel over its cell (wave_t4.cpp
    # aperture_material_exact, since 236bcec): t = f + (1 - f) t_material for
    # open fraction f. The plate centre is index 15.5, so pixel (16, 16) is the
    # cell [0, 1] x [0, 1] um: open for the 3 um hole, the 1 x 1.5 um slot
    # half-widths and the 1 um half-slit; a quarter disk (f = pi/4) for the
    # 1 um holes, which no 1 um pixel fits inside. The material sites are
    # wholly material. The painter measures a cut cell on a kSub = 8 lattice,
    # so f holds to 1 / (2 kSub).
    t_material = complex(re[(0, *material_site)], im[(0, *material_site)])
    assert 0.0 < abs(t_material) < 1.0
    f = math.pi/4 if factory == "holes" else 1.0
    t_open = complex(re[0, 16, 16], im[0, 16, 16])
    tolerance = 1e-6 if f == 1.0 else abs(1.0 - t_material) / 16
    assert abs(t_open - (f + (1.0 - f) * t_material)) <= tolerance
    assert result["absorbed_power"] > 0.0


def _blade_occupancy(world_vertices, normals, axis, points):
    """Whether each world point lies in a blade's top face (normal along the axis)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    tris = world_vertices.reshape(-1, 3, 3)[normals @ axis > 0.999]
    inside = np.zeros(len(points), bool)
    for a, b, c in tris:
        e1, e2 = b - a, c - a
        # Barycentric coordinates of the points projected on the face's plane.
        n = np.cross(e1, e2); nn = n @ n
        rel = points - a
        u = np.einsum('ij,j->i', np.cross(rel, e2), n) / nn
        v = np.einsum('ij,j->i', np.cross(e1, rel), n) / nn
        inside |= (u >= 0) & (v >= 0) & (u + v <= 1)
    return inside


@pytest.mark.parametrize("blades", [5, 6])
@pytest.mark.parametrize("axis", [(0.0, 0.0, 1.0), (0.3, -0.2, 0.93)])
def test_the_world_mesh_lies_where_the_arena_pattern_puts_the_blades(blades, axis):
    from camera_software.physical_aperture import LivePhysicalAperture
    iris = LivePhysicalAperture.iris("mesh.frame", blade_count=blades, opening_radius_m=1.0e-3,
                                     assembly_radius_m=2.0e-3, thickness_m=1.0e-4, rotation_rad=0.3)
    centre = np.array((0.01, -0.02, 0.03))
    vertices, normals = iris.triangle_mesh(axis=axis, center_m=centre)
    ex, ey, ez = LivePhysicalAperture.frame(axis)
    rng = np.random.default_rng(blades)
    # Inside the outer n-gon (the analytic assembly is its circumscribed circle).
    r = 1.9e-3 * math.cos(math.pi / blades) * np.sqrt(rng.uniform(0, 1, 4000))
    phi = rng.uniform(0, 2 * math.pi, 4000)
    x, y = r * np.cos(phi), r * np.sin(phi)
    top = centre + x[:, None] * ex + y[:, None] * ey + 0.5e-4 * ez
    blade = _blade_occupancy(vertices, normals, axis, top)
    assert np.array_equal(blade, ~np.asarray(iris.open_mask(x, y)))
