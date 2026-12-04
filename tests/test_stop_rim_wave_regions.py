"""A lens stop's rim painted with wave patches: graph and payload contract (no GPU)."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_software.physical_aperture import LivePhysicalAperture
from camera_software.optical_transport_graph import stop_rim_wave_regions, wave_context_nodes


def stop(radius=3e-3):
    return LivePhysicalAperture.circular_hole("lens.stop", opening_radius_m=radius,
                                               assembly_radius_m=radius + 1e-3, thickness_m=4e-6)


def test_rim_patches_touch_around_the_stop_and_hold_the_stops_centre():
    regions = stop_rim_wave_regions("lens.stop", .02, 3e-3, stop(), patch_radius_m=60e-6,
                                    longitudinal_step_m=1e-6, longitudinal_steps=8)
    assert len(regions) == math.ceil(2 * math.pi * 3e-3 / 120e-6)
    for key, p in regions:
        c = np.asarray(p["center_m"])
        assert c[0] == .02 and math.hypot(c[1], c[2]) == pytest.approx(3e-3)
        assert p["aperture_center_m"] == (.02, 0.0, 0.0)
    spacing = np.linalg.norm(np.asarray(regions[1][1]["center_m"]) - np.asarray(regions[0][1]["center_m"]))
    assert spacing <= 120e-6


def test_painted_patch_payload_is_version_2_with_the_world_centre():
    key, p = stop_rim_wave_regions("s", .02, 3e-3, stop(), patch_radius_m=60e-6,
                                   longitudinal_step_m=1e-6, longitudinal_steps=8)[5]
    nodes, _ = wave_context_nodes(key, 3, **p)
    arena = next(n for n in nodes if n.key.endswith(".arena"))
    payload = np.asarray(arena.parameters["aperture_payload"])
    assert payload.size == 22 and payload[6] == 41505434.0 and payload[7] == 2.0
    np.testing.assert_allclose(payload[19:22], [.02, 0, 0])
    assert arena.parameters["aperture_material"]["painted_center_m"] == (.02, 0.0, 0.0)


def test_centred_aperture_keeps_version_1_and_its_fit_check():
    nodes, _ = wave_context_nodes("c", 3, center_m=(0, 0, 0), axis=(1, 0, 0), radius_m=60e-6,
                                  longitudinal_step_m=1e-6, longitudinal_steps=8,
                                  aperture_material=LivePhysicalAperture.circular_hole(
                                      "c", opening_radius_m=20e-6, assembly_radius_m=50e-6, thickness_m=4e-6),
                                  aperture_center_m=(0, 0, 0))
    payload = np.asarray(next(n for n in nodes if n.key.endswith(".arena")).parameters["aperture_payload"])
    assert payload.size == 19 and payload[7] == 1.0
    with pytest.raises(ValueError, match="does not fit"):
        wave_context_nodes("c", 3, center_m=(0, 0, 0), axis=(1, 0, 0), radius_m=60e-6,
                           longitudinal_step_m=1e-6, longitudinal_steps=8, aperture_material=stop())


def test_a_patch_outside_the_assembly_is_refused():
    with pytest.raises(ValueError, match="outside the aperture assembly"):
        wave_context_nodes("p", 3, center_m=(.02, 3.99e-3, 0), axis=(1, 0, 0), radius_m=60e-6,
                           longitudinal_step_m=1e-6, longitudinal_steps=8, aperture_material=stop(),
                           aperture_center_m=(.02, 0, 0))


def test_aperture_frame_is_the_native_arena_basis():
    # ray_tracer.cpp WaveArena: x = axis x up, y = axis x x; up = +y unless the axis is near +-y.
    for axis, up in (((0, 0, 1), (0, 1, 0)), ((1, 0, 0), (0, 1, 0)), ((0, 1, 0), (1, 0, 0))):
        x, y, z = LivePhysicalAperture.frame(axis)
        np.testing.assert_allclose(x, np.cross(axis, up)); np.testing.assert_allclose(y, np.cross(z, x))
    x, y, _ = LivePhysicalAperture.frame((0, 0, 1))
    np.testing.assert_allclose(x, (-1, 0, 0)); np.testing.assert_allclose(y, (0, -1, 0))


@pytest.mark.parametrize("blades", (5, 6, 7))
def test_iris_edge_patches_sit_on_the_blade_edges_in_the_arena_frame(blades):
    from camera_software.optical_transport_graph import iris_edge_wave_regions
    iris = LivePhysicalAperture.iris("iris", blade_count=blades, opening_radius_m=3e-4, assembly_radius_m=5e-4,
                                     thickness_m=2e-6, rotation_rad=.1)
    centre = np.array((.02, 1e-3, -2e-3)); axis = (1.0, 0.0, 0.0)
    regions = iris_edge_wave_regions("iris", iris, centre, axis, patch_radius_m=25e-6,
                                     longitudinal_step_m=1e-6, longitudinal_steps=4)
    edge = np.linalg.norm(np.diff(iris.edge_segments()[0], axis=0))
    assert len(regions) == blades * math.ceil(edge / 50e-6 - 1e-9)
    ex, ey, ez = LivePhysicalAperture.frame(axis)
    for _key, p in regions:
        local = np.asarray(p["center_m"]) - centre
        assert abs(local @ ez) < 1e-15 and p["aperture_center_m"] == tuple(centre)
        lx, ly = local @ ex, local @ ey; out = np.array((lx, ly)) / math.hypot(lx, ly)
        # open just inside the edge, blade just outside it
        assert iris.open_mask(lx - 1e-6 * out[0], ly - 1e-6 * out[1])
        assert not iris.open_mask(lx + 1e-6 * out[0], ly + 1e-6 * out[1])
        nodes, _ = wave_context_nodes(_key, 1, **p)
        assert next(n for n in nodes if n.key.endswith(".arena")).parameters["aperture_payload"][7] == 2.0
