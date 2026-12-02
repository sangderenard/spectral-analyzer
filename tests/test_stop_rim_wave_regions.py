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
