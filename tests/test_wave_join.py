"""Coherent join of an iris's painted patches (WaveJoinContract, 2026-12-04).

The patches of one iris close together and leave as one field; the join's opening holds
the rays through the open iris away from the patches, so every straight ray gives up the
one share of the light the join's diffracted rays carry (no light is carried twice).
"""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_join_trailer_declares_member_or_opening():
    from camera_software.optical_transport_graph import WAVE_JOIN_TRAILER_MAGIC, WaveJoinContract
    member = WaveJoinContract(join_id=6, reach_m=1e-3, frame_x=(1.0, 0.0, 0.0), center_m=(0.0, 0.0, 5e-7))
    opening = WaveJoinContract(join_id=6, reach_m=1e-3, opening=True)
    for contract, role in ((member, 0.0), (opening, 1.0)):
        tail = contract.trailer()
        assert len(tail) == 11
        assert tail[-1] == WAVE_JOIN_TRAILER_MAGIC and tail[-2] == 11.0
        assert tail[0] == 6.0 and tail[8] == role
    assert member.trailer()[5:8] == (0.0, 0.0, 5e-7)
    with pytest.raises(ValueError):
        WaveJoinContract(join_id=-1, reach_m=1e-3).trailer()
    with pytest.raises(ValueError):
        WaveJoinContract(join_id=1, reach_m=-1.0).trailer()


def test_opening_region_holds_the_polygon():
    from camera_software.optical_transport_graph import iris_opening_wave_region
    from camera_software.physical_aperture import LivePhysicalAperture
    radius = 0.3e-3
    for n in (5, 6):
        iris = LivePhysicalAperture.iris(f"join.iris{n}", blade_count=n, opening_radius_m=radius,
                                         assembly_radius_m=radius + 0.2e-3, thickness_m=2e-6)
        key, region = iris_opening_wave_region(iris.key, iris, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
                                               longitudinal_step_m=1e-6, longitudinal_steps=4)
        assert key.endswith(".opening")
        # The square region reaches every corner of the opening polygon (opening_radius_m is
        # the polygon's corner radius).
        corners = max(float(np.linalg.norm(p)) for segment in iris.edge_segments() for p in segment)
        assert region["radius_m"] >= corners * (1 - 1e-9)
        assert math.isclose(corners, radius, rel_tol=1e-9)
        ex, _ey, _ez = LivePhysicalAperture.frame((0.0, 0.0, 1.0))
        assert np.allclose(region["aperture_frame_x"], ex)


def test_joined_iris_carries_no_light_twice():
    pytest.importorskip("_spectral_kernels")
    from camera_designer import wave_t4_calibrations as wave
    rows = wave.painted_iris(blades=(6,), radius=0.08e-3, exit_rays_per_contribution=8.0, max_exit_rays=4096)
    led = wave.LEDGER["painted_iris"]["6 blades"]
    r = led["reception"]
    assert led["join"]
    assert r["failed_marches"] == 0
    assert r["join_planes"] == 1
    assert r["joined_classes"] == rows[0]["patches"]
    assert r["join_opening_rays"] > 0 and r["join_opening_refused"] == 0
    assert 0 < r["join_opening_power"] < r["carried_power"]
    # Every straight ray gave up its share: what the diffracted rays carry is taken back,
    # with the straight light counted in two overlapping windows.
    tail = r["join_tail_power"]
    assert tail > 0
    assert r["join_overcarried_power"] <= 1e-9 * tail
    assert math.isclose(r["join_tail_taken_power"], tail + r["join_geometric_excess_power"], rel_tol=1e-6)
    # What leaves is the joined plane's power: its forward cone as straight rays, the rest
    # as diffracted rays.
    out = r["geometric_power"] + r["diffracted_power"]
    assert abs(out - r["join_plane_power"]) <= 0.02 * r["join_plane_power"]
