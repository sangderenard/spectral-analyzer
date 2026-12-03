"""DichroicPrismBack: the three-sensor photon-counting back that fixed:3 transport means."""
import numpy as np

from camera_software.sensor_back import DichroicPrismBack, SensorBackProfile, HookStage
from camera_designer.spectral_sensor_basis import FIXED3_SPECTRAL_GLSL, FIXED3_WAVELENGTHS_NM
from camera_designer.studio_named_emitters import transport_band_edges


def test_prism_partition_is_lossless_and_disjoint():
    nm = np.arange(380.0, 750.01, 0.25)
    sensor = DichroicPrismBack.sensor_of(nm)
    assert (sensor >= 0).all()
    for k in range(3):
        lo, hi = DichroicPrismBack.sensor_range_nm(k)
        inside = (nm >= lo) & ((nm < hi) if k else (nm <= hi))
        assert (sensor[inside] == k).all() and (sensor[~inside] != k).all()
    assert DichroicPrismBack.sensor_of([379.9, 750.1]).tolist() == [-1, -1]
    assert DichroicPrismBack.sensor_of(DichroicPrismBack.LINE_NM).tolist() == [0, 1, 2]


def test_photon_number_and_line_equivalent_weight():
    h, c = 6.62607015e-34, 299792458.0
    assert np.isclose(DichroicPrismBack.photons(1.0, 500.0), 500e-9 / (h * c), rtol=1e-15)
    w = DichroicPrismBack.line_equivalent_weight([650.0, 550.0, 450.0, 620.0, 380.0, 800.0])
    assert w[:3].tolist() == [1.0, 1.0, 1.0]
    assert np.isclose(w[3], 620 / 650) and np.isclose(w[4], 380 / 450) and w[5] == 0.0
    # A deposit E * nm / line read at the line gives the arrival's exact count.
    E, nm = 2.5e-19, 612.0
    deposit = E * DichroicPrismBack.line_equivalent_weight(nm)
    assert np.isclose(DichroicPrismBack.photons(deposit, 650.0), DichroicPrismBack.photons(E, nm), rtol=1e-14)


def test_transport_is_the_prism():
    assert FIXED3_WAVELENGTHS_NM == (650.0, 550.0, 450.0)
    # The fixed:3 bin rule text the shaders compiled before the back owned it.
    assert "return 2.998e17 / ((i == 0) ? 650.0 : ((i == 1) ? 550.0 : 450.0));" in FIXED3_SPECTRAL_GLSL
    assert "return nm >= 600.0 ? 0 : (nm >= 500.0 ? 1 : 2);" in FIXED3_SPECTRAL_GLSL
    assert "float studio_band_photon_weight(float frequency)" in FIXED3_SPECTRAL_GLSL
    for grid in ((.45, .55, .65), (.65, .55, .45)):
        order, edges = transport_band_edges(grid)
        assert edges.tolist() == [380.0, 500.0, 600.0, 750.0]
        assert order.tolist() == np.argsort(grid).tolist()


def test_pipeline_counts_photons_per_sensor():
    back = DichroicPrismBack(SensorBackProfile.raw_passthrough(), res_w=2, res_h=1)
    assert [h.name for h in back._hooks] == ["dichroic_photon_count"]
    assert back._hooks[0].stage == HookStage.RAW_RECEIVED
    power = np.ones((1, 2, 3))
    rate = back.run_pipeline(power)
    expect = DichroicPrismBack.photons(1.0, np.asarray(DichroicPrismBack.LINE_NM))
    assert np.allclose(rate, np.broadcast_to(expect, rate.shape), rtol=1e-15)
    full = DichroicPrismBack.from_profile(res_w=2, res_h=1)
    names = [h.name for h in full._hooks]
    assert names[0] == "dichroic_photon_count" and "develop_digital" in names
    assert full.profile.sensor_chip.cfa_layout == "MONO" and not full.profile.sensor_chip.apply_cfa_weights
