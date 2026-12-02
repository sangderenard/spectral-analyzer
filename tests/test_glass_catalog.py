"""One glass catalog: every reader of glass dispersion gets the same numbers."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_designer.glass_catalog import ALIASES, GLASSES, glass, glass_names


# Manufacturer catalogue n_d and V_d (SCHOTT), to the digits the catalogue prints.
CATALOGUE = {"N-BK7": (1.51680, 64.17), "N-SF10": (1.72828, 28.53), "N-BAK4": (1.56883, 55.98),
             "N-SF11": (1.78472, 25.68), "N-SF6": (1.80518, 25.36), "N-F2": (1.62005, 36.43),
             "FUSED-SILICA": (1.45846, 67.82)}


@pytest.mark.parametrize("name", sorted(CATALOGUE))
def test_sellmeier_reproduces_catalogue_n_d_and_abbe(name):
    n_d, v_d = CATALOGUE[name]
    assert glass(name).n_d == pytest.approx(n_d, abs=6e-6)
    assert glass(name).abbe_d == pytest.approx(v_d, abs=6e-3)


def test_aliases_name_one_glass_each_and_unknowns_are_refused():
    assert glass("BK7") is glass("n-bk7") is GLASSES["N-BK7"]
    assert glass("SiO2") is GLASSES["FUSED-SILICA"]
    assert all(glass(alias).name in GLASSES for alias in ALIASES)
    with pytest.raises(KeyError, match="unknown glass"):
        glass("unobtainium")
    assert "N-SF10" in glass_names() and "N-BAK4" in glass_names()


def test_presets_materials_and_bridge_read_the_catalog():
    from camera_designer.camera_preset import GLASS_CATALOG
    from camera_designer.optical_material import MATERIAL_CATALOG
    for label, name in (("BK7", "N-BK7"), ("SF5", "SF5"), ("SiO2", "FUSED-SILICA")):
        spec, value = GLASS_CATALOG[label], glass(name)
        assert spec.n_d == value.n_d and spec.V_d == value.abbe_d and spec.B == value.B and spec.C == value.C
        assert spec.n_at(.55) == pytest.approx(value.n(.55), abs=1e-15)
    for name in glass_names():
        assert GLASS_CATALOG[name].n_at(.45) == pytest.approx(glass(name).n(.45), abs=1e-15)
    for label, name in (("BK7", "N-BK7"), ("SF5", "SF5"), ("SiO2", "FUSED-SILICA"), ("N-LAK22", "N-LAK22")):
        material = MATERIAL_CATALOG[label]
        assert material.B == glass(name).B and material.C == glass(name).C
        assert material.n_at(.65) == pytest.approx(glass(name).n(.65), abs=1e-15)


def test_tracer_table_reads_the_catalog_without_importing_the_renderer():
    """thick_lens_focus_lab needs native kernels to import; check its table's source text instead."""
    source = (Path(__file__).resolve().parents[1] / "thick_lens_focus_lab.py").read_text(encoding="utf-8")
    assert "from camera_designer.glass_catalog import" in source
    assert '"N-BK7":        (1.03961212' not in source, "no second copy of the coefficients"


def test_index_is_vectorised_and_dispersive():
    wavelengths = np.array([.45, .55, .65])
    n = glass("N-SF10").n(wavelengths)
    assert n.shape == (3,) and np.all(np.diff(n) < 0)
