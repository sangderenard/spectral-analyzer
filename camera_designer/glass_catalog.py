"""The one catalog of optical glasses: measured Sellmeier dispersion, by manufacturer name.

Every index in the optics code comes from here: the thick-lens tracer
(``thick_lens_focus_lab._sellmeier_n``), the camera presets
(``camera_preset.GLASS_CATALOG``), the optical materials
(``optical_material.MATERIAL_CATALOG``) and the stored prescriptions. n_d and the
Abbe number are computed from the Sellmeier law at the Fraunhofer d, F and C
lines, never stored beside it, so they cannot disagree with the dispersion.

    n^2(lambda) = 1 + sum_i B_i lambda^2 / (lambda^2 - C_i),  lambda in um, C_i in um^2

Short names used before this catalog existed ("BK7", "SiO2") are aliases of
the glasses they always meant; an alias never names a second set of data.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

__all__ = ["Glass", "GLASSES", "ALIASES", "glass", "glass_names", "D_LINE_UM", "F_LINE_UM", "C_LINE_UM"]

D_LINE_UM = 0.5875618   # helium d line
F_LINE_UM = 0.4861327   # hydrogen F line
C_LINE_UM = 0.6562725   # hydrogen C line

_SCHOTT_2017 = "SCHOTT Zemax catalog 2017-01-20b (via refractiveindex.info, read 2026-12-02)"
_REPOSITORY = "repository glass table (Schott/Ohara catalog data), carried over unchanged"
_SCHOTT_FILTER_2019 = "SCHOTT optical filter glass data sheet collection 11/2019 (sheet status 2018-12-03), read 2026-12-03"


@dataclass(frozen=True)
class Glass:
    name: str
    B: Tuple[float, float, float]
    C: Tuple[float, float, float]
    source: str

    def n(self, wavelength_um):
        """Refractive index at wavelength(s) in micrometres."""
        l2 = np.asarray(wavelength_um, dtype=np.float64) ** 2
        b1, b2, b3 = self.B
        c1, c2, c3 = self.C
        n2 = 1.0 + b1 * l2 / (l2 - c1) + b2 * l2 / (l2 - c2) + b3 * l2 / (l2 - c3)
        result = np.sqrt(np.maximum(n2, 1.0))
        return float(result) if result.ndim == 0 else result

    @property
    def n_d(self) -> float:
        return self.n(D_LINE_UM)

    @property
    def abbe_d(self) -> float:
        """Abbe number V_d = (n_d - 1) / (n_F - n_C)."""
        return (self.n_d - 1.0) / (self.n(F_LINE_UM) - self.n(C_LINE_UM))

    @property
    def coefficients(self) -> Tuple[float, float, float, float, float, float]:
        return (*self.B, *self.C)


def _g(name, b, c, source=_REPOSITORY):
    return Glass(name, tuple(float(x) for x in b), tuple(float(x) for x in c), source)


GLASSES = {g.name: g for g in (
    _g("N-BK7", (1.03961212, 0.231792344, 1.01046945), (6.00069867e-3, 2.00179144e-2, 1.03560653e2)),
    _g("N-SF11", (1.73759695, 0.313747346, 1.89878101), (1.3188707e-2, 6.23068142e-2, 1.5523629e2)),
    _g("N-SF2", (1.40301821, 0.231767504, 0.939056586), (1.05795466e-2, 4.93226978e-2, 1.12405955e2)),
    _g("N-F2", (1.39757037, 0.159201403, 1.26865430), (9.95906143e-3, 5.46931752e-2, 1.19248346e2)),
    _g("N-SF6", (1.77931763, 0.338149866, 2.08734474), (1.33714182e-2, 6.17533621e-2, 1.74017590e2)),
    _g("FUSED-SILICA", (0.6961663, 0.4079426, 0.8974794), (0.0684043 ** 2, 0.1162414 ** 2, 9.896161 ** 2)),
    _g("N-LASF9", (2.00029547, 0.298926886, 1.80691843), (1.21426017e-2, 5.38736236e-2, 1.56530829e2)),
    _g("SF5", (1.46141885, 0.247713019, 0.949995832), (0.0111826126, 0.0508191367, 112.041888)),
    _g("N-LAK22", (1.14229781, 0.535138441, 1.04088385), (0.00585778594, 0.0198546147, 100.834017)),
    _g("N-SF10", (1.62153902, 0.256287842, 1.64447552), (0.0122241457, 0.0595736775, 147.468793), _SCHOTT_2017),
    _g("N-BAK4", (1.28834642, 0.132817724, 0.945395373), (0.00779980626, 0.0315631177, 105.965875), _SCHOTT_2017),
    # Neutral-density filter glass. Its absorption lives in datasheet_materials (the
    # configs/materials schott_ng1 document); the Sellmeier law is valid 440-1550 nm.
    _g("NG1", (0.8361, 0.4344, 0.8624), (1.081e-2, 1.1185e-2, 100.0), _SCHOTT_FILTER_2019),
)}

# Earlier spellings in this repository, each naming one catalogued glass.
ALIASES = {"BK7": "N-BK7", "NBK7": "N-BK7", "BK-7": "N-BK7",
           "SIO2": "FUSED-SILICA", "SILICA": "FUSED-SILICA", "FUSED SILICA": "FUSED-SILICA"}


def glass(name: str) -> Glass:
    """The catalogued glass for a name or alias, case-insensitively."""
    key = str(name).strip().upper()
    key = ALIASES.get(key, key)
    for canonical, value in GLASSES.items():
        if canonical.upper() == key:
            return value
    raise KeyError(f"unknown glass {name!r}; known: {', '.join(GLASSES)} (aliases {', '.join(ALIASES)})")


def glass_names() -> tuple:
    return tuple(GLASSES)
