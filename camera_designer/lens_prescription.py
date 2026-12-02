"""Lens prescriptions: a lens written the way optical designers write one.

A prescription is an ordered list of surfaces from the scene side to the film:
each with a signed radius of curvature (0 for a flat), the axial distance to
the next surface, the glass after it (``None`` for air, a name from
``glass_catalog`` otherwise), a clear semi-diameter and a conic constant. One
surface is the aperture stop. The last thickness is the back focal distance to
the film. Units are metres.

Nothing here approximates the lens. ``compound_lens()`` builds the existing
``CompoundLens`` from it with each glass's index at the requested wavelength,
so the thick-lens trace is the authority on everything a prescription does.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from typing import Optional

import numpy as np

from .compound_optics import ApertureStop, CentralObscuration, CompoundLens, ConicMirror, ConicSurface
from .glass_catalog import D_LINE_UM, glass

__all__ = ["Surface", "Prescription", "PRESCRIPTION_SCHEMA"]

PRESCRIPTION_SCHEMA = "lens-prescription-v1"


@dataclass(frozen=True)
class Surface:
    radius: float                 # signed radius of curvature, m; 0 = flat; + = centre toward the film
    thickness: float              # axial distance to the next surface (or the film), m
    glass: Optional[str] = None   # medium after this surface; None = air
    semi_diameter: float = 0.0    # clear aperture radius, m; 0 = unlimited
    conic: float = 0.0
    stop: bool = False            # the aperture stop (a plane; radius and glass ignored)
    mirror: bool = False          # reflects; the thickness after it is negative when light turns back
    obscuration: float = 0.0      # on the stop: radius of the central disc in shadow (a secondary mirror)

    def to_dict(self) -> dict:
        return {"radius_m": self.radius, "thickness_m": self.thickness, "glass": self.glass,
                "semi_diameter_m": self.semi_diameter, "conic": self.conic, "stop": self.stop,
                "mirror": self.mirror, "obscuration_m": self.obscuration}

    @classmethod
    def from_dict(cls, value: dict) -> "Surface":
        return cls(float(value["radius_m"]), float(value["thickness_m"]), value.get("glass"),
                   float(value.get("semi_diameter_m", 0.0)), float(value.get("conic", 0.0)), bool(value.get("stop", False)),
                   bool(value.get("mirror", False)), float(value.get("obscuration_m", 0.0)))


@dataclass(frozen=True)
class Prescription:
    key: str
    name: str
    family: str
    surfaces: tuple
    f_number: float
    field_half_angle_rad: float   # the field the design covers, from the axis
    projection: str = "rectilinear"
    notes: str = ""
    design: dict = field(default_factory=dict)   # targets and measured performance, written by lens_design

    def __post_init__(self):
        stops = [s for s in self.surfaces if s.stop]
        if len(stops) != 1:
            raise ValueError(f"{self.key}: a prescription has exactly one aperture stop")
        for s in self.surfaces:
            if s.glass is not None:
                glass(s.glass)   # refuses an uncatalogued glass
            if s.mirror and s.glass is not None:
                raise ValueError(f"{self.key}: a front-surface mirror sits in air; a Mangin mirror is a glass surface then a mirror")
            if not (math.isfinite(s.radius) and math.isfinite(s.thickness)):
                raise ValueError(f"{self.key}: surface values must be finite")

    # ── geometry ──────────────────────────────────────────────────────────
    @property
    def vertex_x(self) -> np.ndarray:
        """Axial position of every surface, the first at 0."""
        return np.concatenate([[0.0], np.cumsum([s.thickness for s in self.surfaces[:-1]])])

    @property
    def film_x(self) -> float:
        return float(sum(s.thickness for s in self.surfaces))

    @property
    def total_track(self) -> float:
        return self.film_x

    def index_after(self, i: int, wavelength_um: float = D_LINE_UM) -> float:
        name = self.surfaces[i].glass
        return 1.0 if name is None else float(glass(name).n(wavelength_um))

    def compound_lens(self, wavelength_um: float = D_LINE_UM, *, obscured: bool = True) -> CompoundLens:
        """The existing thick-lens tracer's model of this prescription at one wavelength.

        ``obscured=False`` leaves out a central obscuration's shadow, as design does: the
        obscuration removes light, not aberration, and the chief ray it hides is still the
        reference every other ray is measured against.
        """
        lens = CompoundLens()
        n_before = 1.0
        for i, (s, x) in enumerate(zip(self.surfaces, self.vertex_x)):
            if s.stop:
                if obscured and s.obscuration > 0:
                    lens.add(CentralObscuration(x_pos=float(x) - 1e-6, r_block=float(s.obscuration), n_medium=n_before))
                lens.add(ApertureStop(x_pos=float(x), r_clear=float(s.semi_diameter), n_medium=n_before))
                continue
            if s.mirror:
                lens.add(ConicMirror(x_pos=float(x), R_curvature=float(s.radius), aperture_r=float(s.semi_diameter),
                                     conic_k=float(s.conic), n_medium=n_before))
                continue
            n_after = self.index_after(i, wavelength_um)
            lens.add(ConicSurface(x_pos=float(x), R_curvature=float(s.radius), n_before=n_before,
                                  n_after=n_after, aperture_r=float(s.semi_diameter), conic_k=float(s.conic)))
            n_before = n_after
        return lens

    def scaled(self, factor: float) -> "Prescription":
        """The same form at another size: every length times ``factor``."""
        return replace(self, surfaces=tuple(replace(s, radius=s.radius * factor, thickness=s.thickness * factor,
                                                    semi_diameter=s.semi_diameter * factor) for s in self.surfaces))

    def with_surfaces(self, surfaces) -> "Prescription":
        return replace(self, surfaces=tuple(surfaces))

    # ── storage ───────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {"schema": PRESCRIPTION_SCHEMA, "key": self.key, "name": self.name, "family": self.family,
                "f_number": self.f_number, "field_half_angle_rad": self.field_half_angle_rad,
                "projection": self.projection, "notes": self.notes, "design": self.design,
                "surfaces": [s.to_dict() for s in self.surfaces]}

    @classmethod
    def from_dict(cls, value: dict) -> "Prescription":
        if value.get("schema") != PRESCRIPTION_SCHEMA:
            raise ValueError("not a lens prescription")
        return cls(value["key"], value["name"], value["family"], tuple(Surface.from_dict(s) for s in value["surfaces"]),
                   float(value["f_number"]), float(value["field_half_angle_rad"]), value.get("projection", "rectilinear"),
                   value.get("notes", ""), dict(value.get("design", {})))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1)
