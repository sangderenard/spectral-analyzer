"""T1.2 in the native tracer: its laws as C++, and what a body of a scene hands it.

The laws are volume_march.volume_march_equations; `python -m camera_designer.volume_march_native` writes them to
csrc/include/volume_march_laws_generated.h.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER = Path(__file__).resolve().parents[1] / "csrc/include/volume_march_laws_generated.h"
#: the laws a ray needs on its way. `rayleigh` is evaluated here, into the body's table
NATIVE_LAWS = ("face", "turn", "flight", "rayleigh_angle", "henyey_angle", "bend")
PAYLOAD_MAGIC, PAYLOAD_VERSION = 14955., 1.
#: how far apart the table's wavelengths are; the tracer reads between them in a straight line
KNOT_UM = .002


def native_laws():
    """The generated header's text."""
    import sympy as sp
    from camera_designer.volume_march import volume_march_equations
    equations = volume_march_equations()
    lines = ["#pragma once", "/* auto-generated from camera_designer/volume_march.py by",
             " * python -m camera_designer.volume_march_native -- DO NOT EDIT */", "#include <cmath>", "",
             "namespace volume_march_laws {", ""]
    for name in NATIVE_LAWS:
        outputs = [equation.lhs.name for equation in equations[name]]
        inputs = sorted({s.name for equation in equations[name] for s in equation.rhs.free_symbols})
        shared, values = sp.cse([equation.rhs for equation in equations[name]], sp.numbered_symbols("v"))
        lines += [f"struct {name}_result {{ double {', '.join(outputs)}; }};",
                  f"inline {name}_result {name}({', '.join('double ' + x for x in inputs)})", "{"]
        lines += [f"    const double {symbol} = {sp.ccode(value)};" for symbol, value in shared]
        lines += [f"    return {{ {', '.join(sp.ccode(value) for value in values)} }};", "}", ""]
    return "\n".join([*lines, "}  // namespace volume_march_laws", ""])


@dataclass(frozen=True)
class VolumeBody:
    """A closed body of one medium, standing in a scene among its other surfaces.

    `triangles` are its faces' numbers in that scene. A ray's flights inside are recorded unless `record` is false."""
    part: str
    triangles: np.ndarray
    medium: object
    max_events: int = 4096
    record: bool = True

    def payload(self, wavelengths_um):
        """index, scattering and absorption over the visible range, exactly at each lane."""
        lanes = np.asarray(wavelengths_um, np.float64)
        low, high = min(.38, lanes.min()), max(.75, lanes.max())
        knots = np.unique(np.concatenate([lanes, np.linspace(low, high, int(np.ceil((high - low) / KNOT_UM)) + 1)]))
        medium, metres = self.medium, knots * 1e-6
        rows = np.stack([knots, medium.index(metres),
                         *(np.zeros(len(knots)) if of is None else np.broadcast_to(of(metres), knots.shape)
                           for of in (medium.scattering, medium.absorption))], 1)
        phase = medium.phase
        if phase[0] not in ("rayleigh", "henyey-greenstein"):
            raise ValueError(f"{self.part}: T1.2 has no phase function {phase[0]}")
        g = 0. if phase[0] == "rayleigh" else float(phase[1])
        head = [PAYLOAD_MAGIC, PAYLOAD_VERSION, len(knots), self.max_events, float(phase[0] != "rayleigh"), g,
                float(self.record), 0.]
        return np.concatenate([head, rows.reshape(-1)]).astype(np.float32)

    def register(self, tracer, wavelengths_um):
        import _spectral_kernels as native
        return int(tracer.register_tri_group(
            native.TRI_GROUP_ROLE_VOLUME, native.TRI_GROUP_SAMPLE_AREA, np.ascontiguousarray(self.triangles, np.int32),
            parametric_surface={"kind": native.TRI_PARAM_SURFACE_VOLUME_MARCH,
                                "payload_f32": self.payload(wavelengths_um)}))


def placed_volume_bodies(fixtures, retained, first_triangle, triangles_m):
    """The bodies a job's fixtures declare, as faces of the packed scene.

    `volume_bodies` rows are {"part", "start", "count", "medium"}: a run of the fixtures' own triangles, closed and
    wound outward, and what fills it, {"glass": catalogue name} or {"material": library key}. `retained` and
    `first_triangle` say where the packed scene keeps the fixtures' triangles."""
    from camera_designer.volume_march import _check_closed, glass, library_medium
    rows = fixtures.get("volume_bodies") or ()
    where = {int(original): first_triangle + i for i, original in enumerate(retained)} if rows else {}
    bodies = []
    for row in rows:
        extra = set(row) - {"part", "start", "count", "medium", "max_events", "record"}
        if extra or len(row["medium"]) != 1:
            raise ValueError(f"volume body {row.get('part')}: undeclared fields {sorted(extra)} or no single medium")
        (kind, name), = row["medium"].items()
        medium = {"glass": glass, "material": library_medium}[kind](name)
        own = range(int(row["start"]), int(row["start"]) + int(row["count"]))
        faces = np.array([where[i] for i in own if i in where], np.int64)
        if not len(faces):
            raise ValueError(f"volume body {row['part']} has no triangle in the scene")
        _check_closed(np.asarray(triangles_m, np.float64)[faces])
        bodies.append(VolumeBody(str(row["part"]), faces, medium, int(row.get("max_events", 4096)),
                                 bool(row.get("record", True))))
    return tuple(bodies)


if __name__ == "__main__":
    HEADER.write_text(native_laws(), encoding="utf-8", newline="\n")
