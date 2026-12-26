"""One sensor table for Studio and native: the declared sensors, one arrival ABI, one reduction.

Sensors (owner, 2026-12-04: MeshBack beside VectorBack) are declared surfaces of the scene:

* ``MeshBack`` -- its subject triangles and a (u, v) per vertex;
* ``VectorBack`` -- the subject triangle range it ``owner``-s, read in its plane frame (s, t).
  A VectorBack with no owner is a bare plane, not a surface, and is not a member here.

A sensor does not occlude and does not change transport: an arrival is light touching one of
its triangles, whatever the triangle's material then does.  Colocated with a card it reads what
touches the card; at a stand-in camera's film position it reads what that camera's lens brings.

Table: a sensor's group id is its index in the declaration.  ``triangle_groups(n)`` is the group
of each packed triangle row, -1 elsewhere -- the per-triangle layout of native's UV integrator
(``tri_uv_group_of_tri``); as uint32 the -1 is 0xFFFFFFFF.

Arrival ABI, both backends: ``csrc/include/bdpt_record.h``.  One ``PathVertex`` per arrival
(``tri_id`` the packed row, ``group_id``, ``pos``, ``dir_in`` the propagation direction,
``path_length_m``, ``bounce_index``, ``side``) and one ``EndpointRecord`` per (arrival, band) with
``vertex_index`` that PathVertex, ``band_id`` an index into the job's bands and the band's complex
amplitude.  Path lengths are optical (phase and time of flight = path / c).  No abs, no
quantisation, no band collapse at deposit (the parity plan in demo_pluck_gl's forward shader).

Reduction (the default: the hologram integrated down into less data): per sensor and population,
on the sensor's declared cells x the job's bands, the coherent field sum(a), the intensity
sum(|a|^2) and the arrival count.  Different bands do not interfere, so a band is always an axis
of its own and a MeshBack in the table declares no wavelength bins.
"""
from __future__ import annotations

import numpy as np

from bdpt_integrator import ENDPOINT_DTYPE
from camera_software.sensor_back import LIGHT_SPEED_M_S, MeshBack, VectorBack

VERSION = 'multisensor-v1'
NO_GROUP = -1

# PathVertex, csrc/include/bdpt_record.h (80 bytes)
PATH_VERTEX_DTYPE = np.dtype([
    ("pos", np.float32, (3,)),
    ("path_length_m", np.float32),
    ("normal", np.float32, (3,)),
    ("pdf_fwd", np.float32),
    ("dir_in", np.float32, (3,)),
    ("pdf_rev", np.float32),
    ("dir_out", np.float32, (3,)),
    ("tri_id", np.int32),
    ("group_id", np.int32),
    ("bounce_index", np.int32),
    ("side", np.int32),
    ("flags", np.uint32),
])
assert PATH_VERTEX_DTYPE.itemsize == 80, "PathVertex dtype size mismatch"

KINDS = {"mesh": MeshBack, "vector": VectorBack}


class Multisensor:
    """The declared sensors of one scene, their packed rows and the reduction of their arrivals."""

    MAPPING_VERSION = 1

    def __init__(self, sensors):
        sensors = list(sensors)
        if not sensors:
            raise ValueError("a multisensor declares at least one sensor")
        seen = set()
        for back in sensors:
            if isinstance(back, MeshBack):
                if "wavelength_nm" in back.bins:
                    raise ValueError("a multisensor's band axis is the job's bands: no wavelength_nm bins")
            elif isinstance(back, VectorBack):
                if back.owner is None or not back.integrate:
                    raise ValueError("a vector back in a multisensor owns triangles and integrates")
            else:
                raise ValueError("multisensor members are MeshBack or VectorBack")
            ordinals = set(self._ordinals(back).tolist())
            if seen & ordinals:
                raise ValueError("a triangle belongs to at most one sensor")
            seen |= ordinals
        self.sensors = sensors
        self.rows = [None] * len(sensors)

    @staticmethod
    def _ordinals(back):
        if isinstance(back, MeshBack):
            return back.triangles
        return np.arange(back.owner["start"], back.owner["start"] + back.owner["count"], dtype=np.int64)

    def ordinals(self, k: int) -> np.ndarray:
        """Subject triangle ordinals of sensor ``k`` (declaration order)."""
        return self._ordinals(self.sensors[k])

    # ── Declaration ──────────────────────────────────────────────────────────

    def mapping(self) -> dict:
        kind = {MeshBack: "mesh", VectorBack: "vector"}
        return {"version": self.MAPPING_VERSION,
                "sensors": [{"kind": kind[type(b)], "back": b.mapping()} for b in self.sensors]}

    @classmethod
    def from_mapping(cls, value) -> "Multisensor":
        if (not isinstance(value, dict) or set(value) != {"version", "sensors"}
                or value["version"] != cls.MAPPING_VERSION or not isinstance(value["sensors"], list)):
            raise ValueError("invalid multisensor declaration")
        sensors = []
        for item in value["sensors"]:
            if not isinstance(item, dict) or set(item) != {"kind", "back"} or item["kind"] not in KINDS:
                raise ValueError("a multisensor member is {kind: mesh|vector, back}")
            sensors.append(KINDS[item["kind"]].from_mapping(item["back"]))
        return cls(sensors)

    # ── Binding to the packed scene ──────────────────────────────────────────

    def bind(self, k: int, rows, v0, e1, e2) -> None:
        """Packed rows of sensor ``k``'s ordinals (declaration order) and their geometry."""
        rows = np.asarray(rows, np.int64).reshape(-1)
        if len(rows) != len(self.ordinals(k)) or len(np.unique(rows)) != len(rows):
            raise ValueError("a sensor binds one distinct packed row per triangle")
        back = self.sensors[k]
        if isinstance(back, MeshBack):
            back.bind_packed(rows, v0, e1, e2)
        self.rows[k] = rows

    def triangle_groups(self, n_tris: int) -> np.ndarray:
        """Group of each packed triangle row (int32, NO_GROUP elsewhere)."""
        table = np.full(int(n_tris), NO_GROUP, np.int32)
        for k, rows in enumerate(self.rows):
            if rows is None:
                raise ValueError(f"sensor {k} is not bound to its packed triangles")
            if np.any(rows < 0) or np.any(rows >= n_tris) or np.any(table[rows] != NO_GROUP):
                raise ValueError("sensor rows must be distinct packed triangles")
            table[rows] = k
        return table

    # ── Reduction ────────────────────────────────────────────────────────────

    def cells(self, k: int):
        """(name, lo, hi, n) for each cell axis of sensor ``k``, row axis first."""
        back = self.sensors[k]
        if isinstance(back, MeshBack):
            return back.texture_axes()
        hw, hh = back.half_extent
        return [("t", -hh, hh, back.res_h), ("s", -hw, hw, back.res_w)]

    def reduce(self, vertices, endpoints, band_hz, population: int):
        """Per sensor: ``field`` (cells..., bands) complex sum(a), ``intensity`` sum(|a|^2),
        ``arrivals`` (distinct PathVertices) -- one population's hologram, integrated down."""
        vt = np.asarray(vertices)
        ep = np.asarray(endpoints)
        if vt.dtype != PATH_VERTEX_DTYPE or ep.dtype != ENDPOINT_DTYPE:
            raise ValueError("arrivals are PathVertex and EndpointRecord arrays")
        band_hz = np.asarray(band_hz, np.float64).reshape(-1)
        if not len(band_hz) or not np.all(np.isfinite(band_hz) & (band_hz > 0)):
            raise ValueError("bands are positive frequencies (Hz)")
        vi = ep["vertex_index"].astype(np.int64)
        if np.any(vi < 0) or np.any(vi >= len(vt)):
            raise ValueError("every endpoint record names its PathVertex")
        if np.any(ep["band_id"] >= len(band_hz)):
            raise ValueError("endpoint band outside the job's bands")
        v = vt[vi]
        if np.any(v["group_id"] != ep["group_id"]):
            raise ValueError("endpoint record and its PathVertex name different sensors")
        out = []
        for k, back in enumerate(self.sensors):
            sel = ep["group_id"] == k
            e, vv = ep[sel], v[sel]
            band = e["band_id"].astype(np.int64)
            a = e["amp_re"].astype(np.float64) + 1j * e["amp_im"].astype(np.float64)
            power = np.abs(a) ** 2
            if isinstance(back, MeshBack):
                nm = LIGHT_SPEED_M_S * 1e9 / band_hz[band]
                mine, ev = back.events(vv["tri_id"], e["pos"], e["dir"], nm, power, e["pathlen_m"], population)
                if not np.all(mine):
                    raise ValueError(f"sensor {k} records lie on triangles that are not sensor {k}'s")
                coords = [((lo + hi) - back.field(ev, name) if name == "v" else back.field(ev, name))
                          for name, lo, hi, _ in self.cells(k)]                     # row 0 at v = 1
            else:
                if self.rows[k] is None or not np.all(np.isin(vv["tri_id"], self.rows[k])):
                    raise ValueError(f"sensor {k} records lie on triangles that are not sensor {k}'s")
                d = e["pos"].astype(np.float64) - back.center
                coords = [-(d @ back.bitangent), d @ back.tangent]                 # row 0 at +t
            axes = self.cells(k)
            sample = np.stack(coords + [band.astype(np.float64)], axis=1) if len(e) else np.zeros((0, len(axes) + 1))
            bins = [n for *_, n in axes] + [len(band_hz)]
            rng = [(lo, hi) for _, lo, hi, _ in axes] + [(-0.5, len(band_hz) - 0.5)]
            re, _ = np.histogramdd(sample, bins=bins, range=rng, weights=a.real)
            im, _ = np.histogramdd(sample, bins=bins, range=rng, weights=a.imag)
            inten, _ = np.histogramdd(sample, bins=bins, range=rng, weights=power)
            out.append({"field": re + 1j * im, "intensity": inten,
                        "arrivals": int(len(np.unique(e["vertex_index"]))), "population": int(population)})
        return out
