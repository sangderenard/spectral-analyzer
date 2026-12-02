"""Starting forms for the lens collection, written as designers start them.

Each form is a classical arrangement (achromat, Cooke triplet, Tessar, Petzval,
Double Gauss, telephoto, retrofocus, ...) at a focal length near 100 mm, with
glasses from the catalog and the stop where that form puts it. ``lens_design``
then scales it to the target focal length and optimises it on real rays; the
forms are only where the search begins, so their radii are round numbers.

Lengths are in millimetres here and converted to metres by ``form()``.
"""
from __future__ import annotations

import math

from .lens_prescription import Prescription, Surface

mm = 1e-3


def _s(radius, thickness, glass=None, stop=False):
    return Surface(radius * mm, thickness * mm, glass, 0.0, 0.0, stop)


def stop(thickness):
    return _s(0, thickness, stop=True)


FORMS = {
    # Cemented achromat, stop in front: crown equiconvex, flint behind.
    "achromat": lambda: (stop(2), _s(57.4, 8, "N-BK7"), _s(-44.2, 4, "N-SF2"), _s(-159, 93.5)),
    # Plano-convex singlet, curved side to the scene, stop in front.
    "plano_convex": lambda: (stop(1), _s(51.7, 6, "N-BK7"), _s(0, 96)),
    # Ball lens: a glass sphere with the stop at its centre.
    "ball": lambda: (_s(10, 10, "N-BK7"), stop(10), _s(-10, 5)),
    # Wollaston landscape lens: a meniscus behind a front stop.
    "landscape": lambda: (stop(14), _s(-28, 5, "N-BK7"), _s(-20, 104)),
    # Cooke triplet: crown, flint, crown; stop behind the flint.
    "triplet": lambda: (_s(40, 6, "N-BAK4"), _s(-250, 8), _s(-45, 2, "N-F2"), _s(40, 4), stop(4),
                        _s(150, 6, "N-BAK4"), _s(-35, 85)),
    # Tessar: triplet with a cemented rear doublet.
    "tessar": lambda: (_s(30, 5, "N-LAK22"), _s(150, 5), _s(-60, 1.5, "N-F2"), _s(30, 4), stop(4),
                       _s(-120, 1.5, "N-F2"), _s(30, 6, "N-LAK22"), _s(-40, 85)),
    # Petzval portrait: cemented front achromat, stop, separated rear doublet.
    "petzval": lambda: (_s(60, 9, "N-BK7"), _s(-50, 3, "N-SF2"), _s(-250, 20), stop(20),
                        _s(110, 2.5, "N-SF2"), _s(45, 8), _s(60, 7, "N-BK7"), _s(-120, 60)),
    # Double Gauss (Planar): two meniscus groups facing a central stop.
    "double_gauss": lambda: (_s(60, 8, "N-LASF9"), _s(180, 1), _s(35, 10, "N-LAK22"), _s(80, 2, "N-SF2"),
                             _s(25, 10), stop(10), _s(-25, 2, "N-SF2"), _s(-80, 10, "N-LAK22"), _s(-35, 1),
                             _s(180, 8, "N-LASF9"), _s(-60, 60)),
    # Telephoto: positive front achromat, negative rear group, total track shorter than f.
    "telephoto": lambda: (_s(45, 7, "N-BK7"), _s(-60, 3, "N-SF2"), _s(-400, 4), stop(18),
                          _s(-30, 2, "N-BAK4"), _s(-60, 3, "N-SF2"), _s(-40, 50)),
    # Retrofocus wide: negative front meniscus, positive rear group, back focus longer than f.
    "retrofocus": lambda: (_s(80, 4, "N-BK7"), _s(30, 25), _s(70, 8, "N-SF2"), _s(-200, 10), stop(6),
                           _s(-60, 2, "N-SF6"), _s(40, 9, "N-LAK22"), _s(-40, 1), _s(120, 6, "N-LAK22"), _s(-100, 75)),
}


def form(key: str, name: str, family_form: str, f_number: float, field_half_angle_rad: float,
         projection: str = "rectilinear", notes: str = "") -> Prescription:
    return Prescription(key, name, family_form, tuple(FORMS[family_form]()), f_number, field_half_angle_rad,
                        projection, notes)


def cassegrain(key: str, name: str, focal_length_m: float, f_number: float, field_half_angle_rad: float,
               primary_f_ratio: float = 2.5, back_focus_m: float = .04, notes: str = "",
               ritchey_chretien: bool = True) -> Prescription:
    """A two-mirror Cassegrain mirror lens, in closed form.

    A concave primary of focal length f1 = primary_f_ratio * D (D the aperture) sends light to its
    focus; a convex secondary at distance d in front of it magnifies that image by m = f / f1 and
    relays it through the primary's central hole to the film, ``back_focus_m`` behind the primary:

        d = (m f1 - e) / (m + 1),   s = f1 - d,   s' = d + e,   R1 = -2 f1,   R2 = -2 s s' / (s' - s)

    With a paraboloid primary (k1 = -1) and a hyperboloid secondary k2 = -((m + 1) / (m - 1))^2
    the axial image is free of spherical aberration (the classical Cassegrain). The
    Ritchey-Chretien conics also remove third-order coma (B = s', the secondary-to-focus distance):

        k1 = -1 - 2 B / (d m^3),   k2 = -1 - 2 / (m - 1)^3 * (m (2 m - 1) + B / d)
 The secondary's
    shadow is the central obscuration; its size is the converging beam's width at the secondary
    plus the field. The stop is the front aperture, one secondary spacing ahead of the secondary.
    """
    f, e = float(focal_length_m), float(back_focus_m)
    D = f / f_number
    f1 = primary_f_ratio * D
    m = f / f1
    if m <= 1:
        raise ValueError("a Cassegrain secondary magnifies: the system focal length must exceed the primary's")
    d = (m * f1 - e) / (m + 1)
    s, s_prime = f1 - d, d + e
    R1, R2 = -2 * f1, -2 * s * s_prime / (s_prime - s)
    if ritchey_chretien:
        k1 = -1 - 2 * s_prime / (d * m ** 3)
        k2 = -1 - 2 / (m - 1) ** 3 * (m * (2 * m - 1) + s_prime / d)
    else:
        k1, k2 = -1.0, -((m + 1) / (m - 1)) ** 2
    # Beam radius at the secondary on axis, plus the chief ray's height there at the field edge.
    r_secondary = (D / 2) * s / f1 + d * math.tan(field_half_angle_rad)
    front = d   # the front aperture sits in the secondary's plane offset by d
    surfaces = (
        Surface(0.0, front + d, None, D / 2, 0.0, True, False, r_secondary),
        Surface(R1, -d, None, 0.0, k1, False, True),
        Surface(R2, s_prime, None, r_secondary, k2, False, True),
    )
    return Prescription(key, name, "ritchey_chretien" if ritchey_chretien else "cassegrain", surfaces, f_number, field_half_angle_rad, "rectilinear", notes,
                        {"closed_form": {"primary_focal_length_m": f1, "secondary_magnification": m,
                                         "mirror_separation_m": d, "back_focus_m": e,
                                         "primary_radius_m": R1, "secondary_radius_m": R2,
                                         "primary_conic": k1, "secondary_conic": k2,
                                         "obscuration_radius_m": r_secondary}})
