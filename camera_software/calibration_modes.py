"""Opt-in calibration scenes and their small, deterministic validators."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from .transport_contract import (
    SpectralLaneDescriptor,
    TransportDomain,
    TransportLaneTable,
    TransportWorkContract,
    fixed_visible_lane_table,
)


@dataclass(frozen=True)
class CalibrationValidationResult:
    validator_key: str
    passed: bool
    measurements: Mapping[str, float] = field(default_factory=dict)
    detail: str = ""


@dataclass(frozen=True)
class CalibrationModeSpec:
    key: str
    label: str
    description: str
    transport: TransportWorkContract | None
    scene_manifest: Mapping[str, Any]
    validator_keys: tuple[str, ...]
    enabled_by_default: bool = False
    # Which program runs the mode: the live spectral demo's work browser, or the Marble Studio
    # page (calibration round-up, 2026-12-02). Each lists only its own surface.
    surface: str = "spectral-live"

    def work_asset_manifest(self) -> dict[str, Any]:
        return {
            "object_kind": "calibration_scene",
            "calibration_mode": self.key,
            "display_name": self.label,
            "description": self.description,
            "surface": self.surface,
            "enabled_by_default": self.enabled_by_default,
            "transport": None if self.transport is None else self.transport.mapping(),
            "scene": dict(self.scene_manifest),
            "validators": list(self.validator_keys),
        }


@dataclass(frozen=True)
class CalibrationBootstrapStage:
    order: int
    mode_key: str
    purpose: str
    acceptance_gate: str
    enables_panel_harvest: bool = False

    def mapping(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "mode_key": self.mode_key,
            "purpose": self.purpose,
            "acceptance_gate": self.acceptance_gate,
            "enables_panel_harvest": self.enables_panel_harvest,
        }


def _fixed_spectral_contract(
    cohort: str, wavelengths_nm: tuple[float, ...]
) -> TransportWorkContract:
    c = 299_792_458.0
    table = TransportLaneTable(
        domain=TransportDomain.FIXED_SPECTRAL,
        cohort_id=cohort,
        lanes=tuple(
            SpectralLaneDescriptor(
                lane_id=i,
                identity=f"wavelength:{wavelength_nm:.3f}nm",
                frequency_hz=c / (wavelength_nm * 1.0e-9),
            )
            for i, wavelength_nm in enumerate(wavelengths_nm)
        ),
    )
    variant = next(size for size in (1, 3, 4, 8, 16, 32) if size >= len(table.lanes))
    return TransportWorkContract(
        lane_table=table,
        material_profile_library_key="canonical-optical-materials",
        emitter_profile_library_key="calibration-lines",
        sensor_profile_key="cie-1931-observer",
        payload_variant=variant,
    )


def focus_hall_scene_manifest() -> dict[str, Any]:
    distances_m = (2.7, 3.1, 3.45, 3.75, 4.1, 4.55, 5.1, 5.5)
    cards = []
    for index, distance in enumerate(distances_m):
        side = -1.0 if index % 2 else 1.0
        cards.append({
            "id": f"distance-{distance:g}m",
            "label": f"{distance:g} m",
            "distance_m": distance,
            "position_m": [distance, side * (0.28 + index * 0.045), 0.06 * ((index % 3) - 1)],
            "face_camera": True,
            "card_size_m": [0.36, 0.18],
        })
    return {
        "scene_type": "focus_hall",
        "units": "metres",
        "hall_length_m": 5.8,
        "focus_target_m": 3.75,
        "distance_cards": cards,
        "composition": "alternating in-field cards with readable distance markers",
    }


def prism_room_scene_manifest() -> dict[str, Any]:
    return {
        "scene_type": "prism_dispersion_room",
        "units": "metres",
        "room": "dark enclosure with white receiver wall",
        "optic": {
            "shape": "triangular_prism",
            "glass": "BK7",
            "closed_mesh": True,
        },
        "emitter": {
            "mode": "collimated",
            "direction_space": "canonical_camera",
            "divergence_deg": 0.0,
            "spectral_profile": "active transport cohort",
        },
        "receiver": "matte white wall",
        "real_camera_exposure": True,
        "gpu_required": True,
    }


def mirror_box_scene_manifest() -> dict[str, Any]:
    """Capacity torture scene: camera and source enclosed by specular walls."""

    return {
        "scene_type": "mirror_box_capacity",
        "units": "metres",
        "enclosure": {
            "closed": True,
            "wall_count": 6,
            "wall_reflectivity": 0.995,
            "roughness": 0.0,
        },
        "emitter": {
            "location": "inside enclosure",
            "spectral_profile": "all fixed visible lanes",
        },
        "capacity_contract": {
            "active_lanes": 32,
            "payload_storage_lanes": 32,
            "constant_stride_records": True,
            "fail_on_record_overflow": True,
            "minimum_bounces": 48,
        },
        "ray_trace_settings": {
            "transport_mode": "fixed",
            "lane_count": 32,
            "total_rays": 4_194_304,
            "max_sensor_epochs": 1,
            "epoch_bundle_count": 16,
            "sensor_samples_per_node": 1024,
            "sensor_t5_pair_budget": 268_435_456,
            "max_bounces": 64,
        },
        "real_camera_exposure": True,
        "gpu_required": True,
    }


def _validate_studio_as_shot_white() -> CalibrationValidationResult:
    """Every built-in named lamp, white balanced as shot, renders its own light neutral."""
    from camera_designer import marble_color_profile as profile
    from camera_designer.studio_named_emitters import KEYS, named_emitter, transport_band_power

    worst = 0.0
    for key in KEYS:
        lines = np.asarray(transport_band_power(named_emitter(key)[0], [.65, .55, .45], None), float)
        out, meta = profile.sensor_to_linear_srgb((profile.response_matrix() @ lines)[None, None, :], None, lines)
        if isinstance(meta["white_balance"], dict):
            v = out[0, 0]
            worst = max(worst, float(np.max(np.abs(v / v.max() - 1.0))))
    return CalibrationValidationResult(
        "studio-as-shot-white", worst < 1e-6, {"worst_channel_error": worst, "lamps": float(len(KEYS))},
        "each named lamp's own light renders neutral under as-shot white balance",
    )


def _validate_studio_light_additivity() -> CalibrationValidationResult:
    """The scene white of all lights on is the sum of each light alone (what one-light-at-a-time
    frames are checked against)."""
    from camera_designer.marble_preview_worker import scene_white_lines
    from camera_designer.studio_named_emitters import KEYS, named_emitter

    def record(material, key, gain):
        return {"material": material, "profile": key, "revision": named_emitter(key)[0]["revision"],
                "gain": gain, "filter": None}
    lamps = [(i, key, 0.5 + i) for i, key in enumerate(KEYS[:3])]
    every = scene_white_lines({"emitter_profiles": {"version": 1, "records": [record(*lamp) for lamp in lamps]}})
    solos = [scene_white_lines({"emitter_profiles": {"version": 1, "records": [
        record(m, k, g if m == lamp[0] else 0.0) for m, k, g in lamps]}}) for lamp in lamps]
    error = float(np.max(np.abs(every - np.sum(solos, axis=0))) / np.max(every))
    return CalibrationValidationResult(
        "studio-light-additivity", error < 1e-12, {"relative_error": error, "lights": float(len(lamps))},
        "the scene white of all lights equals the sum of the one-light whites",
    )


def _validate_color_science() -> CalibrationValidationResult:
    from thick_lens_focus_lab import _wavelength_to_rgb_weights

    wavelengths = np.asarray([450.0, 550.0, 650.0], np.float64)
    rgb = np.asarray(_wavelength_to_rgb_weights(wavelengths), np.float64)
    finite = bool(np.all(np.isfinite(rgb)) and np.all(rgb >= 0.0))
    ordered = bool(
        int(np.argmax(rgb[0])) == 2
        and int(np.argmax(rgb[1])) == 1
        and int(np.argmax(rgb[2])) == 0
    )
    return CalibrationValidationResult(
        "color-science-lines",
        finite and ordered,
        {
            "blue_450": float(rgb[0, 2]),
            "green_550": float(rgb[1, 1]),
            "red_650": float(rgb[2, 0]),
        },
        "450/550/650 nm must map to blue/green/red dominant sensor responses",
    )


def _validate_bk7_glass() -> CalibrationValidationResult:
    from camera_designer.optical_material import MATERIAL_CATALOG

    glass = MATERIAL_CATALOG["BK7"]
    n_f = float(glass.n_at(0.4861327))
    n_d = float(glass.n_at(0.5875618))
    n_c = float(glass.n_at(0.6562725))
    incident = math.radians(30.0)
    transmitted = math.asin(math.sin(incident) / n_d)
    passed = n_f > n_d > n_c > 1.0 and 0.0 < transmitted < incident
    return CalibrationValidationResult(
        "bk7-fraunhofer-lines",
        passed,
        {
            "n_F": n_f,
            "n_d": n_d,
            "n_C": n_c,
            "transmitted_angle_deg": math.degrees(transmitted),
        },
        "BK7 must disperse monotonically and bend a 30 degree air ray toward normal",
    )


def _validate_focus_hall() -> CalibrationValidationResult:
    scene = focus_hall_scene_manifest()
    distances = [float(card["distance_m"]) for card in scene["distance_cards"]]
    positions = [tuple(card["position_m"]) for card in scene["distance_cards"]]
    passed = (
        distances == sorted(distances)
        and len(set(positions)) == len(positions)
        and min(distances) < float(scene["focus_target_m"]) < max(distances)
    )
    return CalibrationValidationResult(
        "focus-hall-layout",
        passed,
        {"card_count": float(len(distances)), "depth_span_m": max(distances) - min(distances)},
        "distance cards must span both sides of the authored focus plane",
    )


def _validate_single_lane_ui() -> CalibrationValidationResult:
    contract = TransportWorkContract(
        lane_table=_fixed_spectral_contract(
            "single-reference-line-ui", (587.5618,)
        ).lane_table,
        payload_variant=1,
    )
    return CalibrationValidationResult(
        "single-lane-ui-contract",
        (
            contract.lane_table.domain is TransportDomain.FIXED_SPECTRAL
            and contract.lane_table.active_lane_count == 1
            and contract.payload_variant == 1
        ),
        {"active_lanes": 1.0, "payload_variant": 1.0},
        "UI image formation uses one explicit 587.5618 nm reference line",
    )


def _validate_prism_room() -> CalibrationValidationResult:
    scene = prism_room_scene_manifest()
    optic = dict(scene["optic"])
    emitter = dict(scene["emitter"])
    passed = (
        optic.get("shape") == "triangular_prism"
        and bool(optic.get("closed_mesh"))
        and emitter.get("mode") == "collimated"
        and scene.get("receiver") == "matte white wall"
    )
    return CalibrationValidationResult(
        "prism-room-contract",
        passed,
        {"divergence_deg": float(emitter.get("divergence_deg", 0.0))},
        "closed BK7 prism, native collimated launch, and white receiver wall are required",
    )


def _validate_mirror_box() -> CalibrationValidationResult:
    scene = mirror_box_scene_manifest()
    enclosure = dict(scene["enclosure"])
    capacity = dict(scene["capacity_contract"])
    settings = dict(scene["ray_trace_settings"])
    passed = bool(
        enclosure.get("closed")
        and int(enclosure.get("wall_count", 0)) == 6
        and float(enclosure.get("wall_reflectivity", 0.0)) >= 0.99
        and int(capacity.get("active_lanes", 0)) == 32
        and int(capacity.get("payload_storage_lanes", 0)) == 32
        and capacity.get("constant_stride_records") is True
        and capacity.get("fail_on_record_overflow") is True
        and int(settings.get("max_bounces", 0)) >= 48
    )
    return CalibrationValidationResult(
        "mirror-box-capacity-contract",
        passed,
        {
            "wall_count": float(enclosure.get("wall_count", 0)),
            "reflectivity": float(enclosure.get("wall_reflectivity", 0.0)),
            "active_lanes": float(capacity.get("active_lanes", 0)),
            "max_bounces": float(settings.get("max_bounces", 0)),
        },
        "closed six-wall mirror enclosure must torture constant-stride fixed-32 records",
    )


def _validate_studio_transport_scenes() -> CalibrationValidationResult:
    """Every transport calibration scene builds a valid Studio photo geometry and work order."""
    from camera_designer import studio_parity_scenes as scenes
    from camera_designer import studio_transport_parity as tp
    from camera_designer.studio_photo_geometry import prepare_photo_geometry

    triangles = 0
    for name in scenes.SCENES:
        config, payload, geometry = scenes.build(name)
        built = prepare_photo_geometry(config, payload["vertices"], payload["material_ids"], payload["pbr"],
                                       prepare_sources=False)[0]
        tp.make_order(tp.scene_packet(config, payload, geometry), "studio-glsl")
        triangles += len(built[3])
    return CalibrationValidationResult(
        "studio-transport-scenes", True, {"scenes": float(len(scenes.SCENES)), "triangles": float(triangles)},
        "each closed-form transport scene prepares as a Studio photo job and a studio-glsl work order",
    )


VALIDATORS: dict[str, Callable[[], CalibrationValidationResult]] = {
    "studio-transport-scenes": _validate_studio_transport_scenes,
    "color-science-lines": _validate_color_science,
    "bk7-fraunhofer-lines": _validate_bk7_glass,
    "focus-hall-layout": _validate_focus_hall,
    "single-lane-ui-contract": _validate_single_lane_ui,
    "prism-room-contract": _validate_prism_room,
    "mirror-box-capacity-contract": _validate_mirror_box,
    "studio-as-shot-white": _validate_studio_as_shot_white,
    "studio-light-additivity": _validate_studio_light_additivity,
}


CALIBRATION_MODES: tuple[CalibrationModeSpec, ...] = (
    CalibrationModeSpec("off", "Off", "Normal rendering; no calibration work is injected.", None, {}, ()),
    CalibrationModeSpec(
        "camera-bootstrap", "Camera bootstrap",
        "Ordered validators, focus proof, one-lane UI exposure, then panel harvest.",
        None,
        {"scene_type": "calibration_sequence", "stages": "see bootstrap_plan"},
        (
            "color-science-lines", "bk7-fraunhofer-lines",
            "focus-hall-layout", "single-lane-ui-contract",
        ),
    ),
    CalibrationModeSpec(
        "color-science", "Color science", "Three exact spectral lines validate sensor color conversion.",
        _fixed_spectral_contract("color-lines", (450.0, 550.0, 650.0)),
        {
            "scene_type": "spectral_line_camera_chart",
            "targets": ["450nm", "550nm", "650nm"],
            "real_camera_exposure": True,
        },
        ("color-science-lines",),
    ),
    CalibrationModeSpec(
        "glass", "Glass / Snell", "Fraunhofer-line rays validate Sellmeier and refraction.",
        _fixed_spectral_contract("bk7-lines", (486.1327, 587.5618, 656.2725)),
        {
            "scene_type": "single_interface",
            "glass": "BK7",
            "incident_angle_deg": 30.0,
            "real_camera_exposure": True,
        },
        ("bk7-fraunhofer-lines",),
    ),
    CalibrationModeSpec(
        "focus-hall", "Focus hall", "Distance cards expose focus falloff across one composition.",
        _fixed_spectral_contract("focus-reference", (587.5618,)),
        {**focus_hall_scene_manifest(), "real_camera_exposure": True},
        ("focus-hall-layout",),
    ),
    CalibrationModeSpec(
        "depth", "Depth / first surface",
        "One native GPU camera ray per sensor site reports the first authored-scene strike in metres.",
        _fixed_spectral_contract("depth-reference", (587.5618,)),
        {
            **focus_hall_scene_manifest(),
            "scene_type": "first_scene_hit_depth",
            "render_product": "sensor_optical_path_depth_m",
            "scene_bounces": 1,
            "camera_optics_traversed": True,
            "real_camera_exposure": True,
            "gpu_required": True,
        },
        ("focus-hall-layout",),
    ),
    CalibrationModeSpec(
        "prism-room", "Prism room",
        "A native collimated spectral beam traverses a closed BK7 prism and lands on a white wall.",
        _fixed_spectral_contract(
            "prism-fraunhofer-default", (486.1327, 587.5618, 656.2725)
        ),
        prism_room_scene_manifest(),
        ("prism-room-contract", "bk7-fraunhofer-lines"),
    ),
    CalibrationModeSpec(
        "mirror-box", "Mirror-box torture",
        "An internal broadband light and six near-perfect mirrors maximize long-path fixed-32 record pressure.",
        TransportWorkContract(
            lane_table=fixed_visible_lane_table("mirror-box-fixed-32", 32),
            material_profile_library_key="canonical-optical-materials",
            emitter_profile_library_key="visible-flat-spectrum",
            sensor_profile_key="cie-1931-observer",
            payload_variant=32,
            metadata={"payload_storage_lanes": 32, "constant_stride_records": True},
        ),
        mirror_box_scene_manifest(),
        ("mirror-box-capacity-contract",),
    ),
    CalibrationModeSpec(
        "single-lane-ui", "Single reference line",
        "Whole-interface image formation at one real 587.5618 nm spectral line.",
        _fixed_spectral_contract("single-reference-line-ui", (587.5618,)),
        {
            "scene_type": "whole_ui",
            "reference_wavelength_nm": 587.5618,
            "harvest_unchanged_panels": True,
            "replacement_policy": "crop_from_wholistic_exposure",
            "real_camera_exposure": True,
        },
        ("single-lane-ui-contract",),
    ),
) + tuple(
    # Marble Studio (calibration round-up, 2026-12-02). Each mode names its reference card(s)
    # (Studio gobo artwork ids, Turing web/marble_studio_grid.js), the renderers it exposes, the
    # page routine that runs it and the gate a run must pass. Transport is the camera's own
    # (scene_orders derives it from the camera manifest), so it is not fixed here.
    CalibrationModeSpec(key, label, description, None,
                        {"scene_type": "marble_studio", "cards": list(cards), "renderers": list(renderers),
                         "routine": routine, "acceptance_gate": gate, "real_camera_exposure": True},
                        validators, surface="marble-studio")
    for key, label, description, cards, renderers, routine, gate, validators in (
        ("studio-exposure", "Exposure response",
         "The exposure target's gray18 patch across light strengths fits the Phong and ray film responses.",
         ("exposure",), ("phong", "ray-photo", "ray-mono-lane"), "exposure-set",
         "gray18 reads its reflectance; fits hold on held-out strengths", ()),
        ("studio-colour", "Colour",
         "Colour-chart and exposure-target patches under as-shot white balance against their spectral expectation.",
         ("colour-chart-backdrop", "exposure"), ("ray-photo",), "colour-patches",
         "per-patch CIEDE2000 within the pass limit", ("studio-as-shot-white",)),
        ("studio-acuity", "Acuity",
         "The tumbling-E eye chart read by ideal-observer probes: the smallest readable line and ink/paper tone.",
         ("eye-chart",), ("phong", "ray-photo"), "vision-probes",
         "the chart reads to its expected logMAR line", ()),
        ("studio-lines", "Distortion and focus",
         "The line chart's grid, gratings and spoke star: distortion in mm, focus and resolved radius.",
         ("line-chart",), ("phong", "ray-photo"), "line-chart-probes",
         "distortion rms within the limit; gratings sharp at focus", ()),
        ("studio-focal-plane", "Focal plane (tilt)",
         "The line chart yawed by an angle while lens tilt is swept: depth of field must spread across the chart.",
         ("line-chart",), ("ray-photo",), "tilt-sweep",
         "every grating column is sharpest at tilt equal to the chart angle", ()),
        ("studio-scale", "Scale",
         "The graph-paper reference's 2 mm pitch measured through the camera.",
         ("graph-paper",), ("phong", "ray-photo"), "scale-probe",
         "2 mm pitch within tolerance", ()),
        ("studio-per-light", "Present scene, one light at a time",
         "The present scene rendered once per light that is on, all other lights off, plus all lights on.",
         (), ("ray-photo",), "per-light",
         "solo frames sum to the all-on frame; each light's grey surfaces carry that lamp's colour",
         ("studio-light-additivity", "studio-as-shot-white")),
    ) + tuple(
        # Closed-form transport calibrations (2026-12-03): parity scenes rendered as transport
        # work orders (camera_designer.studio_transport_parity) and checked against laws that do
        # not come from the renderer (camera_designer.studio_transport_calibrations). Run them
        # with tests/studio_transport_calibration_check.py; the page has no driver for them yet.
        (f"studio-transport-{key}", label, description, (), ("ray-photo",), "transport-orders", gate,
         ("studio-transport-scenes",))
        for key, label, description, gate in (
            ("furnace", "White furnace",
             "A closed, uniformly emitting black box: lossless glass vanishes, a diffuse sphere reads its albedo, "
             "a mirror its reflectance.",
             "glass/wall 1, diffuse/wall = albedo, mirror/wall = reflectance, each within 2% or 3 standard errors"),
            ("reciprocity", "Reciprocity",
             "Two patches that see each other only through a mirror; swapping the lit one swaps the received power.",
             "power into B with A lit equals power into A with B lit within 3% or 3 standard errors"),
            ("superposition", "Superposition",
             "An LED and a 532 nm laser, together and each alone; the laser stays in its band.",
             "both-on equals the sum of the solos within 2%; laser band share at least 99%"),
            ("mirror", "Mirror caustic",
             "A lamp's reflection in a flat mirror lights a dark floor exactly like the lamp's mirror image.",
             "reflected / image-lamp light equals the mirror reflectance in every floor zone within 2%"),
            ("glass", "Glass-sphere caustic",
             "An n=1.5 glass sphere's caustic on a floor against an independent numpy ray tracer.",
             "glass/open floor energy by radius and within 48 mm against the reference"),
            ("prism", "Prism dispersion",
             "Three laser lines through a prism behind a black-felt slit; spot positions on a white floor.",
             "spots at the authored index's Snell positions; separation matches BK7 for scientific glass"),
            ("prism-bk7", "Prism dispersion, N-BK7 glass",
             "The same prism as a tagged boundary whose index is N-BK7 per transport band (canonical volume "
             "optics): each line refracts at its band's index; the line's own index is the continuous target.",
             "spots at BK7's band-centre Snell positions within 3 mm; 405-633 nm separation likewise"),
            ("prism-line", "Prism dispersion, continuous photons",
             "The N-BK7 prism with each photon at its own wavelength (drawn from its source's spectrum inside "
             "its band's bin): every line refracts at its own index.",
             "spots at BK7's Snell positions for each line within 3 mm; 405-633 nm separation likewise"),
            ("newton", "White-light spectrum through an SF5 prism",
             "Newton's experiment: a cool-white line lamp behind a black-felt slit, an SF5 flint prism at "
             "minimum deviation, the dispersed spectrum on a white card, continuous photons.",
             "each band's centroid across the card at SF5's Snell position weighted by the lamp's spectrum in "
             "that band's bin, within 3 mm; band widths reported against the in-bin spread plus the slit image"),
            ("newton-vector", "Newton spectrum on a vector back",
             "The Newton card as a vector back: every photon arrival with its own position, direction and "
             "wavelength; error bars from independent photon populations.",
             "per sensor: photon centroid at SF5 within 3 mm; each photon at SF5's position for its own "
             "wavelength (mean within 0.5 mm, rms = the slit image within 15 %), direction within 1 mrad; "
             "position against SF5 position slope 1 within 2 %"),
            ("convergence", "Convergence and error bars",
             "The mirror calibration at 16 to 1024 samples per pixel with block standard errors.",
             "error falls with sample count and stays inside 3 standard errors of the reflectance"),
        )
    ) + tuple(
        # Closed-form wave calibrations of native T4 (2026-12-03), the solver every painted wave
        # region runs (camera_designer.wave_t4_calibrations). Run them with
        # tests/wave_t4_calibration_check.py: each writes its rows and a picture of T4's field
        # against the exact law; the page has no driver for them yet.
        (f"studio-wave-{key.replace('_', '-')}", label, description, (), ("native-t4",), "wave-t4", gate, ())
        for key, label, description, gate in (
            ("rs_on_axis", "Fresnel zones on axis",
             "A plane wave through a circular hole: on-axis intensity against the exact Rayleigh-Sommerfeld "
             "closed form, across Fresnel-zone maxima and minima.",
             "each depth within 2 % of the closed form, grid-refined"),
            ("talbot", "Talbot self-image",
             "A cosine grating repeats at the exact non-paraxial Talbot distance and shifts half a period at half of it.",
             "both images within 1e-4 of the grating"),
            ("gaussian", "Gaussian beam",
             "A TEM00 beam's radius, on-axis intensity, Gouy phase and power at 0.5, 1 and 2 Rayleigh lengths.",
             "radius and intensity within 0.5 %, Gouy phase within 5 mrad, power within 1e-5"),
            ("double_slit", "Double slit",
             "Two slits infinite along y: fringe maxima against the exact 2D Rayleigh-Sommerfeld field.",
             "each maximum within 1 % of the fringe period"),
            ("airy", "Airy pattern, material aperture",
             "The production circular-hole aperture material: first dark ring and radial profile against the exact "
             "Rayleigh-Sommerfeld field.",
             "dark ring within 1 %, profile within 2 %"),
            ("invariants", "Wave identities",
             "Power, reversibility, 8-lane parity and plan reuse at a new pitch.",
             "each identity within its floating-point tolerance"),
            ("painted_iris", "Painted iris: rays in, waves through, rays out",
             "An iris painted with wave patches only along its blade edges (iris_edge_wave_regions), in the real "
             "scene: the iris solid is present and one collimated beam lights the whole iris. Rays through a "
             "patch leave through the native W2 exit as geometric or edge-diffracted rays. "
             "Run in every supported form: the blade cut by one slice plane or several, the analytic pattern "
             "or the scene's mesh, the default or the edge-aligned patch frame; each form must pass.",
             "N far-field spikes for an even blade count, 2N for an odd one; each spike on its edge normal "
             "within 2 degrees; spike envelope and between-spike power against the full-aperture Fourier "
             "pattern within 5 %"),
            # Light-table calibration battery v2 (2026-12-03): invariants, controls and tool tests.
            ("boundary", "Open boundary",
             "A tilted beam marches out through the side of a wave window with the production absorber; what "
             "re-enters from the other side is the reflection. Control: absorber off.",
             "at most -60 dB left in the window at 30, 45 and 60 degrees; absorber off reads worse than -20 dB"),
            ("evanescent", "Evanescent orders",
             "A grating finer than the wavelength: its first order must decay at the exact evanescent rate.",
             "decay constant within 1 %; nothing reaches the far field"),
            ("oblique", "Oblique plane waves",
             "Plane waves at 0 to 60 degrees: phase advance against z sqrt(k^2 - kx^2) (grid dispersion).",
             "phase within 1 mrad over 100 um, amplitude within 1e-5"),
            ("symmetry", "Symmetry",
             "A circular hole and an annulus keep their mirror and 90-degree symmetry.",
             "within 1e-5 of the peak (float32 floor)"),
            ("z_sweep", "z continuity",
             "On-axis intensity behind a hole from 1 um to 1 mm against the exact closed form.",
             "the residual has no step above 0.02 I0 between neighbouring distances"),
            ("point_phase", "Wavefront phase",
             "A 2 um hole's complex field across three Fresnel zones against the exact Rayleigh-Sommerfeld field.",
             "phase within 1 mrad, amplitude within 1 %"),
            ("convergence_order", "Convergence order",
             "The first Fresnel-zone maximum at pitch h, h/2, h/4: fitted order and the Richardson value.",
             "Richardson-extrapolated intensity within 2 % of the closed form"),
            ("knife_edge", "Knife edge",
             "A straight edge: shadow-line intensity and the first fringe against the exact 2D Rayleigh-Sommerfeld "
             "field.",
             "shadow line within 1 %, first maximum position and value within 3 %"),
            ("poisson_spot", "Poisson spot",
             "Behind an opaque disk the axis is bright: z^2 / (z^2 + a^2) exactly. Control: inverted mask.",
             "within 1 % at three distances; the hole against the disk's law fails"),
            ("phase_grating", "Sinusoidal phase grating",
             "A pure phase object: the complex field against the exact Bessel-order sum. Control: phase discarded.",
             "complex field within 1e-4 at z_T/4, z_T/2, z_T; the phase-discarded field fails"),
            ("wavelengths", "Wavelength scaling",
             "The hole's on-axis intensity at 405 to 780 nm against the exact law at each wavelength. Control: "
             "wavelength hardcoded.",
             "each wavelength within 2 %; every lane against the 550 nm law fails"),
        )
    )
)


def calibration_modes_manifest(surface: str | None = None) -> list[dict[str, Any]]:
    """The serialisable registry a page builds its calibration controls from."""
    return [mode.work_asset_manifest() for mode in CALIBRATION_MODES
            if mode.key != "off" and (surface is None or mode.surface == surface)]


def calibration_bootstrap_plan() -> tuple[CalibrationBootstrapStage, ...]:
    return (
        CalibrationBootstrapStage(
            1, "color-science", "prove exact-line sensor color response",
            "all color-science single/few-ray validators pass",
        ),
        CalibrationBootstrapStage(
            2, "glass", "prove Sellmeier ordering and one-interface Snell bending",
            "all glass single-ray validators pass",
        ),
        CalibrationBootstrapStage(
            3, "focus-hall", "prove camera focus placement across authored depth cards",
            "focus target is sharp and near/far cards show ordered blur",
        ),
        CalibrationBootstrapStage(
            4, "single-lane-ui", "exercise complete UI scene construction cheaply",
            "whole static UI exposure is accepted by the normal quality gate",
        ),
        CalibrationBootstrapStage(
            5, "single-lane-ui", "harvest unchanged panel crops from accepted exposure",
            "camera, light, material, crop, and panel content compatibility keys match",
            enables_panel_harvest=True,
        ),
    )


def calibration_mode(key: str) -> CalibrationModeSpec:
    mode = next(mode for mode in CALIBRATION_MODES if mode.key == str(key))
    if mode.key == "camera-bootstrap":
        return CalibrationModeSpec(
            key=mode.key,
            label=mode.label,
            description=mode.description,
            transport=None,
            scene_manifest={
                "scene_type": "calibration_sequence",
                "stages": [stage.mapping() for stage in calibration_bootstrap_plan()],
            },
            validator_keys=mode.validator_keys,
        )
    return mode


def run_calibration_validators(key: str) -> tuple[CalibrationValidationResult, ...]:
    mode = calibration_mode(key)
    return tuple(VALIDATORS[name]() for name in mode.validator_keys)


__all__ = [
    "CalibrationValidationResult", "CalibrationModeSpec", "CALIBRATION_MODES",
    "VALIDATORS", "calibration_mode", "run_calibration_validators",
    "focus_hall_scene_manifest", "CalibrationBootstrapStage",
    "prism_room_scene_manifest", "mirror_box_scene_manifest",
    "calibration_bootstrap_plan", "calibration_modes_manifest",
]
