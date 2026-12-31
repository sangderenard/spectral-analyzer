"""Transport parity work orders: one Studio scene, rendered by every engine.

An order is one bounded JSON request; ``run_order(order, context)`` is a pure
``build_scene`` callback in the shape of
``turing/examples/meowdoku/studio_product_nodus.StudioProductDispatcher`` and
returns the application's JSON product descriptor ``{content_type, encoding,
sha256, blob}``.  So a Nodus job-stealing pool can later take the same orders:
each order is independent, names its scene by content hash, runs in its own
process, and its product merges additively with the products of its sibling
seeds (``split`` / ``merge``).  Nothing here schedules; the local driver
``tests/studio_transport_parity_check.py`` simply runs the orders in a loop.

Engines (each declares what it cannot render instead of substituting):
  studio-glsl     Studio photo worker (GLSL forward + camera passes).
  native-gpu-vcm  native T1-T5 on GPU with VCM merging.
  native-gpu      native T1-T5 on GPU, connections only.
  native-cpu      native T1-T5 CPU twins, connections only (VCM is GPU-only).

Product NPZ: ``image`` (H,W,3) float64 linear, Studio orientation (row 0 = top);
``weight`` (samples merged; 1 per order); ``meta`` JSON (engine, seed, budget,
normalization, timing).  Native images are the raw sensor sum
(``native-raw-sum``); compare engines through ratios, not absolute levels.
"""
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

VERSION = "transport-parity-order-v1"
ENGINES = ("studio-glsl", "native-gpu-vcm", "native-gpu", "native-cpu")
NATIVE_WAVELENGTHS_UM = (.450, .550, .650)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUDGET = {
    "studio-glsl": {"seconds": 900},
    "native-gpu-vcm": {"res": 64, "emit": 32768, "aperture_samples": 24, "bounces": 4,
                       "vcm_radius_m": 0.004, "vcm_alpha": 0.7, "seconds": 600},
    "native-gpu": {"res": 64, "emit": 32768, "aperture_samples": 24, "bounces": 4, "seconds": 600},
    "native-cpu": {"res": 64, "emit": 8192, "aperture_samples": 8, "bounces": 4, "seconds": 1800},
}


class UnsupportedOrder(ValueError):
    """The engine cannot render this scene; the reason is the parity finding."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def descriptor(data: bytes, content_type="application/octet-stream"):
    return {"content_type": content_type, "encoding": "base64",
            "sha256": hashlib.sha256(data).hexdigest(), "blob": base64.b64encode(data).decode()}


def descriptor_bytes(desc):
    if desc.get("encoding") != "base64":
        raise ValueError("parity products are base64 descriptors")
    data = base64.b64decode(desc["blob"])
    if hashlib.sha256(data).hexdigest() != desc["sha256"]:
        raise ValueError("descriptor bytes differ from their sha256")
    return data


def _npz_bytes(**arrays):
    with io.BytesIO() as stream:
        np.savez(stream, **arrays)
        return stream.getvalue()


def scene_packet(config, payload, geometry=None):
    """A Studio photo job (config + payload arrays) as one content-addressed packet."""
    data = _npz_bytes(**{k: np.asarray(payload[k]) for k in ("vertices", "material_ids", "pbr")})
    body = {"config": config, "payload": descriptor(data), "geometry": geometry or {}}
    return {**body, "sha256": hashlib.sha256(_canonical(
        {"config": config, "payload": body["payload"]["sha256"], "geometry": body["geometry"]})).hexdigest()}


def scene_payload(scene):
    with np.load(io.BytesIO(descriptor_bytes(scene["payload"])), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def make_order(scene, engine, *, seed=1, budget=None):
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}; expected one of {ENGINES}")
    order = {"version": VERSION, "scene": scene, "engine": engine, "seed": int(seed),
             "budget": {**DEFAULT_BUDGET[engine], **(budget or {})}}
    reason = unsupported(order)
    if reason:
        raise UnsupportedOrder(f"{engine} on {scene['geometry'].get('name', scene['sha256'][:12])}: {reason}")
    return order


def order_sha256(order):
    return hashlib.sha256(_canonical({**order, "scene": order["scene"]["sha256"]})).hexdigest()


def split(scene, engine, seeds, *, budget=None):
    """Independent orders whose products merge; the unit a work-stealing pool takes."""
    seeds = list(seeds)
    if engine == "studio-glsl" and len(seeds) > 1:
        raise UnsupportedOrder("studio-glsl: the sensor seed is fixed (_sensor_sample_seed), "
                               "so a Studio scene is one order, not a set of seeds")
    return [make_order(scene, engine, seed=s, budget=budget) for s in seeds]


def unsupported(order):
    """The declared reason an engine cannot render this order, or None."""
    engine, config = order["engine"], order["scene"]["config"]
    camera = config.get("camera", {})
    if engine == "studio-glsl":
        return "the sensor seed is fixed; use seed 1" if order["seed"] != 1 else None
    if camera.get("optical_mode", "analytical") != "analytical":
        return (f"Studio optical_mode {camera.get('optical_mode')!r} has no native camera; "
                "native parity uses the thin-lens pinhole sensor")
    if engine.startswith("native-gpu"):
        if config.get("sphere_coverage") == "exact" or config.get("analytic_spheres"):
            return "native GPU has no exact-sphere traversal (set_studio_spheres binds CPU stages only)"
        if config.get("region_media"):
            return "native GPU T1/T3 refuses authored Studio regions"
    if config.get("transport") != "fixed:3":
        return "native parity covers the three-band fixed:3 transport"
    return None


def run_order(order, context=None):
    """build_scene(request, context): run one order in its own process, return its product."""
    if order.get("version") != VERSION:
        raise ValueError(f"expected a {VERSION} order")
    reason = unsupported(order)
    if reason:
        raise UnsupportedOrder(reason)
    with tempfile.TemporaryDirectory(prefix="parity-") as tmp:
        tmp = Path(tmp)
        (tmp / "order.json").write_text(json.dumps(order))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
        proc = subprocess.run([sys.executable, "-m", "camera_designer.studio_transport_parity",
                               str(tmp / "order.json"), str(tmp / "product.npz")],
                              cwd=ROOT, env=env, capture_output=True, text=True)
        if proc.returncode != 0 or not (tmp / "product.npz").exists():
            raise RuntimeError(f"{order['engine']} order failed (exit {proc.returncode}):\n"
                               + (proc.stderr or proc.stdout)[-4000:])
        return descriptor((tmp / "product.npz").read_bytes())


def read_product(desc):
    with np.load(io.BytesIO(descriptor_bytes(desc)), allow_pickle=False) as z:
        product = {"image": z["image"].astype(np.float64), "weight": float(z["weight"]),
                   "meta": json.loads(str(z["meta"]))}
        if "vector_events" in z.files:
            product["vector"] = {"events": z["vector_events"], "fields": tuple(str(f) for f in z["vector_fields"]),
                                 "sensor": json.loads(str(z["vector_sensor"]))}
        return product


def merge(products):
    """Weighted mean of sibling products (same scene, engine and budget; distinct seeds)."""
    items = [read_product(p) for p in products]
    keys = {(i["meta"]["scene"], i["meta"]["engine"], _canonical(i["meta"]["budget"])) for i in items}
    seeds = [s for i in items for s in i["meta"]["seeds"]]
    if len(keys) != 1 or len(set(seeds)) != len(seeds):
        raise ValueError("merge takes sibling products: one scene, engine and budget, distinct seeds")
    w = sum(i["weight"] for i in items)
    image = sum(i["image"] * i["weight"] for i in items) / w
    meta = {**items[0]["meta"], "seeds": sorted(seeds), "seconds": sum(i["meta"]["seconds"] for i in items)}
    arrays = {}
    if len(items) == 1 and "vector" in items[0]:
        v = items[0]["vector"]
        arrays = {"vector_events": v["events"], "vector_fields": np.array(v["fields"]),
                  "vector_sensor": np.array(json.dumps(v["sensor"]))}
    elif any("vector" in i for i in items):
        raise ValueError("vector back products merge one order at a time")
    return descriptor(_npz_bytes(image=image, weight=np.float64(w), meta=np.array(json.dumps(meta)), **arrays))


# --------------------------------------------------------------------------- engines (child process)

def _studio(order, work):
    scene = order["scene"]
    (work / "config.json").write_text(json.dumps(
        {**scene["config"], **{k: order["budget"][k] for k in ("gpu_rows_per_dispatch",) if k in order["budget"]}}))
    np.savez(work / "payload.npz", **scene_payload(scene))
    seconds = int(order["budget"]["seconds"])
    cmd = [sys.executable, "-m", "camera_designer.marble_preview_worker", "--payload", str(work / "payload.npz"),
           "--config", str(work / "config.json"), "--out", str(work / "out"),
           "--seconds", str(seconds), "--snapshot-seconds", str(min(60, seconds))]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    status = json.loads((work / "out" / "status.json").read_text()) if (work / "out" / "status.json").exists() else {}
    exposures = sorted((work / "out").glob("exposure-*.npz"))
    if proc.returncode != 0 or not exposures:
        raise RuntimeError(f"Studio worker exit {proc.returncode}: {(proc.stderr or proc.stdout)[-3000:]}")
    with np.load(exposures[-1], allow_pickle=False) as z:
        image = z["linear_rgb_exposure"].astype(np.float64)
        normalization = str(z["exposure_normalization"]) if "exposure_normalization" in z.files else "unknown"
    extra = {"normalization": normalization, "status": status.get("state", status.get("status"))}
    route = work / "out" / "wave_route.json"
    if route.exists():
        extra["wave_route"] = json.loads(route.read_text())   # studio_wave_route ledger
    events = work / "out" / "vector_events.npz"
    if events.exists():
        # VectorBack arrivals (camera_software.sensor_back): carried as product arrays.
        with np.load(events, allow_pickle=False) as z:
            extra["_arrays"] = {"vector_events": z["events"].astype(np.float64),
                                "vector_fields": z["fields"], "vector_sensor": z["sensor"]}
    return image, extra


def native_camera_frame(camera):
    """World -> native frame (X forward, Z up) and the pinhole half-extent at focal 5 cm."""
    eye = np.asarray(camera["eye_m"], float)
    f = np.asarray(camera["target_m"], float) - eye; f /= np.linalg.norm(f)
    up = np.array([0, 1., 0]) - f * f[1]; up /= np.linalg.norm(up)
    focal = .05
    return eye, np.stack([f, np.cross(up, f), up]), focal, focal * np.tan(np.radians(camera["fov_degrees"]) / 2)


def _native(order, work):
    import _spectral_kernels as sk
    from camera_designer.studio_photo_geometry import prepare_photo_geometry
    from camera_designer.studio_t5_scene import native_t5_scene_inputs
    engine, b, config = order["engine"], order["budget"], order["scene"]["config"]
    payload = scene_payload(order["scene"])
    scene, spheres, _, _ = prepare_photo_geometry(config, payload["vertices"], payload["material_ids"],
                                                  payload["pbr"], prepare_sources=False)
    inp = native_t5_scene_inputs(scene, NATIVE_WAVELENGTHS_UM, spheres)
    camera = config["camera"]
    eye, M, focal, half = native_camera_frame(camera)
    verts = (inp["verts"].reshape(-1, 3) - eye) @ M.T
    normals = inp["normals"] @ M.T
    # A black sensor quad behind the pinhole, facing +X.
    sq = np.array([[-focal, -half, -half], [-focal, half, -half], [-focal, half, half], [-focal, -half, half]])
    sensor = np.array([[sq[0], sq[1], sq[2]], [sq[0], sq[2], sq[3]]])
    n0, nm = len(inp["mat_idx"]), int(inp["mat_n_mats"])
    mat_buf = np.concatenate([inp["mat_buf"], np.zeros((len(inp["mat_buf"]) // nm, inp["mat_buf"].shape[1]), np.float32)])
    tr = sk.RayTracer(n0 + 2, np.concatenate([verts.reshape(-1, 9), sensor.reshape(-1, 9)]),
                      np.concatenate([normals, [[1., 0, 0]] * 2]), np.r_[inp["mat_idx"], [nm, nm]].astype(np.int32),
                      mat_buf, nm + 1, inp["freq_hz"], 299792458.0, np.zeros(3))
    try:
        flags = np.r_[inp["tri_flags"], [0, 0]].astype(np.uint32)
        tr.clear_tri_groups()
        edges = np.r_[0, np.flatnonzero(flags[1:] != flags[:-1]) + 1, len(flags)]
        for s0, e0 in zip(edges[:-1], edges[1:]):
            if flags[s0]:
                tr.set_tri_ior(int(s0), int(e0 - s0), int(flags[s0]))
        if len(inp["exact_spheres"]):
            es = inp["exact_spheres"].copy(); es[:, :3] = (es[:, :3] - eye) @ M.T
            tr.set_studio_spheres(es)
        emit = inp["emitter_tri_ids"]
        tr.register_tri_group(int(sk.TRI_GROUP_ROLE_EMISSIVE), int(sk.TRI_GROUP_SAMPLE_AREA), emit)
        R, ap, aperture = int(b["res"]), int(b["aperture_samples"]), float(camera.get("aperture_radius_m", .0005))
        tr.register_tri_group(int(sk.TRI_GROUP_ROLE_SENSOR), int(sk.TRI_GROUP_SAMPLE_PIXEL_CONE),
                              np.array([n0, n0 + 1], np.int32), sensor_camera={
                                  "pos": np.zeros(3), "fwd": np.array([1., 0, 0]), "up": np.array([0, 0, 1.]),
                                  "sensor_w_m": 2 * half, "sensor_h_m": 2 * half, "focal_m": focal,
                                  "aperture_radius_m": aperture, "n_px": R, "n_py": R, "n_aperture_samples": ap,
                                  "pixel_stream_divisor": 1, "pixel_stream_phase": 0,
                                  "pixel_stream_phase_from_seed": 0, "aperture_stop_group_id": -1})
        tr.configure_sensor_image(-focal, half, half, R, 0.002, 0.0, aperture, 0.0, 0.0, 0)
        vcm = engine == "native-gpu-vcm"
        tr.set_vcm(vcm, float(b.get("vcm_radius_m", .004)), float(b.get("vcm_alpha", .7)))
        cpu = engine == "native-cpu"
        tr.set_force_cpu_t5(cpu)
        tr.submit_emissive_triangles(emit, int(b["emit"]), 1.0, 1.0, int(b["bounces"]), 0.0, 2, order["seed"],
                                     not cpu, False, str(ROOT / "csrc" / "shaders"), 0.0, 0.0, 0.0, 0.0)
        tr.signal_flash_dispatched(); tr.begin_sensor_batching()
        tr.submit_sensor_sweep(max_bounces=int(b["bounces"]), min_amplitude=0.0, max_rays=0, pix_offset=0,
                               max_children=2, aperture_samples=ap, seed=order["seed"], exposure_weight=1.0)
        tr.signal_sensor_dispatched()
        deadline = time.monotonic() + float(b["seconds"])
        while tr.in_flight_count() != 0 and time.monotonic() < deadline:
            time.sleep(.005)
        if tr.in_flight_count() != 0:
            raise TimeoutError(f"{engine} still in flight after its {b['seconds']} s budget")
        tr.join_t5(); tr.end_sensor_batching()
        raw = np.asarray(tr.get_sensor_image_linear(), np.float64)
        overflow = {k: int(v) for k, v in dict(tr.get_bdpt_overflow()).items()}
    finally:
        tr.stop_pipeline()
    # native pixel [iy, iz] (Y right, Z up) -> Studio row-major top-down.
    return raw.transpose(1, 0, 2)[:, ::-1].copy(), {"normalization": "native-raw-sum", "overflow": overflow}


def _child(order_path, out_path):
    order = json.loads(Path(order_path).read_text())
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="parity-job-") as work:
        image, extra = (_studio if order["engine"] == "studio-glsl" else _native)(order, Path(work))
    arrays = extra.pop("_arrays", {})
    meta = {"version": VERSION, "scene": order["scene"]["sha256"], "scene_name": order["scene"]["geometry"].get("name"),
            "engine": order["engine"], "budget": order["budget"], "seeds": [order["seed"]],
            "order": order_sha256(order), "seconds": round(time.time() - t0, 2), **extra}
    np.savez(out_path, image=image, weight=np.float64(1.0), meta=np.array(json.dumps(meta)), **arrays)


# --------------------------------------------------------------------------- checks

def studio_pixel_rays(camera, shape):
    """World ray directions through each Studio-orientation pixel centre (pinhole)."""
    H, W = shape[:2]
    eye = np.asarray(camera["eye_m"], float); fov = np.radians(camera["fov_degrees"])
    f = np.asarray(camera["target_m"], float) - eye; f /= np.linalg.norm(f)
    rt = np.cross(f, [0, 1, 0]); rt /= np.linalg.norm(rt); up = np.cross(rt, f)
    j, i = np.meshgrid(np.arange(W), np.arange(H))
    sx = ((j + .5) / W * 2 - 1) * np.tan(fov / 2); sy = (1 - (i + .5) / H * 2) * np.tan(fov / 2)
    D = f + sx[..., None] * rt + sy[..., None] * up
    return eye, D / np.linalg.norm(D, axis=-1)[..., None]


MIRROR_ZONES = ((-0.28, -0.10), (-0.10, 0.10), (0.10, 0.25))


def mirror_floor_zones(scene, shape):
    """Masks of floor pixels by x-zone (lamp silhouette excluded) and the image-lamp incidence cosine."""
    g = scene["geometry"]
    eye, D = studio_pixel_rays(scene["config"]["camera"], shape)
    t = (g["floor_y"] - eye[1]) / D[..., 1]; p = eye + t[..., None] * D
    lc, lh = np.asarray(g["lamp"]["center"]), g["lamp"]["half"]
    tl = (lc[0] - eye[0]) / D[..., 0]; q = eye + tl[..., None] * D
    lamp = (tl > 0) & (tl < t) & (abs(q[..., 1] - lc[1]) < lh + .01) & (abs(q[..., 2] - lc[2]) < lh + .01)
    base = (D[..., 1] < 0) & ~lamp & (abs(p[..., 2]) < .4)
    zones = [base & (p[..., 0] > lo) & (p[..., 0] < hi) for lo, hi in MIRROR_ZONES]
    v = p - np.asarray(g["image_lamp"]["center"])
    cos_i = abs(v[..., 0]) / np.maximum(np.linalg.norm(v, axis=-1), 1e-12)
    return zones, cos_i


def conductor_reflectance(n, k, cos_i):
    """Unpolarized Fresnel power reflectance of a conductor n+ik from air."""
    eta = complex(n, k); c = np.asarray(cos_i, float); s2 = 1 - c * c
    ct = np.sqrt(1 - s2 / eta ** 2)
    rs = (c - eta * ct) / (c + eta * ct); rp = (eta * c - ct) / (eta * c + ct)
    return .5 * (abs(rs) ** 2 + abs(rp) ** 2)


def mirror_expectation(scene, engine):
    """Per-band reflectance the engine's own lowered mirror law predicts, as a function of cos_i.

    Studio's camera reads the triangle shade row (mat_in.x); native reads the MatBuf
    band record (conductor n+ik when k > 0.1, else the authored magnitude)."""
    from camera_designer.studio_photo_geometry import prepare_photo_geometry
    from camera_designer.studio_t5_scene import native_t5_scene_inputs
    payload = scene_payload(scene)
    built, spheres, _, _ = prepare_photo_geometry(scene["config"], payload["vertices"], payload["material_ids"],
                                                  payload["pbr"], prepare_sources=False)
    tri = np.asarray(built[3]); mx = scene["geometry"]["mirror"]["x"]
    mirror = int(np.flatnonzero(np.all(np.isclose(tri[:, :, 0], mx), axis=1))[0])
    if engine == "studio-glsl":
        r = float(np.asarray(built[1])[mirror, 0])      # Tri.mat_in.x
        return lambda cos_i: np.stack([np.full(np.shape(cos_i), r)] * 3, -1)
    inp = native_t5_scene_inputs(built, NATIVE_WAVELENGTHS_UM, spheres)
    rows = inp["mat_buf"].reshape(int(inp["mat_n_mats"]), -1, 12)[int(inp["mat_idx"][mirror]), :3]
    def law(cos_i):
        out = []
        for row in rows:
            out.append(conductor_reflectance(row[7], row[8], cos_i) if row[8] > .1
                       else np.full(np.shape(cos_i), float(row[2]) ** 2))
        return np.stack(out, -1)[..., ::-1]     # native bands 450/550/650 nm -> image R,G,B
    return law


def mirror_check(products, scene_by_name, engine):
    """reflected/(image lamp) per floor zone vs the engine's own mirror law."""
    m, v, d = (read_product(products[k])["image"] for k in ("mirror", "virtual", "direct"))
    zones, cos_i = mirror_floor_zones(scene_by_name["mirror"], m.shape)
    law = mirror_expectation(scene_by_name["mirror"], engine)(cos_i)
    rows = []
    for (lo, hi), sel in zip(MIRROR_ZONES, zones):
        vr = (v - d)[sel]
        rows.append({"zone": [lo, hi], "pixels": int(sel.sum()),
                     "measured": ((m - d)[sel].sum(0) / vr.sum(0)).tolist(),
                     "expected": ((law[sel] * vr).sum(0) / vr.sum(0)).tolist()})
    return rows


if __name__ == "__main__":
    _child(*sys.argv[1:3])
