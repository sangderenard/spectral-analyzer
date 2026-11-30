"""Exercise a saved Studio MRP1 scene and real CPU ray through a disposable native Nodus canvas port.

Pass matching Turing, Nodus, and Spectral checkouts and retained native libraries. The returned
product contains the existing native RayTracer.drain_records columns as a pickle-free NPZ.
No compilation, image publication, live service, or evaluated-response shader is requested.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, chdir
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turing", required=True, type=Path)
    parser.add_argument("--nodus", required=True, type=Path)
    parser.add_argument("--headless-lib", required=True, type=Path)
    parser.add_argument("--native-module-dir", required=True, type=Path)
    parser.add_argument("--product-out", type=Path, help="save the accepted native columns as a pickle-free NPZ")
    args = parser.parse_args()
    product_out = args.product_out.resolve() if args.product_out else None
    spectral = Path(__file__).resolve().parents[1]
    native_dir = args.native_module_dir.resolve(strict=True)
    library = args.headless_lib.resolve(strict=True)
    nodus = args.nodus.resolve(strict=True)
    sys.path[:0] = [str(spectral), str(native_dir), str(args.turing.resolve(strict=True) / "examples"),
                    str(nodus), str(nodus / "tools"), str(nodus / "tests")]
    fixture = json.loads((spectral / "tests/fixtures/studio_mrp1_cpu_market.json").read_text())
    with ExitStack() as stack:
        if os.name == "nt":
            stack.enter_context(os.add_dll_directory(str(library.parent)))
        import _spectral_kernels
        from camera_designer.studio_photo_geometry import prepare_photo_geometry
        from camera_designer.studio_t5_scene import create_native_t5_tracer
        from meowdoku import marble_objects, marble_photo, studio_agent, studio_product_nodus
        from nodus_graph import FifoConfig, Graph, PluginTool

        if Path(_spectral_kernels.__file__).resolve().parent != native_dir:
            raise ValueError("loaded Spectral module differs from the requested native directory")
        service, storage = studio_product_nodus.nodus_modules(nodus / "tools")
        temporary = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(chdir(temporary))
        objects = marble_objects.Store(temporary / "saved")
        objects.put(fixture["saved_object"])
        requests = storage.PayloadStore(temporary / "requests")
        results = storage.PayloadStore(temporary / "results")
        graph = stack.enter_context(Graph(lib_path=str(library)))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        prefix = "studio.cpu.receipt"
        graph.acquire_contract_pair(prefix, 2, 100000)
        for slot, role in enumerate(("market", "worker")):
            module = graph.add_module(f"{prefix} {role}", x=480*slot, y=0, width=420, height=320)
            module.set_rows(PluginTool(f"{prefix}.{role}", 0, 0))
        edge = graph.apply_port_pair(f"{prefix} market.0:result > {prefix} worker.0:result",
                                     fifo=FifoConfig(token_bytes=64, slots=2, top_k=0,
                                                     type_id=0x534A5231, layout=2, dtype=8))
        port = graph.declare_contract_port(prefix, 2, edge, 0)
        request = {"scene": fixture["scene"]}
        contract = studio_product_nodus.retain_request(requests, prefix=prefix, contract_id=1, engine_id=7,
                                                       revision=1, request=request)
        receipt = {"packet_sha256": request["scene"]["sha256"], "native_module": str(_spectral_kernels.__file__)}
        replies = []

        def run_cpu(req, context):
            raw = studio_agent.product_bytes(req["scene"], content_type="application/octet-stream")
            vertices, material_ids, pbr, config, _ = marble_photo.decode_upload(raw, objects, spectral)
            if config["transport"] != "fixed:3":
                raise ValueError("this receipt uses the three-band Studio scene")
            scene, spheres, _, target = prepare_photo_geometry(config, vertices, material_ids, pbr,
                                                              prepare_sources=False)
            tracer = create_native_t5_tracer(scene, [.450, .550, .650], spheres=spheres)
            try:
                camera = config["camera"]
                eye = np.asarray(camera.get("eye_m", [0, 0, .07]), dtype=np.float64)
                direction = np.asarray(camera.get("target_m", target)) - eye
                direction /= np.linalg.norm(direction)
                tracer.submit_rays(eye[None, :], direction[None, :], np.ones((1, 3), np.complex128),
                                   max_bounces=1, max_children=1, min_amplitude=0.,
                                   use_gpu_compute=False, gpu_all_stages=False)
                deadline = time.monotonic() + 5
                while tracer.in_flight_count() and time.monotonic() < deadline:
                    time.sleep(.001)
                if tracer.in_flight_count():
                    raise TimeoutError("native CPU ray did not finish")
                columns = tracer.drain_records(16)
                with io.BytesIO() as stream:
                    np.savez(stream, **columns)
                    data = stream.getvalue()
                receipt["scene_triangles"] = len(scene[3])
                return {"content_type": "application/octet-stream", "encoding": "base64",
                        "sha256": hashlib.sha256(data).hexdigest(), "blob": base64.b64encode(data).decode()}
            finally:
                tracer.stop_pipeline()

        verified = None

        def commit(product):
            nonlocal verified
            data = studio_agent.product_bytes(product, content_type="application/octet-stream")
            with np.load(io.BytesIO(data), allow_pickle=False) as rows:
                if rows["kind"].tolist() != [0, 2] or rows["hit_tri"].tolist() != [45089, -1]:
                    raise ValueError("native result differs from the fixture's STRIKE and MISS records")
                np.testing.assert_allclose(rows["pos"][0, 2], .155, rtol=0, atol=1e-7)
                selected = b"".join(rows[key].tobytes() for key in ("kind", "hit_tri", "pos"))
                receipt.update(bytes=len(data), sha256=product["sha256"], columns=len(rows.files),
                               position_columns_sha256=hashlib.sha256(selected).hexdigest(),
                               hit=int(rows["hit_tri"][0]), hit_z=float(rows["pos"][0, 2]))
            verified = data
            return 1

        producer = studio_product_nodus.StudioProductProducer(contract, prefix=prefix, results=results, commit=commit)
        dispatcher = studio_product_nodus.StudioProductDispatcher(
            prefix=prefix, requests=requests, results=results,
            authorize=lambda loan, incoming: loan.engine == 7 and incoming == request, build_scene=run_cpu)

        def received(loan, accepted):
            dispatcher.on_receipt(loan, accepted)
            replies.append((loan.host, loan.generation, accepted))

        engine = service.EnginePeer(service.connect_loopback(port, service.ROLE_ENGINE, 7), producer)
        stack.callback(engine.close)
        host = service.ServicePeer(service.connect_loopback(port, service.ROLE_HOST, 33), pool,
                                   dispatcher.dispatch, received, announce=False)
        stack.callback(host.close)
        if not engine.submit(contract):
            raise RuntimeError("native engine refused submission")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not ("sha256" in receipt and replies):
            graph.step(.001)
            engine.poll()
            host.poll()
            if engine.error or host.error or producer.error:
                raise RuntimeError(f"native contract failed: {engine.error or host.error or producer.error}")
            time.sleep(.001)
        if not producer.admitted_seen or replies != [(33, 1, True)] or "sha256" not in receipt:
            raise TimeoutError("incomplete native submission/commit/receipt")
        receipt["host"], receipt["generation"], receipt["accepted"] = replies[0]
        if product_out:
            if verified is None:
                raise RuntimeError("accepted receipt has no native columns")
            product_out.write_bytes(verified)
        print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
