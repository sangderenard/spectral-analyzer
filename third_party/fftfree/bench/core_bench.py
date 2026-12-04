"""FFT core only, as ff_vs_pf.cpp: forward 2D C2C then inverse 2D C2C over (bands, n, n) complex64 or complex128.
Best of 5 after a warm-up. Correctness: round trip vs input (catches a wrong inverse scale).
usage: python core_bench.py <mkl|cufft|cufft_copy> <threads> <bands> <n,n,...> [c64|c128]"""
import sys, json, time, numpy as np, torch
lib, threads, bands = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); torch.set_num_threads(threads)
prec = sys.argv[5] if len(sys.argv) > 5 else "c64"
real, cplx = (np.float64, np.complex128) if prec == "c128" else (np.float32, np.complex64)
for n in [int(v) for v in sys.argv[4].split(",")]:
    rng = np.random.default_rng(n)
    u = np.empty((bands, n, n), cplx)
    u.real = rng.standard_normal((bands, n, n), real); u.imag = rng.standard_normal((bands, n, n), real)
    if lib == "mkl":
        tu = torch.from_numpy(u)
        def step():
            t0 = time.perf_counter(); r = torch.fft.ifft2(torch.fft.fft2(tu)); return time.perf_counter() - t0, r.numpy()
    else:
        dev = torch.device("cuda"); g = torch.from_numpy(u).to(dev)
        def step():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            x = torch.from_numpy(u).to(dev) if lib == "cufft_copy" else g
            r = torch.fft.ifft2(torch.fft.fft2(x))
            if lib == "cufft_copy": r = r.cpu()
            torch.cuda.synchronize(); return time.perf_counter() - t0, r.cpu().numpy() if lib == "cufft" else r.numpy()
    step(); best = 1e9
    for _ in range(5):
        dt, r = step(); best = min(best, dt)
    err = float(np.abs(r - u).max() / np.abs(u).max())
    print(json.dumps({"lib": lib, "build": "torch-" + torch.__version__.split("+")[0], "precision": prec, "threads": threads,
                      "bands": bands, "n": n, "seconds": best, "roundtrip_rel_err": err}), flush=True)
    del u, r
    if lib != "mkl": torch.cuda.empty_cache()
