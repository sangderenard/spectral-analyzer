# fftfree bench: the FFT core against the go-to libraries

Forward 2D C2C followed by inverse 2D C2C over `bands` planes of n x n `complex<float>`, in place, timed
as one round trip, best of 5 after a warm-up. Plans are built outside the timing. Every library does the
same work on the same memory: no harness, no transfer function, no copies other than each library's own.

| file | what it does |
|---|---|
| `ff_vs_pf.cpp` | fftfree (`fft_inplace_2d_planes`, the batched 1D entry, or the 2D entry) and pocketfft C++. Accuracy is the forward spectrum against pocketfft in double, plus the round trip. `FF_RADIX` sets `PlanRuntimeConfig::radix`. |
| `ff_timing.cpp` | One 1-thread axis pass at a time, split by fftfree's own `EIGFFT_TIMING` bins. The bins nest: load = pre - stage, transform = stage - post, store = post. The timing build changes codegen, so use it for the split and `ff_vs_pf` for A/B. |
| `ff_pass.cpp` | Wall time of one axis pass alone (axis 0 over columns, axis 1 blocked over planes), at any thread count. |
| `core_bench.py` | MKL (torch CPU) and cuFFT (resident, and with host copies) on the same round trip. |
| `run_matrix.sh` | The streaming matrix: bands 1/8/32 x 256^2..4096^2. |
| `matrix_plot.py` | The chart: ns per point per log2(points) per band. Solid lines are the best thread count, dashed lines 1 thread. |
| `results/` | The 2026-12-03 runs on a Ryzen 9 7900X and RTX 3060 (MSVC 19.4x /O2 /GL /arch:AVX512; clang -O3 -march=x86-64-v4; torch 2.5.1). `matrix.jsonl` and `single.jsonl` hold the go-tos and fftfree before the 2026-12-03 changes. `fftfree_v3.jsonl` holds fftfree after the single-thread cuts. `fftfree_v4.jsonl` holds it after the small-plane threading work. |

## Build and run

```
set EIGEN_DIR=...\eigen-src
set POCKETFFT_DIR=...\folder-with-pocketfft_hdronly.h
build_msvc.bat
bash run_matrix.sh results/new.jsonl
python matrix_plot.py results/matrix.jsonl out.png "Head|notes..."
```

Known go-to fault: torch 2.5.1's MKL CPU `ifft2` at 2048^2 normalises twice at 2, 4, 8, 12 and 16 threads
(round-trip ratio 2.4e-7). Those cells fail the round-trip check and are excluded from the chart.
