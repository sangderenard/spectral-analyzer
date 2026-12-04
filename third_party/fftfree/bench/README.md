# fftfree bench: the FFT core against the go-to libraries

Forward 2D C2C followed by inverse 2D C2C over `bands` planes of n x n `complex<float>` (c64) or `complex<double>` (c128), in place, timed
as one round trip, best of 5 after a warm-up. Plans are built outside the timing. Every library does the
same work on the same memory: no harness, no transfer function, no copies other than each library's own.

| file | what it does |
|---|---|
| `ff_vs_pf.cpp` | fftfree (`fft_inplace_2d_planes`, the batched 1D entry, or the 2D entry) and pocketfft C++. Precision is the last argument (`c64` default, `c128`). Accuracy is the forward spectrum against pocketfft in double, plus the round trip. `FF_RADIX` sets `PlanRuntimeConfig::radix`; `FF_NOREF=1` skips the reference spectrum. |
| `ff_timing.cpp` | One 1-thread axis pass at a time, split by fftfree's own `EIGFFT_TIMING` bins. The bins nest: load = pre - stage, transform = stage - post, store = post. The timing build changes codegen, so use it for the split and `ff_vs_pf` for A/B. |
| `ff_pass.cpp` | Wall time of one axis pass alone (axis 0 over columns, axis 1 blocked over planes), at any thread count. |
| `core_bench.py` | MKL (torch CPU) and cuFFT (resident, and with host copies) on the same round trip, at either precision. |
| `run_matrix.sh` | The streaming matrix: bands 1/8/32 x 256^2..4096^2, at one precision, limited to cells between a minimum and maximum size in bytes. |
| `matrix_plot.py` | The chart: ns per point per log2(points) per band. Solid lines are the best thread count, dashed lines 1 thread. Takes any result files and a precision. |
| `results/` | The 2026-12-03 runs on a Ryzen 9 7900X and RTX 3060 (MSVC 19.4x /O2 /GL /arch:AVX512; clang -O3 -march=x86-64-v4; torch 2.5.1). `matrix.jsonl` and `single.jsonl` hold the go-tos and fftfree before the 2026-12-03 changes. `fftfree_v3.jsonl` holds fftfree after the single-thread cuts. `fftfree_v4.jsonl` holds it after the small-plane threading work. `fftfree_c64_big.jsonl` adds the 1 GiB c64 cells (8 x 4096^2, 32 x 2048^2) for every library. `fftfree_c128.jsonl` is the whole c128 matrix up to 1 GiB per cell. The 4 GiB c64 cell (32 x 4096^2) and the 2 GiB c128 cells are not run: they need more memory than the machine had free. |

## Build and run

```
set EIGEN_DIR=...\eigen-src
set POCKETFFT_DIR=...\folder-with-pocketfft_hdronly.h
build_msvc.bat
bash run_matrix.sh results/new.jsonl c128 1073741824
python matrix_plot.py --out c128.png --precision c128 --files results/fftfree_c128.jsonl
python matrix_plot.py --out c64.png --precision c64 --reference-lib fftfreebatched     --files results/matrix.jsonl results/single.jsonl results/fftfree_v4.jsonl results/fftfree_c64_big.jsonl
```

Known go-to fault: torch 2.5.1's MKL CPU `ifft2` at 2048^2 normalises twice at 2, 4, 8, 12 and 16 threads
(round-trip ratio 2.4e-7). Those cells fail the round-trip check and are excluded from the chart.

## Where fftfree stands (2026-12-03)

- **c64, best thread count:** 0.40-0.84x pocketfft's time in every cell. Against MKL it takes 0.67-0.88x
  MKL's time from 2048^2 with 1 band, from 1024^2 with 8 bands and from 512^2 with 32 bands. MKL leads in
  the other cells (1.12-2.32x).
- **c64, 1 thread:** ahead of pocketfft in every cell up to 2048^2 except one 256^2 band. Behind pocketfft
  (1.22x its time) and MKL (1.29x) at 8 x 4096^2.
- **c128, best thread count:** 0.18-0.82x pocketfft's time in every cell. Against MKL it takes 0.71-0.92x
  MKL's time from 2048^2 with 1 band, from 512^2 with 8 bands, and at 512^2 and 1024^2 with 32 bands.
  With host copies counted, it is faster than cuFFT in every cell. Round-trip error is 5-8e-16, the
  same as the other libraries.
- **c128, 1 thread:** behind in every cell but 1 x 512^2: 1.07-2.04x pocketfft's time, 1.01-1.50x MKL's.

### Why c128 is behind on one core (measured 2026-12-03, `ff_timing ... c128`)

- Per point and stage, the c128 transform costs twice what c64 costs: 0.25-0.41 against 0.13-0.15 ns.
  A complex<double> packet (`Packet4cd`) holds half as many points as a complex<float> packet
  (`Packet8cf`), and each complex multiply still needs its permutes and `fmaddsub`.
- pocketfft keeps the real and imaginary parts in separate vectors. Its complex multiply needs no
  permutes, so its double transform runs close to its float speed (1 x 4096^2, one core, clang: 210 ms
  c128 against 217 ms c64).
- Two changes were tried and rejected. Radix 8 does not change the c128 cost per point and stage
  (0.265 ns). A lane capacity of 8 for double is slower (1024^2: 21 against 15 ms).
- At 4096^2 the strided axis adds more: its load is 41 ms against 12.5 ms for the contiguous axis.
- The remaining lever is a Stockham arena with real and imaginary parts held separately.
- For comparison, on one core c64 fftfree beats pocketfft at 4096^2 (186 against 217 ms). pocketfft
  built with MSVC is 2.2-3.5x slower than with clang, which is why the matrix uses the clang build.
