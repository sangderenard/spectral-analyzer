# fftfree vendored snapshot

- Source: `C:\dev\Powershell\fftfree`
- Source Git commit: `642dcf4`
- Snapshot date: 2026-07-23
- Imported by explicit project-owner authorization.

This directory contains source, public headers, focused project tests, build
metadata, and implementation documentation. The source repository's `.git`,
build products, editor state, generated logs, media experiments, images,
trained weights, and binaries were intentionally excluded.

## Integration boundary

`fftfree` is a transform executor candidate, not a wave solver. T4 retains
authority over persistent field ownership, angular-spectrum transfer
functions, boundary conditions, polarization, spectral lanes, and pipeline
scheduling.

Initial adoption was limited to the complex C2C Cooley–Tukey path. Since
2026-12-03 T4 uses the complex C2C **Stockham** path, threaded through one shared
WorkerPool. Its T4 output is identical to the bit to the serial Cooley–Tukey path
(4 cases, 256^2 to 2048^2 x 3 bands, 1 to 16 threads, 280 calls), and it is
3.7x (serial) to 11x (8 threads) faster; see
`STUDIO_CALIBRATION_IMAGE_STANDARD.md` section 8.3. Mixed-radix, real transforms,
magnitude/polar packing, STFT helpers, recovery operators, and metadata capture
remain opt-in until isolated parity and allocation tests demonstrate their
suitability.

**Local change to the snapshot (2026-12-03), not yet in the source repository:**
`WorkerPool::worker_loop` in `eigen_fft.hpp` joins each job once, by job
generation. Before the fix, a worker that had drained a job and decremented
`pending` saw `active` still set, re-entered the job and decremented again.
The caller then returned while another worker was still inside a chunk: one
chunk of a batched transform intermittently wrong, for every kernel.

**Owner's decision (2026-12-03):** this vendored copy is where fftfree work
happens. `C:\dev\Powershell\fftfree` stays as it is. This copy becomes the new
fftfree only once the work is finished and has beaten something in a contest.

**Returned to fftfree (2026-12-03, owner's instruction):** the source repository
now carries this work as `adb5a23` on `nogodsnomasters` (branch
`claude/streaming-core`, on top of upstream `cb88453`). Apart from `bench/`, only
`eigen_fft.hpp` and `butterfly_kernel.hpp` differ from `642dcf4` here, and
upstream had not touched either. The changes are recorded there in
`docs/streaming_core_2026-12-03.md`. fftfree's five registered tests pass there
(MSVC Release). Pushed to GitHub (`sangderenard/fftfree`) the same night.

**C API brought to the source repository's head (2026-12-03, owner's
instruction).** `fft_cffi.hpp`, `fft_cffi.cpp`, `main.cpp`, `README.md`,
`tests/cffi_stft_compare_test.cpp` and `tests/restore_test_cffi.cpp` now equal
fftfree `a4bced0` byte for byte (Git blob ids match). Until then only the core
headers had been carried back and forth; the C API here was still `642dcf4`'s.
The C API changes it brings:

- `564448b`: the `stft_mode` argument is gone from `fft_init_ex`,
  `fft_init_full` and the windowed initializer; streaming is always on, with
  `fft_stream_push_pcm` / `fft_stream_push_spectrum` and their helpers.
- `7533f05`: the windowed initializer is exported as `fft_init_full_v3` (30
  arguments). There is no `fft_init_full_v2` any more, so a caller built for the
  31-argument list fails the symbol lookup instead of passing every argument
  after `hop` one place late. Nodus's `nodus.fftfree` row asks for v3 only.
- `fft_init_full` keeps its name with 20 arguments. A caller still passing 21
  gets the silent shift that v3 was renamed to stop. `audio_reactive_controls.py`
  here, fftfree's own Python tools (`af771ea`) and amp's native backend
  (`3b30c0c`, submodule moved to `a4bced0`) were updated; no other caller of
  either initializer was found in the workspace's repositories.
- `a4bced0`: `fft_stream_push_pcm` no longer prints two or three diagnostic
  lines to stderr on every push; its error-path messages stay.

Nothing here was built or run with this sync.

**Further local changes (2026-12-03, night).** These are measured with `bench/`
against pocketfft C++ and MKL; the method and data are in `bench/README.md`.

- **Stockham radix:** radix 4 is the default (`ButterflyScatterRadix4`). Radix 8
  (`ButterflyScatterRadix8`) is exact but no faster under MSVC. Either is
  selected by `ButterflyConfig::radix` / `PlanRuntimeConfig::radix`.
- **Transpose-free 2D:** `fft_inplace_2d_planes` takes several planes in one
  call. With the Stockham kernel the axis-1 pass reads 8 consecutive rows as
  its lanes, with no transpose and no scratch plane. Other kernels keep the
  transposes, now threaded on the plan's dispatcher. `fft_inplace_2d` calls it
  with one plane.
- **Twiddles** are computed in double, then rounded. Forward error went from
  6e-7 to 2e-7.
- **Bounds checks:** one per lane and axis, not one per element.
- **Strided-gather prefetch:** when an axis stride crosses a page, the load
  loop prefetches `EIGFFT_GATHER_AHEAD` (16) elements ahead. The axis-1 load at
  4096^2 went from 40 to 19 ms.
- **Fused copies:** when a worker's lanes are contiguous, the forward
  transform's last radix-4 pass writes the layout directly. The first pass
  reads it directly while the pass spans at most half the OS-reported
  last-level cache (`detail::fuse_load_max_bytes`).
- **Result, one thread, round trip (Ryzen 9 7900X):** fftfree takes 0.63-0.93x
  pocketfft's time in every cell but one (a single 256^2 band, 1.10x), and
  0.97x MKL's at 4096^2. fftfree's own tests, `restore_test` and
  `threads_trace_test` pass.
- **Small-plane threading:**
  - `AxisLayout` has an optional block level (`batch_block`, `block_stride`),
    so the axis-1 pass over every plane is one layout and one dispatch.
    Blocked layouts are for the Stockham kernel only.
  - A worker claims up to `EIGFFT_STOCKHAM_GROUPS_PER_CLAIM` (8) adjacent lane
    groups at a time, so adjacent rows stay on one core.
  - The pool builds each job's callable, dropout wrapper and SEH context once
    per worker, not once per chunk.
  - Threaded result: 0.40-0.84x pocketfft's time in every cell, and 0.67-0.88x
    MKL's from 2048^2 with 1 band, from 1024^2 with 8 bands and from 512^2 with
    32 bands (`bench/results/fftfree_v4.jsonl`).
- **complex128 and the 1 GiB cells:** the bench runs either precision
  (`bench/results/fftfree_c128.jsonl`, `fftfree_c64_big.jsonl`). At its best thread
  count, c128 fftfree takes 0.18-0.82x pocketfft's time in every cell. It is faster
  than MKL from 2048^2 with 1 band and from 512^2 with 8 or 32 bands. With host copies
  counted it is faster than cuFFT in every cell. Its round-trip error is 5-8e-16. On
  one core it is behind: 1.07-2.04x pocketfft's time and 1.01-1.50x MKL's. c64 on one
  core is also behind at 8 x 4096^2 (1.22x pocketfft's time).
- **Split re/im endpoints (2026-12-03, late):** `AxisLayout` has optional
  `split_in_re/im` and `split_out_re/im` (Stockham, plain C2C only; `validate_fft_axis`
  refuses them otherwise). A load reads its elements from two real arrays instead of
  `base`; a store writes them to two real arrays. `fft_2d_planes_split` uses them on the
  first and last pass of a multi-plane 2D transform; `fft_inplace_2d_planes` is that call
  with no endpoints. Other kernels pack and unpack on the plan's dispatcher. The normal
  path's round trip is unchanged (c64 and c128, 1 and 8 threads, 512^2 to 2048^2, 1 and 8
  bands: 0.94-1.03x, within run-to-run noise), and fftfree's tests, `restore_test` and
  `threads_trace_test` pass. T4 uses the endpoints from 4 threads (`wave_t4.cpp`,
  `transform_core`). In fftfree as `a4b44b7` (`claude/streaming-core`), merged onto
  the C API sync as `feed85b`; every file here that fftfree also has (43) equals
  `feed85b` apart from line endings.

The useful T4-facing capabilities are:

- in-place complex batched transforms;
- explicit axis and batch strides;
- preplanned twiddles and work arenas;
- preallocated 2D transpose workspace;
- caller-owned dispatch;
- optional stage/twiddle/layout telemetry.

The vendored CMake project is not added as a subdirectory of the production
build yet. Its current test registration also exposes dependency tests and one
focused test executable is absent from the old build tree. Integration should
use a narrow adapter target and a clean, isolated test configuration.

## Licensing

On 2026-11-11 the project owner selected MIT for owner-authored material in
this repository, including the first-party parts of this snapshot. See the
root LICENSE and LICENSING.md. The recorded source commit and import history
remain unchanged. This replaces the earlier deferral of license selection.

The source history attributes commits to Albert and sangderenard; that is
provenance evidence, not a claim of ownership of every dependency. Eigen and
other third-party material retain their own terms and notices. This declaration
does not modify the separate fftfree source repository.
