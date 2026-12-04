#!/usr/bin/env bash
# The streaming matrix: bands 1/8/32 x plane 256^2..4096^2 (cells up to 1 GiB), round trip, best of 5.
# fftfree at 1/8/16 threads, pocketfft at 1/8/24, MKL (torch CPU) at 1/8/24, cuFFT resident and with copies.
# usage: run_matrix.sh <out.jsonl> [fftfree-only]
D="$(cd "$(dirname "$0")" && pwd)"; OUT="$1"; : > "$OUT"
for b in 1 8 32; do
  sizes=""; for n in 256 512 1024 2048 4096; do [ $((b*n*n*16)) -le $((1<<30)) ] && sizes="$sizes,$n"; done; sizes="${sizes#,}"
  for th in 1 8 16; do "$D/build/ff_vs_pf_msvc.exe" fftfree $th $b $sizes msvc >> "$OUT"; done
  [ "$2" = "fftfree-only" ] && continue
  for th in 1 8 24; do "$D/build/ff_vs_pf_msvc.exe" pocketfft $th $b $sizes msvc >> "$OUT"; done
  for th in 1 8 24; do python "$D/core_bench.py" mkl $th $b $sizes >> "$OUT"; done
  python "$D/core_bench.py" cufft 1 $b $sizes >> "$OUT"; python "$D/core_bench.py" cufft_copy 1 $b $sizes >> "$OUT"
done
