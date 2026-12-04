#!/usr/bin/env bash
# The streaming matrix: bands 1/8/32 x plane 256^2..4096^2, round trip, best of 5.
#   fftfree (MSVC) at 1/8/12/16 threads, pocketfft (clang, SIMD on) at 1/8/24, MKL (torch CPU) at 1/8/24,
#   cuFFT resident and with host copies.
# usage: run_matrix.sh <out.jsonl> <c64|c128> <max cell bytes> [min cell bytes]
#   A cell is bands * n^2 * sizeof(element); cells outside [min, max] are skipped.
D="$(cd "$(dirname "$0")" && pwd)"; OUT="$1"; P="$2"; MAX="$3"; MIN="${4:-0}"
case "$P" in c128) EB=16;; *) EB=8;; esac
for b in 1 8 32; do
  sizes=""; for n in 256 512 1024 2048 4096; do c=$((b*n*n*EB)); [ $c -le $MAX ] && [ $c -ge $MIN ] && sizes="$sizes,$n"; done
  sizes="${sizes#,}"; [ -z "$sizes" ] && continue
  for th in 1 8 12 16; do "$D/build/ff_vs_pf_msvc.exe" fftfree $th $b $sizes msvc $P >> "$OUT"; done
  for th in 1 8 24; do "$D/build/ff_vs_pf_clang.exe" pocketfft $th $b $sizes clang $P >> "$OUT"; done
  for th in 1 8 24; do python "$D/core_bench.py" mkl $th $b $sizes $P >> "$OUT"; done
  python "$D/core_bench.py" cufft 1 $b $sizes $P >> "$OUT"; python "$D/core_bench.py" cufft_copy 1 $b $sizes $P >> "$OUT"
done
