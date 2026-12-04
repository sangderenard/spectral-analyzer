@echo off
rem Builds the fftfree-vs-pocketfft round-trip bench and the timing-bin probe with MSVC.
rem   EIGEN_DIR     Eigen source root (the one fftfree builds with)
rem   POCKETFFT_DIR folder holding pocketfft_hdronly.h (github.com/mreineck/pocketfft, cpp branch, BSD-3)
rem Run from a VS x64 developer prompt, in this folder. Outputs go to build\.
if not exist build mkdir build
set COMMON=/nologo /O2 /Ob2 /GL /DNDEBUG /EHsc /std:c++17 /arch:AVX512 /bigobj /I .. /I "%EIGEN_DIR%" /I "%POCKETFFT_DIR%"
cl %COMMON% ff_vs_pf.cpp /Fo:build\ /Fe:build\ff_vs_pf_msvc.exe /link /LTCG || exit /b 1
cl %COMMON% /DEIGFFT_TIMING=1 ff_timing.cpp /Fo:build\ /Fe:build\ff_timing_msvc.exe /link /LTCG || exit /b 1
