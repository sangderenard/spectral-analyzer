// fftfree vs pocketfft, the FFT core only: forward 2D C2C then inverse 2D C2C over `bands` planes of n x n
// complex<T>, in place, same memory, same compiler and flags. Timed as a round trip, best of 5 after a
// warm-up (plans built outside the timing).
// Accuracy:
//   c64  - forward spectrum against pocketfft in double (fwd_rel_err), and the round trip.
//   c128 - forward spectrum against pocketfft in double, an independent implementation at the same precision
//          (fwd_rel_err is then the disagreement between two double FFTs), and the round trip.
// FF_NOREF=1 skips the reference spectrum (no double copy of the data; fwd_rel_err reported as -1).
// usage: ff_vs_pf <fftfree|fftfree2d|fftfreebatched|pocketfft> <threads> <bands> <n,n,...> <build-label> [c64|c128]
#include "eigen_fft.hpp"
#include "plan_support.hpp"
#include "pocketfft_hdronly.h"
#include <chrono>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using cd = std::complex<double>;

template <class T> void pf2(std::complex<T>* p, size_t bands, size_t n, bool fwd, size_t th) {
    pocketfft::shape_t shape{bands, n, n};
    pocketfft::stride_t st{ptrdiff_t(sizeof(std::complex<T>) * n * n), ptrdiff_t(sizeof(std::complex<T>) * n), ptrdiff_t(sizeof(std::complex<T>))};
    pocketfft::c2c(shape, st, st, pocketfft::shape_t{1, 2}, fwd, p, p, fwd ? T(1) : T(1) / T(n * n), th);
}

template <class T> struct FF {
    using C = std::complex<T>;
    using Mat = Eigen::Matrix<C, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
    eigfft::WorkerPool pool; eigfft::PoolDispatcher disp;
    eigfft::PlanEnvironment<T> fx, fy, ix, iy;
    FF(int n, int threads, size_t transpose_elems) {
        eigfft::PlanRuntimeConfig cfg;
        cfg.threads = threads; cfg.lanes = eigfft::Plan<T>::Limits::compile_time_max_lane_capacity();
        cfg.transpose_capacity = transpose_elems; cfg.allow_outer_parallel = threads > 1; cfg.allow_inner_parallel = false; cfg.transform = 0;
        if (const char* r = std::getenv("FF_RADIX")) cfg.radix = std::atoi(r);
        fx.initialize(n, false, cfg); fy.initialize(n, false, cfg); ix.initialize(n, true, cfg); iy.initialize(n, true, cfg);
        if (threads > 1) { pool.reset(threads); disp.set_pool(&pool); }
        for (auto* e : {&fx, &fy, &ix, &iy}) {
            if (!e->plan().use_kernel(eigfft::KernelKind::Stockham)) { std::fprintf(stderr, "Stockham refused\n"); std::exit(2); }
            if (threads > 1) e->plan().set_dispatcher(&disp);
        }
    }
    // fftfree's public 2D entry, one plane at a time
    void two_d(C* p, size_t bands, int n, bool fwd) {
        for (size_t b = 0; b < bands; ++b) {
            Eigen::Map<Mat> m(p + b * size_t(n) * n, n, n);
            eigfft::fft_inplace_2d<T>(m, fwd ? fx.plan() : ix.plan(), fwd ? fy.plan() : iy.plan());
        }
    }
    // fftfree's multi-plane 2D entry
    void planes(C* p, size_t bands, int n, bool fwd) {
        eigfft::fft_inplace_2d_planes<T>(p, n, n, Eigen::Index(bands), fwd ? fx.plan() : ix.plan(), fwd ? fy.plan() : iy.plan());
    }
    // fftfree's public batched 1D entry: one axis pass across every plane's columns, per-plane transposes
    void batched(C* p, size_t bands, int n, bool fwd) {
        auto& a0 = fwd ? fx.plan() : ix.plan(); auto& a1 = fwd ? fy.plan() : iy.plan();
        const size_t plane = size_t(n) * n;
        Eigen::Map<Mat> wide(p, n, Eigen::Index(n) * bands); eigfft::fft_inplace_batched<T>(wide, a0);
        a0.ensure_nd_workspace(n, Eigen::Index(n) * bands); C* s = a0.transpose_buffer_data();
        for (size_t b = 0; b < bands; ++b) eigfft::detail::tiled_transpose_colmajor<T>(p + b * plane, n, n, s + b * plane, 64, 128);
        Eigen::Map<Mat> wide_t(s, n, Eigen::Index(n) * bands); eigfft::fft_inplace_batched<T>(wide_t, a1);
        for (size_t b = 0; b < bands; ++b) eigfft::detail::tiled_transpose_colmajor<T>(s + b * plane, n, n, p + b * plane, 64, 128);
    }
};

template <class T> int run(const std::string& lib, int threads, size_t bands, const char* sizes, const std::string& label, const char* prec) {
    using C = std::complex<T>;
    const bool noref = std::getenv("FF_NOREF") != nullptr;
    std::stringstream ns(sizes); std::string tok;
    while (std::getline(ns, tok, ',')) {
        const int n = std::stoi(tok); const size_t total = bands * size_t(n) * n;
        std::mt19937_64 rng(n); std::normal_distribution<T> g;
        std::vector<C> u0(total); for (auto& v : u0) v = C(g(rng), g(rng));
        std::vector<C> u(u0);
        std::unique_ptr<FF<T>> ff; if (lib != "pocketfft") ff = std::make_unique<FF<T>>(n, threads, total);
        auto fwd = [&](C* p) { if (lib == "pocketfft") pf2(p, bands, n, true, threads); else if (lib == "fftfree2d") ff->two_d(p, bands, n, true); else if (lib == "fftfree") ff->planes(p, bands, n, true); else ff->batched(p, bands, n, true); };
        auto inv = [&](C* p) { if (lib == "pocketfft") pf2(p, bands, n, false, threads); else if (lib == "fftfree2d") ff->two_d(p, bands, n, false); else if (lib == "fftfree") ff->planes(p, bands, n, false); else ff->batched(p, bands, n, false); };
        fwd(u.data());
        double num = -1, den = 1;
        if (!noref) {
            std::vector<cd> ref(u0.begin(), u0.end()); pf2(ref.data(), bands, n, true, threads);
            num = 0; den = 0;
            for (size_t i = 0; i < total; ++i) { num = std::max(num, std::abs(cd(u[i]) - ref[i])); den = std::max(den, std::abs(ref[i])); }
        }
        inv(u.data());
        double scale = std::abs(u[0]) / std::abs(u0[0]), rt = 0, rd = 0;
        for (size_t i = 0; i < total; ++i) { rt = std::max(rt, std::abs(cd(u[i]) / scale - cd(u0[i]))); rd = std::max(rd, std::abs(cd(u0[i]))); }
        double best = 1e9;
        for (int r = 0; r < 5; ++r) {
            u = u0; auto t0 = std::chrono::steady_clock::now(); fwd(u.data()); inv(u.data());
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        std::printf("{\"lib\": \"%s\", \"build\": \"%s\", \"precision\": \"%s\", \"threads\": %d, \"bands\": %zu, \"n\": %d, \"seconds\": %.6g, \"fwd_rel_err\": %.3g, \"roundtrip_rel_err\": %.3g, \"inverse_scale\": %.6g}\n",
                    lib.c_str(), label.c_str(), prec, threads, bands, n, best, noref ? -1.0 : num / den, rt / rd, scale);
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
    const std::string lib = argv[1]; const int threads = std::atoi(argv[2]); const size_t bands = std::atoi(argv[3]);
    const std::string prec = argc > 6 ? argv[6] : "c64";
    if (prec == "c128") return run<double>(lib, threads, bands, argv[4], argv[5], "c128");
    return run<float>(lib, threads, bands, argv[4], argv[5], "c64");
}
