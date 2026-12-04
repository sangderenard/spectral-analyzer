// fftfree vs pocketfft, the FFT core only: forward 2D C2C then inverse 2D C2C over `bands` planes of n x n
// complex<float>, in place, same memory, same compiler and flags. Timed as a round trip, best of 5 after a
// warm-up (plans built outside the timing). Accuracy: forward spectrum vs pocketfft<double>.
// usage: ff_vs_pf <fftfree2d|fftfreebatched|pocketfft> <threads> <bands> <n,n,...> <build-label>
#include "eigen_fft.hpp"
#include "plan_support.hpp"
#include "pocketfft_hdronly.h"
#include <chrono>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using cf = std::complex<float>; using cd = std::complex<double>;
using Mat = Eigen::Matrix<cf, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

template <class T> void pf2(std::complex<T>* p, size_t bands, size_t n, bool fwd, size_t th) {
    pocketfft::shape_t shape{bands, n, n};
    pocketfft::stride_t st{ptrdiff_t(sizeof(std::complex<T>) * n * n), ptrdiff_t(sizeof(std::complex<T>) * n), ptrdiff_t(sizeof(std::complex<T>))};
    pocketfft::c2c(shape, st, st, pocketfft::shape_t{1, 2}, fwd, p, p, fwd ? T(1) : T(1) / T(n * n), th);
}

struct FF {
    eigfft::WorkerPool pool; eigfft::PoolDispatcher disp;
    eigfft::PlanEnvironment<float> fx, fy, ix, iy;
    std::vector<cf> scratch;
    FF(int n, int threads, size_t transpose_elems) {
        eigfft::PlanRuntimeConfig cfg;
        cfg.threads = threads; cfg.lanes = eigfft::Plan<float>::Limits::compile_time_max_lane_capacity();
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
    void two_d(cf* p, size_t bands, int n, bool fwd) {
        for (size_t b = 0; b < bands; ++b) {
            Eigen::Map<Mat> m(p + b * size_t(n) * n, n, n);
            eigfft::fft_inplace_2d<float>(m, fwd ? fx.plan() : ix.plan(), fwd ? fy.plan() : iy.plan());
        }
    }
    // fftfree's multi-plane 2D entry (threaded transposes)
    void planes(cf* p, size_t bands, int n, bool fwd) {
        eigfft::fft_inplace_2d_planes<float>(p, n, n, Eigen::Index(bands), fwd ? fx.plan() : ix.plan(), fwd ? fy.plan() : iy.plan());
    }
    // fftfree's public batched 1D entry: one axis pass across every plane's columns, per-plane transposes
    void batched(cf* p, size_t bands, int n, bool fwd) {
        auto& a0 = fwd ? fx.plan() : ix.plan(); auto& a1 = fwd ? fy.plan() : iy.plan();
        const size_t plane = size_t(n) * n;
        Eigen::Map<Mat> wide(p, n, Eigen::Index(n) * bands); eigfft::fft_inplace_batched<float>(wide, a0);
        a0.ensure_nd_workspace(n, Eigen::Index(n) * bands); cf* s = a0.transpose_buffer_data();
        for (size_t b = 0; b < bands; ++b) eigfft::detail::tiled_transpose_colmajor<float>(p + b * plane, n, n, s + b * plane, 64, 128);
        Eigen::Map<Mat> wide_t(s, n, Eigen::Index(n) * bands); eigfft::fft_inplace_batched<float>(wide_t, a1);
        for (size_t b = 0; b < bands; ++b) eigfft::detail::tiled_transpose_colmajor<float>(s + b * plane, n, n, p + b * plane, 64, 128);
    }
};

int main(int argc, char** argv) {
    const std::string lib = argv[1]; const int threads = std::atoi(argv[2]); const size_t bands = std::atoi(argv[3]);
    const std::string label = argv[5];
    std::stringstream ns(argv[4]); std::string tok;
    while (std::getline(ns, tok, ',')) {
        const int n = std::stoi(tok); const size_t total = bands * size_t(n) * n;
        std::mt19937_64 rng(n); std::normal_distribution<float> g;
        std::vector<cf> u0(total); for (auto& v : u0) v = cf(g(rng), g(rng));
        std::vector<cf> u(u0);
        std::unique_ptr<FF> ff; if (lib != "pocketfft") ff = std::make_unique<FF>(n, threads, total);
        auto fwd = [&](cf* p) { if (lib == "pocketfft") pf2(p, bands, n, true, threads); else if (lib == "fftfree2d") ff->two_d(p, bands, n, true); else if (lib == "fftfree") ff->planes(p, bands, n, true); else ff->batched(p, bands, n, true); };
        auto inv = [&](cf* p) { if (lib == "pocketfft") pf2(p, bands, n, false, threads); else if (lib == "fftfree2d") ff->two_d(p, bands, n, false); else if (lib == "fftfree") ff->planes(p, bands, n, false); else ff->batched(p, bands, n, false); };
        // accuracy of the forward spectrum and of the round trip (fftfree's inverse scale found, not assumed)
        fwd(u.data());
        std::vector<cd> ref(u0.begin(), u0.end()); pf2(ref.data(), bands, n, true, threads);
        double num = 0, den = 0; for (size_t i = 0; i < total; ++i) { num = std::max(num, std::abs(cd(u[i]) - ref[i])); den = std::max(den, std::abs(ref[i])); }
        inv(u.data());
        double scale = std::abs(u[0]) / std::abs(u0[0]), rt = 0, rd = 0;
        for (size_t i = 0; i < total; ++i) { rt = std::max(rt, std::abs(cd(u[i]) / scale - cd(u0[i]))); rd = std::max(rd, double(std::abs(u0[i]))); }
        double best = 1e9;
        for (int r = 0; r < 5; ++r) {
            u = u0; auto t0 = std::chrono::steady_clock::now(); fwd(u.data()); inv(u.data());
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        std::printf("{\"lib\": \"%s\", \"build\": \"%s\", \"threads\": %d, \"bands\": %zu, \"n\": %d, \"seconds\": %.6g, \"fwd_rel_err\": %.3g, \"roundtrip_rel_err\": %.3g, \"inverse_scale\": %.6g}\n",
                    lib.c_str(), label.c_str(), threads, bands, n, best, num / den, rt / rd, scale);
        std::fflush(stdout);
    }
}
