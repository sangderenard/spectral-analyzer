// Where a 1-thread fftfree axis pass spends its time, from fftfree's own EIGFFT_TIMING bins.
// Bins nest: PreButterfly = load+transform+store, ButterflyStage = transform+store, PostButterfly = store.
// usage: ff_timing <n,n,...>   (one n x n complex<float> plane, forward, Stockham, FF_RADIX honoured)
#include "eigen_fft.hpp"
#include "plan_support.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using cf = std::complex<float>;
namespace ti = eigfft::detail::timing_internal;
int main(int, char** argv) {
    std::stringstream ns(argv[1]); std::string tok;
    while (std::getline(ns, tok, ',')) {
        const int n = std::stoi(tok); const size_t total = size_t(n) * n;
        eigfft::PlanRuntimeConfig cfg; cfg.threads = 1; cfg.lanes = eigfft::Plan<float>::Limits::compile_time_max_lane_capacity();
        cfg.transpose_capacity = total; cfg.allow_outer_parallel = false; cfg.allow_inner_parallel = false; cfg.transform = 0;
        if (const char* r = std::getenv("FF_RADIX")) cfg.radix = std::atoi(r);
        eigfft::PlanEnvironment<float> fx; fx.initialize(n, false, cfg); fx.plan().use_kernel(eigfft::KernelKind::Stockham);
        std::mt19937_64 rng(n); std::normal_distribution<float> g;
        std::vector<cf> u(total); for (auto& v : u) v = cf(g(rng), g(rng));
        for (int axis = 0; axis < 2; ++axis) {
            eigfft::AxisLayout<float> L; L.base = u.data(); L.axis_size = n; L.batch_size = n;
            L.axis_stride = axis == 0 ? 1 : n; L.batch_stride = axis == 0 ? n : 1;
            eigfft::fft_apply_axis(fx.plan(), L);  // warm
            const int reps = n >= 2048 ? 3 : 10;
            auto s0 = ti::timing_snapshot(); auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) eigfft::fft_apply_axis(fx.plan(), L);
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
            auto s1 = ti::timing_snapshot();
            auto d = [&](ti::Bin b) { int i = int(b); return (s1.dur[i] - s0.dur[i]) / reps; };
            const double pre = d(ti::Bin::PreButterfly), stg = d(ti::Bin::ButterflyStage), post = d(ti::Bin::PostButterfly);
            const double pts = double(n) * n * std::log2(double(n));
            std::printf("n=%5d axis%d wall %8.3f ms | load %7.3f  transform %7.3f  store %7.3f ms | transform %.3f ns/(pt*stage)\n",
                        n, axis, wall * 1e3, (pre - stg) * 1e3, (stg - post) * 1e3, post * 1e3, (stg - post) * 1e9 / pts);
        }
    }
}
