// Wall time of one axis pass alone (axis 0: columns; axis 1: rows, blocked over planes), best of 9.
// usage: ff_pass <threads> <bands> <n> [c64|c128]
#include "eigen_fft.hpp"
#include "plan_support.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
template <class T> int run(char** argv) {
    using cf = std::complex<T>;
    const int th = std::atoi(argv[1]); const long b = std::atol(argv[2]); const int n = std::atoi(argv[3]);
    const size_t total = size_t(b) * n * n;
    eigfft::PlanRuntimeConfig cfg; cfg.threads = th; cfg.lanes = eigfft::Plan<T>::Limits::compile_time_max_lane_capacity(); cfg.transpose_capacity = total;
    cfg.allow_outer_parallel = th > 1; cfg.allow_inner_parallel = false; cfg.transform = 0;
    eigfft::PlanEnvironment<T> fx; fx.initialize(n, false, cfg); fx.plan().use_kernel(eigfft::KernelKind::Stockham);
    eigfft::WorkerPool pool; eigfft::PoolDispatcher disp;
    if (th > 1) { pool.reset(th); disp.set_pool(&pool); fx.plan().set_dispatcher(&disp); }
    std::mt19937_64 rng(n); std::normal_distribution<T> g; std::vector<cf> u(total); for (auto& v : u) v = cf(g(rng), g(rng));
    for (int axis = 0; axis < 2; ++axis) {
        eigfft::AxisLayout<T> L; L.base = u.data(); L.axis_size = n;
        if (axis == 0) { L.batch_size = n * b; L.axis_stride = 1; L.batch_stride = n; }
        else { L.batch_size = n * b; L.axis_stride = n; L.batch_stride = 1; L.batch_block = n; L.block_stride = Eigen::Index(n) * n; }
        double best = 1e9;
        for (int r = 0; r < 10; ++r) { auto t0 = std::chrono::steady_clock::now(); eigfft::fft_apply_axis(fx.plan(), L);
            double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); if (r) best = std::min(best, t); }
        std::printf("threads=%2d bands=%ld n=%d axis%d %.3f ms\n", th, b, n, axis, best * 1e3);
    }
    return 0;
}
int main(int argc, char** argv) {
    if (argc > 4 && std::string(argv[4]) == "c128") return run<double>(argv);
    return run<float>(argv);
}
