/**
 * wave_t4.cpp — Stateful T4 CPU-side field ownership helpers.
 *
 * Numerical propagation backends remain separate, but all of them use the
 * exact-band selection and boundary accounting defined here.
 */
#include "wave_t4.h"
#include "plan_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace wave_t4 {
namespace {

using FftMatrix = Eigen::Matrix<std::complex<float>,
                                Eigen::Dynamic,
                                Eigen::Dynamic,
                                Eigen::ColMajor>;

/* fftfree's threading model: one outer WorkerPool owns the thread budget, and
 * every plan that shares it gets a PoolDispatcher (eigen_fft.hpp, PoolDispatcher).
 * T4 keeps one such pool for the whole process. The pool has a single job slot,
 * so a transform holds `mutex` while it uses the pool: arenas stepped from two
 * threads take turns, each with every worker. Threads: SPECTRAL_T4_FFT_THREADS,
 * read once (default kDefaultThreads), clamped to [1, fftfree's compile-time
 * maximum] and to the hardware; 1 runs inline.
 * Heap-allocated and never destroyed: joining worker threads from a static
 * destructor during DLL unload can deadlock on Windows. */
struct T4FftPool {
    int threads = 1;
    eigfft::WorkerPool pool;
    eigfft::PoolDispatcher dispatcher;
    std::mutex mutex;

    T4FftPool()
    {
        constexpr int max_threads =
            eigfft::Plan<float>::Limits::kCompileTimeMaxThreads;
        int requested = kDefaultThreads;
        if (const char* env = std::getenv("SPECTRAL_T4_FFT_THREADS"))
            requested = std::atoi(env);
        threads = std::max(1, std::min(requested, max_threads));
        if (threads > 1) {
            pool.reset(threads);
            threads = std::max(1, pool.size());
            dispatcher.set_pool(&pool);
        }
    }

    /* Measured 2026-12-03 (24 hardware threads, AVX-512), one step, ns per
     * n^2 log2 n per band: 1: 1.0-1.3, 8: 0.31-0.34, 12: 0.26-0.31,
     * 16: 0.26-0.31. 12 and 16 gain under 15 % on 8, so 8 leaves the other
     * cores to the ray stages. */
    static constexpr int kDefaultThreads = 8;

    static T4FftPool& instance()
    {
        static T4FftPool* shared = new T4FftPool();
        return *shared;
    }
};

struct FftfreeExecutor {
    /* Threading history. Real multi-threading was attempted here (a shared
     * WorkerPool + PoolDispatcher on all four plans) and reverted after two
     * failures found by direct testing:
     *
     *   1. fftfree's own tests/restore_test.cpp, driving CooleyTukey through
     *      a WorkerPool-backed dispatcher at N=256, B=32, threads=4, corrupts
     *      output in 3 of 5 runs (rel_err up to 0.996): a race in the vendored
     *      CT kernel's threaded execute-axis path.
     *   2. With the CT plans serial and only this file's per-band loops
     *      (transpose, transfer multiply) on a WorkerPool, the broader suite hit
     *      a Windows access violation; root cause not isolated. fftfree's
     *      WorkerPool has ONE job slot, so two callers sharing a pool without a
     *      lock overwrite each other's job: a candidate cause.
     *
     * The race of 1 was WorkerPool::worker_loop re-joining a drained job
     * (VENDORED_FROM.md), fixed 2026-12-03: the same restore_test case (CT,
     * N=256, B=32, through a WorkerPool) then passed 20 of 20 runs at 4 and 8
     * threads (rel_err 1.8e-7), so the CT measurement fallback keeps the pool.
     *
     * 2026-12-03: the plans run fftfree's Stockham kernel (not CT, so not the
     * race of 1). Every pool job -- fftfree's kernel work (whose first and
     * last passes also read and write re/im from 4 threads) and this file's
     * packing, unpacking and transfer multiply (parallel_elements) -- goes
     * through T4FftPool, which serializes callers (2). The output is the
     * same to the bit at 1, 8 and 16 threads. Thread count: T4FftPool. */
    eigfft::PlanEnvironment<float> forward_x;
    eigfft::PlanEnvironment<float> forward_y;
    eigfft::PlanEnvironment<float> inverse_x;
    eigfft::PlanEnvironment<float> inverse_y;
    std::vector<std::complex<float>> interleaved;

    /* Angular-spectrum transfer function H(kx,ky) for one (|dz|, wavelength,
     * pitch) triple. H never changes for a given arena geometry, yet the previous
     * implementation recomputed sqrt+cos+sin for every pixel of every band
     * on every substep of every march (~tens of millions of libm calls per
     * traversal -- the measured T4 hot spot). Built once here with the
     * identical double-precision formula, each step becomes FFT + one
     * elementwise complex multiply. Backward propagation is the conjugate:
     * the sign multiplies t_sin at apply time. Evanescent components decay
     * by exp(-|dz|sqrt(-kz2)) regardless of direction, stored in t_cos with
     * t_sin = 0, exactly as the analytic loop produced.
     *
     * H depends on kx and ky only through kx^2 + ky^2, and the signed
     * frequency index of a bin is f or f - n, so H(x, y) = H(|fx|, |fy|):
     * the table holds the quarter 0 <= |fx| <= nx/2, 0 <= |fy| <= ny/2
     * ((nx/2+1)(ny/2+1) entries, row stride nx/2+1), the same doubles the
     * full plane held. 2026-12-04: a full double plane was 4.3 GB at
     * 16384^2 per (distance, wavelength); the quarter is 1.07 GB, and the
     * product is the same to the bit. */
    struct TransferTable {
        double distance = -1.0;
        double wavelength = -1.0;
        /* H depends on the sample pitch through kx = 2 pi fx / (nx dx); nx
         * and ny are fixed for this executor, the pitch is not (one plan can
         * be stepped at several pitches), so it is part of the key. */
        double pitch = -1.0;
        std::uint64_t last_use = 0;
        std::vector<double> t_cos;
        std::vector<double> t_sin;
    };
    std::vector<TransferTable> transfer_tables;
    std::uint64_t transfer_clock = 0;
    /* Reused scratch for multiply_transfer_all_bands() so per-call band
     * counts (up to a few dozen) don't force a heap allocation every march
     * substep. */
    std::vector<const TransferTable*> band_tables_scratch;

    const TransferTable& transfer_for(
        int nx, int ny, double dx, double abs_dz, double wavelength)
    {
        ++transfer_clock;
        for (auto& table : transfer_tables) {
            if (table.distance == abs_dz
                && table.wavelength == wavelength
                && table.pitch == dx) {
                table.last_use = transfer_clock;
                return table;
            }
        }
        TransferTable* slot;
        /* Fixed-band arenas use a handful of (distance, wavelength) pairs;
         * continuous cohorts resolve fresh wavelengths per round, so the
         * cache is bounded and recycles its least-recently-used entry. */
        if (transfer_tables.size() < 64u) {
            transfer_tables.emplace_back();
            slot = &transfer_tables.back();
        } else {
            slot = &*std::min_element(
                transfer_tables.begin(), transfer_tables.end(),
                [](const TransferTable& a, const TransferTable& b) {
                    return a.last_use < b.last_use;
                });
        }
        constexpr double tau = 6.283185307179586476925286766559;
        const int qx = nx / 2 + 1, qy = ny / 2 + 1;
        const std::size_t quarter = static_cast<std::size_t>(qx) * qy;
        slot->distance = abs_dz;
        slot->wavelength = wavelength;
        slot->pitch = dx;
        slot->last_use = transfer_clock;
        /* Release a recycled slot's storage before the new one exists. */
        std::vector<double>().swap(slot->t_cos);
        std::vector<double>().swap(slot->t_sin);
        slot->t_cos.resize(quarter);
        slot->t_sin.resize(quarter);
        const double k = tau / wavelength;
        for (int fy = 0; fy < qy; ++fy) {
            const double ky = tau * fy / (static_cast<double>(ny) * dx);
            for (int fx = 0; fx < qx; ++fx) {
                const double kx = tau * fx / (static_cast<double>(nx) * dx);
                const double kz2 = k * k - kx * kx - ky * ky;
                const std::size_t index =
                    static_cast<std::size_t>(fy) * qx + fx;
                if (kz2 >= 0.0) {
                    const double phase = abs_dz * std::sqrt(kz2);
                    slot->t_cos[index] = std::cos(phase);
                    slot->t_sin[index] = std::sin(phase);
                } else {
                    slot->t_cos[index] =
                        std::exp(-abs_dz * std::sqrt(-kz2));
                    slot->t_sin[index] = 0.0;
                }
            }
        }
        return *slot;
    }

    FftfreeExecutor(int nx, int ny)
        : interleaved(static_cast<std::size_t>(nx) * ny)
    {
        /* transfer_for() hands back a `const TransferTable&` into this
         * vector, and multiply_transfer_all_bands() resolves several of
         * those references (one per band) into band_tables_scratch before
         * using any of them. transfer_for()'s own cap (transfer_tables.
         * size() < 64u) means it never grows past 64 entries -- reserving
         * that capacity up front makes every emplace_back() up to the cap
         * a no-op for the underlying allocation, so a table resolved for
         * band 0 can never be invalidated by band 1's lookup reallocating
         * the vector out from under it. Past the cap, transfer_for()
         * reuses an existing slot in place (mutates contents, never moves
         * the vector's storage), so this reservation covers the whole
         * object's lifetime, not just until the cache fills up. */
        transfer_tables.reserve(64);

        T4FftPool& shared = T4FftPool::instance();
        eigfft::PlanRuntimeConfig config;
        /* Threads come from the shared pool (T4FftPool); the arena's thread
         * capacity must match the pool so no worker id exceeds its scratch. */
        config.threads = shared.threads;
        config.lanes =
            eigfft::Plan<float>::Limits::compile_time_max_lane_capacity();
        /* No transpose scratch up front: the Stockham kernel reads each
         * band's rows in place and never uses it, and fftfree's arena
         * resizer (PlanEnvironment::ResizeArena) grows axis 0's on first use
         * if the Cooley-Tukey measurement fallback runs. 2026-12-04: a
         * full-field scratch in each of the four plans was 8 GiB at 16384^2. */
        config.transpose_capacity = 0;
        config.allow_outer_parallel = shared.threads > 1;
        config.allow_inner_parallel = false;
        config.transform = 0;
        forward_x.initialize(nx, false, config);
        forward_y.initialize(ny, false, config);
        inverse_x.initialize(nx, true, config);
        inverse_y.initialize(ny, true, config);
        /* fftfree's Stockham autosort kernel (hand-written, eigen_fft.hpp
         * stockham_execute_axis), not Cooley-Tukey: measured 2026-12-03 at
         * 2.7 vs 10.6 ns per point-stage, single thread, batched C2C, the
         * same results to 6e-7. Selection must succeed: a plan that silently
         * kept another kernel would change T4's cost without notice, so a
         * refused kernel fails the plan (build_angular_spectrum_plan catches). */
        /* SPECTRAL_T4_FFT_KERNEL=cooley-tukey selects the previous kernel, for
         * measurement only (STUDIO_CALIBRATION_IMAGE_STANDARD.md 8.3). */
        const char* kernel_env = std::getenv("SPECTRAL_T4_FFT_KERNEL");
        const bool cooley_tukey = kernel_env
            && std::string(kernel_env) == "cooley-tukey";
        const auto kind = cooley_tukey ? eigfft::KernelKind::CooleyTukey
                                       : eigfft::KernelKind::Stockham;
        for (auto* env : {&forward_x, &forward_y, &inverse_x, &inverse_y})
            if (!env->plan().use_kernel(kind))
                throw std::runtime_error("fftfree refused the selected kernel");
        if (shared.threads > 1)
            for (auto* env : {&forward_x, &forward_y, &inverse_x, &inverse_y})
                env->plan().set_dispatcher(&shared.dispatcher);
    }

    /* Runs both 1D-axis FFT passes (with the required per-band transposes)
     * directly on `interleaved`, which the caller has already populated (or
     * which already holds a prior stage's output). Leaves the result in
     * `interleaved` and never touches re/im -- this is the part that's
     * actually FFT work; packing and unpacking are separate so a caller
     * that needs to operate on the spectrum in between a forward and
     * inverse pass (the angular-spectrum transfer-function multiply) can
     * do it on this same contiguous Eigen-mapped buffer instead of paying
     * a materialize-to-re/im-and-back round trip it doesn't need.
     *
     * Each band's plane is itself a (nx rows, ny cols) ColMajor block, and
     * bands are stored contiguously (band stride = nx*ny), so the whole
     * buffer is already a valid (nx, ny*n_bands) ColMajor matrix with no
     * reshaping: column b*ny+j is band b's column j. The axis-0 (row) pass
     * can therefore batch across every band's columns in one
     * fft_inplace_batched call. The transpose step must stay per-band
     * (transposing the whole (nx, ny*n_bands) block as one unit would
     * scramble band boundaries), but transposition is a memory-bound copy,
     * not FFT work, so looping it costs nothing like the FFT calls did. */
    /* Runs fn(start, end) over [0, total) on the shared pool (T4FftPool),
     * which takes one job at a time, so callers take turns on its mutex.
     * Every element is computed by the same expression whatever the thread
     * count, so the result does not depend on it. */
    static constexpr std::size_t kElementwiseChunk = 32768;
    template <class Fn>
    static void parallel_elements(std::size_t total, const Fn& fn)
    {
        T4FftPool& shared = T4FftPool::instance();
        if (shared.threads <= 1 || total <= kElementwiseChunk) {
            fn(std::size_t{0}, total);
            return;
        }
        std::lock_guard<std::mutex> pool_lock(shared.mutex);
        shared.dispatcher.parallel_for(
            total, kElementwiseChunk,
            [&](std::size_t start, std::size_t end, int) { fn(start, end); });
    }

    /* Both axes of every band in one call: fftfree's multi-plane 2D entry.
     * With the Stockham kernel its axis-1 pass reads each band's rows in
     * place (no transposes, no scratch plane) in one dispatch across all
     * bands; the Cooley-Tukey measurement fallback keeps the transposes,
     * threaded on the plan's dispatcher. Each band is a (nx rows, ny cols)
     * ColMajor plane, band stride nx*ny.
     *
     * in_re/in_im, when set, are the input (packed into `interleaved`);
     * out_re/out_im, when set, receive the result (unpacked from it). From
     * 4 threads fftfree's first pass reads the split input and its last pass
     * writes the split output (fft_2d_planes_split), with no separate sweeps;
     * below that pack_bands/unpack_bands run. */
    void transform_core(int nx, int ny, int n_bands, bool inverse,
                        const float* in_re = nullptr, const float* in_im = nullptr,
                        float* out_re = nullptr, float* out_im = nullptr)
    {
        const std::size_t total = static_cast<std::size_t>(nx) * ny
                                 * static_cast<std::size_t>(n_bands);
        T4FftPool& shared = T4FftPool::instance();
        /* Split endpoints from 4 threads: they save the pack and unpack
         * sweeps through memory, but their store writes two half-lines on
         * two pages per element where the complex store writes one line, so
         * they pay only once the pool is bandwidth-bound. Measured 2026-12-03
         * (7900X, AVX-512, best of 2), split vs pack/unpack:
         *   1 thread  1024^2 x 8: 108 vs 94.5 ms (slower)
         *   2 threads 1024^2 x 8:  59 vs 53 ms   (slower)
         *   4 threads 2048^2 x 3:  55 vs 59 ms,  4096^2: 76 vs 82
         *   8 threads 2048^2 x 3: 40.2 vs 46.5,  4096^2: 57.1 vs 63.3
         *  16 threads 2048^2 x 3: 35.1 vs 43.1,  4096^2: 52.6 vs 59.8
         * Each element gets the same float operations either way. */
        const bool split = shared.threads >= 4;
        if (!split && in_re) pack_bands(in_re, in_im, total);
        if (interleaved.size() < total) interleaved.resize(total);
        {
            /* The shared pool runs one job at a time (T4FftPool). */
            std::unique_lock<std::mutex> pool_lock;
            if (shared.threads > 1)
                pool_lock = std::unique_lock<std::mutex>(shared.mutex);
            auto& axis0 = inverse ? inverse_x.plan() : forward_x.plan();
            auto& axis1 = inverse ? inverse_y.plan() : forward_y.plan();
            if (split)
                eigfft::fft_2d_planes_split<float>(
                    interleaved.data(), nx, ny, n_bands, axis0, axis1,
                    in_re, in_im, out_re, out_im);
            else
                eigfft::fft_inplace_2d_planes<float>(
                    interleaved.data(), nx, ny, n_bands, axis0, axis1);
        }
        if (!split && out_re) unpack_bands(out_re, out_im, total);
    }

    void pack_bands(const float* re, const float* im, std::size_t total)
    {
        if (interleaved.size() < total) interleaved.resize(total);
        std::complex<float>* out = interleaved.data();
        parallel_elements(total, [&](std::size_t start, std::size_t end) {
            for (std::size_t i = start; i < end; ++i)
                out[i] = {re[i], im[i]};
        });
    }

    void unpack_bands(float* re, float* im, std::size_t total) const
    {
        const std::complex<float>* in = interleaved.data();
        parallel_elements(total, [&](std::size_t start, std::size_t end) {
            for (std::size_t i = start; i < end; ++i) {
                re[i] = in[i].real();
                im[i] = in[i].imag();
            }
        });
    }

    void transform_multiband(
        float* re, float* im, int nx, int ny, int n_bands, bool inverse)
    {
        transform_core(nx, ny, n_bands, inverse, re, im, re, im);
    }

    void transform(float* re, float* im, int nx, int ny, bool inverse)
    {
        transform_multiband(re, im, nx, ny, 1, inverse);
    }

    /* Forward-transforms `n_bands` planes and leaves the spectrum resident
     * in `interleaved` instead of writing it back to re/im. Pairs with
     * multiply_transfer_all_bands() and hold_then_inverse() below to
     * fuse the angular-spectrum transfer-function multiply directly onto
     * the FFT output. */
    void forward_then_hold(const float* re, const float* im,
                           int nx, int ny, int n_bands)
    {
        transform_core(nx, ny, n_bands, false, re, im);
    }

    /* Resolves every active band's transfer table, then complex-multiplies
     * each band's already-resident spectrum by its table, in place, shared
     * by both angular_spectrum_exact and angular_spectrum_wide below. The
     * product is formed in double from the double table and rounded once to
     * float. Pixel (x, y), index y*nx + x, reads the quarter table at
     * (|fx|, |fy|) = (min(x, nx-x), min(y, ny-y)), row stride nx/2+1.
     *
     * wavelengths_m[band] <= 0.0 marks an inactive band -- left untouched,
     * exactly as before: its already-zeroed spectrum passes through
     * hold_then_inverse() as zero. `dir` is the propagation-direction sign
     * for this whole call (forward vs. backward march), not a per-band
     * quantity, so it's a single scalar rather than a table field. */
    void multiply_transfer_all_bands(
        int nx, int ny, int n_bands, const double* wavelengths_m,
        double dx, double abs_dz, double dir)
    {
        band_tables_scratch.resize(static_cast<std::size_t>(n_bands));
        for (int band = 0; band < n_bands; ++band) {
            const double wavelength = wavelengths_m[band];
            band_tables_scratch[static_cast<std::size_t>(band)] =
                (wavelength > 0.0)
                    ? &transfer_for(nx, ny, dx, abs_dz, wavelength)
                    : nullptr;
        }
        /* Every band's plane at once, on the shared pool. */
        const std::size_t plane = static_cast<std::size_t>(nx) * ny;
        const std::size_t total = plane * static_cast<std::size_t>(n_bands);
        std::complex<float>* field = interleaved.data();
        const TransferTable* const* tables = band_tables_scratch.data();
        const std::size_t row = static_cast<std::size_t>(nx);
        const std::size_t qx = row / 2 + 1;
        const std::size_t ny_size = static_cast<std::size_t>(ny);
        parallel_elements(total, [&](std::size_t start, std::size_t end) {
            while (start < end) {
                const std::size_t band = start / plane;
                const std::size_t band_end = std::min(end, (band + 1) * plane);
                const TransferTable* table = tables[band];
                if (table) {
                    const double* t_cos = table->t_cos.data();
                    const double* t_sin = table->t_sin.data();
                    std::size_t y = (start - band * plane) / row;
                    std::size_t x = (start - band * plane) - y * row;
                    const double* c_row = t_cos + std::min(y, ny_size - y) * qx;
                    const double* s_row = t_sin + std::min(y, ny_size - y) * qx;
                    for (std::size_t i = start; i < band_end; ++i) {
                        const std::size_t ax = std::min(x, row - x);
                        const double transfer_re = c_row[ax];
                        const double transfer_im = dir * s_row[ax];
                        const double ar = field[i].real();
                        const double ai = field[i].imag();
                        field[i] = std::complex<float>(
                            static_cast<float>(ar * transfer_re - ai * transfer_im),
                            static_cast<float>(ar * transfer_im + ai * transfer_re));
                        if (++x == row) {
                            x = 0; ++y;
                            const std::size_t ay = std::min(y, ny_size - y);
                            c_row = t_cos + ay * qx;
                            s_row = t_sin + ay * qx;
                        }
                    }
                }
                start = band_end;
            }
        });
    }

    /* Inverse-transforms `interleaved` (already holding the post-multiply
     * spectrum) back to the space domain and unpacks the result into
     * re/im -- the other half of the forward_then_hold() pair. */
    void hold_then_inverse(float* re, float* im, int nx, int ny, int n_bands)
    {
        transform_core(nx, ny, n_bands, true, nullptr, nullptr, re, im);
    }
};

inline bool is_power_of_two(int value) noexcept
{
    return value > 0 && (value & (value - 1)) == 0;
}

/* One FFT entry point, one execution path: fftfree, always batched across
 * every band in a single call. B is a compile-time lane-width specialization
 * (see angular_spectrum_step()'s dispatch below), not a second algorithm. */
template <int B>
bool angular_spectrum_exact(int nx,
                            int ny,
                            double dx,
                            double dz,
                            const double* wavelengths_m,
                            int direction_sign,
                            const AngularSpectrumPlan* plan,
                            float* re,
                            float* im) noexcept
{
    if (!re || !im || !wavelengths_m || !is_power_of_two(nx)
        || !is_power_of_two(ny) || !(dx > 0.0) || dz == 0.0
        || (direction_sign != 1 && direction_sign != -1)
        || !plan || plan->nx != nx || plan->ny != ny)
        return false;

    const double signed_distance = direction_sign * dz;

    auto* executor = static_cast<FftfreeExecutor*>(
        plan->transform_executor.get());
    if (!executor) return false;
    /* One batched forward pass over all B bands instead of B separate
     * 2D FFT calls, left resident in the executor's interleaved buffer
     * (not written back to re/im) so the transfer multiply below can
     * run directly on the spectrum. Inactive bands (wavelength <= 0)
     * still hold zeroed field data (arenas are cleared at seed time),
     * so transforming them is harmless -- only the transfer-function
     * multiply, which would divide by that zero wavelength, must skip
     * them (multiply_transfer_all_bands does this internally). */
    /* One guarded region: the transfer multiply allocates its table (4.3 GB of
     * complex double at 16384^2), and an exception escaping this noexcept function
     * terminated the process (2026-12-04, poisson_spot at 16384^2). */
    try {
        executor->forward_then_hold(re, im, nx, ny, B);
        const double dir = signed_distance >= 0.0 ? 1.0 : -1.0;
        executor->multiply_transfer_all_bands(
            nx, ny, B, wavelengths_m, dx, std::abs(dz), dir);
        executor->hold_then_inverse(re, im, nx, ny, B);
    } catch (...) {
        return false;
    }
    return true;
}

/* Same math as angular_spectrum_exact<B>, with a runtime band count
 * instead of a compile-time one. angular_spectrum_step()'s public dispatch
 * is restricted to the exact lane widths {1,3,4,8,16,32} -- a deliberate
 * ABI invariant for ordinary per-ray transport, not a limitation of the
 * math itself. A ray cohort's *combined* lane count (n_bands * ray count)
 * is not one ray's transport width and has no reason to obey that same
 * per-ray specialization set, so this is a separate entry point rather
 * than a relaxation of angular_spectrum_step's contract. Every lane still
 * gets exactly the same FFT + transfer-function math either way. */
bool angular_spectrum_wide(int bands,
                           int nx,
                           int ny,
                           double dx,
                           double dz,
                           const double* wavelengths_m,
                           int direction_sign,
                           const AngularSpectrumPlan* plan,
                           float* re,
                           float* im) noexcept
{
    if (!re || !im || !wavelengths_m || bands <= 0 || !is_power_of_two(nx)
        || !is_power_of_two(ny) || !(dx > 0.0) || dz == 0.0
        || (direction_sign != 1 && direction_sign != -1)
        || !plan || plan->nx != nx || plan->ny != ny)
        return false;
    auto* executor = static_cast<FftfreeExecutor*>(
        plan->transform_executor.get());
    if (!executor) return false;

    const double signed_distance = direction_sign * dz;
    /* One guarded region: the transfer multiply allocates its table (4.3 GB of
     * complex double at 16384^2), and an exception escaping this noexcept function
     * terminated the process (2026-12-04, poisson_spot at 16384^2). */
    try {
        executor->forward_then_hold(re, im, nx, ny, bands);
        const double dir = signed_distance >= 0.0 ? 1.0 : -1.0;
        /* Table resolution (sequential, cheap -- cohort lanes repeat a few
         * distinct wavelengths so most lookups are cache hits) followed by the
         * parallel per-band multiply, same as angular_spectrum_exact's
         * UseFftfree path. */
        executor->multiply_transfer_all_bands(
            nx, ny, bands, wavelengths_m, dx, std::abs(dz), dir);
        executor->hold_then_inverse(re, im, nx, ny, bands);
    } catch (...) {
        return false;
    }
    return true;
}

template <int B>
bool measure_exact(int nx,
                   int ny,
                   const BoundaryConfig& config,
                   const float* re,
                   const float* im,
                   Progress* progress) noexcept
{
    if (!re || !im || !progress || nx <= 0 || ny <= 0) return false;
    const int edge = std::max(0, std::min(config.absorber_cells,
                                          std::min(nx, ny) / 2));
    const std::size_t plane = static_cast<std::size_t>(nx) * ny;
    double total = 0.0;
    double border = 0.0;
    for (int b = 0; b < B; ++b) {
        const std::size_t band = static_cast<std::size_t>(b) * plane;
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const std::size_t i = band + static_cast<std::size_t>(y) * nx + x;
                const double p = static_cast<double>(re[i]) * re[i]
                               + static_cast<double>(im[i]) * im[i];
                total += p;
                if (x < edge || x >= nx - edge || y < edge || y >= ny - edge)
                    border += p;
            }
        }
    }
    progress->field_power = total;
    progress->border_power = border;
    return true;
}

template <int B>
bool absorb_exact(int nx,
                  int ny,
                  const BoundaryConfig& config,
                  float step_fraction,
                  float* re,
                  float* im,
                  Progress* progress) noexcept
{
    if (!re || !im || !progress || nx <= 0 || ny <= 0) return false;
    const int edge = std::max(0, std::min(config.absorber_cells,
                                          std::min(nx, ny) / 2));
    if (edge == 0 || !(config.absorber_strength > 0.0f))
        return measure_exact<B>(nx, ny, config, re, im, progress);

    const std::size_t plane = static_cast<std::size_t>(nx) * ny;
    double removed = 0.0;
    const float fraction = std::max(0.0f, step_fraction);
    for (int y = 0; y < ny; ++y) {
        const int dy = std::min(y, ny - 1 - y);
        for (int x = 0; x < nx; ++x) {
            const int dx = std::min(x, nx - 1 - x);
            const int distance = std::min(dx, dy);
            if (distance >= edge) continue;
            const float u = static_cast<float>(edge - distance)
                          / static_cast<float>(edge);
            const float u2 = u * u;
            const float attenuation = std::exp(
                -config.absorber_strength * fraction * u2 * u2);
            for (int b = 0; b < B; ++b) {
                const std::size_t i = static_cast<std::size_t>(b) * plane
                                    + static_cast<std::size_t>(y) * nx + x;
                const double before = static_cast<double>(re[i]) * re[i]
                                    + static_cast<double>(im[i]) * im[i];
                re[i] *= attenuation;
                im[i] *= attenuation;
                const double after = static_cast<double>(re[i]) * re[i]
                                   + static_cast<double>(im[i]) * im[i];
                removed += std::max(0.0, before - after);
            }
        }
    }
    progress->absorbed_power += removed;
    progress->numerical_border_absorbed_power += removed;
    ++progress->completed_steps;
    return measure_exact<B>(nx, ny, config, re, im, progress);
}

/* The physical boundary kinds (GradedAbsorber, MaterialWall): one complex
 * factor per lane and depth, Beer-Lambert per metre of the step, so the
 * result does not depend on how a march is divided into steps. Only border
 * pixels are visited. */
template <int B>
bool boundary_exact(int nx,
                    int ny,
                    const BoundaryConfig& config,
                    double dz,
                    const double* vacuum_wavelengths_m,
                    float* re,
                    float* im,
                    Progress* progress) noexcept
{
    if (!re || !im || !progress || !vacuum_wavelengths_m || nx <= 0 || ny <= 0)
        return false;
    const int edge = std::max(0, std::min(config.absorber_cells,
                                          std::min(nx, ny) / 2));
    const double length = std::abs(dz);
    if (edge == 0 || !(length > 0.0))
        return measure_exact<B>(nx, ny, config, re, im, progress);
    const bool wall = config.kind == BoundaryKind::MaterialWall;
    constexpr double two_pi = 6.283185307179586476925286766559;
    thread_local std::vector<std::complex<float>> factor;
    thread_local std::vector<float> keep;
    try {
        factor.resize(static_cast<std::size_t>(B) * edge);
        keep.resize(static_cast<std::size_t>(B) * edge);
    } catch (...) {
        return false;
    }
    for (int b = 0; b < B; ++b) {
        const double lam = vacuum_wavelengths_m[b];
        for (int depth = 0; depth < edge; ++depth) {
            const std::size_t k = static_cast<std::size_t>(b) * edge + depth;
            if (!(lam > 0.0)) { factor[k] = {1.0f, 0.0f}; keep[k] = 1.0f; continue; }
            double kappa = 0.0, phase = 0.0;
            if (wall) {
                kappa = std::max(0.0, config.wall_n_imag[static_cast<std::size_t>(b)]);
                phase = two_pi * (config.wall_n_real[static_cast<std::size_t>(b)]
                                  - config.background_n_real) * length / lam;
            } else {
                const double u = static_cast<double>(edge - depth) / edge;
                kappa = std::max(0.0, config.extinction_max[static_cast<std::size_t>(b)])
                      * std::pow(u, std::max(0, config.profile_power));
            }
            const double amplitude = std::exp(-two_pi * kappa * length / lam);
            factor[k] = std::complex<float>(std::polar(amplitude, phase));
            keep[k] = static_cast<float>(amplitude * amplitude);
        }
    }
    const std::size_t plane = static_cast<std::size_t>(nx) * ny;
    double removed = 0.0;
    auto apply = [&](int x, int y, int depth) {
        for (int b = 0; b < B; ++b) {
            const std::size_t k = static_cast<std::size_t>(b) * edge + depth;
            const std::size_t i = static_cast<std::size_t>(b) * plane
                                + static_cast<std::size_t>(y) * nx + x;
            const std::complex<float> v(re[i], im[i]);
            removed += static_cast<double>(std::norm(v)) * (1.0 - keep[k]);
            const std::complex<float> w = v * factor[k];
            re[i] = w.real();
            im[i] = w.imag();
        }
    };
    for (int y = 0; y < ny; ++y) {
        const int dy = std::min(y, ny - 1 - y);
        if (dy < edge) {
            for (int x = 0; x < nx; ++x)
                apply(x, y, std::min(dy, std::min(x, nx - 1 - x)));
        } else {
            for (int x = 0; x < edge; ++x) {
                apply(x, y, x);
                apply(nx - 1 - x, y, x);
            }
        }
    }
    progress->absorbed_power += removed;
    if (wall)
        progress->material_absorbed_power += removed;
    else
        progress->numerical_border_absorbed_power += removed;
    ++progress->completed_steps;
    return measure_exact<B>(nx, ny, config, re, im, progress);
}

/* Per-pixel aperture test with everything that is constant across an entire
 * aperture_material_exact() call precomputed once. IrisPolygon in particular
 * was calling cos/sin ~4 times per edge inside aperture_open() for *every
 * pixel* (28 trig calls/pixel at element_count=7, ~1.8M total for a 256x256
 * grid, repeated for every active direction/component/substep) even though
 * the polygon vertices and rotation only depend on the material, not the
 * pixel. Precomputing the vertices (and the shared edge between consecutive
 * blades, computed once instead of twice) makes the per-pixel test pure
 * arithmetic. Vertex values are bit-identical to aperture_open()'s per-pixel
 * computation: same formula (2*pi*edge/n), same inputs, deterministic FP. */
struct AperturePixelTest {
    static constexpr int kMaxEdges = 64;
    double cos_rot = 1.0;
    double sin_rot = 0.0;
    AperturePattern pattern = AperturePattern::None;
    std::array<double, kMaxEdges> edge_x0{};
    std::array<double, kMaxEdges> edge_y0{};
    std::array<double, kMaxEdges> edge_x1{};
    std::array<double, kMaxEdges> edge_y1{};
    int edge_count = 0;
    double pitch_x_m = 0.0, pitch_y_m = 0.0;
    double opening_x_m = 0.0, opening_y_m = 0.0;
};

inline AperturePixelTest build_aperture_pixel_test(
    const ApertureMaterial& material) noexcept
{
    AperturePixelTest test;
    test.cos_rot = std::cos(material.rotation_rad);
    test.sin_rot = std::sin(material.rotation_rad);
    test.pattern = material.pattern;
    test.pitch_x_m = material.pitch_x_m;
    test.pitch_y_m = material.pitch_y_m;
    test.opening_x_m = material.opening_x_m;
    test.opening_y_m = material.opening_y_m;
    if (material.pattern == AperturePattern::IrisPolygon
        && material.element_count >= 3 && material.opening_x_m > 0.0
        && material.element_count <= AperturePixelTest::kMaxEdges) {
        const double radius = material.opening_x_m;
        const int n = material.element_count;
        test.edge_count = n;
        double prev_x = radius * std::cos(0.0);
        double prev_y = radius * std::sin(0.0);
        for (int edge = 0; edge < n; ++edge) {
            const double a1 =
                6.2831853071795864769 * (edge + 1) / n;
            const double x1 = radius * std::cos(a1);
            const double y1 = radius * std::sin(a1);
            test.edge_x0[static_cast<std::size_t>(edge)] = prev_x;
            test.edge_y0[static_cast<std::size_t>(edge)] = prev_y;
            test.edge_x1[static_cast<std::size_t>(edge)] = x1;
            test.edge_y1[static_cast<std::size_t>(edge)] = y1;
            prev_x = x1;
            prev_y = y1;
        }
    }
    return test;
}

inline bool aperture_open_fast(
    const AperturePixelTest& test, double x, double y) noexcept
{
    const double u = test.cos_rot*x + test.sin_rot*y;
    const double v = -test.sin_rot*x + test.cos_rot*y;
    switch (test.pattern) {
        case AperturePattern::IrisPolygon: {
            if (test.edge_count < 3) return false;
            for (int edge = 0; edge < test.edge_count; ++edge) {
                const std::size_t e = static_cast<std::size_t>(edge);
                if ((test.edge_x1[e]-test.edge_x0[e])*(v-test.edge_y0[e])
                    - (test.edge_y1[e]-test.edge_y0[e])*(u-test.edge_x0[e])
                    < 0.0)
                    return false;
            }
            return true;
        }
        case AperturePattern::ShadowMask: {
            if (test.pitch_x_m <= 0.0 || test.pitch_y_m <= 0.0
                || test.opening_x_m <= 0.0 || test.opening_y_m <= 0.0)
                return false;
            const double cell_x =
                u - std::round(u/test.pitch_x_m)*test.pitch_x_m;
            const double cell_y =
                v - std::round(v/test.pitch_y_m)*test.pitch_y_m;
            const double ex = cell_x/test.opening_x_m;
            const double ey = cell_y/test.opening_y_m;
            return ex*ex + ey*ey <= 1.0;
        }
        case AperturePattern::SlotMask: {
            if (test.pitch_x_m <= 0.0 || test.pitch_y_m <= 0.0)
                return false;
            const double cell_x =
                u - std::round(u/test.pitch_x_m)*test.pitch_x_m;
            const double cell_y =
                v - std::round(v/test.pitch_y_m)*test.pitch_y_m;
            return std::abs(cell_x) <= test.opening_x_m
                && std::abs(cell_y) <= test.opening_y_m;
        }
        case AperturePattern::ApertureGrille: {
            if (test.pitch_x_m <= 0.0) return false;
            const double cell_x =
                u - std::round(u/test.pitch_x_m)*test.pitch_x_m;
            return std::abs(cell_x) <= test.opening_x_m;
        }
        case AperturePattern::CircularHole:
            return test.opening_x_m > 0.0
                && u*u + v*v <= test.opening_x_m*test.opening_x_m;
        case AperturePattern::None:
        default:
            return true;
    }
}

template <int B>
bool aperture_material_exact(int nx,
                             int ny,
                             double dx,
                             const double* wavelengths_m,
                             int direction_sign,
                             const ApertureMaterial& material,
                             double distance_m,
                             float* re,
                             float* im,
                             Progress* progress) noexcept
{
    if (!re || !im || !wavelengths_m || !progress || nx <= 0 || ny <= 0
        || !(dx > 0.0) || !(distance_m > 0.0)
        || (direction_sign != 1 && direction_sign != -1)
        || material.pattern == AperturePattern::None
        || material.assembly_radius_m <= 0.0
        || material.material_n_imag < 0.0)
        return false;
    constexpr double tau = 6.283185307179586476925286766559;
    const std::size_t plane = static_cast<std::size_t>(nx) * ny;
    const double origin_x = 0.5 * static_cast<double>(nx - 1) * dx;
    const double origin_y = 0.5 * static_cast<double>(ny - 1) * dx;
    const double assembly_r2 =
        material.assembly_radius_m * material.assembly_radius_m;
    const AperturePixelTest pixel_test = build_aperture_pixel_test(material);
    /* A pixel is a cell of the sampled field, not a point: its transmission
     * is the cell average of the thin element, open fraction f at 1 and
     * 1 - f at the material's t. A pixel-centre test staircases the edge and
     * converges first order in the pitch; the cell average converges second
     * order. Cells whose centre and four corners agree are taken whole; the
     * rest are measured on a kSub x kSub lattice of the same pattern test. */
    constexpr int kSub = 8;
    auto open_fraction = [&](double xm, double ym) -> double {
        auto inside = [&](double u, double v) -> bool {
            return u*u + v*v > assembly_r2
                || aperture_open_fast(pixel_test, u, v);
        };
        const double h = 0.5*dx;
        const bool c = inside(xm, ym);
        if (inside(xm-h, ym-h) == c && inside(xm+h, ym-h) == c
            && inside(xm-h, ym+h) == c && inside(xm+h, ym+h) == c)
            return c ? 1.0 : 0.0;
        int open = 0;
        for (int sy = 0; sy < kSub; ++sy)
            for (int sx = 0; sx < kSub; ++sx)
                open += inside(xm + ((sx+0.5)/kSub - 0.5)*dx,
                               ym + ((sy+0.5)/kSub - 0.5)*dx) ? 1 : 0;
        return static_cast<double>(open) / (kSub*kSub);
    };
    double removed = 0.0;
    for (int y = 0; y < ny; ++y) {
        const double ym = y*dx - origin_y - material.center_y_m;
        for (int x = 0; x < nx; ++x) {
            const double xm = x*dx - origin_x - material.center_x_m;
            if ((xm*xm + ym*ym)
                > (material.assembly_radius_m + dx)
                  * (material.assembly_radius_m + dx))
                continue;
            const double open = open_fraction(xm, ym);
            if (open >= 1.0) continue;
            const std::size_t pixel = static_cast<std::size_t>(y)*nx + x;
            for (int band = 0; band < B; ++band) {
                const double wavelength = wavelengths_m[band];
                if (!(wavelength > 0.0)) continue;
                const double k0 = tau/wavelength;
                const double phase = direction_sign * k0
                    * (material.material_n_real-material.background_n_real)
                    * distance_m;
                const double attenuation = std::exp(
                    -k0*material.material_n_imag*distance_m);
                const double tr = open
                    + (1.0-open)*attenuation*std::cos(phase);
                const double ti = (1.0-open)*attenuation*std::sin(phase);
                const std::size_t i =
                    static_cast<std::size_t>(band)*plane + pixel;
                const double ar = re[i];
                const double ai = im[i];
                const double before = ar*ar + ai*ai;
                const double nr = ar*tr - ai*ti;
                const double ni = ar*ti + ai*tr;
                re[i] = static_cast<float>(nr);
                im[i] = static_cast<float>(ni);
                removed += std::max(0.0, before-(nr*nr+ni*ni));
            }
        }
    }
    progress->absorbed_power += removed;
    progress->material_absorbed_power += removed;
    return true;
}

}  // namespace

/* Exported (the helpers it uses live in the unnamed namespace above). */
bool aperture_transmits(const ApertureMaterial& material, double x_m, double y_m) noexcept
{
    const double x = x_m - material.center_x_m;
    const double y = y_m - material.center_y_m;
    if (x*x + y*y > material.assembly_radius_m*material.assembly_radius_m)
        return true;
    return aperture_open_fast(build_aperture_pixel_test(material), x, y);
}


bool build_angular_spectrum_plan(int nx,
                                 int ny,
                                 AngularSpectrumPlan* plan) noexcept
{
    if (!plan || !is_power_of_two(nx) || !is_power_of_two(ny))
        return false;
    try {
        plan->nx = nx;
        plan->ny = ny;
        plan->transform_executor =
            std::make_shared<FftfreeExecutor>(nx, ny);
    } catch (...) {
        *plan = {};
        return false;
    }
    return true;
}

bool apply_absorbing_border(int bands,
                            int nx,
                            int ny,
                            const BoundaryConfig& config,
                            float step_fraction,
                            float* re,
                            float* im,
                            Progress* progress) noexcept
{
    switch (bands) {
        case 1:  return absorb_exact<1>(nx, ny, config, step_fraction, re, im, progress);
        case 3:  return absorb_exact<3>(nx, ny, config, step_fraction, re, im, progress);
        case 4:  return absorb_exact<4>(nx, ny, config, step_fraction, re, im, progress);
        case 8:  return absorb_exact<8>(nx, ny, config, step_fraction, re, im, progress);
        case 16: return absorb_exact<16>(nx, ny, config, step_fraction, re, im, progress);
        case 32: return absorb_exact<32>(nx, ny, config, step_fraction, re, im, progress);
        default: return false;
    }
}

bool apply_boundary(int bands,
                    int nx,
                    int ny,
                    const BoundaryConfig& config,
                    double dz,
                    const double* vacuum_wavelengths_m,
                    float step_fraction,
                    float* re,
                    float* im,
                    Progress* progress) noexcept
{
    switch (config.kind) {
    case BoundaryKind::Periodic:
        return measure(bands, nx, ny, config, re, im, progress);
    case BoundaryKind::NumericalSponge:
        return apply_absorbing_border(
            bands, nx, ny, config, step_fraction, re, im, progress);
    case BoundaryKind::GradedAbsorber:
    case BoundaryKind::MaterialWall:
        switch (bands) {
        case 1:  return boundary_exact<1>(nx, ny, config, dz, vacuum_wavelengths_m, re, im, progress);
        case 3:  return boundary_exact<3>(nx, ny, config, dz, vacuum_wavelengths_m, re, im, progress);
        case 4:  return boundary_exact<4>(nx, ny, config, dz, vacuum_wavelengths_m, re, im, progress);
        case 8:  return boundary_exact<8>(nx, ny, config, dz, vacuum_wavelengths_m, re, im, progress);
        case 16: return boundary_exact<16>(nx, ny, config, dz, vacuum_wavelengths_m, re, im, progress);
        case 32: return boundary_exact<32>(nx, ny, config, dz, vacuum_wavelengths_m, re, im, progress);
        default: return false;
        }
    }
    return false;
}

bool configure_graded_absorber(BoundaryConfig* config,
                               int bands,
                               const double* vacuum_wavelengths_m,
                               double dx,
                               double thickness_m,
                               int min_cells,
                               double attenuation_db,
                               double design_angle_rad) noexcept
{
    constexpr double half_pi = 1.5707963267948966192313216916398;
    constexpr double two_pi = 6.283185307179586476925286766559;
    if (!config || !vacuum_wavelengths_m || bands < 1 || bands > 32
        || !(dx > 0.0) || !(thickness_m >= 0.0) || min_cells < 1
        || !(attenuation_db > 0.0)
        || !(design_angle_rad > 0.0 && design_angle_rad < half_pi))
        return false;
    const double cells_needed = std::ceil(thickness_m / dx - 1.0e-9);
    if (!(cells_needed < 1.0e6)) return false;
    const int cells = std::max(min_cells, static_cast<int>(cells_needed));
    config->kind = BoundaryKind::GradedAbsorber;
    config->absorber_cells = cells;
    /* A beam at angle theta crosses the coating's depth w over an axial
     * length w / tan(theta); the ramp kappa_max u^p averages kappa_max/(p+1)
     * over it. Power falls by exp(-2 k0 kappa_max L / (p+1)) in one crossing. */
    const double axial = cells * dx / std::tan(design_angle_rad);
    const double nepers = attenuation_db * std::log(10.0) / 10.0;
    const int p = std::max(0, config->profile_power);
    config->extinction_max.fill(0.0);
    for (int b = 0; b < bands; ++b) {
        const double lam = vacuum_wavelengths_m[b];
        if (!(lam > 0.0)) continue;
        config->extinction_max[static_cast<std::size_t>(b)] =
            nepers * (p + 1) / (2.0 * (two_pi / lam) * axial);
    }
    return true;
}

double wall_fresnel_reflectance(double n1, double n2, double k2) noexcept
{
    const std::complex<double> wall(n2, k2);
    return std::norm((n1 - wall) / (n1 + wall));
}

bool forward_spectrum(int bands,
                      int nx,
                      int ny,
                      const AngularSpectrumPlan* plan,
                      float* re,
                      float* im) noexcept
{
    if (!re || !im || bands <= 0 || !plan || plan->nx != nx || plan->ny != ny)
        return false;
    auto* executor = static_cast<FftfreeExecutor*>(plan->transform_executor.get());
    if (!executor) return false;
    try {
        executor->transform_multiband(re, im, nx, ny, bands, false);
    } catch (...) {
        return false;
    }
    return true;
}

bool measure(int bands,
             int nx,
             int ny,
             const BoundaryConfig& config,
             const float* re,
             const float* im,
             Progress* progress) noexcept
{
    switch (bands) {
        case 1:  return measure_exact<1>(nx, ny, config, re, im, progress);
        case 3:  return measure_exact<3>(nx, ny, config, re, im, progress);
        case 4:  return measure_exact<4>(nx, ny, config, re, im, progress);
        case 8:  return measure_exact<8>(nx, ny, config, re, im, progress);
        case 16: return measure_exact<16>(nx, ny, config, re, im, progress);
        case 32: return measure_exact<32>(nx, ny, config, re, im, progress);
        default: return false;
    }
}

bool angular_spectrum_step_wide(int bands,
                                int nx,
                                int ny,
                                double dx,
                                double dz,
                                const double* wavelengths_m,
                                int direction_sign,
                                const AngularSpectrumPlan* plan,
                                float* re,
                                float* im) noexcept
{
    return angular_spectrum_wide(
        bands, nx, ny, dx, dz, wavelengths_m, direction_sign, plan, re, im);
}

bool angular_spectrum_step(int bands,
                           int nx,
                           int ny,
                           double dx,
                           double dz,
                           const double* wavelengths_m,
                           int direction_sign,
                           const AngularSpectrumPlan* plan,
                           float* re,
                           float* im) noexcept
{
#define WAVE_AS_CASE(B) case B: return angular_spectrum_exact<B>( \
    nx, ny, dx, dz, wavelengths_m, direction_sign, plan, re, im)
    switch (bands) {
        WAVE_AS_CASE(1);
        WAVE_AS_CASE(3);
        WAVE_AS_CASE(4);
        WAVE_AS_CASE(8);
        WAVE_AS_CASE(16);
        WAVE_AS_CASE(32);
        default: return false;
    }
#undef WAVE_AS_CASE
}

bool apply_aperture_material(int bands,
                             int nx,
                             int ny,
                             double dx,
                             const double* wavelengths_m,
                             int direction_sign,
                             const ApertureMaterial& material,
                             double distance_m,
                             float* re,
                             float* im,
                             Progress* progress) noexcept
{
#define WAVE_APERTURE_CASE(B) case B: return aperture_material_exact<B>( \
    nx, ny, dx, wavelengths_m, direction_sign, material, distance_m, \
    re, im, progress)
    switch (bands) {
        WAVE_APERTURE_CASE(1);
        WAVE_APERTURE_CASE(3);
        WAVE_APERTURE_CASE(4);
        WAVE_APERTURE_CASE(8);
        WAVE_APERTURE_CASE(16);
        WAVE_APERTURE_CASE(32);
        default: return false;
    }
#undef WAVE_APERTURE_CASE
}

template<int Bands>
static bool rigid_interface_exact(
    int nx,
    int ny,
    RigidFieldMap coordinate_map,
    const float* jones_re,
    const float* jones_im,
    const float* in_s_re,
    const float* in_s_im,
    const float* in_p_re,
    const float* in_p_im,
    float* out_s_re,
    float* out_s_im,
    float* out_p_re,
    float* out_p_im) noexcept
{
    if (nx <= 0 || ny <= 0 || !jones_re || !jones_im
        || !in_s_re || !in_s_im || !in_p_re || !in_p_im
        || !out_s_re || !out_s_im || !out_p_re || !out_p_im)
        return false;
    const int map = static_cast<int>(coordinate_map);
    if (map < 0 || map > 7 || ((map & 4) && nx != ny))
        return false;
    const bool transpose = (map & 4) != 0;
    const bool flip_x = (map & 1) != 0;
    const bool flip_y = (map & 2) != 0;
    const std::size_t plane =
        static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    for (int band = 0; band < Bands; ++band) {
        const std::size_t band_base = static_cast<std::size_t>(band) * plane;
        const std::size_t matrix_base = static_cast<std::size_t>(band) * 4u;
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int sx = transpose ? y : x;
                int sy = transpose ? x : y;
                if (flip_x) sx = nx - 1 - sx;
                if (flip_y) sy = ny - 1 - sy;
                const std::size_t source =
                    band_base + static_cast<std::size_t>(sy) * nx + sx;
                const std::size_t destination =
                    band_base + static_cast<std::size_t>(y) * nx + x;
                const float sr = in_s_re[source];
                const float si = in_s_im[source];
                const float pr = in_p_re[source];
                const float pi = in_p_im[source];
                for (int output = 0; output < 2; ++output) {
                    const std::size_t j0 =
                        matrix_base + static_cast<std::size_t>(output) * 2u;
                    const float a_re = jones_re[j0];
                    const float a_im = jones_im[j0];
                    const float b_re = jones_re[j0 + 1u];
                    const float b_im = jones_im[j0 + 1u];
                    const float value_re =
                        a_re*sr - a_im*si + b_re*pr - b_im*pi;
                    const float value_im =
                        a_re*si + a_im*sr + b_re*pi + b_im*pr;
                    if (output == 0) {
                        out_s_re[destination] = value_re;
                        out_s_im[destination] = value_im;
                    } else {
                        out_p_re[destination] = value_re;
                        out_p_im[destination] = value_im;
                    }
                }
            }
        }
    }
    return true;
}

bool apply_rigid_field_interface(
    int bands,
    int nx,
    int ny,
    RigidFieldMap coordinate_map,
    const float* jones_re,
    const float* jones_im,
    const float* in_s_re,
    const float* in_s_im,
    const float* in_p_re,
    const float* in_p_im,
    float* out_s_re,
    float* out_s_im,
    float* out_p_re,
    float* out_p_im) noexcept
{
#define WAVE_INTERFACE_CASE(B) case B: return rigid_interface_exact<B>( \
    nx, ny, coordinate_map, jones_re, jones_im, \
    in_s_re, in_s_im, in_p_re, in_p_im, \
    out_s_re, out_s_im, out_p_re, out_p_im)
    switch (bands) {
        WAVE_INTERFACE_CASE(1);
        WAVE_INTERFACE_CASE(3);
        WAVE_INTERFACE_CASE(4);
        WAVE_INTERFACE_CASE(8);
        WAVE_INTERFACE_CASE(16);
        WAVE_INTERFACE_CASE(32);
        default: return false;
    }
#undef WAVE_INTERFACE_CASE
}

}  // namespace wave_t4
