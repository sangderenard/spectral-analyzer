#pragma once
/*
 * ray_pipeline.h — 4-stage threaded ray transport pipeline.
 *
 * Architecture: persistent machine model.
 *   T1 intersector  — BVH query, amplitude propagation, field capture.
 *                     Routes to T4 if hit is inside a RT_SCALE_WAVE arena, else T2.
 *   T2 refiner      — parametric surface point / normal refinement.
 *   T3 material     — Fresnel / Snell / diffuse / specular physics.
 *                     Emits child RayIntents back into T1.
 *   T4 field stage  — pipeline-scheduled, persistent per-arena complex state;
 *                     backend-selected propagation; exit work re-enters T1.
 *
 * Usage:
 *   RayPipelineState* ps = ray_pipeline_create(st, &cfg);
 *   ray_pipeline_submit(ps, intents, n);          // non-blocking; call any time
 *   int n = ray_pipeline_drain(ps, records, max); // non-blocking poll
 *   int live = ray_pipeline_in_flight(ps);         // 0 means batch is done
 *   ray_pipeline_destroy(ps);                      // joins all workers
 */

#include <Eigen/Dense>
#include <complex>
#include <vector>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <thread>
#include <random>
#include <array>
#include "sensor_mipmap.h"
#include "wave_t4.h"
#include "optical_branch_abi.h"
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <type_traits>
#include "bdpt_record.h"
#include "complex_transport.h"
#include "wave_exit_state.h"

struct RayTracerState;

/* ─── Pipeline data types ───────────────────────────────────────────────── */

/* Reverse traversal through reciprocal parametric optics without declaring a
 * sensor/BDPT-backward path.  Bit 0 remains sensor ownership; bit 6 selects
 * only the lens traversal direction. */
static constexpr uint8_t RT_COLOR_FLAG_REVERSE_OPTICS = 1u << 6;
/* Path-history ownership for the first non-delta Studio photon receiver.
 * Context kinds occupy low interaction bits; this high bit survives children. */
static constexpr uint32_t RAY_INTERACTION_NON_DELTA = 1u << 31;

struct RayIntent {
    Eigen::Vector3d  pos, dir;
    Eigen::VectorXcd amp;
    double           path_len          = 0.0;
    /* Wall/sim-clock time this ray's root was launched (seconds), assigned
     * once at submission and propagated unchanged into every child intent --
     * same pattern as spectral_frequency_hz/bdpt_subpath_id below. The local
     * time at any later crossing is launch_time + path_len / speed_m_s
     * (RayTracerState::speed_m_s); path_len is the optical path length
     * (index-weighted), not raw geometric distance. */
    double           launch_time       = 0.0;
    int              medium_mat_idx    = -1;
    uint32_t         interaction_flags = 0u;
    int              src_id            = 0;
    int              bounce            = 0;
    int              bounces_left      = 0;
    double           min_amplitude     = 1e-6;
    uint64_t         tag               = 0;
    /* Native branch identity: a root or spawned child owns one path id.
     * Ordinary stage continuations retain it; a child names its parent. */
    uint64_t         path_id           = 0;
    uint64_t         parent_path_id    = 0;
    uint8_t          color_flag        = 0;  /* user-supplied; carried through all stages */
    float            priority          = 1.0f; /* auxin/sugar scheduling weight; higher = sooner */
    /* Original sensor pixel position for backward rays (color_flag==1).
     * Set at submit time; propagated unchanged through all child bounces so
     * any emissive hit can splat back to the correct sensor pixel regardless
     * of how many refractions the ray traversed. */
    float            sensor_origin_y   = 0.0f;
    float            sensor_origin_z   = 0.0f;

    /* Continuous spectral state.  spectral_lut_index is the lane's lookup
     * signal.  A root ray resolves frequency_hz/pdf exactly once at launch;
     * child intents copy these fields unchanged for the complete path.  A
     * negative LUT index denotes ordinary fixed-band transport. */
    double           spectral_frequency_hz = 0.0;
    float            spectral_pdf          = 1.0f;
    int16_t          spectral_lut_index    = -1;
    uint8_t          spectral_lane_id      = 0u;
    uint8_t          spectral_resolved     = 0u;

    /* ── BDPT sidecar identity ────────────────────────────────────────────
     * Assigned at launch; propagated unchanged into every child intent so
     * that T1/T2/T3 side-data records can be correlated back to a subpath.
     * subpath_id  : unique id for the full subpath (assigned by submitter).
     * bdpt_vertex : vertex index within the subpath (incremented per bounce).
     * bdpt_stream : BDPT_SIDE_LIGHT (0) or BDPT_SIDE_SENSOR (1).
     * bdpt_strategy: which (s,t) strategy launched this subpath. */
    uint32_t         bdpt_subpath_id   = 0u;
    uint16_t         bdpt_vertex       = 0u;
    uint8_t          bdpt_stream       = 0u;
    uint8_t          bdpt_strategy     = 0u;

    /* CPU exact-conic continuation after an interior T4 aperture. The
     * original T2 triangle identifies the immutable PLENS payload; the
     * surface index is the first surface after the wave region. */
    int              lens_resume_hit_tri = -1;
    int              lens_resume_si = -1;
    /* Stable context id of the embedded exact T2 lens sphere currently crossed. */
    int              active_lens_context_id = -1;
    /* After a completed T2 transfer, ignore only this context's trigger faces
     * until the ray leaves its sphere; other scene geometry remains live. */
    int              completed_lens_context_id = -1;

    /* Scalar amplitude fast-path: when amp_n_bands > 0 the amp Eigen vector
     * is NOT allocated.  All bands carry (amp_scalar, 0i).  Only valid for
     * initial submissions; GPU child intents are packed directly from SSBO.
     * The GPU dispatch pack loop checks this and skips the heap pointer. */
    float            amp_scalar        = 0.0f;
    int8_t           amp_n_bands       = 0;    /* 0 = use amp VXcd; >0 = use amp_scalar */

    /* Ray differentials (Igehy 1999): the tangent map from the root's launch
     * tube to this ray.  Columns are d/du, d/dv (launch position, metres
     * along the two launch transverse axes) and d/ds, d/dt (launch direction,
     * radians about the same axes).  A reception's footprint is
     * |det A| a0 + |det B| w on its window (A: the position columns, B: the
     * direction columns, a0 / w the bundle's declared tube per ray).
     * diff_valid = 0: none carried (GPU-produced intents, diffuse and GGX
     * scatter, wave-arena exits); reception then uses the free-space law. */
    Eigen::Matrix<float, 3, 4, Eigen::DontAlign> dpos =
        Eigen::Matrix<float, 3, 4, Eigen::DontAlign>::Zero();
    Eigen::Matrix<float, 3, 4, Eigen::DontAlign> ddir =
        Eigen::Matrix<float, 3, 4, Eigen::DontAlign>::Zero();
    uint8_t          diff_valid        = 0u;
};

/* A root ray's differentials at launch: position and direction each move
 * along two unit axes transverse to dir. */
inline void ray_intent_seed_differentials(RayIntent& ri)
{
    const Eigen::Vector3d d = ri.dir.normalized();
    const Eigen::Vector3d seed = std::abs(d.x()) < 0.9
        ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    const Eigen::Vector3d e1 = d.cross(seed).normalized();
    const Eigen::Vector3d e2 = d.cross(e1);
    ri.dpos.setZero();
    ri.ddir.setZero();
    ri.dpos.col(0) = e1.cast<float>();
    ri.dpos.col(1) = e2.cast<float>();
    ri.ddir.col(2) = e1.cast<float>();
    ri.ddir.col(3) = e2.cast<float>();
    ri.diff_valid = 1u;
}

struct HitRecord {
    RayIntent        ray;
    Eigen::Vector3d  seg_start;
    Eigen::Vector3d  incoming_dir;
    double           path_at_seg_start = 0.0;
    int              hit_tri           = -1;
    uint32_t         hit_tri_flags     = 0u;
    Eigen::Vector3d  hit_pos;
    Eigen::Vector3d  hit_n;
    double           t_hit             = 0.0;
    Eigen::VectorXcd amp_propagated;
    bool             is_sensor_hit     = false;
    bool             is_emissive_hit   = false;
    int              sensor_group_id   = -1;
};

struct RefinedHit {
    HitRecord        base;
    Eigen::Vector3d  refined_pos;
    Eigen::Vector3d  refined_n;
    bool             was_parametric = false;
};

struct ChildRay {
    RayIntent intent;
};

/* Explicit role of a T4 queue item, never encoded in an impossible ray
 * value. A ReceptionClosure item is the completion credit raised at the
 * pipeline's quiescent frontier (every live ray is waiting in a reception
 * pool, so no further contribution can arrive in the open epoch); it carries
 * no ray and is not counted in flight. */
enum class WaveIntentRole : uint8_t {
    Ray = 0,
    ReceptionClosure = 1,
};

/* The transverse field direction a ray carries from the T4 region it left to the
 * next T4 region it enters. Unit complex world vector, perpendicular to `dir`;
 * the ray's own amplitude keeps all power. A ray whose lanes left with different
 * polarizations leaves as one ray per polarization, so one vector is exact. */
enum class WaveCarry : uint32_t {
    None = 0u,       /* no T4 region behind it: the declared source mode applies */
    Field = 1u,      /* field_re/field_im hold */
    Unknown = 2u,    /* left a T4 region, then met a surface T4 does not own: the
                      * source's direction stands in, its power is not applied again */
};
struct WaveCarriedField {
    float field_re[3] = {0.0f, 0.0f, 0.0f};
    float field_im[3] = {0.0f, 0.0f, 0.0f};
    float dir[3] = {0.0f, 0.0f, 0.0f};
    WaveCarry state = WaveCarry::None;
};

struct WaveIntent {
    RayIntent ray;
    WaveCarriedField carried{};
    int       arena_id = -1;
    WaveIntentRole role = WaveIntentRole::Ray;
    /* Small scheduling sidecar.  Exact N-lane field blocks belong to the
     * arena/backend and are not replicated on every geometric ray. */
    complex_transport::RaySidecar complex{};
};

/* Cold-installed association between a stable ray correlation tag and an
 * index in the deduplicated Jones/coherence source-mode table. Bindings and
 * modes live in one immutable pipeline-owned state; ordinary RayIntent and GPU
 * intent ABIs stay unchanged.
 */
struct ComplexSourceModeBinding {
    uint64_t ray_tag = 0u;
    uint32_t source_mode_id = 0u;
    uint32_t reserved = 0u;
};

/* ─── Per-stage profiling with adaptive batch control ───────────────────── */

/* Lockfree stats kept by each pipeline stage.
 *
 * CPU path: batch_sz adapts based on queue depth (doubles when queue is deep,
 * halves when thin).
 *
 * GPU path: batch_sz_gpu is the preferred GPU pop size; it adapts independently.
 * gpu_fraction (stored as IEEE-754 float bits in an atomic uint32) tracks the
 * observed fraction of items processed by the GPU vs CPU.  It is updated after
 * each batch: if GPU throughput > CPU throughput the fraction drifts toward 1,
 * otherwise toward 0.  The routing call-site reads gpu_fraction to decide
 * probabilistically whether to push a new item onto the GPU or CPU queue.
 *
 * Both CPU and GPU workers pop from the same upstream queue (competition model);
 * gpu_fraction is therefore an *observed* metric, not a directive.  Callers that
 * want a hard split can override it via set_gpu_fraction(). */
struct StageStats {
    /* CPU */
    std::atomic<uint64_t> n_processed{0};
    std::atomic<uint64_t> ns_active{0};       /* total ns spent on CPU          */
    std::atomic<int>      batch_sz{64};        /* adaptive CPU pop batch size    */
    std::atomic<int>      q_depth{0};          /* last observed upstream q len   */
    /* GPU */
    std::atomic<uint64_t> n_gpu{0};            /* items processed by GPU dispatch */
    std::atomic<uint64_t> ns_gpu{0};           /* total ns spent on GPU dispatch  */
    std::atomic<int>      batch_sz_gpu{262144}; /* adaptive GPU pop batch size (start large) */
    /* Observed GPU fraction [0,1] stored as IEEE-754 float bits */
    std::atomic<uint32_t> gpu_frac_bits{0};    /* reinterpret as float            */

    void record(int n, uint64_t elapsed_ns, int q_now) noexcept {
        n_processed.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
        ns_active  .fetch_add(elapsed_ns,               std::memory_order_relaxed);
        q_depth.store(q_now, std::memory_order_relaxed);
        /* Adapt CPU batch size */
        int cur = batch_sz.load(std::memory_order_relaxed);
        if      (q_now > cur * 4 && cur < 512) batch_sz.store(cur * 2, std::memory_order_relaxed);
        else if (q_now < 2       && cur > 4)   batch_sz.store(cur / 2, std::memory_order_relaxed);
        _update_gpu_fraction();
    }

    void record_gpu(int n, uint64_t elapsed_ns, int q_now) noexcept {
        n_gpu.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
        ns_gpu.fetch_add(elapsed_ns,              std::memory_order_relaxed);
        q_depth.store(q_now, std::memory_order_relaxed);
        /* Adapt GPU batch size as a preferred pop capacity, not as a reaction to
         * finite burst tails.  Staged exposure often drains Q_intent to zero; if
         * we shrink on low post-pop depth, the next exposure packet is forced
         * through tiny dispatches. */
        int cur = batch_sz_gpu.load(std::memory_order_relaxed);
        if (q_now > cur && cur < 1048576)
            batch_sz_gpu.store(std::min(cur * 2, 1048576), std::memory_order_relaxed);
        _update_gpu_fraction();
    }

    /* Manually pin the GPU fraction (0=all CPU, 1=all GPU). */
    void set_gpu_fraction(float f) noexcept {
        uint32_t bits;
        memcpy(&bits, &f, 4);
        gpu_frac_bits.store(bits, std::memory_order_relaxed);
    }

    float gpu_fraction() const noexcept {
        uint32_t bits = gpu_frac_bits.load(std::memory_order_relaxed);
        float f; memcpy(&f, &bits, 4); return f;
    }

    double items_per_sec() const noexcept {
        uint64_t ns = ns_active.load(std::memory_order_relaxed);
        return ns ? static_cast<double>(n_processed.load(std::memory_order_relaxed))
                    * 1e9 / static_cast<double>(ns)
                  : 0.0;
    }

    double gpu_items_per_sec() const noexcept {
        uint64_t ns = ns_gpu.load(std::memory_order_relaxed);
        return ns ? static_cast<double>(n_gpu.load(std::memory_order_relaxed))
                    * 1e9 / static_cast<double>(ns)
                  : 0.0;
    }

private:
    void _update_gpu_fraction() noexcept {
        double cpu_tp = items_per_sec();
        double gpu_tp = gpu_items_per_sec();
        double total  = cpu_tp + gpu_tp;
        float frac    = (total > 0.0) ? static_cast<float>(gpu_tp / total) : 0.0f;
        /* Exponential moving average with alpha=0.1 to smooth outliers */
        float prev = gpu_fraction();
        float next = prev * 0.9f + frac * 0.1f;
        uint32_t bits; memcpy(&bits, &next, 4);
        gpu_frac_bits.store(bits, std::memory_order_relaxed);
    }
};

/* Snapshot of all pipeline stages + output queue, returned to callers. */
struct RayPipelineStats {
    struct Stage {
        double   throughput;       /* CPU items / second */
        uint64_t processed;        /* CPU items processed */
        int      batch_size;       /* current CPU batch size */
        int      queue_depth;      /* last observed upstream queue depth */
        double   gpu_throughput;   /* GPU items / second */
        uint64_t gpu_processed;    /* GPU items processed */
        int      gpu_batch_size;   /* current GPU batch size */
        float    gpu_fraction;     /* observed fraction going to GPU [0,1] */
        double   cpu_active_ms;    /* cumulative CPU stage wall time */
        double   gpu_active_ms;    /* cumulative GPU stage wall time */
    } t1, t2, t3, t4, t5;
    int output_queue_depth;
    int intent_queue_depth;
    int intent_queue_done;
    int in_flight;
    uint64_t gpu_uv_readback_bytes;
    uint64_t gpu_uv_readback_count;
    uint64_t gpu_hit_readback_bytes;
    uint64_t gpu_hit_readback_count;
};

/* ─── Output record ─────────────────────────────────────────────────────── */

static constexpr int RAY_RECORD_MAX_BANDS = 32;

enum class RayRecordKind : uint8_t {
    STRIKE   = 0,  /* intersection event — every bounce, from T1              */
    TERMINAL = 1,  /* ray path ended in T3 (absorbed/aperture/budget/dim)     */
    MISS     = 2,  /* ray escaped all geometry — from T1                      */
    FIELD    = 3,  /* wave-solver traversal — from T4                         */
    VOLUME   = 4,  /* a straight flight inside a body — from T1.2             */
};

/* Flat POD record pushed to the output queue by all stages.
 * float32 for positions/amplitudes keeps the struct compact and cache-friendly.
 * seg_start+pos give both endpoints of a ray segment for visualisation. */
struct RayRecord {
    RayRecordKind kind              = RayRecordKind::TERMINAL;
    uint64_t      tag               = 0;
    uint64_t      path_id           = 0;
    uint64_t      parent_path_id    = 0;
    int32_t       src_id            = 0;
    int32_t       bounce            = 0;
    float         seg_start[3]      = {};  /* ray origin entering this segment */
    float         pos[3]            = {};  /* hit position (STRIKE/TERMINAL) or last pos */
    float         dir[3]            = {};  /* incoming ray direction            */
    float         normal[3]         = {};  /* surface normal at hit (STRIKE)    */
    float         path_len          = 0.f; /* cumulative path length at hit     */
    float         path_at_seg_start = 0.f;
    uint32_t      interaction_flags = 0u;  /* completed native context transfers */
    /* Root ray's launch time (seconds). Local time at this record =
     * launch_time + path_len / speed_m_s. 0 for GPU-compute-path records
     * (the GPU hit buffer does not carry launch_time through its SSBO
     * layout yet). */
    float         launch_time       = 0.f;
    int32_t       hit_tri           = -1;
    int32_t       hit_group_id      = -1;  /* tri_param_group_of_tri[hit_tri], or -1 */
    int32_t       mat_idx           = -1;
    int32_t       segment_medium_mat_idx = -2; /* resolved medium during the incoming segment; -1 exterior, -2 unknown */
    float         bary_u            = 0.f; /* Möller–Trumbore u at hit (STRIKE) */
    float         bary_v            = 0.f; /* Möller–Trumbore v at hit (STRIKE) */
    int32_t       arena_id          = -1;  /* FIELD: which wave arena           */
    bool          is_sensor         = false;
    int32_t       sensor_group_id   = -1;
    int32_t       n_bands           = 0;
    float         amp_re[RAY_RECORD_MAX_BANDS] = {};
    float         amp_im[RAY_RECORD_MAX_BANDS] = {};
    uint8_t       color_flag        = 0;   /* propagated from submitting RayIntent */
    float         sensor_origin_y   = 0.f; /* camera-stream launch site on sensor */
    float         sensor_origin_z   = 0.f;
};

/* T2's authenticated authored-Studio crossing off ramp. One record retains
 * the exact frequency set used for classification, including a continuous
 * sample's resolved frequency. A nonzero status is a visible refusal; T3
 * still receives the refined hit. This is an in-process record layout, not
 * the network envelope owned by the Nodus graph. */
struct RayTransitionRecordV1 {
    uint32_t version = 1;
    int32_t status = 0;
    uint64_t tag = 0;
    uint32_t subpath_id = 0;
    uint16_t vertex_index = 0;
    uint8_t stream = 0;
    uint8_t spectral_resolved = 0;
    int32_t src_id = 0;
    int32_t bounce = 0;
    int32_t triangle_id = -1;
    int32_t region_id = -1;
    int32_t before_base_material = -1;
    int32_t after_base_material = -1;
    uint32_t transition_flags = 0;
    uint32_t lane_count = 0;
    uint32_t active_lane = 0;
    double launch_time_s = 0.0;
    double path_length_m = 0.0;
    double margin_m = 0.0; /* one longest vacuum wavelength; frame contract scales it */
    double crossing_point[3] = {};
    double incoming_direction[3] = {};
    double outward_normal[3] = {};
    double frequency_hz[RAY_RECORD_MAX_BANDS] = {};
    double before_n_real[RAY_RECORD_MAX_BANDS] = {};
    double before_n_imag[RAY_RECORD_MAX_BANDS] = {};
    double after_n_real[RAY_RECORD_MAX_BANDS] = {};
    double after_n_imag[RAY_RECORD_MAX_BANDS] = {};
    double amp_re[RAY_RECORD_MAX_BANDS] = {};
    double amp_im[RAY_RECORD_MAX_BANDS] = {};
};
static_assert(std::is_standard_layout_v<RayTransitionRecordV1>);
static_assert(std::is_trivially_copyable_v<RayTransitionRecordV1>);

/* Noninteracting calibration shell observation. T1 samples its ordinary
 * propagation law at the crossing without splitting or redirecting the ray.
 * Complex amplitudes remain float64; RayRecord's display floats are not a
 * sufficient phase/energy archive for spectral transform fitting. */
struct RayBoundarySampleV1 {
    uint32_t version = 1;
    uint32_t n_bands = 0;
    uint64_t tag = 0;
    uint64_t path_id = 0;
    uint64_t parent_path_id = 0;
    int32_t src_id = 0;
    int32_t bounce = 0;
    int32_t orientation = 0; /* -1 ingress, +1 egress */
    int32_t segment_medium_mat_idx = -2;
    double point_m[3] = {};
    double direction[3] = {};
    double normal[3] = {};
    double path_len_m = 0.;
    double frequency_hz[RAY_RECORD_MAX_BANDS] = {};
    double frequency_pdf_hz = 0.;
    double amp_re[RAY_RECORD_MAX_BANDS] = {};
    double amp_im[RAY_RECORD_MAX_BANDS] = {};
};
static_assert(std::is_standard_layout_v<RayBoundarySampleV1>);
static_assert(std::is_trivially_copyable_v<RayBoundarySampleV1>);

/* ─── Thread-safe pipeline queue ────────────────────────────────────────── */

template<typename T>
class PipelineQueue {
public:
    struct TransactionSnapshot {
        std::deque<T> items;
        bool done = false;
        int high_priority_count = 0;
    };

    bool push(T item) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (done_) return false;
            q_.push_back(std::move(item));
        }
        cv_.notify_one();
        return true;
    }

    bool push_front(T item) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (done_) return false;
            q_.push_front(std::move(item));
            ++n_high_priority_;
        }
        cv_.notify_one();
        return true;
    }

    void push_many(std::vector<T>& items) {
        if (items.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (done_) {
                items.clear();
                return;
            }
            for (T& item : items)
                q_.push_back(std::move(item));
        }
        cv_.notify_one();
        items.clear();
    }

    template<typename KeyFn>
    void push_many_priority(std::vector<T>& items, KeyFn key_fn, float front_threshold = 1.0f) {
        if (items.empty()) return;
        std::vector<T> high;
        std::vector<T> normal;
        high.reserve(items.size());
        normal.reserve(items.size());
        for (T& item : items) {
            if (key_fn(item) > front_threshold)
                high.push_back(std::move(item));
            else
                normal.push_back(std::move(item));
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (done_) {
                items.clear();
                return;
            }
            for (auto it = high.rbegin(); it != high.rend(); ++it)
                q_.push_front(std::move(*it));
            for (T& item : normal)
                q_.push_back(std::move(item));
        }
        cv_.notify_one();
        items.clear();
    }

    /* Bounded push: a write on a bounded KPN channel.  Blocks until the queue
     * holds fewer than max_size items, woken by the reader that made room (every
     * removal signals waiting writers; no polling), and returns false once the
     * queue is done.  max_size <= 0 is an unbounded push. */
    bool push_bounded(T item, int max_size) {
        if (max_size <= 0) return push(std::move(item));
        {
            std::unique_lock<std::mutex> lk(mu_);
            ++writers_waiting_;
            space_cv_.wait(lk, [&]{ return done_ || (int)q_.size() < max_size; });
            --writers_waiting_;
            if (done_) return false;
            q_.push_back(std::move(item));
        }
        cv_.notify_one();
        return true;
    }

    /* push_many on a bounded channel: waits as push_bounded does until the queue
     * holds fewer than max_size items, then appends the whole batch (the queue
     * exceeds max_size by at most one batch per writer).  Once the queue is
     * done the batch is cleared, as push_many does, and false is returned.
     * max_size <= 0: push_many. */
    bool push_many_bounded(std::vector<T>& items, int max_size) {
        if (items.empty()) return true;
        if (max_size <= 0) { push_many(items); return true; }
        {
            std::unique_lock<std::mutex> lk(mu_);
            ++writers_waiting_;
            space_cv_.wait(lk, [&]{ return done_ || (int)q_.size() < max_size; });
            --writers_waiting_;
            if (done_) { items.clear(); return false; }
            for (T& item : items)
                q_.push_back(std::move(item));
        }
        cv_.notify_one();
        items.clear();
        return true;
    }

    /* Blocking pop.  Brief spin before sleeping — reduces CV overhead on hot queues.
     * Spin count kept small (8) to avoid mutex thrashing when the queue is idle.
     * 512 iterations with a lock/yield per iter caused max-CPU on multi-threaded paths. */
    bool pop(T& out) {
        RoomOnExit room(*this);
        for (int s = 0; s < 8; ++s) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return false;
                if (!q_.empty()) { out = std::move(q_.front()); q_.pop_front(); return true; }
            }
            std::this_thread::yield();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]{ return !q_.empty() || done_; });
        if (done_ || q_.empty()) return false;
        out = std::move(q_.front()); q_.pop_front(); return true;
    }

    /* Blocking batch pop — waits for ≥1 item, takes up to max_n.
     * Appends to out.  Returns count taken; 0 means done+empty. */
    int pop_batch(std::vector<T>& out, int max_n) {
        RoomOnExit room(*this);
        for (int s = 0; s < 8; ++s) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return 0;
                if (!q_.empty()) {
                    int n = std::min(max_n, (int)q_.size());
                    for (int i = 0; i < n; ++i) { out.push_back(std::move(q_.front())); q_.pop_front(); }
                    return n;
                }
            }
            std::this_thread::yield();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]{ return !q_.empty() || done_; });
        if (done_ || q_.empty()) return 0;
        int n = std::min(max_n, (int)q_.size());
        for (int i = 0; i < n; ++i) { out.push_back(std::move(q_.front())); q_.pop_front(); }
        return n;
    }

    /* Timed batch pop — same as pop_batch but returns -1 on timeout instead
     * of blocking indefinitely.  The caller can service side-channel work
     * (e.g. a T5 GPU job) and then loop back.  Returns 0 only when done.  */
    int pop_batch_timed(std::vector<T>& out, int max_n,
                        int timeout_ms = 5) {
        RoomOnExit room(*this);
        for (int s = 0; s < 8; ++s) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return 0;
                if (!q_.empty()) {
                    int n = std::min(max_n, (int)q_.size());
                    for (int i = 0; i < n; ++i) { out.push_back(std::move(q_.front())); q_.pop_front(); }
                    return n;
                }
            }
            std::this_thread::yield();
        }
        std::unique_lock<std::mutex> lk(mu_);
        const bool fired = cv_.wait_for(
            lk, std::chrono::milliseconds(timeout_ms),
            [this]{ return !q_.empty() || done_; });
        if (done_ && q_.empty()) return 0;
        if (!fired || q_.empty()) return -1;   /* timeout — nothing yet */
        int n = std::min(max_n, (int)q_.size());
        for (int i = 0; i < n; ++i) { out.push_back(std::move(q_.front())); q_.pop_front(); }
        return n;
    }

    template<typename KeyFn>
    int pop_batch_exclusive_priority(std::vector<T>& out, int max_n, KeyFn key_fn,
                                     float threshold = 1.0f) {
        RoomOnExit room(*this);
        if (max_n <= 0) return 0;
        for (int s = 0; s < 8; ++s) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return 0;
                if (!q_.empty()) goto take;
            }
            std::this_thread::yield();
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this]{ return !q_.empty() || done_; });
            if (done_ || q_.empty()) return 0;
        }
    take:
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (done_) return 0;
            /* Skip O(n) scan when no push_front items exist in queue. */
            const bool has_hi = n_high_priority_ > 0;
            int n = 0;
            if (has_hi) {
                for (auto it = q_.begin(); it != q_.end() && n < max_n; ) {
                    if (key_fn(*it) > threshold) {
                        out.push_back(std::move(*it));
                        it = q_.erase(it);
                        --n_high_priority_;
                        ++n;
                    } else {
                        ++it;
                    }
                }
            } else {
                n = std::min(max_n, (int)q_.size());
                for (int i = 0; i < n; ++i) {
                    out.push_back(std::move(q_.front()));
                    q_.pop_front();
                }
            }
            return n;
        }
    }

    template<typename KeyFn>
    int pop_batch_exclusive_priority_timed(std::vector<T>& out, int max_n, KeyFn key_fn,
                                           int timeout_ms = 5, float threshold = 1.0f) {
        RoomOnExit room(*this);
        if (max_n <= 0) return 0;
        for (int s = 0; s < 8; ++s) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return 0;
                if (!q_.empty()) goto take;
            }
            std::this_thread::yield();
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            const bool fired = cv_.wait_for(
                lk, std::chrono::milliseconds(timeout_ms),
                [this]{ return !q_.empty() || done_; });
            if (done_ && q_.empty()) return 0;
            if (!fired || q_.empty()) return -1;
        }
    take:
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (done_ && q_.empty()) return 0;
            if (q_.empty()) return -1;
            /* Skip O(n) scan when no push_front items exist in queue. */
            const bool has_hi = n_high_priority_ > 0;
            int n = 0;
            if (has_hi) {
                for (auto it = q_.begin(); it != q_.end() && n < max_n; ) {
                    if (key_fn(*it) > threshold) {
                        out.push_back(std::move(*it));
                        it = q_.erase(it);
                        --n_high_priority_;
                        ++n;
                    } else {
                        ++it;
                    }
                }
            } else {
                n = std::min(max_n, (int)q_.size());
                for (int i = 0; i < n; ++i) {
                    out.push_back(std::move(q_.front()));
                    q_.pop_front();
                }
            }
            return n;
        }
    }

    /* Non-blocking drain — takes up to max_n items immediately.
     * Appends to out.  Returns count taken (0 if empty). */
    int drain(std::vector<T>& out, int max_n) {
        RoomOnExit room(*this);
        std::lock_guard<std::mutex> lk(mu_);
        int n = std::min(max_n, (int)q_.size());
        for (int i = 0; i < n; ++i) { out.push_back(std::move(q_.front())); q_.pop_front(); }
        return n;
    }

    template<typename KeyFn>
    int drain_exclusive_priority(std::vector<T>& out, int max_n, KeyFn key_fn,
                                 float threshold = 1.0f) {
        RoomOnExit room(*this);
        std::lock_guard<std::mutex> lk(mu_);
        if (max_n <= 0 || q_.empty()) return 0;
        const bool has_hi = n_high_priority_ > 0;
        int n = 0;
        if (has_hi) {
            for (auto it = q_.begin(); it != q_.end() && n < max_n; ) {
                if (key_fn(*it) > threshold) {
                    out.push_back(std::move(*it));
                    it = q_.erase(it);
                    --n_high_priority_;
                    ++n;
                } else {
                    ++it;
                }
            }
        } else {
            n = std::min(max_n, (int)q_.size());
            for (int i = 0; i < n; ++i) {
                out.push_back(std::move(q_.front()));
                q_.pop_front();
            }
        }
        return n;
    }

    /* Shuffled batch pop: waits for ≥1 item, then picks a random contiguous
     * window of up to max_n elements anywhere in the queue.
     * shuffle_frac in [0,1]: 0 = pure FIFO (falls through to pop_batch),
     * 1 = window start uniformly random over whole queue.
     * Returns count taken; 0 means done+empty. */
    int pop_batch_shuffled(std::vector<T>& out, int max_n, float shuffle_frac,
                           std::mt19937& rng) {
        RoomOnExit room(*this);
        if (shuffle_frac <= 0.0f)
            return pop_batch(out, max_n);

        /* Spin-wait then CV-wait for at least one item (same as pop_batch). */
        for (int s = 0; s < 8; ++s) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return 0;
                if (!q_.empty()) goto take;
            }
            std::this_thread::yield();
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this]{ return !q_.empty() || done_; });
            if (done_ || q_.empty()) return 0;
        }
    take:
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (done_) return 0;
            int sz = (int)q_.size();
            if (sz == 0) return 0;
            int n      = std::min(max_n, sz);
            /* Slide the window start by a random fraction of the slack. */
            int slack  = sz - n;
            int offset = 0;
            if (slack > 0 && shuffle_frac > 0.0f) {
                int max_off = (int)std::ceil(slack * shuffle_frac);
                max_off = std::max(1, std::min(slack, max_off));
                offset  = (int)(std::uniform_int_distribution<int>(0, max_off - 1)(rng));
            }
            /* Move window to front by rotating offset items to the back, take
             * n items, then rotate the remainder back to preserve order. */
            for (int i = 0; i < offset; ++i) {
                q_.push_back(std::move(q_.front())); q_.pop_front();
            }
            for (int i = 0; i < n; ++i) {
                out.push_back(std::move(q_.front())); q_.pop_front();
            }
            /* Undo the rotation so the items we skipped stay at the front. */
            for (int i = 0; i < offset; ++i) {
                q_.push_front(std::move(q_.back())); q_.pop_back();
            }
            return n;
        }
    }

    /* Priority-biased batch pop: grabs up to max_n*oversample items, sorts by
     * key_fn(item) descending outside the lock, emits the top max_n to out,
     * and returns any remainder to the front of the queue in priority order.
     * Higher-priority intents are therefore processed before lower-priority
     * ones even within an otherwise-FIFO queue.
     * Returns count emitted; 0 means done+empty. */
    template<typename KeyFn>
    int pop_batch_priority(std::vector<T>& out, int max_n, KeyFn key_fn,
                           int oversample = 4) {
        RoomOnExit room(*this);
        if (max_n <= 0) return 0;
        for (int s = 0; s < 8; ++s) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return 0;
                if (!q_.empty()) goto priority_take;
            }
            std::this_thread::yield();
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this]{ return !q_.empty() || done_; });
            if (done_ || q_.empty()) return 0;
        }
    priority_take:
        {
            std::vector<T> grabbed;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return 0;
                int sz   = (int)q_.size();
                if (sz == 0) return 0;
                int grab = std::min(max_n * oversample, sz);
                grabbed.reserve(grab);
                for (int i = 0; i < grab; ++i) {
                    grabbed.push_back(std::move(q_.front())); q_.pop_front();
                }
            }
            std::sort(grabbed.begin(), grabbed.end(),
                      [&](const T& a, const T& b){ return key_fn(a) > key_fn(b); });
            int take = std::min(max_n, (int)grabbed.size());
            for (int i = 0; i < take; ++i)
                out.push_back(std::move(grabbed[i]));
            if (take < (int)grabbed.size()) {
                std::lock_guard<std::mutex> lk(mu_);
                if (done_) return take;
                for (int i = (int)grabbed.size() - 1; i >= take; --i)
                    q_.push_front(std::move(grabbed[i]));
                cv_.notify_one();
            }
            return take;
        }
    }

    int size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return (int)q_.size();
    }

    bool is_done() const {
        std::lock_guard<std::mutex> lk(mu_);
        return done_;
    }

    /* Exact queue checkpoint for a scheduler-held quiescent frontier.
     * Copying is non-destructive: readers and writers see no cursor change.
     * Restore keeps the checkpoint reusable and atomically swaps a fully
     * copied replacement under the queue lock. The owning process coordinator
     * must ensure no worker is concurrently executing an item. */
    TransactionSnapshot copy_transaction_state() const {
        std::lock_guard<std::mutex> lk(mu_);
        return TransactionSnapshot{q_, done_, n_high_priority_};
    }

    void restore_transaction_state(const TransactionSnapshot& snapshot) {
        RoomOnExit room(*this);
        std::deque<T> replacement = snapshot.items;
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.swap(replacement);
            done_ = snapshot.done;
            n_high_priority_ = snapshot.high_priority_count;
        }
        cv_.notify_all();
    }

    void restore_transaction_state(TransactionSnapshot&& snapshot) {
        RoomOnExit room(*this);
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.swap(snapshot.items);
            done_ = snapshot.done;
            n_high_priority_ = snapshot.high_priority_count;
        }
        cv_.notify_all();
    }

    /* Signal that no new items will be pushed.  Unblocks blocked pops/pop_batch
     * calls so workers can drain and exit.  Does NOT clear the queue: items
     * pushed before set_done() remain available for drain() callers.  This is
     * intentional — clearing accumulated data as a side-effect of signalling
     * shutdown discards in-flight records (e.g. BDPT PDFs) before consumers
     * (e.g. T5) have had a chance to read them. */
    void set_done() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_ = true;
            /* DO NOT clear q_ here — see comment above. */
        }
        cv_.notify_all();
        space_cv_.notify_all();   /* bounded writers return false */
    }

private:
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::deque<T>           q_;
    bool                    done_ = false;
    int                     n_high_priority_ = 0;  /* items pushed via push_front */
    /* Bounded writers wait on space_cv_; a removal wakes them once it has
     * released the lock (the count is changed under mu_, so no wake is lost). */
    std::condition_variable space_cv_;
    std::atomic<int>        writers_waiting_{0};
    struct RoomOnExit {
        PipelineQueue& q;
        explicit RoomOnExit(PipelineQueue& owner) : q(owner) {}
        ~RoomOnExit() {
            if (q.writers_waiting_.load(std::memory_order_acquire) > 0)
                q.space_cv_.notify_all();
        }
    };
};

/* ─── Wave solver arena ─────────────────────────────────────────────────── */

struct WaveFieldLink {
    int destination = -1;
    int coordinate_map = -1;
    std::array<float, 32 * 4> jones_re = {};
    std::array<float, 32 * 4> jones_im = {};
};

struct WaveArena {
    int              id      = -1;
    int              context_id = -1;
    int              next_forward = -1;
    int              next_backward = -1;
    int              next_forward_coordinate_map = -1;
    int              next_backward_coordinate_map = -1;
    std::array<float, 32 * 4> next_forward_jones_re = {};
    std::array<float, 32 * 4> next_forward_jones_im = {};
    std::array<float, 32 * 4> next_backward_jones_re = {};
    std::array<float, 32 * 4> next_backward_jones_im = {};
    /* Cold-allocated branch products. The singular fields above retain the
     * linear-chain fast path and ABI telemetry; hot T4 dispatch never grows
     * either vector. */
    std::vector<WaveFieldLink> forward_links;
    std::vector<WaveFieldLink> backward_links;
    bool             graph_component_has_branching = false;
    uint64_t         linked_transfers = 0;
    uint64_t         linked_generation = 0;
    int              linked_terminal_arena = -1;
    Eigen::Vector3d  center;
    double           radius  = 0.0;
    double           radius_sq = 0.0;
    /* Oriented plane-to-plane wave patch. radius is the transverse half
     * extent; half_depth is derived exactly from nz*dz so routing geometry
     * and numerical propagation can never describe different distances. */
    double           half_depth = 0.0;
    double           n_real  = 1.0;
    double           speed_m_s = 299792458.0;
    Eigen::Vector3d  axis_z;
    Eigen::Vector3d  axis_x, axis_y;
    int              nx = 0, ny = 0;
    int              fft_nx = 0, fft_ny = 0;
    int              pad_x = 0, pad_y = 0;
    int              nz = 0;
    double           dx = 0.0;
    double           dz = 0.0;
    int              n_bands = 0;
    /* Total lane planes allocated per field (multiple of n_bands; >= n_bands;
     * <= 32). Lanes are grouped into n_bands-wide per-ray slices so one march
     * advances a whole cohort of independent rays in one batched FFT pass. */
    int              cohort_lanes = 0;
    /* Lanes carrying live field data for the current march (set by seeding
     * and propagated by arena-to-arena transfer). Slices beyond this hold
     * zeros and are skipped by material/border/measure accounting. */
    int              active_lanes = 0;
    /* Per-lane-slice z-step progress (index by lane0/n_bands, i.e. one entry
     * per cohort ray-slice, not per raw lane). -1 = slot empty/inactive.
     * Lets a slice reach nz and retire independently of every other slice's
     * progress, so a freed slot can be re-seeded with a newly queued ray
     * without waiting for slower slices in the same cohort to finish their
     * own march. Populated and consumed by the per-tick march path; unused
     * (left at -1) by the legacy whole-cohort wave_arena_march() path. */
    std::array<int, 32> lane_step = []{
        std::array<int, 32> a{}; a.fill(-1); return a;
    }();
    int              band_specialization = -1;
    wave_t4::SpectralMode spectral_mode = wave_t4::SpectralMode::FixedBands;
    wave_t4::BackendKind backend = wave_t4::BackendKind::AngularSpectrum;
    std::array<wave_t4::SpectralLane, 32> spectral_lanes = {};
    wave_t4::BoundaryConfig boundary;
    wave_t4::ApertureMaterial aperture_material;
    bool             has_aperture_material = false;
    double           aperture_center_z_m = 0.0;
    /* A patch painted on the edge of a larger aperture (payload version 2 with
     * the aperture centre away from the patch): its exit follows the geometric
     * theory of diffraction instead of the representative mean ray. */
    bool             aperture_painted = false;
    /* The obstacle as the scene's own triangles (the payload's SOLD trailer): chords
     * measured once at build, the material's law applied per band in the march. A
     * painted solid patch exits by Keller with the solid's silhouette as its shadow. */
    wave_t4::SolidObstacle solid_obstacle;
    bool             has_solid_obstacle = false;
    bool             solid_painted = false;
    /* Coherent reception (WaveReceptionContract; the payload's RCPT trailer).
     * PerRay keeps one march and one representative exit per ray. Coherence-
     * Classes pools every ray whose source declares a coherence identity (a
     * source-mode binding) until its epoch closes; rays of one class (coherence
     * id, direction, spectral identity, BDPT family) are summed as one field,
     * solved once, and leave as rays drawn from that field: the geometric part
     * along each ray's own line, the rest from the class's angular spectrum, as
     * many as the declared budget asks, not one per arrival. Rays without a
     * declared coherence identity are one-ray classes and keep the PerRay path.
     * Pending rays stay in flight; pending storage is cold-reserved. */
    int              reception_policy = 0;   /* 0 PerRay, 1 CoherenceClasses */
    double           reception_exit_rays_per_contribution = 1.0;
    int              reception_max_exit_rays = 4096;
    int              reception_capacity = 0;
    uint64_t         reception_epoch = 0;
    std::vector<WaveIntent> reception_pending;
    /* Coherent join (the payload's JOIN trailer): painted patches of one obstacle
     * that share join_id close together at the quiescent frontier and leave as one
     * field. Each member deposits its neighbours' samples near its window (a halo,
     * into its padding as well), so its march sees the light beside it; the join
     * lays every member's exit field on one plane in the join frame (join_center,
     * join_frame_x about axis_z), fills the opening around them with the plain
     * rays' field (every ray of the join deposited on that plane and carried across
     * the slab, at most join_reach_m from the windows), and draws the diffracted rays
     * from that plane's far field. join_opening: this arena is the join's opening,
     * not a patch: it holds the rays that cross the open part of the obstacle outside
     * every patch, is never marched, and its rays leave straight with the members'
     * geometric rays, all dimmed by the one share the diffracted rays took. */
    int              join_id = -1;
    double           join_reach_m = 0.0;
    Eigen::Vector3d  join_center = Eigen::Vector3d::Zero();
    Eigen::Vector3d  join_frame_x = Eigen::Vector3d::UnitX();
    bool             join_opening = false;
    struct ReceptionLedger {
        uint64_t epochs = 0;
        uint64_t classes = 0;
        uint64_t contributions = 0;
        uint64_t capacity_closures = 0;
        uint64_t geometric_rays = 0;
        uint64_t diffracted_rays = 0;
        uint64_t failed_marches = 0;
        uint64_t refused_linked = 0;      /* linked arenas keep PerRay      */
        double carried_power = 0.0;        /* sum |a|^2 |J|^2 of contributions */
        double reconstructed_power = 0.0;  /* class fields as deposited        */
        double marched_power = 0.0;        /* class fields at the exit plane   */
        double absorbed_power = 0.0;       /* material + border, in the march  */
        double geometric_power = 0.0;      /* carried by geometric exits       */
        double diffracted_power = 0.0;     /* carried by spectrum-drawn exits  */
        double evanescent_power = 0.0;     /* non-propagating spectrum, kept   */
        /* Declared tubes as the class fields deposited them (own samples, not
         * a join's halo): their count, how many a carried tangent map sized
         * (the rest by the free-space law), and their footprints on the window. */
        uint64_t tube_samples = 0;
        uint64_t tube_samples_mapped = 0;
        double tube_area_sum_m2 = 0.0;
        /* Keller exits: the shadow line fitted by projection, one per class lane
         * (m, + = the opening moved inward). A fit at the search's end (thickness
         * plus a wavelength) is counted: the true line may lie beyond it. */
        uint64_t shadow_line_fits = 0;
        uint64_t shadow_line_bracket_hits = 0;
        double shadow_line_offset_sum_m = 0.0;
        double shadow_line_offset_abs_max_m = 0.0;
        /* Transverse momentum, world frame, in units of power x (transverse
         * direction sine): of the marched field E (its propagating spectrum) and
         * of every exit ray (geometric and diffracted). They must agree: the exits
         * stand for E's far field. Their difference is momentum the split lost,
         * e.g. the G-S cross term when G's shadow is not where E's edge is. */
        double marched_transverse_momentum[3] = {0.0, 0.0, 0.0};
        double exit_transverse_momentum[3] = {0.0, 0.0, 0.0};
        /* Coherent join. Each member books its own halo; a join's plane is booked
         * on the member that leads it (the lowest arena id of the class).
         * join_tail_power: the geometric field's far field outside the forward
         * cone, which the diffracted rays carry and the straight rays carried
         * too; join_tail_taken_power: the part taken back from the straight rays
         * (the members' geometric rays and the opening's rays, one share each);
         * join_overcarried_power: the rest, carried twice (straight light the join
         * cannot reach: a join without an opening, or plain rays outside it).
         * join_capacity_overflows: arrivals past capacity, kept (a joined arena
         * closes only with its join). join_opening_rays / join_opening_power: the
         * rays an opening held and their power; join_opening_refused: rays routed
         * to an opening that it could not pool (finished, never marched).
         * join_geometric_excess_power: the held straight rays' geometric power above
         * the plane's geometric field (a member's window field holds its neighbours'
         * light where windows overlap, which the plane counts once); the straight
         * rays then carry the plane's forward cone exactly, and the excess is
         * taken with the tail (join_tail_taken_power = tail + excess). */
        uint64_t joined_classes = 0;
        uint64_t join_planes = 0;
        uint64_t join_halo_contributions = 0;
        uint64_t join_capacity_overflows = 0;
        uint64_t join_opening_rays = 0;
        uint64_t join_opening_refused = 0;
        double join_halo_power = 0.0;
        double join_fill_power = 0.0;
        double join_plane_power = 0.0;
        double join_tail_power = 0.0;
        double join_tail_taken_power = 0.0;
        double join_overcarried_power = 0.0;
        double join_opening_power = 0.0;
        double join_geometric_excess_power = 0.0;
        double join_forward_cone_rad = 0.0;
    } reception_ledger;
    wave_t4::Progress       progress;
    wave_t4::AngularSpectrumPlan angular_plan;
    double           wavelengths_m[32] = {};
    double           fixed_wavelengths_m[32] = {};
    double           n_real_by_lane[32] = {};
    double           n_imag_by_lane[32] = {};
    /* Persistent T4 numerical state buffer. T4 remains pipeline-scheduled:
     * WaveIntent enters the stage, this state is updated in place, and a
     * continuation returns to T1. */
    std::vector<float> state_block;
    std::array<size_t, wave_t4::kFieldCount> re_offsets = {};
    std::array<size_t, wave_t4::kFieldCount> im_offsets = {};
    std::array<unsigned char, wave_t4::kFieldCount> field_active = {};
    struct BoundaryTelemetry {
        uint64_t generation = 0;
        int state_lane = -1;
        int direction = 0;
        Eigen::Vector3d entry_world = Eigen::Vector3d::Zero();
        Eigen::Vector3d exit_world = Eigen::Vector3d::Zero();
        Eigen::Vector3d entry_local = Eigen::Vector3d::Zero();
        Eigen::Vector3d exit_local = Eigen::Vector3d::Zero();
        Eigen::Vector3d entry_direction = Eigen::Vector3d::Zero();
        Eigen::Vector3d exit_direction = Eigen::Vector3d::Zero();
        double input_ray_power = 0.0;
        double seeded_field_power = 0.0;
        double propagated_field_power = 0.0;
        double output_ray_power = 0.0;
        int linked_from_arena = -1;
        int linked_to_arena = -1;
    } boundary_telemetry;
    size_t plane_size = 0;
    float* field_re(wave_t4::Direction direction,
                    wave_t4::TransverseComponent component) noexcept {
        return state_block.data()
             + re_offsets[static_cast<size_t>(
                 wave_t4::field_index(direction, component))];
    }
    float* field_im(wave_t4::Direction direction,
                    wave_t4::TransverseComponent component) noexcept {
        return state_block.data()
             + im_offsets[static_cast<size_t>(
                 wave_t4::field_index(direction, component))];
    }
    const float* field_re(wave_t4::Direction direction,
                          wave_t4::TransverseComponent component) const noexcept {
        return state_block.data()
             + re_offsets[static_cast<size_t>(
                 wave_t4::field_index(direction, component))];
    }
    const float* field_im(wave_t4::Direction direction,
                          wave_t4::TransverseComponent component) const noexcept {
        return state_block.data()
             + im_offsets[static_cast<size_t>(
                 wave_t4::field_index(direction, component))];
    }
    /* Lock-free single-owner claim word (0 = unowned). One CAS claims the
     * arena's whole linked component; workers that lose the race requeue
     * their wave intents and move on to other work instead of blocking (KPN
     * node semantics -- the work stays queued until the owner releases).
     * Cold readers (snapshots, checkpoints, display taps) spin-yield, which
     * is no longer than they previously blocked on the mutex this replaces. */
    mutable std::atomic<uint32_t> claim{0};
};

/* ── T5 GPU connection pass types ────────────────────────────────────────── */
static constexpr int T5_LGV_STRIDE    = 57;  /* light vertex, floats (must match shader) */
static constexpr int T5_CGV_STRIDE    = 72;  /* camera vertex, floats (must match shader) */
static constexpr int T5_TILE_C        = 16;  /* WG X dim: camera verts per tile          */
static constexpr int T5_TILE_L        = 16;  /* WG Y dim: light verts per tile            */
static constexpr int T5_MAX_GPU_BANDS = 32;  /* per-band betas packed into GPU vert buffers */
static constexpr int LGV_BAND_BASE    = 16;  /* first per-band beta field in LGV (field index) */
static constexpr int CGV_BAND_BASE    = 22;  /* first per-band beta field in CGV (field index) */

/* ── LGV named field offsets (stride 40) ────────────────────────────────── *
 * [0..2]   pos xyz                                                           *
 * [3..5]   normal xyz                                                        *
 * [6]      intBitsToFloat(tri_id) for endpoint visibility skip               *
 * [7]      flags (MAT_FLAG_*, bit-cast uint)                                 *
 * [8]      subpath_id (bit-cast uint)                                        *
 * [9]      vertex_index | (stream<<16)  (bit-cast uint)                      *
 * [10]     beta_lum  (sum of per-band |beta|, scalar throughput fallback)    *
 * [11]     pdf_fwd  (BdptVertexRecord::pdf_fwd, raw)                         *
 * [12]     pdf_rev  (BdptVertexRecord::pdf_rev, raw)                         *
 * [13]     BdptPdfRecord::flags  (BDPT_PDF_FLAG_*, bit-cast uint)            *
 * [14]     optical_block  (non-zero = absorb/TIR/clip; bit-cast uint)        *
 * [15]     prefix_pdf  (cumulative subpath forward-PDF up to this vertex)    *
 * [16..47] per-band beta magnitudes [band 0..31]  (LGV_BAND_BASE)           *
 * [48..50] dir_in xyz  (incident direction at this vertex)                   *
 * [51]     diffuse_p  (mat_cache_diffusion result)                           *
 * [52]     ggx_alpha  (surf_cache_ggx_alpha result)                          *
 * [53]     optical_jacobian  (phase-space jacobian product from optical LUT) *
 * [54]     edge_fwd_area  (area-domain fwd PDF: this vertex → next in path)  *
 * [55]     edge_bwd_area  (area-domain bwd PDF: next vertex → this in path)  */
static constexpr int LGV_DIR_IN_X       = 48;
static constexpr int LGV_DIFFUSE_P      = 51;
static constexpr int LGV_GGX_ALPHA      = 52;
static constexpr int LGV_OPT_JACOBIAN   = 53;
static constexpr int LGV_EDGE_FWD_AREA  = 54;
static constexpr int LGV_EDGE_BWD_AREA  = 55;

/* ── CGV named field offsets (stride 56) ────────────────────────────────── *
 * [0..2]   pos xyz                                                           *
 * [3..5]   normal xyz                                                        *
 * [6]      intBitsToFloat(tri_id) for endpoint visibility skip               *
 * [7]      flags (MAT_FLAG_*, bit-cast uint)                                 *
 * [8]      subpath_id (bit-cast uint)                                        *
 * [9]      vertex_index (bit-cast uint)                                      *
 * [10]     spectral_beta_r  (display-weighted, band_to_display_rgb sum)      *
 * [11]     spectral_beta_g                                                   *
 * [12]     spectral_beta_b                                                   *
 * [13]     sensor_origin_y                                                   *
 * [14]     sensor_origin_z                                                   *
 * [15]     pdf_fwd  (BdptVertexRecord::pdf_fwd, raw)                         *
 * [16]     pdf_rev  (BdptVertexRecord::pdf_rev, raw)                         *
 * [17]     BdptPdfRecord::flags  (BDPT_PDF_FLAG_*, bit-cast uint)            *
 * [18]     optical_block  (non-zero = absorb/TIR/clip; bit-cast uint)        *
 * [19]     prefix_pdf  (cumulative subpath forward-PDF up to this vertex)    *
 * [20]     mis_denom_sum  (reserved, 0.0)                                    *
 * [21]     tri_mat_idx  (int bits of material index)                         *
 * [22..53] per-band beta magnitudes [band 0..31]  (CGV_BAND_BASE)           *
 * [54..56] dir_in xyz                                                        *
 * [57]     diffuse_p                                                         *
 * [58]     ggx_alpha                                                         *
 * [59]     optical_jacobian                                                  *
 * [60]     edge_fwd_area                                                     *
 * [61]     edge_bwd_area                                                     *
 * [62..71] pad / reserved                                                    */
static constexpr int CGV_DIR_IN_X       = 54;
static constexpr int CGV_DIFFUSE_P      = 57;
static constexpr int CGV_GGX_ALPHA      = 58;
static constexpr int CGV_OPT_JACOBIAN   = 59;
static constexpr int CGV_EDGE_FWD_AREA  = 60;
static constexpr int CGV_EDGE_BWD_AREA  = 61;

/* GPU params block uploaded to binding 3 of t5_full_connect.comp.glsl. */
struct T5GpuParams {
    float    min_geom;         /* geometry-term floor                   */
    float    sensor_half_w;    /* sensor half-width  (Y axis, metres)   */
    float    sensor_half_h;    /* sensor half-height (Z axis, metres)   */
    uint32_t cam_offset;       /* first cam vert index for this cbatch  */
    uint32_t n_light_verts;    /* total light vertices                  */
    uint32_t n_cam_verts;      /* upper bound: cam_offset + cbatch size */
    int32_t  sensor_res;       /* pixel grid side (res×res image)       */
    uint32_t light_batch_size; /* light verts per dispatch (TDR guard)  */
    uint32_t light_offset;     /* first light vert index in this batch  */
    int32_t  n_bands;          /* number of spectral bands (≥1)         */
    int32_t  tile_x0;          /* pixel column of tile left edge        */
    int32_t  tile_y0;          /* pixel row of tile top edge            */
    int32_t  tile_w;           /* tile width  in pixels (0 = full res)  */
    int32_t  tile_h;           /* tile height in pixels (0 = full res)  */
    uint32_t light_sample_stride; /* 0=contiguous; else stratified index stride */
    float    light_sample_weight; /* inverse probability for sampled lights     */
    float    vm_area;          /* pi*r^2 of the VCM merge kernel for THIS pass; —
                                * 0 when no vertex-merging pass will run, which
                                * removes the weld techniques from the T5 MIS
                                * denominator (connection-only estimator).     */
};
static_assert(sizeof(T5GpuParams) == 68, "T5GpuParams layout mismatch");

/* ── Flash light modifier ─────────────────────────────────────────────────
 * Applied per-ray inside submit_emissive_triangles.  All modes use the same
 * interaction target (target_x/y/z/r) as the reference geometry.
 *
 * NONE  : no modification; cosine-hemisphere rays all submitted.
 * SNOOT : conic tube from each emitter point to the exit disk at the target.
 *         Rays that miss the disk are culled (replaces legacy sphere test).
 *         param0 unused; set target_r to control exit-disk radius.
 * GRID  : egg-crate square grid placed at the emitter face.
 *         param0 = cell diameter in mm (default 5).
 *         param1 = grid tube depth in mm (default 25).
 *         Rays that cannot exit their cell's square aperture are culled.
 * SCRIM : translucent attenuating diffuser.
 *         param0 = transmittance in [0,1] (default 0.5).
 *         Rays are accepted with probability = transmittance. */
enum class FlashModifierType : int {
    NONE  = 0,
    SNOOT = 1,
    GRID  = 2,
    SCRIM = 3,
};

/* ─── Pipeline config ───────────────────────────────────────────────────── */

struct RayPipelineConfig {
    /* Radius zero disables the passive native calibration shell. */
    double observation_center_m[3] = {};
    double observation_radius_m = 0.;
    double wave_grid_dx_m   = 2e-6;
    /* T4 cohort lane budget per arena. Fixed-band rays queued for the same
     * arena and direction are seeded side by side into disjoint n_bands-wide
     * lane slices of one shared state block and advanced by ONE batched
     * angular-spectrum march per round, instead of one full march per ray.
     * The buffer holds floor(wave_cohort_lanes / n_bands) rays per round
     * (ABI ceiling: 32 lanes). n_bands (or less) disables cohort growth and
     * restores the historical one-ray state size. Cold-allocated at arena
     * build; never grown in hot dispatch. */
    int    wave_cohort_lanes = 32;
    int    max_children     = 2;
    int    seed             = 42;
    /* A native host drives the five CPU stages individually. No internal
     * stage threads run, and the host must drain output between ticks. */
    bool   external_stage_steps = false;
    /* Pipeline-wide amplitude floor. */
    double min_amplitude    = 1e-6;
    /* Bounded intent queue capacity (0 = unbounded). */
    int    max_intent_queue = 0;
    /* Intent-queue shuffle lever (0 = FIFO, 1 = fully random window). */
    float  intent_queue_shuffle = 0.0f;
    /* Sensor image accumulator: world-space plate geometry.
     * plate_x: sensor X position; plate_half_w/h: rectangular half-extents (Y/Z);
     * pip_res: pixel grid side (res×res); bdpt_eps: Y/Z proximity for BDPT snap in metres. */
    float  sensor_plate_x      = 0.0f;
    float  sensor_plate_half_w = 0.0f;
    float  sensor_plate_half_h = 0.0f;
    int    sensor_pip_res   = 0;      /* 0 = disabled */
    float  sensor_bdpt_eps  = 0.008f;

    /* ── BDPT side-queue caps ─────────────────────────────────────────────
     * When a side queue reaches the cap the incoming record is dropped and
     * the corresponding overflow counter is incremented.  0 = unlimited
     * (not recommended for production — will grow unbounded for any scene).
     *
     * These are STARTING caps, not hard ceilings: when the GPU-resident T5
     * pass observes an overflow (requested high-water > cap) it schedules a
     * cap raise that takes effect at the next BDPT cycle start, so recurring
     * truncation is self-healing.  Growth is bounded by
     * bdpt_record_float_budget below.  NOTE: do not set these huge a priori —
     * the GPU record SSBO is sized cap_v*28 + cap_s*8 + cap_p*12 + cap_o*28
     * floats up front, and base offsets must stay below INT32_MAX floats for
     * shader indexing. */
    int    bdpt_max_vertices = 10000000;  /* BdptVertexRecord cap */
    int    bdpt_max_spectral = 25000000;  /* BdptSpectralWeightRecord cap */
    int    bdpt_max_pdfs     = 10000000;  /* BdptPdfRecord cap */
    int    bdpt_max_optical  = 10000000;  /* BdptOpticalEventRecord cap */
    int    bdpt_max_connections = 10000000; /* BdptConnectionRecord cap; 0 omits diagnostic records */

    /* Total float budget for the GPU BDPT record SSBO (verts+spectral+pdfs+
     * optical sections combined).  Auto-grown caps are rebalanced to fit this
     * budget by demand ratio.  Hard-clamped to INT32_MAX floats regardless
     * (shader int indexing).  1.1e9 floats ≈ 4.4 GiB. */
    uint64_t bdpt_record_float_budget = 1100000000ull;

    /* ── T5 connection ───────────────────────────────────────────────────
     * GPU path: t5_full_connect.comp.glsl — O(N_cam × N_light) brute force.
     * CPU fallback: run_t5_allpairs() via ThreadPool.
     * t5_min_geom: geometry-term floor; pairs below this are skipped. */
    float      t5_min_geom = 1e-8f;

    /* ── Flash modifier ─────────────────────────────────────────────────── */
    FlashModifierType flash_modifier_type   = FlashModifierType::SNOOT;
    float             flash_modifier_param0 = 0.0f;  /* GRID: cell_mm  SCRIM: transmittance */
    float             flash_modifier_param1 = 0.0f;  /* GRID: depth_mm                      */

    /* ── GPU compute dispatch ────────────────────────────────────────────
     * When use_gpu_compute=true a GlPipelineDispatch thread is spawned that
     * competes with the CPU workers on the shared intent/hit/refined queues.
     * Both CPU and GPU workers remain active; adaptive batch sizing and the
     * gpu_fraction stat in StageStats track which operator handles more work.
     *
     * shader_dir: directory containing the four .comp.glsl shader files.
     *   Empty string → searches "csrc/shaders/" relative to cwd.
     *
     * gpu_batch_size_t{1,2,3,4,5}: initial GPU pop batch size per stage.
     *   0 = use the StageStats default (262144). */
    bool        use_gpu_compute    = false;
    bool        force_cpu_t5       = false; /* keep GPU T1-T4 but run host T5 fallback */
    std::string shader_dir;
    int         gpu_batch_size_t1  = 0;
    int         gpu_batch_size_t2  = 0;
    int         gpu_batch_size_t3  = 0;
    int         gpu_batch_size_t4  = 0;
    int         gpu_batch_size_t5  = 0;
    uint32_t    t5_light_batch_size  = 0;  /* 0 = use built-in default (T5_LIGHT_BATCH) */
    uint32_t    t5_cam_batch_size    = 0;  /* 0 = use built-in default (8192)           */
    uint32_t    t5_sensor_tile_size  = 0;  /* 0 = use built-in default (128)            */
    uint64_t    t5_pair_budget       = 200000000ull; /* per-pass connect budget; 0 = drain all scored units this pass */
    bool        t5_profile           = false; /* profile cumulative T5 shader stages      */

    /* Spectral vertex connection and merging (VCM).  This augments BDPT with
     * a physically valid density estimator for paths that contain one or more
     * specular events.  It never makes a delta vertex arbitrarily connectable:
     * photons are merged only after they land on a non-delta receiving surface.
     * The radius is in world metres and follows the progressive photon-mapping
     * update R_k = R_0 sqrt((k + alpha)/(k + 1)). */
    bool  vcm_enabled          = true;
    float vcm_merge_radius_m   = 0.002f;
    float vcm_radius_alpha     = 0.7f;

    /* ── T5 deferred-pair backlog ────────────────────────────────────────
     * When t5_pair_budget defers units, the pass snapshots the un-dispatched
     * (cam-batch × light-batch) units (with their packed vertex buffers) to
     * host memory.  Each subsequent T5 pass spends a slice of its pair budget
     * working the backlog highest-score-first.  The slice grows with how long
     * the backlog has been accumulating:
     *   share = min(t5_backlog_share_max,
     *               t5_backlog_share_base * age_in_passes)
     * so back work takes proportionally more time the longer it has waited. */
    float    t5_backlog_share_base    = 0.15f;
    float    t5_backlog_share_max     = 0.60f;
    /* Retain more deferred snapshots before evicting the lowest-score one: with
     * finer units the per-snapshot byte cost is unchanged but each snapshot holds
     * more (smaller) units, so eviction was discarding high-value deferred work
     * before the backlog could drain it.  8 × ~300 MiB stays within max_bytes. */
    int      t5_backlog_max_snapshots = 8;            /* oldest evicted beyond this */
    uint64_t t5_backlog_max_bytes     = 6ull << 30;   /* host-memory cap for snapshots */

    /* Fraction of work to pin to GPU per stage (0=compete freely, >0=soft target).
     * 0.0 = CPU and GPU compete naturally on the shared queue.
     * 1.0 = route all new intents/hits to the GPU sub-queues; CPU workers idle. */
    float       gpu_fraction_t1    = 0.0f;
    float       gpu_fraction_t2    = 0.0f;
    float       gpu_fraction_t3    = 0.0f;
    float       gpu_fraction_t5    = 0.0f;

    /* Optional legacy CPU field-grid updater for GPU hit segments.  When true
     * the GPU worker reads hit records back to CPU and feeds full segments into
     * accumulate_field_capture_segment.  Off by default: the GPU display path
     * accumulates from GPU hit records without a full CPU field-grid walk. */
    bool        gpu_segment_field_capture = false;

    /* When true (and use_gpu_compute=true) the CPU T1/T2/T3 workers are NOT
     * spawned; the GPU handles all intent→hit→material work exclusively.
     * This eliminates CPU/GPU competition and prevents CPU thrashing when the
     * GPU is capable of processing all work.  T4 wave-solver still runs on GPU
     * when use_gpu_compute=true.  If GPU init or required shader loading fails,
     * this mode fails pipeline creation instead of falling back to CPU. */
    bool        gpu_all_stages = false;

    /* When true, skip per-bounce terminal-record, hit-record, and T5 tile
     * readbacks to CPU.  Enabled for production GPU-resident rendering; the
     * display image goes dark until a GPU-side sensor accumulator is wired
     * (Pass B/C).  Has no effect when use_gpu_compute is false.
     * Settable at runtime via ray_pipeline_set_skip_record_readback(). */
    bool        gpu_skip_record_readback = false;

    /* Diagnostic/scientific capture of fixed-stride Jones state at terminal
     * T4 reductions. Off by default so ordinary wave work pays neither the
     * component reduction nor the output-queue memory cost. */
    bool        capture_wave_exit_states = false;

    /* Bound on the queues the caller drains (output records and captured wave
     * exit states), as KPN channels: a stage writing to a full one blocks until
     * the caller drains it.  Only for a caller that drains while rays are in
     * flight; 0 (the default) keeps them unbounded for callers that drain once
     * the pipeline is idle. */
    int         caller_queue_bound = 0;

    /* Sparse recursive sensor mipmap. Axis parity dispatches one of two
     * hard-unrolled kernels: even=2×2, odd=3×3. Disabled until explicitly
     * configured; legacy fixed-sweep rendering remains unchanged. */
    bool        sensor_mipmap_enabled = false;
    uint32_t    sensor_mipmap_max_nodes = 0;
    uint32_t    sensor_mipmap_max_depth = 0;
    uint32_t    sensor_mipmap_samples_per_epoch = 0;
    uint32_t    sensor_mipmap_subdivision_axis = 3;
    bool        sensor_priority_network_enabled = false;
    std::array<float, SENSOR_PRIORITY_NETWORK_PARAMS>
                sensor_priority_network_params{};
    /* Optional camera/network request for the next scan. This is a separate
     * channel from inferred work value so control intent remains auditable. */
    std::vector<float> sensor_requested_priority_map{};
    uint32_t    sensor_requested_priority_res = 0;
    std::vector<float> sensor_restore_rgb{};
    std::vector<float> sensor_restore_weight{};
    std::vector<uint32_t> sensor_dirty_sites{};
    uint32_t    sensor_restore_res = 0;

    /* Handle to the display GL context (e.g. Pygame's HGLRC on Windows).
     * When non-zero the compute context is created as a share partner of this
     * context so all GL objects (SSBOs, textures) are visible in both.
     * Must be set before the first submit_rays call.  Set via the pybind
     * method set_gl_display_hglrc() on the Python-facing RayTracer object. */
    uint64_t    gl_display_hglrc = 0;
    /* HDC of the Pygame display window.  When non-zero, the hidden compute
     * window copies this DC's pixel format so wglCreateContextAttribsARB
     * finds compatible formats and succeeds even with stricter drivers. */
    uint64_t    gl_display_hdc   = 0;
};

/* ─── Opaque pipeline state (defined in ray_tracer.cpp) ─────────────────── */

struct RayPipelineState;

/* Thin accessors so callers don't need the full RayPipelineState definition. */

/* Number of spectral bands in the associated tracer (0 if none). */
int ray_pipeline_n_bands(const RayPipelineState* ps);

/* Return the latest completed shared UV texture object ID (0 if none is ready). */
uint64_t ray_pipeline_get_uv_pages_tex_id(const RayPipelineState* ps);

/* Return the latest shared GPU field-display volume texture (GL_TEXTURE_3D), or 0. */
uint64_t ray_pipeline_get_field_display_tex_id(const RayPipelineState* ps);
int ray_pipeline_get_field_display_info(const RayPipelineState* ps,
                                        uint64_t* tex_id,
                                        int* nx, int* ny, int* nz,
                                        uint64_t* generation);

/* Latest completed deterministic center-site surface scan texture (RGBA32F).
 * The getter adopts a pending back buffer; the worker never writes the active
 * texture until a later generation has been adopted. */
uint64_t ray_pipeline_get_surface_scan_tex_id(RayPipelineState* ps);
int ray_pipeline_get_surface_scan_info(RayPipelineState* ps,
                                       uint64_t* tex_id,
                                       int* resolution,
                                       uint64_t* generation);

/* Ask the GPU dispatch thread to clear the field-display accumulator. */
void ray_pipeline_request_field_display_clear(RayPipelineState* ps);

/* Enable the optional presentation resolve of persistent T4 state.  Disabled
 * by default so an unobserved wave arena pays no CPU staging or texture-upload
 * cost in the transport hot path. */
void ray_pipeline_set_wave_arena_display_enabled(RayPipelineState* ps,
                                                 bool enabled);

struct WaveArenaSnapshot {
    int arena_id;
    int context_id;
    int next_forward;
    int next_backward;
    int forward_link_count;
    int backward_link_count;
    uint64_t linked_transfers;
    int bands;
    int cohort_lanes;
    int band_specialization;
    int spectral_mode;
    int backend;
    int nx;
    int ny;
    int fft_nx;
    int fft_ny;
    int pad_x;
    int pad_y;
    int field_count;
    uint64_t state_float_count;
    int longitudinal_steps;
    int absorber_cells;
    int aperture_pattern;
    int aperture_element_count;
    double aperture_opening_x_m;
    double aperture_opening_y_m;
    double aperture_thickness_m;
    double aperture_material_n_real;
    double aperture_material_n_imag;
    double transverse_half_extent_m;
    double longitudinal_extent_m;
    double sample_pitch_m;
    double longitudinal_step_m;
    double center_world[3];
    double axis_x_world[3];
    double axis_y_world[3];
    double axis_z_world[3];
    uint64_t generation;
    uint64_t completed_steps;
    double input_power;
    double field_power;
    double border_power;
    double absorbed_power;
    double frequency_hz[32];
    float spectral_pdf[32];
    uint64_t coherence_id[32];
    uint32_t lane_active[32];
    uint32_t field_active[wave_t4::kFieldCount];
    uint64_t boundary_generation;
    int boundary_state_lane;
    int boundary_direction;
    double boundary_entry_world[3];
    double boundary_exit_world[3];
    double boundary_entry_local[3];
    double boundary_exit_local[3];
    double boundary_entry_direction[3];
    double boundary_exit_direction[3];
    double boundary_input_ray_power;
    double boundary_seeded_field_power;
    double boundary_propagated_field_power;
    double boundary_output_ray_power;
    int boundary_linked_from_arena;
    int boundary_linked_to_arena;
    double material_absorbed_power;
    double numerical_border_absorbed_power;
    /* Coherent reception (WaveArena::reception_*). */
    int reception_policy;
    int reception_pending;
    uint64_t reception_epoch;
    WaveArena::ReceptionLedger reception;
};

/* Same-process managed-time checkpoint for mutable T4 wave state.
 *
 * This deliberately does not claim to checkpoint the complete ray pipeline:
 * queues, sensor/BDPT accumulators, and GPU-resident state require separate
 * participants. Creation and restore require an idle CPU-visible pipeline and
 * reject arena topology/configuration drift. The opaque object owns copies of
 * field blocks, active lanes, progress, link telemetry, and boundary telemetry.
 */
struct RayPipelineWaveCheckpoint;
RayPipelineWaveCheckpoint* ray_pipeline_wave_checkpoint_create(
    const RayPipelineState* ps);
int ray_pipeline_wave_checkpoint_restore(
    RayPipelineState* ps, const RayPipelineWaveCheckpoint* checkpoint);
void ray_pipeline_wave_checkpoint_destroy(
    RayPipelineWaveCheckpoint* checkpoint);

/* Same-process checkpoint for every CPU PipelineQueue owned by T1-T5,
 * including output, wave-exit, and BDPT side-data queues. Creation/restore
 * require an idle frontier with no queued/running T5 connection. This does not
 * include sensor/BDPT accumulator vectors or GPU-resident buffers. */
struct RayPipelineQueueCheckpoint;
RayPipelineQueueCheckpoint* ray_pipeline_queue_checkpoint_create(
    const RayPipelineState* ps);
int ray_pipeline_queue_checkpoint_restore(
    RayPipelineState* ps, const RayPipelineQueueCheckpoint* checkpoint);
void ray_pipeline_queue_checkpoint_destroy(
    RayPipelineQueueCheckpoint* checkpoint);

int ray_pipeline_wave_arena_count(const RayPipelineState* ps);
int ray_pipeline_get_wave_arena_snapshot(const RayPipelineState* ps,
                                         int arena_id,
                                         WaveArenaSnapshot* out);

/* Copy one physical (unpadded) complex T4 plane for bounded diagnostics,
 * calibration, and scientific capture. direction: 0=forward, 1=backward;
 * component: 0=S, 1=P.  Pass null output buffers to query dimensions. */
int ray_pipeline_copy_wave_arena_field(const RayPipelineState* ps,
                                       int arena_id,
                                       int direction,
                                       int component,
                                       int band,
                                       float* out_re,
                                       float* out_im,
                                       int capacity,
                                       int* out_nx,
                                       int* out_ny,
                                       uint64_t* out_generation);

/* Latest display-resolved T4 arena texture. This is distinct from the
 * ray-hit complex accumulation volume above. */
int ray_pipeline_get_wave_arena_display_info(const RayPipelineState* ps,
                                             uint64_t* texture_id,
                                             int* width,
                                             int* height,
                                             int* arena_id,
                                             int* band,
                                             int* direction,
                                             uint64_t* generation);

/* Upload per-band RGB weights for the GPU UV blit shader.
 * weights : float array of length n_bands*3 (interleaved r,g,b per band).
 * n_bands : number of bands (clamped to [1, MAX_SPECTRAL_BANDS]).
 * mode    : 0=combined, 1=forward only, 2=sensor only. */
void ray_pipeline_set_uv_blit_weights(RayPipelineState* ps,
                                       const float* weights,
                                       int n_bands,
                                       int mode);

/* Toggle the production readback-skip flag at runtime.
 * Safe to call concurrently; takes effect on the next GPU bounce. */
void ray_pipeline_set_skip_record_readback(RayPipelineState* ps, bool skip);

/* ── Pass E: explicit debug readback taps ──────────────────────────────── *
 * Returns a flat float32 buffer from the last completed GPU batch.        *
 * Blocks until the GPU thread services the request (≤ ~5 ms idle window). *
 * Never call from the normal frame loop.                                  */
std::vector<float> ray_pipeline_debug_read_hits        (RayPipelineState* ps, int max_n);
std::vector<float> ray_pipeline_debug_read_terminals   (RayPipelineState* ps, int max_n);
std::vector<float> ray_pipeline_debug_read_bdpt_vertices(RayPipelineState* ps, int max_n);

/* Debug/validation bridge for the recursive GPU hierarchy. Production frame
 * scheduling will use the resident frontier directly and must not read back. */
bool ray_pipeline_debug_sensor_mip_subdivide(
    RayPipelineState* ps,
    const uint32_t* completed_node_ids,
    int n_completed,
    std::vector<SensorMipNodeGpu>& out_nodes,
    std::array<uint32_t, 8>& out_control);
bool ray_pipeline_debug_sensor_mip_samples(
    RayPipelineState* ps,
    uint32_t node_id,
    uint32_t sample_begin,
    uint32_t sample_count,
    uint32_t seed,
    std::vector<SensorMipSampleLineageGpu>& out_lineage);
bool ray_pipeline_debug_sensor_mip_select(
    RayPipelineState* ps,
    uint32_t top_k,
    uint32_t seed,
    float targeted_fraction,
    std::vector<SensorMipWorkGpu>& out_work);
bool ray_pipeline_debug_sensor_mip_score(
    RayPipelineState* ps,
    const SensorMipPriorityFeaturesGpu* features,
    uint32_t feature_count,
    const std::array<float, 4>& weights,
    std::vector<float>& out_priorities);
bool ray_pipeline_debug_sensor_mip_accumulate(
    RayPipelineState* ps,
    const float* spectra,
    uint32_t sample_count,
    uint32_t n_bands,
    std::vector<float>& out_sum,
    std::vector<float>& out_sum_sq,
    std::vector<float>& out_weight,
    std::vector<uint32_t>& out_sample_count);
bool ray_pipeline_debug_sensor_mip_rollup(
    RayPipelineState* ps,
    std::vector<float>& out_mean,
    std::vector<float>& out_evidence,
    uint32_t& out_n_bands);
bool ray_pipeline_submit_sensor_mip_epoch(
    RayPipelineState* ps,
    uint32_t top_k,
    uint32_t seed,
    uint32_t max_bounces,
    float min_amplitude,
    float exposure_weight,
    float targeted_fraction);
void ray_pipeline_get_sensor_learned_priority_map(
    const RayPipelineState* ps, float* buf, int* out_res);

/* Feed display frame timing back into the GPU producer governor.
 * frame_ms  : most recent interactive frame time.
 * target_ms : desired frame budget, e.g. 16.667 for 60 Hz or 33.333 for 30 Hz.
 * The pipeline responds by shrinking/growing GPU batch sizes and UV update cadence.
 */
void ray_pipeline_report_display_frame_time(RayPipelineState* ps,
                                            double frame_ms,
                                            double target_ms);

/* mat_idx of triangle tri_idx (-1 if ps/st is null or index out of range). */
int ray_pipeline_tri_mat_idx(const RayPipelineState* ps, int tri_idx);

/* Non-blocking drain from Q_refined: pops up to max_n into out.
 * Returns count appended (0 if queue empty). */
int ray_pipeline_drain_refined(RayPipelineState* ps,
                                std::vector<RefinedHit>& out,
                                int max_n);

/* Non-blocking T2 authored-interface transition stream, separate from the
 * transport output and BDPT side records. */
int ray_pipeline_drain_transitions(RayPipelineState* ps,
                                  std::vector<RayTransitionRecordV1>& out,
                                  int max_n);

int ray_pipeline_drain_boundary_samples(RayPipelineState* ps,
                                        std::vector<RayBoundarySampleV1>& out,
                                        int max_n);

/* ── BDPT side-data drains (non-blocking, pop up to max_n each) ─────────────
 * Each function is independent of the others.  Returns count appended (0 if
 * the corresponding queue is empty).  These queues are never affected by
 * ray_pipeline_drain() or drain_records_slim() on the Python side. */
int ray_pipeline_drain_bdpt_vertices(RayPipelineState* ps,
                                      std::vector<BdptVertexRecord>& out,
                                      int max_n);
int ray_pipeline_drain_bdpt_spectral(RayPipelineState* ps,
                                      std::vector<BdptSpectralWeightRecord>& out,
                                      int max_n);
int ray_pipeline_drain_bdpt_pdfs(RayPipelineState* ps,
                                  std::vector<BdptPdfRecord>& out,
                                  int max_n);
int ray_pipeline_drain_bdpt_optical(RayPipelineState* ps,
                                     std::vector<BdptOpticalEventRecord>& out,
                                     int max_n);
int ray_pipeline_drain_bdpt_connections(RayPipelineState* ps,
                                         std::vector<BdptConnectionRecord>& out,
                                         int max_n);

/* Snapshot cumulative overflow counts for BDPT side queues.
 * Any out-pointer may be null.  Counts only increase; never wrap.
 * A non-zero count means records were silently dropped at the cap. */
void ray_pipeline_get_bdpt_overflow(const RayPipelineState* ps,
                                     uint64_t* out_vertices,
                                     uint64_t* out_spectral,
                                     uint64_t* out_pdfs,
                                     uint64_t* out_optical,
                                     uint64_t* out_connections);

/* Run BDPT connection pass with balance-heuristic MIS.
 * Drains Q_bdpt_vertices, Q_bdpt_spectral, Q_bdpt_pdfs and evaluates all
 * valid (sensor-stream vertex, light-stream vertex) strategies accumulated
 * since the last call.  Results accumulate into sensor channel 2.
 * Call once per sensor sweep after ray_pipeline_wait_idle(). */
void ray_pipeline_run_bdpt_connection(RayPipelineState* ps);

/* Declare the light-side estimator family for the current exposure substage.
 * This is a work-dispatch marker, not evidence that transport completed.
 * T5 becomes eligible only after both family markers exist and the native
 * pipeline observes in_flight == 0 for every resulting path generation. */
void ray_pipeline_signal_flash_dispatched(RayPipelineState* ps);

/* Declare the sensor-side importance-query family for the current exposure
 * substage. These probes are computational work, not physical sensor emission.
 * Completion remains governed by the T5 zero-in-flight latch above. */
void ray_pipeline_signal_sensor_dispatched(RayPipelineState* ps);

/* Block until the T5 worker has connected/reduced the declared work families
 * and finished writing ch2 of sensor_accum. Returning from this function is a
 * valid reception/detector-commit boundary for the current BDPT substage. */
bool ray_pipeline_join_t5(RayPipelineState* ps);

/* GPU dispatch health state (safe to call from any thread / Python):
 *   0 = disabled (use_gpu_compute=false)
 *   1 = init failed (GL context creation or shader compile error)
 *   2 = thread spawned, make_current not yet attempted
 *   3 = thread running (make_current succeeded, scene uploaded)
 *   4 = thread failed (make_current failed in worker thread)
 *   5 = thread exited normally (Q_intent exhausted) */
int ray_pipeline_gpu_dispatch_state(const RayPipelineState* ps);

/* Live-update T5 connection-pass configuration. */
void ray_pipeline_set_t5_min_geom(RayPipelineState* ps, float v);
void ray_pipeline_set_t5_light_batch_size(RayPipelineState* ps, uint32_t n);
void ray_pipeline_set_t5_cam_batch_size(RayPipelineState* ps, uint32_t n);
void ray_pipeline_set_t5_sensor_tile_size(RayPipelineState* ps, uint32_t n);
void ray_pipeline_set_t5_pair_budget(RayPipelineState* ps, uint64_t n);
void ray_pipeline_set_t5_backlog_policy(RayPipelineState* ps,
                                        float share_base, float share_max,
                                        int max_snapshots, uint64_t max_bytes);
void ray_pipeline_set_bdpt_record_float_budget(RayPipelineState* ps, uint64_t n_floats);
void ray_pipeline_set_t5_profile(RayPipelineState* ps, bool v);
void ray_pipeline_set_vcm(RayPipelineState* ps, bool enabled,
                          float merge_radius_m, float radius_alpha);
void ray_pipeline_set_max_children(RayPipelineState* ps, int n);
void ray_pipeline_set_force_cpu_t5(RayPipelineState* ps, bool v);

/* Live-update the flash light modifier applied in submit_emissive_triangles. */
void ray_pipeline_set_flash_modifier(RayPipelineState* ps, FlashModifierType type,
                                      float param0, float param1);

/* Submit one native sensor-frame sweep into the same T1->T2->T3 pipeline.
 * pix_offset: first tiled-Morton film/pupil schedule index.
 * max_rays:   cap on schedule entries submitted (0 = from pix_offset onward).
 * aperture_samples: number of deterministic pupil placements interleaved per film bin.
 * aperture_seed: 0 = center if aperture_samples == 1, otherwise schedule base.
 * Film origins are continuous low-discrepancy sub-pixel samples keyed by film
 * bin, aperture stratum, and exposure epoch; bin centres are never ray origins.
 * Returns number of submitted intents. */
int ray_pipeline_submit_sensor_sweep(RayPipelineState* ps,
                                     int max_bounces,
                                     double min_amplitude,
                                     int max_rays,
                                     int pix_offset,
                                     int aperture_samples,
                                     uint64_t aperture_seed,
                                     int shutter_mode,
                                     double shutter_open,
                                     double shutter_center_u,
                                     double shutter_center_v,
                                     double shutter_softness,
                                     double exposure_weight,
                                     std::vector<RayIntent>* sampled_roots = nullptr);

/* Sensor-batching: call begin before multi-pass sensor sweeps on the same
 * flash, end (or frame reset) when done.  begin clears any stash; end clears
 * it again.  Between begin and end, run_bdpt_connection() automatically
 * stashes light records on the first pass and reuses them on subsequent ones. */
void ray_pipeline_begin_sensor_batching(RayPipelineState* ps);
void ray_pipeline_end_sensor_batching(RayPipelineState* ps);

RayPipelineState* ray_pipeline_create(
    RayTracerState*          st,
    const RayPipelineConfig* cfg);

void ray_pipeline_destroy(RayPipelineState* ps);

/* Native board entry for a host-owned pipeline configured for stage steps.
 * Stage is 1 (geometry) through 5 (connection). Positive means work was
 * performed, zero means idle, and a negative value reports an error.
 * Calls on one pipeline are serialized by the owning host. */
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#else
SK_API
#endif
int spectral_ray_stage_tick(void* pipeline, int stage);

/* Non-blocking submit: push intents into the T1 input queue. */
void ray_pipeline_submit(
    RayPipelineState*  ps,
    const RayIntent*   intents,
    int                n_intents);

/* Replace the immutable complex source-mode state used at T4 entry.
 * Configuration is accepted only while no rays are in flight. An empty range
 * clears the block. Bindings are sorted by ray_tag for allocation-free lookup
 * and may share records in the deduplicated modes table. */
int ray_pipeline_set_complex_source_modes(
    RayPipelineState*                 ps,
    const ComplexSourceModeBinding*   bindings,
    int                               n_bindings,
    const complex_optical_operators::PackedSourceModeGpu* modes,
    int                               n_modes,
    const complex_optical_operators::PackedTransverseBasisGpu* bases,
    int                               n_bases,
    const complex_optical_operators::PackedOperatorGpu* operators,
    int                               n_operators);

/* Native forward-light launcher: samples authored emissive triangles inside C++
 * and submits RayIntents directly to the persistent T1 queue.  This avoids the
 * Python path building origin/direction/amplitude arrays for every exposure
 * stage.  Returns the number of intents submitted. */
int ray_pipeline_submit_emissive_triangles(
    RayPipelineState* ps,
    const int*        tri_ids,
    int               n_tris,
    int               rays_per_tri,
    double            exposure_weight,
    double            emitter_amp_gain,
    int               max_bounces,
    double            min_amplitude,
    double            interaction_target_x,
    double            interaction_target_y,
    double            interaction_target_z,
    double            interaction_target_r,
    int               launch_mode,
    double            launch_dir_x,
    double            launch_dir_y,
    double            launch_dir_z,
    double            launch_divergence_rad,
    uint32_t          seed,
    /* launch_mode 2: the emitter's declared polar law about the face normal
     * (RayBundleContract). law_theta[band*law_nodes + k] is the polar angle
     * at quantile k/(law_nodes-1) of the band's angular PDF, law_pdf the PDF
     * per steradian there; law_bands is 1 (one law) or the band count.
     * unique_tags: tag = (tri_id << 32) | j, j the ray's index on its
     * triangle in this call, so source modes can be bound by tag. */
    const double*     law_theta = nullptr,
    const double*     law_pdf = nullptr,
    int               law_nodes = 0,
    int               law_bands = 0,
    bool              unique_tags = false);

/* Non-blocking drain: pop up to max_n records from the output queue.
 * Appends to out.  Returns count appended (0 if output queue is empty). */
int ray_pipeline_drain(
    RayPipelineState*        ps,
    std::vector<RayRecord>&  out,
    int                      max_n);

/* Drain fixed-stride Jones wave-exit side records. These are emitted before
 * the representative continuation re-enters T1 and are joined to that ray by
 * ray_tag plus (subpath_id, vertex_index). */
/* Out: [0] exits whose polarization was stored, [1] entries that resumed it,
 * [2] entries where it was unknown. */
void ray_pipeline_wave_carry_stats(const RayPipelineState* ps, uint64_t out[3]);

int ray_pipeline_drain_wave_exit_states(
    RayPipelineState*                 ps,
    std::vector<WaveExitStateRecord>& out,
    int                               max_n);

/* How many ray paths are currently live inside the pipeline. */
int ray_pipeline_in_flight(const RayPipelineState* ps);

/* Snapshot throughput / batch-size / queue-depth for all four stages. */
void ray_pipeline_get_stats(const RayPipelineState* ps, RayPipelineStats* out);

/* Update the pipeline-wide amplitude floor and rebuild material epsilon flags. */
void ray_pipeline_set_min_amplitude(RayPipelineState* ps, double eps);

/* (Re)scan material reflectances and mark those whose max |refl| < min_amplitude
 * as epsilon-kill materials so T3 can skip child spawning immediately. */
void ray_pipeline_precompute_epsilon_flags(RayPipelineState* ps);

/* Set the intent-queue shuffle lever (0 = FIFO, 1 = fully random window). */
void ray_pipeline_set_shuffle(RayPipelineState* ps, float shuffle_frac);

/* Configure sensor image accumulator.  Call before submitting rays.
 * plate_x: world X of sensor plane; plate_half_w/h: rectangular half-extents (Y/Z);
 * res: pixel grid side (res×res RGB); bdpt_eps: world-space YZ proximity for BDPT snap.
 * Resets the accumulator buffer. */
void ray_pipeline_configure_sensor_image(
    RayPipelineState* ps,
    float plate_x, float plate_half_w, float plate_half_h,
    int   res,
    float bdpt_eps,
    float target_x,
    float target_r,
    float target_y,
    float target_z,
    int   target_mode);

/* Configure the physical pose used by sensor-ray generation and hit projection.
 * right/up are the film-plane local axes; aperture_right/up span the fixed
 * lens aperture. Local sensor_origin_y/z coordinates remain film coordinates. */
void ray_pipeline_configure_sensor_pose(
    RayPipelineState* ps,
    const float sensor_center[3],
    const float sensor_right[3],
    const float sensor_up[3],
    const float aperture_center[3],
    const float aperture_right[3],
    const float aperture_up[3]);

/* Copy current sensor image into caller-owned float32 buffer.
 * buf must hold res*res*3 floats (row-major RGB).
 * Applies log tone-map: log(1 + v*9)/log(10), normalised to [0,1].
 * Sets *out_res to the configured resolution. Thread-safe. */
void ray_pipeline_get_sensor_image(
    const RayPipelineState* ps,
    float* buf,
    int*   out_res);

/* Copy linear sensor RGB. Recursive adaptive exposures are divided by their
 * continuous tent-splat exposure weights; legacy uniform exposures retain
 * their historical raw-sum semantics. No display curve is applied. */
void ray_pipeline_get_sensor_image_linear(
    const RayPipelineState* ps,
    float* buf,
    int*   out_res);

/* Copy the retained pre-normalization RGB sums for audit/checkpoint output. */
void ray_pipeline_get_sensor_image_sum_linear(
    const RayPipelineState* ps,
    float* buf,
    int* out_res);

/* Copy adaptive continuous exposure weights as float32 (res×res), in the same
 * orientation as the linear sensor image. Zero means the bin is unexposed. */
void ray_pipeline_get_sensor_exposure_weight(
    const RayPipelineState* ps,
    float* buf,
    int* out_res);

/* Copy per-bin completed primary film-stratum counts. Orientation matches the
 * linear sensor image. These counts normalize unequal regional exposure. */
void ray_pipeline_get_sensor_epoch_count(
    const RayPipelineState* ps,
    uint32_t* buf,
    int* out_res);

/* Copy the sugar-auxin priority map as a float32 (res×res) array.
 * Values ≥ 1 indicate regions of recent BDPT convergence; 1.0 = baseline.
 * buf must hold res*res floats.  Sets *out_res to the resolution. */
void ray_pipeline_get_priority_map(
    const RayPipelineState* ps,
    float* buf,
    int*   out_res);

/* Snapshot of live BDPT diagnostic stats (lock-free, updated by T3).
 * nearest_dist_m : √(min YZ d²) of any fwd/rev STRIKE pair seen so far, in metres.
 *                  -1 if no pairs have been observed yet.
 * best_collinearity : |cos θ| of best-collinear fwd/rev direction pair [0,1].
 * exact_snaps / near_miss_count : cumulative pixel accumulation counts. */
void ray_pipeline_get_bdpt_stats(
    const RayPipelineState* ps,
    float*    out_nearest_dist_m,
    float*    out_best_collinearity,
    uint64_t* out_exact_snaps,
    uint64_t* out_near_miss_count);

/* Snapshot of the four BDPT latch counters — all lock-free relaxed reads.
 * flash_dispatched: incremented once per trace_forward() call.
 * sensor_dispatched: incremented once per submit_sensor_sweep() call.
 * t5_fired: incremented at the end of each connection pass.
 * connection_running: 1 while a T5 thread is active, 0 otherwise. */
void ray_pipeline_get_bdpt_latch_state(
    const RayPipelineState* ps,
    uint32_t* out_flash_dispatched,
    uint32_t* out_sensor_dispatched,
    uint32_t* out_t5_fired,
    int*      out_connection_running);
