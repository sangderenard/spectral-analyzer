/**
 * wave_t4.h — Stable ownership and specialization contract for optical T4.
 *
 * Production T4 fields are compiled for an exact spectral lane count.  The
 * selected specialization owns only the memory required by that count; an
 * unsupported count is rejected instead of being rounded up to a wider ABI.
 * The production numerical target is the bidirectional two-component vector
 * angular-spectrum engine specified by WAVE_ENGINE_ACTION_PLAN.md. Localized
 * full-Maxwell patches are compiled separately according to
 * MAXWELL_PATCH_CONTEXT.md and enter T4 as scattering artifacts.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace wave_t4 {

inline constexpr std::array<int, 6> kBandCounts = {1, 3, 4, 8, 16, 32};

inline constexpr int specialization_index(int bands) noexcept
{
    for (std::size_t i = 0; i < kBandCounts.size(); ++i)
        if (kBandCounts[i] == bands) return static_cast<int>(i);
    return -1;
}

inline constexpr bool supports_band_count(int bands) noexcept
{
    return specialization_index(bands) >= 0;
}

enum class SpectralMode : int {
    FixedBands = 0,
    ContinuousCohort = 1,
};

/* T4 is an execution/ownership slot, not the name of the current numerical
 * method. Backends can change without changing the packed-state contract. */
enum class BackendKind : int {
    AngularSpectrum = 0,
};

enum class AperturePattern : int {
    None = 0,
    IrisPolygon = 1,
    ShadowMask = 2,
    SlotMask = 3,
    ApertureGrille = 4,
    CircularHole = 5,
};

enum class Direction : int {
    Forward = 0,
    Backward = 1,
};

enum class TransverseComponent : int {
    S = 0,
    P = 1,
};

/* Exact sampled-coordinate transforms used by rigid planar field ports.
 * They cover interfaces whose outgoing transverse basis is an axis-aligned
 * reflection/permutation of the incoming basis. General tilted-plane
 * interpolation is deliberately not hidden behind this ABI. */
enum class RigidFieldMap : int {
    Identity = 0,
    FlipX = 1,
    FlipY = 2,
    FlipXY = 3,
    Transpose = 4,
    TransposeFlipX = 5,
    TransposeFlipY = 6,
    TransposeFlipXY = 7,
};

inline constexpr int kDirectionCount = 2;
inline constexpr int kTransverseComponentCount = 2;
inline constexpr int kFieldCount =
    kDirectionCount * kTransverseComponentCount;

inline constexpr int field_index(Direction direction,
                                 TransverseComponent component) noexcept
{
    return static_cast<int>(direction) * kTransverseComponentCount
         + static_cast<int>(component);
}

struct SpectralLane {
    double frequency_hz = 0.0;
    double wavelength_m = 0.0;
    float pdf = 1.0f;
    std::uint64_t coherence_id = 0u;
    unsigned int active = 0;
};

/* The window's boundary condition, declared by contract (2026-12-04, owner:
 * "a robust system of boundary conditions should be available by contract").
 * Each kind is a physical statement about what lies beyond the window, in
 * physical units, except NumericalSponge, the original unitless sponge kept
 * only for its old callers. Values match the Python WaveBoundaryStyle and the
 * arena payload's BNDY trailer. */
enum class BoundaryKind : int {
    /* Raw FFT wrap: the window tiles the plane. Explicitly authored only. */
    Periodic = 0,
    /* exp(-strength * step_fraction * u^4): no length and no wavelength, so
     * its absorption depends on how many steps a caller takes. */
    NumericalSponge = 1,
    /* padded-absorbing: open space beyond the window, modelled as a graded
     * black coating. Extinction kappa(u) = kappa_max * u^profile_power over
     * absorber_cells, Beer-Lambert per metre: each step multiplies the field
     * by exp(-2 pi kappa |dz| / lambda_vacuum), whatever the step count. */
    GradedAbsorber = 2,
    /* material-wall: a real material (complex index n + i kappa by lane)
     * fills absorber_cells, starting abruptly. Phase relative to the window's
     * medium and Beer-Lambert extinction per metre. T4 marches forward only,
     * so the wall's Fresnel reflection is not simulated; its normal-incidence
     * reflectance is reported with the wall for the ledger. */
    MaterialWall = 3,
};

struct BoundaryConfig {
    int guard_cells = 16;
    int absorber_cells = 12;
    float absorber_strength = 8.0f;
    BoundaryKind kind = BoundaryKind::NumericalSponge;
    int profile_power = 2;
    /* GradedAbsorber: kappa at the outermost cell, by lane. */
    std::array<double, 32> extinction_max{};
    /* MaterialWall: the wall's complex index by lane, and the window medium's
     * real index the wall's phase is taken against. */
    std::array<double, 32> wall_n_real{};
    std::array<double, 32> wall_n_imag{};
    double background_n_real = 1.0;
};

/* Size a GradedAbsorber from its physical contract: a coating at least
 * thickness_m deep (and never fewer than min_cells cells), whose extinction
 * removes attenuation_db of the power of a beam crossing it once at
 * design_angle_rad from the axis, per lane of vacuum wavelength. Returns false
 * for invalid input. 2026-12-04 measurement (n = 256, dx = 0.25 um, 550 nm):
 * a quadratic ramp 12 cells (5 lambda) deep reflects -29 dB of a 60 deg beam at
 * any strength, 48 cells (22 lambda) -80 dB: the depth in wavelengths, not
 * the strength, sets the reflection. */
bool configure_graded_absorber(BoundaryConfig* config,
                               int bands,
                               const double* vacuum_wavelengths_m,
                               double dx,
                               double thickness_m,
                               int min_cells,
                               double attenuation_db,
                               double design_angle_rad) noexcept;

/* Normal-incidence Fresnel power reflectance of a wall n2 + i k2 seen from a
 * medium of real index n1. */
double wall_fresnel_reflectance(double n1, double n2, double k2) noexcept;

struct Progress {
    unsigned long long generation = 0;
    unsigned long long completed_steps = 0;
    double input_power = 0.0;
    double field_power = 0.0;
    double border_power = 0.0;
    double absorbed_power = 0.0;
    double material_absorbed_power = 0.0;
    double numerical_border_absorbed_power = 0.0;
};

/** Fixed-layout live material operator embedded in a wave-arena payload.
 *
 * This describes material occupancy, not an ideal transmission mask. The
 * complex index and finite path length determine phase and attenuation.
 * Repeated patterns share the same ABI as an iris so CRT masks/grilles do not
 * require a second wave implementation.
 */
struct ApertureMaterial {
    AperturePattern pattern = AperturePattern::None;
    int element_count = 0;       /* iris blades; unused by repeated patterns */
    double opening_x_m = 0.0;    /* iris circumradius / hole or slot half-width */
    double opening_y_m = 0.0;    /* hole or slot half-height */
    double pitch_x_m = 0.0;
    double pitch_y_m = 0.0;
    double rotation_rad = 0.0;
    double assembly_radius_m = 0.0;
    double thickness_m = 0.0;
    double background_n_real = 1.0;
    double material_n_real = 1.0;
    double material_n_imag = 0.0;
    /* Centre of the pattern and its assembly in the arena's transverse frame
     * (axis_x, axis_y). Zero for an aperture centred in its arena; non-zero
     * for a patch painted on the edge of a larger aperture, e.g. a lens stop's
     * rim, so the patch holds the true edge of an aperture it does not contain. */
    double center_x_m = 0.0;
    double center_y_m = 0.0;
};

/* Whether the aperture lets light through at (x_m, y_m) in its arena's transverse
 * frame: the same pattern, centre and assembly the material law uses. */
bool aperture_transmits(const ApertureMaterial& material, double x_m, double y_m) noexcept;

struct AngularSpectrumPlan {
    int nx = 0;
    int ny = 0;
    /* Cold-owned implementation state. This remains opaque so the persistent
     * T4 ABI does not acquire an Eigen/fftfree dependency. */
    std::shared_ptr<void> transform_executor;
};

/** Build immutable transform metadata during cold arena construction. */
bool build_angular_spectrum_plan(int nx,
                                 int ny,
                                 AngularSpectrumPlan* plan) noexcept;

/** Apply the numerical exterior absorber in-place using an exact-band CPU
 * specialization. Returns false for unsupported band counts or invalid input. */
bool apply_absorbing_border(int bands,
                            int nx,
                            int ny,
                            const BoundaryConfig& config,
                            float step_fraction,
                            float* re,
                            float* im,
                            Progress* progress) noexcept;

/** Apply the declared boundary condition after one step of |dz| metres.
 * vacuum_wavelengths_m is per lane (<= 0 marks an inactive lane).
 * step_fraction is read by NumericalSponge only. Removed power goes to
 * progress->absorbed_power, and to numerical_border_absorbed_power
 * (sponge, graded absorber) or material_absorbed_power (material wall). */
bool apply_boundary(int bands,
                    int nx,
                    int ny,
                    const BoundaryConfig& config,
                    double dz,
                    const double* vacuum_wavelengths_m,
                    float step_fraction,
                    float* re,
                    float* im,
                    Progress* progress) noexcept;

/** Measure field and border power without modifying the field. */
bool measure(int bands,
             int nx,
             int ny,
             const BoundaryConfig& config,
             const float* re,
             const float* im,
             Progress* progress) noexcept;

/** Exact homogeneous angular-spectrum propagation of one transverse field.
 *
 * nx and ny are the padded FFT dimensions and must both be powers of two.
 * The field is laid out band-major as [band][y][x].  Positive direction_sign
 * advances the forward field; negative advances the backward field.  No
 * allocation occurs in this call: split-complex arena planes are staged
 * through one cold plan-owned interleaved workspace and copied back in place.
 */
bool angular_spectrum_step(int bands,
                           int nx,
                           int ny,
                           double dx,
                           double dz,
                           const double* wavelengths_m,
                           int direction_sign,
                           const AngularSpectrumPlan* plan,
                           float* re,
                           float* im) noexcept;

/** Same as angular_spectrum_step, but for an arbitrary runtime band count
 * instead of the exact per-ray lane widths {1,3,4,8,16,32}. For a ray
 * cohort's combined lane count (n_bands per ray times however many rays
 * share this march), not for ordinary single-ray transport. */
bool angular_spectrum_step_wide(int bands,
                                int nx,
                                int ny,
                                double dx,
                                double dz,
                                const double* wavelengths_m,
                                int direction_sign,
                                const AngularSpectrumPlan* plan,
                                float* re,
                                float* im) noexcept;

/** Forward 2D FFT of `bands` planes in place, on the plan's executor: the
 * angular spectrum of a field (unnormalized, the same transform a step uses;
 * index y*nx + x, kernel e^{-i k x}). Used by coherent reception to sample
 * a closed class's exit directions. */
bool forward_spectrum(int bands,
                      int nx,
                      int ny,
                      const AngularSpectrumPlan* plan,
                      float* re,
                      float* im) noexcept;

/** Apply a finite material slice to an existing complex field in-place.
 * The slice is centered on the field grid and uses the same exact lane
 * specializations as propagation. distance_m is the actual material path
 * represented by this split step; phase is signed by direction_sign while
 * extinction is reciprocal. */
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
                             Progress* progress) noexcept;

/** Apply one cold-compiled rigid interface operator.
 *
 * Input/output are split-complex transverse fields laid out
 * [band][y][x]. jones_{re,im} contain [band][out_component][in_component].
 * Source and destination buffers must not alias. No allocation occurs.
 */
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
    float* out_p_im) noexcept;

}  // namespace wave_t4
