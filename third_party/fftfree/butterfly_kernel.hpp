// butterfly_kernel.hpp
#pragma once

#include <complex>
#include <cstdint>
#include <functional>
#include <vector>
#include <utility>
#include <Eigen/Core>

namespace eigfft {

// Small policy enums and config for future extensions.

// Modular FFT butterfly configuration enums
enum class ButterflyRadix {
  Radix2,
  Radix4,
  Radix8,
  Radix16
};

// ButterflyMethod is strictly local math: DIT or DIF
enum class ButterflyMethod {
  DIT,
  DIF
};

enum class ButterflyFlow {
  InPlace,
  OutOfPlace
};

enum class ButterflySort {
  None,
  BitReversal,
  Stride,
  Custom
};

enum class TwiddlePlacement {
  PreRHS,
  PostRHS,
  PreLHS,
  PostLHS
};


template <class T>
struct ButterflyConfig {
  ButterflyRadix radix = ButterflyRadix::Radix2;
  ButterflyMethod method = ButterflyMethod::DIT;
  ButterflyFlow flow = ButterflyFlow::InPlace;
  ButterflySort sort = ButterflySort::None;
  TwiddlePlacement tw_place = TwiddlePlacement::PreRHS;
  bool forward = true;
  bool conjugate_tw = false;
  int simd_width = 1;
  int bit_rate = 0; // bits per value, for quantized/precision-aware FFTs
  std::vector<float> metrics; // e.g. [accuracy, speed, memory, ...] for negotiation
  // Snapshot hook: stage,pos,y0,y1
  std::function<void(int,int,const std::complex<T>&,const std::complex<T>&)> snapshot;
  // Invariant hook: stage, r0, energy
  std::function<void(int,T,T)> invariant;
  // Twiddle index hook: stage,pos,tw_index
  std::function<void(int,int,int)> twiddle_index;
};

// Minimal, efficient vectorized radix-2 DIT/DIF implementations.
template <class T>
struct DefaultButterflyImpl {
  using Complex = std::complex<T>;
  using Traits = Eigen::internal::packet_traits<Complex>;
  using Packet = typename Traits::type;
  static constexpr int PacketSize = Traits::size;

  // Radix-2 DIT: t = w*b; y0 = a + t; y1 = a - t
  static inline void radix2_dit(Complex* a, Complex* b, std::int64_t width, const Complex& w) {
    std::int64_t lane = 0;
    if constexpr (PacketSize > 1) {
      const Packet w_packet = Eigen::internal::pset1<Packet>(w);
      for (; lane + PacketSize <= width; lane += PacketSize) {
        const Packet a_pack = Eigen::internal::ploadu<Packet>(a + lane);
        const Packet b_pack = Eigen::internal::ploadu<Packet>(b + lane);
        const Packet b_twiddled = Eigen::internal::pmul(b_pack, w_packet);
        const Packet sum = Eigen::internal::padd(a_pack, b_twiddled);
        const Packet diff = Eigen::internal::psub(a_pack, b_twiddled);
        Eigen::internal::pstoreu<Complex, Packet>(a + lane, sum);
        Eigen::internal::pstoreu<Complex, Packet>(b + lane, diff);
      }
    }
    for (; lane < width; ++lane) {
      const Complex ai = a[static_cast<std::size_t>(lane)];
      const Complex bt = b[static_cast<std::size_t>(lane)] * w;
      a[static_cast<std::size_t>(lane)] = ai + bt;
      b[static_cast<std::size_t>(lane)] = ai - bt;
    }
  }

  // Radix-2 DIF: u = a + b; v = a - b; y0 = u; y1 = w*v
  static inline void radix2_dif(Complex* a, Complex* b, std::int64_t width, const Complex& w) {
    std::int64_t lane = 0;
    if constexpr (PacketSize > 1) {
      const Packet w_packet = Eigen::internal::pset1<Packet>(w);
      for (; lane + PacketSize <= width; lane += PacketSize) {
        const Packet a_pack = Eigen::internal::ploadu<Packet>(a + lane);
        const Packet b_pack = Eigen::internal::ploadu<Packet>(b + lane);
        const Packet sum = Eigen::internal::padd(a_pack, b_pack);
        const Packet diff = Eigen::internal::psub(a_pack, b_pack);
        const Packet diff_tw = Eigen::internal::pmul(diff, w_packet);
        Eigen::internal::pstoreu<Complex, Packet>(a + lane, sum);
        Eigen::internal::pstoreu<Complex, Packet>(b + lane, diff_tw);
      }
    }
    for (; lane < width; ++lane) {
      const Complex ai = a[static_cast<std::size_t>(lane)];
      const Complex bi = b[static_cast<std::size_t>(lane)];
      const Complex u = ai + bi;
      const Complex v = ai - bi;
      a[static_cast<std::size_t>(lane)] = u;
      b[static_cast<std::size_t>(lane)] = v * w;
    }
  }
};

// Backwards-compatible API: ButterflyKernel and ButterflyScatter wrappers.
// They call the configured algorithm; by default, Radix-2 DIT is used.
template <class T>
struct ButterflyKernel {
  using Complex = std::complex<T>;
  static void apply(Complex* a, Complex* b, std::int64_t width, const Complex& w,
                    const ButterflyConfig<T>* cfg = nullptr) {
    // Respect conjugation flag if present in config; default no-conjugation.
    const Complex w_use = (cfg && cfg->conjugate_tw) ? std::conj(w) : w;
    if (!cfg) {
      DefaultButterflyImpl<T>::radix2_dit(a, b, width, w_use);
      return;
    }
    // Use method (DIT/DIF) to select local math. Radix/flow/sort can be used
    // by more advanced kernels; for this simple default implementation we
    // dispatch only on method.
    if (cfg->method == ButterflyMethod::DIF) {
      DefaultButterflyImpl<T>::radix2_dif(a, b, width, w_use);
    } else {
      DefaultButterflyImpl<T>::radix2_dit(a, b, width, w_use);
    }
  }
};

template <class T>
struct ButterflyScatter {
  using Complex = std::complex<T>;
  // Scatter (out-of-place) apply: providers should implement this path. By
  // default we use the efficient, packetized scatter implementations below.
  static void apply(const Complex* a, const Complex* b, Complex* out0, Complex* out1,
                    std::int64_t width, const Complex& w, const ButterflyConfig<T>* cfg = nullptr) {
    using Traits = Eigen::internal::packet_traits<Complex>;
    using Packet = typename Traits::type;
    constexpr int PacketSize = Traits::size;

    // Compute twiddle use once (cfg may request conjugation)
    const Complex w_use = (cfg && cfg->conjugate_tw) ? std::conj(w) : w;
    if (!cfg) {
      // DIT scatter
      std::int64_t lane = 0;
      if constexpr (PacketSize > 1) {
        const Packet w_packet = Eigen::internal::pset1<Packet>(w_use);
        for (; lane + PacketSize <= width; lane += PacketSize) {
          const Packet a_pack = Eigen::internal::ploadu<Packet>(a + lane);
          const Packet b_pack = Eigen::internal::ploadu<Packet>(b + lane);
          const Packet b_twiddled = Eigen::internal::pmul(b_pack, w_packet);
          const Packet sum = Eigen::internal::padd(a_pack, b_twiddled);
          const Packet diff = Eigen::internal::psub(a_pack, b_twiddled);
          Eigen::internal::pstoreu<Complex, Packet>(out0 + lane, sum);
          Eigen::internal::pstoreu<Complex, Packet>(out1 + lane, diff);
        }
      }
      for (; lane < width; ++lane) {
        const Complex ai = a[static_cast<std::size_t>(lane)];
        const Complex bt = b[static_cast<std::size_t>(lane)] * w_use;
        out0[static_cast<std::size_t>(lane)] = ai + bt;
        out1[static_cast<std::size_t>(lane)] = ai - bt;
      }
      return;
    }

    if (cfg->method == ButterflyMethod::DIF) {
      // DIF scatter
      std::int64_t lane = 0;
      if constexpr (PacketSize > 1) {
        const Packet w_packet = Eigen::internal::pset1<Packet>(w_use);
        for (; lane + PacketSize <= width; lane += PacketSize) {
          const Packet a_pack = Eigen::internal::ploadu<Packet>(a + lane);
          const Packet b_pack = Eigen::internal::ploadu<Packet>(b + lane);
          const Packet sum = Eigen::internal::padd(a_pack, b_pack);
          const Packet diff = Eigen::internal::psub(a_pack, b_pack);
          const Packet diff_tw = Eigen::internal::pmul(diff, w_packet);
          Eigen::internal::pstoreu<Complex, Packet>(out0 + lane, sum);
          Eigen::internal::pstoreu<Complex, Packet>(out1 + lane, diff_tw);
        }
      }
      for (; lane < width; ++lane) {
        const Complex ai = a[static_cast<std::size_t>(lane)];
        const Complex bi = b[static_cast<std::size_t>(lane)];
        const Complex u = ai + bi;
        const Complex v = ai - bi;
        out0[static_cast<std::size_t>(lane)] = u;
        out1[static_cast<std::size_t>(lane)] = v * w_use;
      }
    } else {
      // DIT scatter
      std::int64_t lane = 0;
      if constexpr (PacketSize > 1) {
        const Packet w_packet = Eigen::internal::pset1<Packet>(w_use);
        for (; lane + PacketSize <= width; lane += PacketSize) {
          const Packet a_pack = Eigen::internal::ploadu<Packet>(a + lane);
          const Packet b_pack = Eigen::internal::ploadu<Packet>(b + lane);
          const Packet b_twiddled = Eigen::internal::pmul(b_pack, w_packet);
          const Packet sum = Eigen::internal::padd(a_pack, b_twiddled);
          const Packet diff = Eigen::internal::psub(a_pack, b_twiddled);
          Eigen::internal::pstoreu<Complex, Packet>(out0 + lane, sum);
          Eigen::internal::pstoreu<Complex, Packet>(out1 + lane, diff);
        }
      }
      for (; lane < width; ++lane) {
        const Complex ai = a[static_cast<std::size_t>(lane)];
        const Complex bt = b[static_cast<std::size_t>(lane)] * w_use;
        out0[static_cast<std::size_t>(lane)] = ai + bt;
        out1[static_cast<std::size_t>(lane)] = ai - bt;
      }
    }
  }
};

// Higher-radix scatter butterflies for the Stockham kernel (eigen_fft.hpp),
// selected by ButterflyConfig::radix. Out-of-place across `width` lanes like
// ButterflyScatter; the kernel supplies the twiddles (already conjugated when
// ButterflyConfig::conjugate_tw asks) and the output addresses.
// Two radix-2 Stockham stages fused into one radix-4 pass, across `width`
// lanes. With m = 2^stage and s = N/(4m), for j < m and g < s the inputs are
// a_k = x[(4j+k)s+g] and the outputs y[(j+q m)s+g], q = 0..3:
//   b = a0, c = w^2 a2, d = w a1, e = w^3 a3   (w = W_N^{j s} = omega_{4m}^j)
//   y0 = (b+c) + (d+e)        y2 = (b+c) - (d+e)
//   y1 = (b-c) + r (d-e)      y3 = (b-c) - r (d-e)      (r = W_N^{N/4} = -+i)
// which is exactly stage `stage` followed by stage `stage+1` of the radix-2
// loop: one pass over the lane buffers instead of two.
template <class T>
struct ButterflyScatterRadix4 {
  static void apply(const std::complex<T>* a0, const std::complex<T>* a1,
                                  const std::complex<T>* a2, const std::complex<T>* a3,
                                  std::complex<T>* o0, std::complex<T>* o1,
                                  std::complex<T>* o2, std::complex<T>* o3,
                                  std::int64_t width, const std::complex<T>& w1,
                                  const std::complex<T>& w2, const std::complex<T>& w3,
                                  const std::complex<T>& r) {
  using Complex = std::complex<T>;
  using Traits = Eigen::internal::packet_traits<Complex>;
  using Packet = typename Traits::type;
  constexpr int PacketSize = Traits::size;
  std::int64_t lane = 0;
  if constexpr (PacketSize > 1) {
    const Packet p1 = Eigen::internal::pset1<Packet>(w1);
    const Packet p2 = Eigen::internal::pset1<Packet>(w2);
    const Packet p3 = Eigen::internal::pset1<Packet>(w3);
    const Packet pr = Eigen::internal::pset1<Packet>(r);
    for (; lane + PacketSize <= width; lane += PacketSize) {
      const Packet b = Eigen::internal::ploadu<Packet>(a0 + lane);
      const Packet c = Eigen::internal::pmul(Eigen::internal::ploadu<Packet>(a2 + lane), p2);
      const Packet d = Eigen::internal::pmul(Eigen::internal::ploadu<Packet>(a1 + lane), p1);
      const Packet e = Eigen::internal::pmul(Eigen::internal::ploadu<Packet>(a3 + lane), p3);
      const Packet s0 = Eigen::internal::padd(b, c);
      const Packet s1 = Eigen::internal::psub(b, c);
      const Packet t0 = Eigen::internal::padd(d, e);
      const Packet t1 = Eigen::internal::pmul(Eigen::internal::psub(d, e), pr);
      Eigen::internal::pstoreu<Complex, Packet>(o0 + lane, Eigen::internal::padd(s0, t0));
      Eigen::internal::pstoreu<Complex, Packet>(o2 + lane, Eigen::internal::psub(s0, t0));
      Eigen::internal::pstoreu<Complex, Packet>(o1 + lane, Eigen::internal::padd(s1, t1));
      Eigen::internal::pstoreu<Complex, Packet>(o3 + lane, Eigen::internal::psub(s1, t1));
    }
  }
  for (; lane < width; ++lane) {
    const Complex b = a0[lane];
    const Complex c = a2[lane] * w2;
    const Complex d = a1[lane] * w1;
    const Complex e = a3[lane] * w3;
    const Complex s0 = b + c, s1 = b - c, t0 = d + e, t1 = (d - e) * r;
    o0[lane] = s0 + t0;
    o2[lane] = s0 - t0;
    o1[lane] = s1 + t1;
    o3[lane] = s1 - t1;
  }
  }
};

// Three radix-2 Stockham stages fused into one radix-8 pass. The radix-R
// Stockham step (R = 2, 4, 8) is, with s = N/(R m), a_k = x[(R j+k)s+g]:
//   y[(j + q m)s + g] = sum_k  w^k omega_R^{q k} a_k,   w = W_N^{j s}
// i.e. pre-twiddle a_k by w^k, then an R-point DFT across k. The 8-point DFT
// is two 4-point DFTs (even and odd k) joined by omega_8^q, q = 0..3.
// tw[k-1] = w^k for k = 1..7; r = omega_4 = W_N^{N/4}; e8 = omega_8 = W_N^{N/8}.
template <class T>
struct ButterflyScatterRadix8 {
  static void apply(const std::complex<T>* a, std::size_t in_step,
                                  std::complex<T>* o, std::size_t out_step,
                                  std::int64_t width, const std::complex<T>* tw,
                                  const std::complex<T>& r, const std::complex<T>& e8) {
  using Complex = std::complex<T>;
  using Traits = Eigen::internal::packet_traits<Complex>;
  using Packet = typename Traits::type;
  constexpr int PacketSize = Traits::size;
  const Complex e83 = e8 * r;  // omega_8^3
  std::int64_t lane = 0;
  if constexpr (PacketSize > 1) {
    using namespace Eigen::internal;
    const Packet pr = pset1<Packet>(r), pe8 = pset1<Packet>(e8), pe83 = pset1<Packet>(e83);
    for (; lane + PacketSize <= width; lane += PacketSize) {
      Packet x[8];
      x[0] = ploadu<Packet>(a + lane);
      for (int k = 1; k < 8; ++k)
        x[k] = pmul(ploadu<Packet>(a + k * in_step + lane), pset1<Packet>(tw[k - 1]));
      // even k: 0,2,4,6   odd k: 1,3,5,7
      const Packet es0 = padd(x[0], x[4]), es1 = psub(x[0], x[4]);
      const Packet et0 = padd(x[2], x[6]), et1 = pmul(psub(x[2], x[6]), pr);
      const Packet os0 = padd(x[1], x[5]), os1 = psub(x[1], x[5]);
      const Packet ot0 = padd(x[3], x[7]), ot1 = pmul(psub(x[3], x[7]), pr);
      const Packet E0 = padd(es0, et0), E2 = psub(es0, et0), E1 = padd(es1, et1), E3 = psub(es1, et1);
      const Packet O0 = padd(os0, ot0);
      const Packet O1 = pmul(padd(os1, ot1), pe8);
      const Packet O2 = pmul(psub(os0, ot0), pr);
      const Packet O3 = pmul(psub(os1, ot1), pe83);
      pstoreu<Complex, Packet>(o + lane, padd(E0, O0));
      pstoreu<Complex, Packet>(o + 4 * out_step + lane, psub(E0, O0));
      pstoreu<Complex, Packet>(o + 1 * out_step + lane, padd(E1, O1));
      pstoreu<Complex, Packet>(o + 5 * out_step + lane, psub(E1, O1));
      pstoreu<Complex, Packet>(o + 2 * out_step + lane, padd(E2, O2));
      pstoreu<Complex, Packet>(o + 6 * out_step + lane, psub(E2, O2));
      pstoreu<Complex, Packet>(o + 3 * out_step + lane, padd(E3, O3));
      pstoreu<Complex, Packet>(o + 7 * out_step + lane, psub(E3, O3));
    }
  }
  for (; lane < width; ++lane) {
    Complex x[8];
    x[0] = a[lane];
    for (int k = 1; k < 8; ++k) x[k] = a[k * in_step + lane] * tw[k - 1];
    const Complex es0 = x[0] + x[4], es1 = x[0] - x[4], et0 = x[2] + x[6], et1 = (x[2] - x[6]) * r;
    const Complex os0 = x[1] + x[5], os1 = x[1] - x[5], ot0 = x[3] + x[7], ot1 = (x[3] - x[7]) * r;
    const Complex E0 = es0 + et0, E2 = es0 - et0, E1 = es1 + et1, E3 = es1 - et1;
    const Complex O0 = os0 + ot0, O1 = (os1 + ot1) * e8, O2 = (os0 - ot0) * r, O3 = (os1 - ot1) * e83;
    o[lane] = E0 + O0;                   o[4 * out_step + lane] = E0 - O0;
    o[1 * out_step + lane] = E1 + O1;    o[5 * out_step + lane] = E1 - O1;
    o[2 * out_step + lane] = E2 + O2;    o[6 * out_step + lane] = E2 - O2;
    o[3 * out_step + lane] = E3 + O3;    o[7 * out_step + lane] = E3 - O3;
  }
  }
};

} // namespace eigfft

// Backwards compatibility: expose aliases in the detail namespace as the rest of the
// code expects 'eigfft::detail::ButterflyKernel' and 'eigfft::detail::ButterflyScatter'.
namespace eigfft { namespace detail {
template <class T> using ButterflyKernel = ::eigfft::ButterflyKernel<T>;
template <class T> using ButterflyScatter = ::eigfft::ButterflyScatter<T>;
template <class T> using ButterflyScatterRadix4 = ::eigfft::ButterflyScatterRadix4<T>;
template <class T> using ButterflyScatterRadix8 = ::eigfft::ButterflyScatterRadix8<T>;
template <class T> using ButterflyConfig_t = ::eigfft::ButterflyConfig<T>;
}} // namespace eigfft::detail
