// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2018-2025 Rasmus Munk Larsen <rmlarsen@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_ARCH_GENERIC_PACKET_MATH_POW_H
#define EIGEN_ARCH_GENERIC_PACKET_MATH_POW_H

// IWYU pragma: private
#include "../../InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

//----------------------------------------------------------------------
// Cubic Root Functions
//----------------------------------------------------------------------

// This function implements a single step of Halley's iteration for
// computing x = y^(1/3):
//   x_{k+1} = x_k - (x_k^3 - y) x_k / (2x_k^3 + y)
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet cbrt_halley_iteration_step(const Packet& x_k,
                                                                                      const Packet& y) {
  using Scalar = typename unpacket_traits<Packet>::type;
  Packet x_k_cb = pmul(x_k, pmul(x_k, x_k));
  Packet denom = pmadd(pset1<Packet>(Scalar(2)), x_k_cb, y);
  Packet num = psub(x_k_cb, y);
  Packet r = pdiv(num, denom);
  return pnmadd(x_k, r, x_k);
}

// The last Halley step, the only one whose rounding error reaches the result. Where pmadd is fused,
// x_k_sq + x_k_sq_lo = x_k^2 exactly and num = fl(fl(x_k_sq * x_k - y) + x_k_sq_lo * x_k) is within
// 2u |x_k^3 - y| + u^2 y of x_k^3 - y for the unit roundoff u; cbrt_halley_iteration_step loses up to 2u y to the
// two roundings of x_k^3. The result's relative error is then 2/3 e^3 for a relative error e in x_k, plus the
// rounding of the final pnmadd.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet cbrt_last_halley_iteration_step(const Packet& x_k,
                                                                                           const Packet& y) {
  EIGEN_IF_CONSTEXPR (is_fused_madd<Packet>::value) {
    using Scalar = typename unpacket_traits<Packet>::type;
    const Packet x_k_sq = pmul(x_k, x_k);
    const Packet x_k_sq_lo = pmsub(x_k, x_k, x_k_sq);
    const Packet x_k_cb = pmul(x_k_sq, x_k);
    const Packet denom = pmadd(pset1<Packet>(Scalar(2)), x_k_cb, y);
    const Packet num = pmadd(x_k_sq_lo, x_k, pmsub(x_k_sq, x_k, y));
    const Packet r = pdiv(num, denom);
    return pnmadd(x_k, r, x_k);
  } else {
    return cbrt_halley_iteration_step(x_k, y);
  }
}

// Returns s in [1/2, 1) and sets the integers e_mod3 in {-2, -1, 0} and e_div3 such that
// |x| = s * 2^e_mod3 * 2^(3 * e_div3), given abs_x = |x|. Sets is_special in the lanes where x is zero, infinite or
// NaN. In those lanes e_mod3 and e_div3 are finite but meaningless, and s has the significand bits of x.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet cbrt_decompose(const Packet& abs_x, Packet& e_mod3,
                                                                          Packet& e_div3, Packet& is_special) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using ScalarUI = std::make_unsigned_t<typename make_integer<Scalar>::type>;
  static constexpr int kMantissaBits = numext::numeric_limits<Scalar>::digits - 1;
  static constexpr int kExponentBits = sizeof(Scalar) * CHAR_BIT - kMantissaBits - 1;
  static constexpr int kMaxBiasedExponent = (1 << kExponentBits) - 1;
  static constexpr int kExponentBias = kMaxBiasedExponent / 2;

  // |x| = s * 2^e with s in [0.5, 1). For a normal x with biased exponent E, s has the significand bits of x and
  // e = E - (kExponentBias - 1).
  const Packet half = pset1<Packet>(Scalar(0.5));
  const Packet mantissa_mask = pset1frombits<Packet>((ScalarUI(1) << kMantissaBits) - 1);
  Packet s = por(pand(abs_x, mantissa_mask), half);
  Packet biased_exponent = pfrexp_generic_get_biased_exponent(abs_x);
  Packet exponent_offset = pset1<Packet>(Scalar(1 - kExponentBias));
  const Packet is_not_finite = pcmp_eq(biased_exponent, pset1<Packet>(Scalar(kMaxBiasedExponent)));

  // If the exponent bits of |x| are zero, |x| = (s - 0.5) * 2^(2 - kExponentBias). Use s for these x: hardware can
  // treat a subnormal operand as zero, as ARMv7 NEON always does.
  const Packet has_zero_exponent = pcmp_eq(biased_exponent, pzero(abs_x));
  const Packet is_zero = pand(has_zero_exponent, pcmp_eq(s, half));
  is_special = por(is_zero, is_not_finite);

  // Subnormals are rare, so only a packet that holds one pays for normalizing it.
  const Packet is_subnormal = pandnot(has_zero_exponent, is_zero);
  if (predux_any(is_subnormal)) {
    const Packet normalized = pselect(is_subnormal, psub(s, half), abs_x);
    s = por(pand(normalized, mantissa_mask), half);
    biased_exponent = pfrexp_generic_get_biased_exponent(normalized);
    exponent_offset = pselect(is_subnormal, pset1<Packet>(Scalar(3 - 2 * kExponentBias)), exponent_offset);
  }
  const Packet e = padd(biased_exponent, exponent_offset);

  constexpr Scalar kOneThird = Scalar(1) / 3;
  e_div3 = pceil(pmul(e, pset1<Packet>(kOneThird)));
  e_mod3 = pnmadd(pset1<Packet>(Scalar(3)), e_div3, e);
  return s;
}

// Returns abs_root with the sign of x, or x itself where is_special, as set by cbrt_decompose, says so.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet cbrt_special_cases_and_sign(const Packet& x,
                                                                                       const Packet& abs_root,
                                                                                       const Packet& is_special) {
  const Packet root = por(pand(psignmask<Packet>(), x), abs_root);
  return pselect(is_special, x, root);
}

// Generic implementation of cbrt(x) for float.
//
// The algorithm computes the cubic root of the input by first
// decomposing it into an exponent and significand
//   x = s * 2^e.
//
// We can then write the cube root as
//
//   x^(1/3) = 2^(e/3) * s^(1/3)
//           = 2^((3*e_div3 + e_mod3)/3) * s^(1/3)
//           = 2^(e_div3) * 2^(e_mod3/3) * s^(1/3)
//           = 2^(e_div3) * (s * 2^e_mod3)^(1/3)
//
// where e_div3 = ceil(e/3) and e_mod3 = e - 3*e_div3.
//
// The cube root of the second term y = (s * 2^e_mod3)^(1/3) is coarsely
// approximated using a quartic polynomial and subsequently refined using a
// single step of Halley's iteration, and finally the two terms are combined
// using pldexp_fast.
//
// Note: Many alternatives exist for implementing cbrt. See, for example,
// the excellent discussion in Kahan's note:
//   https://csclub.uwaterloo.ca/~pbarfuss/qbrt.pdf
// This particular implementation was found to be very fast and accurate
// among several alternatives tried, but is probably not "optimal" on all
// platforms.
//
// Measured over every float in [1/8, 1), the error is at most 0.58 ULP where
// pmadd is fused and 0.98 ULP elsewhere.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet pcbrt_float(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  static_assert(std::is_same<Scalar, float>::value, "Scalar type must be float");

  Packet e_mod3, e_div3, is_special;
  const Packet s = cbrt_decompose(pabs(x), e_mod3, e_div3, is_special);
  const Packet y = pldexp_fast(s, e_mod3);

  // Initial approximation with relative error <= 1.87e-3, which one Halley step reduces to 0.07 ULP. Sollya 8.0:
  //   fpminimax(x^(1/3), 4, [|single...|], [1/8; 1], relative, floating);
  constexpr float alpha[] = {-0.884942114353179931640625f, 2.4534566402435302734375f, -2.6808016300201416015625f,
                             1.7967746257781982421875f, 0.31364738941192626953125f};
  Packet r = ppolevl<Packet, 4>::run(y, alpha);

  // Take one step of Halley's iteration.
  r = cbrt_last_halley_iteration_step(r, y);

  // Finally multiply by 2^(e_div3)
  r = pldexp_fast(r, e_div3);
  return cbrt_special_cases_and_sign(x, r, is_special);
}

// Generic implementation of cbrt(x) for double.
//
// The algorithm is identical to the one for float except that a different initial
// approximation is used for y^(1/3) and two Halley iteration steps are performed.
//
// Measured, the result is within 1 ULP of the correctly rounded one, and where
// pmadd is fused it is correctly rounded for all but about one input in a million.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet pcbrt_double(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  static_assert(std::is_same<Scalar, double>::value, "Scalar type must be double");

  Packet e_mod3, e_div3, is_special;
  const Packet s = cbrt_decompose(pabs(x), e_mod3, e_div3, is_special);
  const Packet y = pldexp_fast(s, e_mod3);

  // Initial approximation with relative error <= 5.22e-3, which two Halley steps reduce to 6e-22. Sollya 8.0:
  //   fpminimax(x^(1/3), 3, [|double...|], [1/8; 1], relative, floating);
  constexpr double alpha[] = {
      0.59218535776880332210936330739059485495090484619140625, -1.3859252584188996859637654779362492263317108154296875,
      1.4581131468387165117661652402603067457675933837890625, 0.340841899750747245878557123432983644306659698486328125};
  Packet r = ppolevl<Packet, 3>::run(y, alpha);

  // Take two steps of Halley's iteration.
  r = cbrt_halley_iteration_step(r, y);
  r = cbrt_last_halley_iteration_step(r, y);

  // Finally multiply by 2^(e_div3).
  r = pldexp_fast(r, e_div3);
  return cbrt_special_cases_and_sign(x, r, is_special);
}

// Returns abs_root * 2^(-e_div3) with the sign of x, or where is_special says so, 1 / x for a zero or infinite x and
// NaN for NaN. s, e_div3 and is_special come from cbrt_decompose.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet rcbrt_scale_and_special_cases(
    const Packet& x, const Packet& s, const Packet& abs_root, const Packet& e_div3, const Packet& is_special) {
  using Scalar = typename unpacket_traits<Packet>::type;
  const Packet scaled = pldexp_fast(abs_root, pnegate(e_div3));
  // A special x other than zero is NaN if its significand bits, which s holds, are not all zero. Unlike pisnan, this
  // compares finite values.
  const Packet is_nan = pcmp_lt(pset1<Packet>(Scalar(0.5)), s);
  Packet inf = pinf<Packet>();
  EIGEN_FAST_MATH_CONSTANT_BARRIER(inf);
  const Packet special = pselect(pcmp_eq(x, pzero(x)), inf, pand(is_nan, x));
  return por(pand(psignmask<Packet>(), x), pselect(is_special, special, scaled));
}

// Returns x^(-1/3), given the coefficients of polynomials that approximate s^(-1/3) on [1/2, 1] (seed) and w below.
//
// |x|^(-1/3) = y^(-1/3) * 2^(-e_div3) for y = s * 2^e_mod3 in [1/8, 1), see cbrt_decompose. For an approximation r of
// y^(-1/3), let h = 1 - y * r^3. Then
//   y^(-1/3) = r * (1 - h)^(-1/3) = r + r * h * w(h),  w(h) = 1/3 + 2/9 h + 14/81 h^2 + 35/243 h^3 + ...,
// so approximating w refines r without a division. The r that enters this step has only Bits significant bits, at most
// a third of those of Scalar, so r^3 is exact. A fused pmadd then rounds h correctly; otherwise rounding y * r^3 adds
// a relative error of at most u / 3 to the result, for the unit roundoff u.
//
// Largest error measured on [1/8, 1), over every float and 4e6 doubles: 0.54 and 0.501 ULP where pmadd is fused, 0.85
// and 0.83 ULP elsewhere.
template <int Bits, typename Packet, typename Scalar, std::size_t N>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet rcbrt_impl(const Packet& x, const Scalar (&seed)[N],
                                                                      const Scalar (&w)[3]) {
  using ScalarUI = std::make_unsigned_t<typename make_integer<Scalar>::type>;
  static constexpr int kDigits = numext::numeric_limits<Scalar>::digits;
  static_assert(3 * Bits <= kDigits, "The cube of the truncated value must be exact");

  Packet e_mod3, e_div3, is_special;
  const Packet s = cbrt_decompose(pabs(x), e_mod3, e_div3, is_special);

  // Interpolate 2^e_mod3 and 2^(-e_mod3/3) at e_mod3 = -2, -1, 0. The former is exact.
  constexpr Scalar pow2[] = {Scalar(0.125), Scalar(0.625), Scalar(1)};
  constexpr Scalar pow2_rcbrt[] = {Scalar(3.37794760892265733e-2), Scalar(-2.26141573805646581e-1), Scalar(1)};
  const Packet y = pmul(s, ppolevl<Packet, 2>::run(e_mod3, pow2));

  // The offset, half a unit in the last place kept, turns the truncation into a rounding to nearest.
  constexpr Scalar offset = Scalar(1) / Scalar(ScalarUI(1) << Bits);
  Packet r = pmadd(ppolevl<Packet, 2>::run(e_mod3, pow2_rcbrt), ppolevl<Packet, int(N) - 1>::run(s, seed),
                   pset1<Packet>(offset));
  r = pand(r, pset1frombits<Packet>(static_cast<ScalarUI>(~ScalarUI(0) << (kDigits - Bits))));

  const Packet h = pnmadd(y, pmul(pmul(r, r), r), pset1<Packet>(Scalar(1)));
  r = pmadd(pmul(r, h), ppolevl<Packet, 2>::run(h, w), r);
  return rcbrt_scale_and_special_cases(x, s, r, e_div3, is_special);
}

// Generic implementation of rcbrt(x) = x^(-1/3) for float.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet prcbrt_float(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  static_assert(std::is_same<Scalar, float>::value, "Scalar type must be float");

  // Relative error <= 1.77e-3. Sollya 8.0:
  //   fpminimax(x^(-1/3), 2, [|single...|], [1/2; 1], relative, floating);
  constexpr float seed[] = {0.470695674419403076171875f, -1.21789586544036865234375f, 1.7489678859710693359375f};
  // With g the Taylor polynomial of degree 6 of w: |h| <= 0.0173, |h * w(h) - ((1 - h)^(-1/3) - 1)| <= 3.3e-9.
  //   fpminimax(g, 2, [|single...|], [-0.0173; 0.0173], absolute, floating);
  constexpr float w[] = {0.17282950878143310546875f, 0.22225455939769744873046875f, 0.3333333432674407958984375f};
  return rcbrt_impl<8>(x, seed, w);
}

// Generic implementation of rcbrt(x) = x^(-1/3) for double.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet prcbrt_double(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  static_assert(std::is_same<Scalar, double>::value, "Scalar type must be double");

  // Relative error <= 5.75e-6. Sollya 8.0, prec = 300:
  //   fpminimax(x^(-1/3), 5, [|double...|], [1/2; 1], relative, floating);
  constexpr double seed[] = {
      -0.68616387645236975867391038264031521975994110107421875, 3.14620422945511624135406236746348440647125244140625,
      -6.02617915316637464684390579350292682647705078125,       6.26828604573514081010898735257796943187713623046875,
      -3.946145081492864026273537092492915689945220947265625,   2.24399208713664233272311321343295276165008544921875};
  // With g the Taylor polynomial of degree 6 of w: |h| <= 4.2e-5, |h * w(h) - ((1 - h)^(-1/3) - 1)| <= 1.2e-19.
  //   fpminimax(g, 2, [|double...|], [-4.2e-5; 4.2e-5], absolute, floating);
  constexpr double w[] = {0.1728395203608688313057228924662922509014606475830078125,
                          0.22222222241277778120860375565825961530208587646484375,
                          0.333333333333333314829616256247390992939472198486328125};
  return rcbrt_impl<17>(x, seed, w);
}

//----------------------------------------------------------------------
// Power Functions (generic_pow, unary_pow)
//----------------------------------------------------------------------

// pow(x, y) = 2^(y log2(x)) for x = 2^e m with m in [sqrt(1/2), sqrt(2)). With r = (m - 1) / (m + 1) and t = r^2,
//   log2(m) = 2 atanh(r) / ln(2) = r L(t),  0 <= t <= (3 - 2 sqrt(2))^2.
// Except for 2^f in float and 2^d in double, the polynomials are minimax fits by Sollya 8.0 with prec = 200,
// T = [1b-60; (3 - 2 * sqrt(2))^2] and E = [-1/2; 1/2]:
//   L = fpminimax(2 * atanh(sqrt(x)) / (sqrt(x) * log(2)), n, formats, T, relative, floating);

// Splits a normal double x > 0 into 2^e m with m in [sqrt(1/2), sqrt(2)).
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_split(const Packet& x, Packet& e) {
  // Subtracting the fraction bits of sqrt(1/2) borrows one exponent unit exactly when the significand
  // is below sqrt(2). The biased exponent left is e + 1022, and removing it leaves m with 1022 still to add.
  const Packet shifted = unary_pow::exponent_bits_sub(x, pset1frombits<Packet>(numext::uint64_t(0x6a09e667f3bcdull)));
  const Packet biased = unary_pow::exponent_bits_shift_right(shifted);
  constexpr double kTwo52 = 4503599627370496.0;
  e = psub(por(biased, pset1<Packet>(kTwo52)), pset1<Packet>(kTwo52 + 1022.0));
  pbarrier(e);  // Keep -ffast-math from combining the bias with a small log2(m).
  const Packet mask = pset1frombits<Packet>(numext::uint64_t(0x7ff0000000000000ull));
  return por(unary_pow::exponent_bits_sub(x, pand(shifted, mask)), pset1<Packet>(0.5));
}

// even(x^2) + x odd(x^2), with the coefficients of the highest degree first as for ppolevl.
template <typename Packet, std::size_t NumEven, std::size_t NumOdd>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_polynomial(const Packet& x, const double (&even)[NumEven],
                                                            const double (&odd)[NumOdd]) {
  const Packet x2 = pmul(x, x);
  return pmadd(x, ppolevl<Packet, int(NumOdd) - 1>::run(x2, odd), ppolevl<Packet, int(NumEven) - 1>::run(x2, even));
}

// The low bits of shifted contain n + 1023. For float inputs n can lie far outside the double range.
template <bool Clamp, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_scale(const Packet& x, const Packet& n, Packet shifted) {
#ifdef EIGEN_VECTORIZE_AVX512
  // For Packet8d alone, pldexp_fast is a single vscalef.
  EIGEN_IF_CONSTEXPR (std::is_same<Packet, Packet8d>::value) return pldexp_fast(x, n);
#endif
  EIGEN_UNUSED_VARIABLE(n);
  EIGEN_IF_CONSTEXPR (Clamp) {
    // Clamp n to [-1000, 1000]: the factor stays finite and nonzero, and the conversion to float raises FE_OVERFLOW or
    // FE_UNDERFLOW.
    const Packet lower = pset1<Packet>(6755399441055744.0 + 23.0);
    const Packet upper = pset1<Packet>(6755399441055744.0 + 2023.0);
    shifted = pmin(pmax(shifted, lower), upper);
  }
  return pmul(x, unary_pow::exponent_bits_shift_left(shifted));
}

// x^y for normal x > 0, both floats held in double. The logarithm error is amplified by at most
// |y log2(x)| ln(2) <= 150 ln(2) for a finite nonzero float result.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_float_kernel(const Packet& x, const Packet& y) {
  // n = 5, relative error 2.7e-14.
  constexpr double kLog2Even[] = {0.3199057328843109, 0.5770779423684187, 2.88539008177785};
  constexpr double kLog2Odd[] = {0.28289955656264054, 0.4122092517060287, 0.9617966941133506};
  // 2^f = 1 + u P(u) with u = f + f^2 Q(f), P and Q fitted together. dirtyinfnorm(p / 2^x - 1, E) = 7.9e-14 for the
  // expanded polynomial p.
  constexpr double kExp2Q[] = {5.1971413618947606e-05, 0.0011945806286267919, 0.016845027932244884,
                               0.17004029492975822};
  constexpr double kExp2P[] = {0.0022145547669965705, 0.12236355594155907, 0.6931471805599453, 1.0};
  const Packet one = pset1<Packet>(1.0);
  Packet e, n, f;
  const Packet m = pow_split(x, e);
  const Packet r = pdiv(psub(m, one), padd(m, one));
  const Packet t = pmul(r, r);
  const Packet p = pmul(y, pmadd(r, pow_polynomial(t, kLog2Even, kLog2Odd), e));
  const Packet shifted = absolute_split(p, n, f);
  const Packet f2 = pmul(f, f);
  const Packet q_hi = pmadd(f, pset1<Packet>(kExp2Q[0]), pset1<Packet>(kExp2Q[1]));
  const Packet q_lo = pmadd(f, pset1<Packet>(kExp2Q[2]), pset1<Packet>(kExp2Q[3]));
  const Packet u = pmadd(f2, pmadd(f2, q_hi, q_lo), f);
  return pow_scale<true>(ppolevl<Packet, 3>::run(u, kExp2P), n, shifted);
}

// The double kernel keeps a number as hi + lo. Without an FMA hi is truncated to 26 significant bits, so that a product
// of two such hi is exact. The part cut off is below 2^-25 |hi|, and its rounding errors are at most about 2^-78 |hi|.
// Where pmadd is fused, pow_factor keeps all 53 bits, and only r_hi is truncated.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_head(const Packet& x) {
  return pand(x, pset1frombits<Packet>(~numext::uint64_t(0) << 27));
}

// a - b, where -ffast-math may not merge it with the terms around it.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_exact_sub(const Packet& a, const Packet& b) {
  Packet d = psub(a, b);
  pbarrier(d);
  return d;
}

// lo = (a + b) - hi for the rounded sum hi, where a = 0 or the exponent of a is not below that of b. Exact in
// round-to-nearest, otherwise up to 2^-104 |a + b|.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_tail(const Packet& hi, const Packet& a, const Packet& b) {
  return pow_exact_sub(b, pow_exact_sub(hi, a));
}

// The factor of a head: x if pmadd is fused, else the head of x, which makes the product exact.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_factor(const Packet& x) {
  EIGEN_IF_CONSTEXPR (is_fused_madd<Packet>::value) return x;
  return pow_head(x);
}

// s_hi + s_lo = c + t p for an exact product t p. Where pmadd is fused, the product need not be exact, but s_hi has all
// 53 bits, and c - s_hi has to be exact: c = 0, or s_hi / c in [1/2, 2] (Sterbenz's lemma).
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void pow_horner_step(const Packet& t, const Packet& p, const Packet& c,
                                                           Packet& s_hi, Packet& s_lo) {
  s_hi = pow_factor(pmadd(t, p, c));
  s_lo = pmadd(t, p, pow_exact_sub(c, s_hi));
  pbarrier(s_lo);
}

// x y - z for a z close to x y and x from pow_factor or pow_head. In round-to-nearest and without underflow only the
// last operation rounds.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_residual(const Packet& x, const Packet& y, const Packet& z) {
  EIGEN_IF_CONSTEXPR (is_fused_madd<Packet>::value) return pmsub(x, y, z);
  const Packet y_hi = pow_head(y);
  Packet s = pmsub(x, y_hi, z);
  pbarrier(s);
  return pmadd(x, pow_exact_sub(y, y_hi), s);
}

// x^y for x > 0 in double. The head of log2(x) alone gives y log2(x) = n + h + d up to a small d. So 2^h, which is
// nearly the whole result, and the low part of the logarithm, which only enters d, are computed at the same time.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pow_double_kernel(Packet x, const Packet& y) {
  struct Coefficients {
    // L(t) = q(t) + (t - t0) S(t) with q = c0 + c1 t + c2 t^2 below and t0 = log2_root, the largest zero of L - q in T.
    // Relative error 6.2e-23: fpminimax(L - q, [|x - t0, (x - t0) * x, ..., (x - t0) * x^8|], [|D...|], T, absolute,
    // floating).
    double log2_root = 0.027473538710527438;
    double log2[9] = {0.17410654705612963, 0.17306086229965484,   0.1971657247308987,
                      0.22736881124404246, 0.2685548298445122,    0.32797704936987077,
                      0.4212092732737121,  -0.007130694024362199, 1.2465411361874311e-05};
    // 2^h = g + h ln2_lo + h^2 P(h) with g = g_hi below and ln2_lo = round(ln(2) - a, D, RN), absolute error 7.9e-22:
    // fpminimax(2^x, [|2, ..., 13|], [|D...|], E, absolute, floating, g + x * ln2_lo).
    // P = p2 + h^4 p1 + h^8 p0, and row i has the coefficients of the cubic p_i. This is shorter than one Horner chain.
    double exp2_even[3][2] = {{2.573511495939265e-11, 7.054893340970286e-09},
                              {1.3215486818507752e-06, 0.0001540353039336029},
                              {0.009618129107628484, -0.0018100740803279987}};
    double exp2_odd[3][2] = {{1.372094724772654e-12, 4.44552727030357e-10},
                             {1.0178086029838861e-07, 1.5252733804040014e-05},
                             {0.0013333558146428452, -0.00015995383517842005}};
    // (2^d - 1) / d, a Taylor polynomial.
    double exp2_small[4] = {0.009618129107628477, 0.05550410866482158, 0.24022650695910072, 0.6931471805599453};
    double c0 = 2.8853904242468884, c1 = 0.9615883231163025, c2 = 0.5957808196544647;
    double a = 0.693158514717652, b = 0.2420365810394287, c = 0.0556640625;
    double ln2_lo = -1.1334157706687345e-05;
  };
#if EIGEN_ARCH_ARM64 && EIGEN_COMP_CLANG && !defined(EIGEN_GPU_COMPILE_PHASE)
  // Clang (seen in 18 and 22) builds each constant it knows from up to four integer moves and a dup instead of loading
  // it, which hides most of the gain of this kernel. So it must not see that the pointer is to this table.
  static constexpr Coefficients table{};
  const Coefficients* table_ptr = &table;
  __asm__("" : "+r"(table_ptr));
  const Coefficients& coeff = *table_ptr;
#else
  constexpr Coefficients coeff{};
#endif
  constexpr double kMaxExponent = numext::numeric_limits<double>::max_exponent;
  const Packet one = pset1<Packet>(1.0);
  const Packet x_is_subnormal = pcmp_lt(x, pset1<Packet>((numext::numeric_limits<double>::min)()));
  const bool any_subnormal = predux_any(x_is_subnormal);
  if (any_subnormal) {
    // With the exponent of 1, the fraction bits of a subnormal x represent 1 + x * 2^1022.
    const Packet lifted = por(one, pand(x_is_subnormal, x));
    x = pselect(x_is_subnormal, psub(lifted, one), x);
  }
  Packet e;
  const Packet m = pow_split(x, e);
  if (any_subnormal) e = psub(e, pand(x_is_subnormal, pset1<Packet>(1022.0)));

  // r_hi + r_lo = z / (m + 1) for z = m - 1, which is exact. Here -1 / (m + 1) = (r - 1) / 2.
  const Packet half = pset1<Packet>(0.5);
  const Packet z = pow_exact_sub(m, one);
  const Packet r = pdiv(z, padd(m, one));
  const Packet r_hi = pow_head(r);
  const Packet r_lo = pmul(pmsub(half, r, half), pow_residual(r_hi, m, pow_exact_sub(z, r_hi)));

  // l_hi + l_lo = q(t) for t = r_hi^2, which is exact. As the best quadratic for L and not its start, q gives nearly
  // all of log2(x): fpminimax with n = 2, formats [|D, 26, 26|], relative error 1.2e-7.
  const Packet c0 = pset1<Packet>(coeff.c0);
  const Packet c1 = pset1<Packet>(coeff.c1);
  const Packet c2 = pset1<Packet>(coeff.c2);
  const Packet t = pmul(r_hi, r_hi);
  const Packet t_hi = pow_factor(t);
  Packet k_hi, k_lo, l_hi, l_lo;
  pow_horner_step(t_hi, c2, c1, k_hi, k_lo);
  pow_horner_step(t_hi, k_hi, c0, l_hi, l_lo);

  // Add what the cut-off bits of t, k and l contribute. The factor of r_lo in log2(x) is
  // (r q(r^2) - r_hi l_hi) / r_lo = l_hi + (r^2 + r r_hi) (c1 + c2 (r^2 + r_hi^2)).
  const Packet r2 = pmul(r, r);
  const Packet r4 = pmul(r2, r2);
  const Packet k_r = pmadd(c2, r2, k_hi);
  const Packet r_factor = pmadd(pmadd(r, r_hi, r2), k_r, l_hi);
  l_lo = pmadd(r2, k_lo, l_lo);
  EIGEN_IF_CONSTEXPR (!is_fused_madd<Packet>::value) l_lo = pmadd(pow_exact_sub(t, t_hi), k_r, l_lo);

  // log_hi + log_lo = e + r L(r^2), where log_lo follows below. For e = +-1, e - log_hi is exact because
  // |r_hi l_hi| <= 1/2. The margin is narrow: 1/2 - 5.9e-8 at m = sqrt(2) and sqrt(1/2), where q is below L. Check it
  // again after a refit of c0, c1 or c2.
  Packet log_hi, log_lo;
  pow_horner_step(r_hi, l_hi, e, log_hi, log_lo);

  // y log2(x) = n + h + d, where h is a multiple of 2^-14 with |h| <= 1/2. The sum rounds y log_hi, or pow_head(y)
  // log_hi without an FMA, to a multiple nh of 2^-14, and cutting off its 14 fraction bits gives n = floor(nh + 1/2).
  // So h is in range in every rounding mode.
  constexpr double kShift = 412316860416.0;  // 1.5 * 2^38
  constexpr double kCap = 1076.0;            // 2^-1076 and 2^1076 are out of range, also with d.
  const Packet shift = pset1<Packet>(kShift + 0.5);
  Packet shifted = pmadd(log_hi, pow_factor(y), shift);
  pbarrier(shifted);
  Packet nh = pow_exact_sub(shifted, shift);
  const Packet nh_abs = pabs(nh);
  // Leave room for d to take the exponent below -1022.
  const bool extreme = predux_any(pcmp_lt(pset1<Packet>(kMaxExponent - 2.5), nh_abs));
  if (extreme) {
    const Packet cap = pset1<Packet>(kCap);
    shifted = pmin(pmax(shifted, psub(shift, cap)), padd(shift, cap));
    nh = pow_exact_sub(shifted, shift);
  }
  const Packet n = psub(pand(shifted, pset1frombits<Packet>(~numext::uint64_t(0) << 14)), pset1<Packet>(kShift));
  const Packet h = pow_exact_sub(nh, n);

  // L(r^2) - q(r^2) = v w for v = r^2 - t0 and w = S(r^2), in steps of r^4. The difference is steepest at the end of T,
  // where the rounding error of r^2 would dominate, so v starts from the exact r_hi^2.
  const Packet v = pmadd(r_lo, padd(r, r_hi), pow_exact_sub(t, pset1<Packet>(coeff.log2_root)));
  Packet w = pset1<Packet>(coeff.log2[0]);
  w = pmadd(r4, w, ppolevl<Packet, 1>::run(r2, coeff.log2 + 1));
  w = pmadd(r4, w, ppolevl<Packet, 1>::run(r2, coeff.log2 + 3));
  w = pmadd(r4, w, ppolevl<Packet, 1>::run(r2, coeff.log2 + 5));
  w = pmadd(r4, w, ppolevl<Packet, 1>::run(r2, coeff.log2 + 7));
  log_lo = pmadd(r, pmadd(v, w, l_lo), pmadd(r_lo, r_factor, log_lo));

  // |d| < 2^-14 + 2.5e-7 |y log2(x)| < 4e-4. In round-to-nearest the first term is 2^-15.
  Packet d = pmadd(y, log_lo, pow_residual(log_hi, y, nh));
  if (extreme) d = pandnot(d, pcmp_lt(pset1<Packet>(kCap), nh_abs));

  // 2^h = g_hi + g_lo with g_hi = 1 + h (a + h (b + h c)). Here a, b and c are multiples of 2^-38, 2^-24 and 2^-10, so
  // g_hi is a multiple of 2^-52 and exact. The quadratic is again a best fit: fpminimax((2^x - 1) / x, 2,
  // [|38, 24, 10|], E, absolute, fixed). So |g_lo| < 2^-12, and its rounding errors rarely change the result.
  Packet g_hi = pmadd(h, pset1<Packet>(coeff.c), pset1<Packet>(coeff.b));
  g_hi = pmadd(h, pmadd(h, g_hi, pset1<Packet>(coeff.a)), one);
  const Packet h2 = pmul(h, h);
  const Packet h4 = pmul(h2, h2);
  Packet p = pow_polynomial(h, coeff.exp2_even[0], coeff.exp2_odd[0]);
  p = pmadd(h4, p, pow_polynomial(h, coeff.exp2_even[1], coeff.exp2_odd[1]));
  p = pmadd(h4, p, pow_polynomial(h, coeff.exp2_even[2], coeff.exp2_odd[2]));
  const Packet ln2_lo = pset1<Packet>(coeff.ln2_lo);  // ln(2) - a
  Packet g_lo = pmadd(h2, p, pmul(h, ln2_lo));

  // 2^(h + d) = 2^h + 2^h (2^d - 1).
  g_lo = pmadd(pmul(d, padd(g_hi, g_lo)), ppolevl<Packet, 3>::run(d, coeff.exp2_small), g_lo);
  pbarrier(g_lo);
  const Packet biased = padd(n, pset1<Packet>(6755399441055744.0 + 1023.0));  // 1.5 * 2^52 + 1023
  if (!extreme) return pow_scale<false>(padd(g_hi, g_lo), n, biased);

  // For a subnormal result add 2^(-1022-n) before rounding, so the low bit after scaling is exactly
  // 2^-1074. Recover the rounding error of adding the bias first.
  const Packet offset = psub(pset1<Packet>(-1022.0), n);
  const Packet under = pcmp_lt(padd(h, d), offset);
  const Packet bits = psub(pset1<Packet>(6755399441055744.0 + 1.0), n);  // low bits 1023 + offset
  const Packet bias = pand(under, unary_pow::exponent_bits_shift_left(bits));
  Packet sum = padd(bias, g_hi);
  pbarrier(sum);
  Packet tail = padd(g_lo, pow_tail(sum, bias, g_hi));
  pbarrier(tail);  // -ffast-math would add g_lo to sum first and round twice.
  Packet rounded = padd(sum, tail);
  pbarrier(rounded);
  // The scaled bias is the smallest normal. Subtract its bits to avoid subnormal arithmetic.
  return unary_pow::exponent_bits_sub(pldexp(rounded, n),
                                      pand(under, pset1<Packet>((numext::numeric_limits<double>::min)())));
}

template <typename Packet, typename Scalar = typename unpacket_traits<Packet>::type>
struct pow_kernel {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const Packet& y) {
    return pow_double_kernel(x, y);
  }
};

// Evaluates floats in the widest packet of double with no more lanes, or with std::pow where there is none.
template <typename Packet>
struct pow_kernel<Packet, float> {
  static constexpr int kSize = unpacket_traits<Packet>::size;
  static constexpr int kMaxSizeD = unpacket_traits<typename packet_traits<double>::type>::size;
  using PacketD = typename find_packet_by_size<double, (kSize < kMaxSizeD ? kSize : kMaxSizeD)>::type;
  static constexpr int kSizeD = unpacket_traits<PacketD>::size;
  static constexpr bool kHasCasts = bool(type_casting_traits<float, double>::VectorizedCast) &&
                                    bool(type_casting_traits<double, float>::VectorizedCast);
  // The number of PacketD that cover a Packet, or 0 to convert through memory where the casts are missing.
  using Halves = std::integral_constant<int, kHasCasts ? kSize / kSizeD : 0>;

  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const Packet& y) {
    return run(x, y, Halves());
  }

 private:
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE PacketD run_lower(const Packet& x, const Packet& y) {
    return pow_float_kernel(pcast<Packet, PacketD>(x), pcast<Packet, PacketD>(y));
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const Packet& y,
                                                          std::integral_constant<int, 1>) {
    return pcast<PacketD, Packet>(run_lower(x, y));
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const Packet& y,
                                                          std::integral_constant<int, 2>) {
    return pcast<PacketD, Packet>(run_lower(x, y), preverse(run_lower(preverse(x), preverse(y))));
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const Packet& y,
                                                          std::integral_constant<int, 0>) {
    EIGEN_ALIGN_MAX float xf[static_cast<std::size_t>(kSize)], yf[static_cast<std::size_t>(kSize)];
    pstoreu(xf, x);
    pstoreu(yf, y);
    EIGEN_IF_CONSTEXPR (kSizeD == 1) {
      for (int i = 0; i < kSize; ++i) xf[i] = numext::pow(xf[i], yf[i]);
      return ploadu<Packet>(xf);
    }
    EIGEN_ALIGN_MAX double xd[static_cast<std::size_t>(kSize)], yd[static_cast<std::size_t>(kSize)];
    for (int i = 0; i < kSize; ++i) xd[i] = double(xf[i]);
    for (int i = 0; i < kSize; ++i) yd[i] = double(yf[i]);
    for (int i = 0; i < kSize; i += kSizeD)
      pstoreu(xd + i, pow_float_kernel(ploadu<PacketD>(xd + i), ploadu<PacketD>(yd + i)));
    for (int i = 0; i < kSize; ++i) xf[i] = float(xd[i]);
    return ploadu<Packet>(xf);
  }
};

// Generic implementation of pow(x,y).
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS std::enable_if_t<!is_scalar<Packet>::value, Packet> generic_pow(
    const Packet& x, const Packet& y) {
  using Scalar = typename unpacket_traits<Packet>::type;

  Packet cst_inf = pinf<Packet>();
  EIGEN_FAST_MATH_CONSTANT_BARRIER(cst_inf);
  const Packet cst_zero = pset1<Packet>(Scalar(0));
  const Packet cst_one = pset1<Packet>(Scalar(1));

  // From this |y| on, x^y is 0 or inf for every |x| != 1. The |x| nearest 1 is 1 - eps/2, with |log(x)| > eps/2,
  // and |y| eps/2 >= (digits - min_exponent + 1) ln(2) takes x^y below half the smallest subnormal or past the
  // largest finite value.
  constexpr Scalar huge_exponent =
      Scalar(2 * (numext::numeric_limits<Scalar>::digits - numext::numeric_limits<Scalar>::min_exponent + 1)) *
      Scalar(EIGEN_LN2) / NumTraits<Scalar>::epsilon();
  const Packet x_abs = pabs(x);
  const Packet y_abs = pabs(y);
  const Packet y_abs_is_not_huge = pcmp_lt(y_abs, pset1<Packet>(huge_exponent));

  Packet is_regular = pand(pand(pcmp_lt(cst_zero, x), pcmp_lt(x, cst_inf)), y_abs_is_not_huge);
  EIGEN_FAST_MATH_CONSTANT_BARRIER(is_regular);
  const bool all_regular = !predux_any(pandnot(ptrue(x), is_regular));
  Packet kernel_x = x_abs, kernel_y = y;
  if (!all_regular) {
    // The kernel computes 1^0 in the lanes that are replaced below: it is slow for zeros, and NaN or huge values would
    // raise spurious exceptions.
    const Packet in_kernel = pand(pand(pcmp_lt(cst_zero, x_abs), pcmp_lt(x_abs, cst_inf)), y_abs_is_not_huge);
    kernel_x = pselect(in_kernel, x_abs, cst_one);
    kernel_y = pand(in_kernel, y);
  }
  Packet result = pow_kernel<Packet>::run(kernel_x, kernel_y);
  // The kernel does not return x^1 = x where arithmetic flushes subnormals or the rounding mode is directed.
  const Packet y_is_one = pcmp_eq(y, cst_one);
  if (all_regular) return pselect(y_is_one, x, result);

  // In the following we enforce the special case handling prescribed in
  // https://en.cppreference.com/w/cpp/numeric/math/pow.

  // Predicates for sign and magnitude of x.
  const Packet x_is_negative = pcmp_lt(x, cst_zero);
  const Packet x_is_zero = pcmp_eq(x, cst_zero);
  const Packet x_is_one = pcmp_eq(x, cst_one);
  const Packet x_has_signbit = psignbit(x);
  const Packet x_abs_gt_one = pcmp_lt(cst_one, x_abs);
  const Packet x_abs_is_inf = pcmp_eq(x_abs, cst_inf);

  // Predicates for sign and magnitude of y.
  const Packet y_abs_is_inf = pcmp_eq(y_abs, cst_inf);
  const Packet y_is_negative = pcmp_lt(y, cst_zero);
  const Packet y_is_zero = pcmp_eq(y, cst_zero);
  // Predicates for whether y is integer and odd/even.
  const Packet y_is_int = pandnot(pcmp_eq(pfloor(y), y), y_abs_is_inf);
  const Packet y_div_2 = pmul(y, pset1<Packet>(Scalar(0.5)));
  const Packet y_is_even = pcmp_eq(pfloor(y_div_2), y_div_2);
  const Packet y_is_odd_int = pandnot(y_is_int, y_is_even);

  // *  pow(base, exp) returns NaN if base is finite and negative
  //    and exp is finite and non-integer.
  // A packet comparison mask is all ones, a NaN bit pattern, so por selects NaN and pand selects a constant
  // against zero. Scalar masks hold the value one instead, but this overload takes packets only.
  result = por(pandnot(x_is_negative, y_is_int), result);

  // * pow(±0, exp), where exp is negative, finite, and is an even integer or
  // a non-integer, returns +∞
  // * pow(±0, exp), where exp is positive non-integer or a positive even
  // integer, returns +0
  // * pow(+0, exp), where exp is a negative odd integer, returns +∞
  // * pow(-0, exp), where exp is a negative odd integer, returns -∞
  // * pow(+0, exp), where exp is a positive odd integer, returns +0
  // * pow(-0, exp), where exp is a positive odd integer, returns -0
  // Sign is flipped by the rule below.
  result = pselect(x_is_zero, pand(y_is_negative, cst_inf), result);

  // pow(base, exp) returns -pow(abs(base), exp) if base has the sign bit set,
  // and exp is an odd integer exponent.
  result = pselect(pand(x_has_signbit, y_is_odd_int), pnegate(result), result);

  // * pow(base, -∞) returns +∞ for any |base|<1
  // * pow(base, -∞) returns +0 for any |base|>1
  // * pow(base, +∞) returns +0 for any |base|<1
  // * pow(base, +∞) returns +∞ for any |base|>1
  // * pow(±0, -∞) returns +∞
  // * pow(-1, +-∞) = 1
  Packet inf_y_val = pand(pxor(y_is_negative, x_abs_gt_one), cst_inf);
  inf_y_val = pselect(pcmp_eq(x, pset1<Packet>(Scalar(-1.0))), cst_one, inf_y_val);
  result = pselect(y_abs_is_not_huge, result, inf_y_val);

  // * pow(+∞, exp) returns +0 for any negative exp
  // * pow(+∞, exp) returns +∞ for any positive exp
  // * pow(-∞, exp) returns -0 if exp is a negative odd integer.
  // * pow(-∞, exp) returns +0 if exp is a negative non-integer or negative
  //     even integer.
  // * pow(-∞, exp) returns -∞ if exp is a positive odd integer.
  // * pow(-∞, exp) returns +∞ if exp is a positive non-integer or positive
  //     even integer.
  auto x_pos_inf_value = pandnot(cst_inf, y_is_negative);
  auto x_neg_inf_value = pselect(y_is_odd_int, pnegate(x_pos_inf_value), x_pos_inf_value);
  result = pselect(x_abs_is_inf, pselect(x_is_negative, x_neg_inf_value, x_pos_inf_value), result);

  // All cases of NaN inputs return NaN, except the two below. Only for NaN do the bits of |x| exceed those of infinity;
  // with -ffast-math, floating-point comparisons may take any value for NaN.
  const Packet any_is_nan =
      psignbit(por(unary_pow::exponent_bits_sub(cst_inf, x_abs), unary_pow::exponent_bits_sub(cst_inf, y_abs)));
  result = por(any_is_nan, result);

  // * pow(base, 1) returns base.
  // * pow(base, +/-0) returns 1, regardless of base, even NaN.
  // * pow(+1, exp) returns 1, regardless of exponent, even NaN.
  result = pselect(y_is_one, x, pselect(por(x_is_one, y_is_zero), cst_one, result));

  return result;
}

template <typename Scalar>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS std::enable_if_t<is_scalar<Scalar>::value, Scalar> generic_pow(
    const Scalar& x, const Scalar& y) {
  return numext::pow(x, y);
}

namespace unary_pow {

// Integer exponents up to this magnitude use repeated squaring; larger ones take generic_pow where that can represent
// them. Squaring takes one step per exponent bit and one per set bit: measured on SSE2, AVX2, AVX-512 and NEON,
// generic_pow overtakes it between 15 and 64 for float and between 15 and 200 for double. Complex bases have no packet
// generic_pow, so their limit applies to their scalar path alone.
template <typename Scalar>
constexpr numext::uint64_t max_squaring_exponent() {
  constexpr bool kIsDouble = std::is_same<typename NumTraits<Scalar>::Real, double>::value;
  EIGEN_IF_CONSTEXPR (NumTraits<Scalar>::IsComplex) return kIsDouble ? 1 << 20 : 1 << 12;
  return kIsDouble ? 128 : 64;
}

template <typename ScalarExponent, bool IsInteger = NumTraits<ScalarExponent>::IsInteger>
struct exponent_helper {
  using safe_abs_type = numext::uint64_t;
  // this routine assumes that exp is an integer of magnitude at most max_squaring_exponent() stored as a floating
  // point type
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE safe_abs_type safe_abs(const ScalarExponent& exp) {
    eigen_assert(((numext::isfinite)(exp) && exp == numext::floor(exp)) && "exp must be an integer");
    return static_cast<safe_abs_type>(numext::abs(exp));
  }
};

template <typename ScalarExponent>
struct exponent_helper<ScalarExponent, true> {
  // if `exp` is a signed integer type, cast it to its unsigned counterpart to safely store its absolute value
  // consider the (rare) case where `exp` is an int32_t: abs(-2147483648) != 2147483648
  using safe_abs_type = typename numext::get_integer_by_size<sizeof(ScalarExponent)>::unsigned_type;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE safe_abs_type safe_abs(const ScalarExponent& exp) {
    ScalarExponent mask = numext::signbit(exp);
    safe_abs_type result = safe_abs_type(exp ^ mask);
    return result + safe_abs_type(ScalarExponent(1) & mask);
  }
};

template <typename ScalarExponent, bool IsSigned = NumTraits<ScalarExponent>::IsSigned>
struct exponent_is_negative {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool run(const ScalarExponent& exponent) {
    return exponent < ScalarExponent(0);
  }
};

template <typename ScalarExponent>
struct exponent_is_negative<ScalarExponent, false> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool run(const ScalarExponent&) { return false; }
};

// Left-to-right binary exponentiation, so that the base is multiplied in as is: each step squares the running
// power and multiplies by the base when the next exponent bit is set.
template <typename AbsExponentType>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE AbsExponentType highest_set_bit(AbsExponentType m) {
  AbsExponentType bit = AbsExponentType(1);
  while ((m >> 1) >= bit) bit <<= 1;
  return bit;
}

// Repeated squaring for integer bases, wrapping on overflow like the underlying multiplication.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet int_pow_wrapping(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using ExponentHelper = exponent_helper<ScalarExponent>;
  using AbsExponentType = typename ExponentHelper::safe_abs_type;
  Packet cst_pos_one = pset1<Packet>(Scalar(1));
  if (exponent == ScalarExponent(0)) return cst_pos_one;
  eigen_assert(!exponent_is_negative<ScalarExponent>::run(exponent));

  AbsExponentType m = ExponentHelper::safe_abs(exponent);
  Packet y = x;
  for (AbsExponentType bit = highest_set_bit(m) >> 1; bit != 0; bit >>= 1) {
    y = pmul(y, y);
    if ((m & bit) != 0) y = pmul(y, x);
  }
  return y;
}

// Double-word repeated squaring needs an exact two-product and the binary layout below; it serves binary32 and
// binary64 bases, real or complex. Other bases keep plain repeated squaring.
template <typename Scalar>
struct is_double_word_base : has_iec559_binary_encoding<Scalar> {};
template <typename RealScalar>
struct is_double_word_base<std::complex<RealScalar>> : is_double_word_base<RealScalar> {};

// Whether the exponent-bit shifts and subtraction are available, even without integer_packet.
// AVX/PacketMath.h supplies them for Packet4d without AVX2, where there is no Packet4l.
template <typename Packet, typename>
struct has_exponent_bit_ops : false_type {};
template <typename Packet>
struct has_exponent_bit_ops<Packet, void_t<typename unpacket_traits<Packet>::integer_packet>> : true_type {};

template <typename Packet>
struct use_double_word : bool_constant<is_double_word_base<typename unpacket_traits<Packet>::type>::value &&
                                       has_exponent_bit_ops<typename real_view<Packet>::type>::value> {};

// ARMv7 NEON flushes subnormal float operands and results to zero in its arithmetic and comparisons; the scalar VFP
// unit, which runs the scalar path, does not. Its dispatch is also under #if EIGEN_ARCH_ARM: elsewhere, although it
// selects the unchanged path, GCC inlines the pow kernels differently.
template <typename Packet>
struct flushes_subnormals
    : bool_constant<EIGEN_ARCH_ARM && !is_scalar<Packet>::value &&
                    std::is_same<typename NumTraits<typename unpacket_traits<Packet>::type>::Real, float>::value> {};

// Declared in GenericPacketMathFunctionsFwd.h so that a backend header can override them.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet exponent_bits_shift_right(const Packet& bits) {
  using PacketI = typename unpacket_traits<Packet>::integer_packet;
  constexpr int kMantissaBits = numext::numeric_limits<typename unpacket_traits<Packet>::type>::digits - 1;
  return preinterpret<Packet>(plogical_shift_right<kMantissaBits>(preinterpret<PacketI>(bits)));
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet exponent_bits_shift_left(const Packet& bits) {
  using PacketI = typename unpacket_traits<Packet>::integer_packet;
  constexpr int kMantissaBits = numext::numeric_limits<typename unpacket_traits<Packet>::type>::digits - 1;
  return preinterpret<Packet>(plogical_shift_left<kMantissaBits>(preinterpret<PacketI>(bits)));
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet exponent_bits_sub(const Packet& a_bits, const Packet& b_bits) {
  using PacketI = typename unpacket_traits<Packet>::integer_packet;
  return preinterpret<Packet>(psub(preinterpret<PacketI>(a_bits), preinterpret<PacketI>(b_bits)));
}

// Power-of-two scaling of a real packet through its exponent bits. A finite value's magnitude is never let far
// from one, so the residuals of the double-word arithmetic stay normal (a subnormal residual costs a microcode
// assist on x86 for every operation that touches it) and no intermediate overflows or underflows.
template <typename Packet>
struct binary_exponent_scaling {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Bits = std::make_unsigned_t<typename make_integer<Scalar>::type>;
  static constexpr int kMantissaBits = numext::numeric_limits<Scalar>::digits - 1;
  static constexpr int kBias = numext::numeric_limits<Scalar>::max_exponent - 1;
  static constexpr Bits kExponentMask = ((Bits(1) << (CHAR_BIT * sizeof(Scalar) - kMantissaBits - 1)) - Bits(1))
                                        << kMantissaBits;
  // 2^kMantissaBits: or-ing an integer below 2^kMantissaBits into its low bits adds that integer to it.
  static constexpr Bits kMagicBits = Bits(kBias + kMantissaBits) << kMantissaBits;

  // For a normal x = m * 2^e with 2 <= |m| < 4, returns 2^-e and sets e (as a floating-point value). The
  // target [2, 4) rather than [1, 2) keeps 2^-e a normal number for every x.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet inverse_scale(const Packet& x, Packet& e) {
    Packet exponent_bits = pand(x, pset1frombits<Packet>(kExponentMask));
    Packet biased = exponent_bits_shift_right(exponent_bits);
    Packet magic = pset1frombits<Packet>(kMagicBits);
    e = psub(por(biased, magic), padd(magic, pset1<Packet>(Scalar(kBias + 1))));
    // 2^(bias + 1 - E) has biased exponent 2 * bias + 1 - E, in [1, 2 * bias] for a normal x.
    Packet two_bias_plus_one = pset1frombits<Packet>(Bits(2 * kBias + 1) << kMantissaBits);
    return exponent_bits_sub(two_bias_plus_one, exponent_bits);
  }

  // x * 2^e for the scaled power, whose |x| is below 2^62: beyond the clamp the result is infinite or zero
  // either way, and the scalar pldexp converts the exponent to int. Below kZeroBelow the result rounds to zero,
  // which multiplying by zero gives exactly, whereas pldexp would underflow through several subnormal
  // intermediates, each a microcode assist on x86.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet scale_result(const Packet& x, const Packet& e) {
    constexpr int kLimit = 4 * numext::numeric_limits<Scalar>::max_exponent;
    constexpr int kZeroBelow =
        numext::numeric_limits<Scalar>::min_exponent - numext::numeric_limits<Scalar>::digits - 64;
    Packet zero_below = pset1<Packet>(Scalar(kZeroBelow));
    Packet value = pselect(pcmp_lt(e, zero_below), pmul(x, pzero(x)), x);
    Packet exponent = pmin(pmax(e, zero_below), pset1<Packet>(Scalar(kLimit)));
#if EIGEN_ARCH_ARM
    return with_subnormals(value, exponent, pldexp(value, exponent), flushes_subnormals<Packet>());
#else
    return pldexp(value, exponent);
#endif
  }

  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet with_subnormals(const Packet&, const Packet&, const Packet& r,
                                                                      false_type) {
    return r;
  }
  // A flushing pldexp returns zero where x * 2^e lies below the smallest normal, i.e. t = |x| * 2^(e - min_exponent +
  // digits) < 2^kMantissaBits. Rounded once, as pldexp rounds, that is k * 2^(min_exponent - digits) for k = rint(t) <=
  // 2^kMantissaBits, the bit pattern of its magnitude. Only lanes with |r| < min are scaled, as elsewhere the scaling
  // can overflow and its conversion raise FE_INVALID, and of those only lanes with t < 2^kMantissaBits are rebuilt:
  // pldexp also zeroes some normal x * 2^e through a flushed partial product (2^-124 * 2^-1 in float).
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet with_subnormals(const Packet& x, const Packet& e, const Packet& r,
                                                                      true_type) {
    using PacketI = typename unpacket_traits<Packet>::integer_packet;
    constexpr int kShift = numext::numeric_limits<Scalar>::digits - numext::numeric_limits<Scalar>::min_exponent;
    Packet below = pcmp_lt(pabs(r), pset1<Packet>((numext::numeric_limits<Scalar>::min)()));
    if (!predux_any(below)) return r;
    Packet t = pldexp(pand(below, pabs(x)), padd(e, pset1<Packet>(Scalar(kShift))));
    Packet k = preinterpret<Packet>(pcast<Packet, PacketI>(print(t)));
    Packet rebuilt = pand(below, pcmp_lt(t, pset1<Packet>(Scalar(Bits(1) << kMantissaBits))));
    return pselect(rebuilt, por(k, pand(x, pset1<Packet>(Scalar(-0.0)))), r);
  }

  // Whether a lane is subnormal, tested on its bits, as a flushing comparison reads a subnormal as zero.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_subnormal(const Packet& x) {
    using PacketI = typename unpacket_traits<Packet>::integer_packet;
    using Int = typename unpacket_traits<PacketI>::type;
    PacketI magnitude = preinterpret<PacketI>(pandnot(x, pset1<Packet>(Scalar(-0.0))));
    PacketI subnormal =
        pand(pcmp_lt(pzero(magnitude), magnitude), pcmp_lt(magnitude, pset1<PacketI>(Int(1) << kMantissaBits)));
    return predux_any(preinterpret<Packet>(subnormal));
  }

  // Factors x = m * 2^e with 2 <= |m| < 4 for a finite, nonzero x, where m = (x * lift) * scale: lift is 2^digits
  // for a subnormal x and one otherwise, and both products are exact. Zero and infinity make m NaN (their scale
  // is infinite, respectively zero), which the callers resolve at the end; NaN stays NaN.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void input_scale(const Packet& x, Packet& lift, Packet& scale,
                                                                Packet& e) {
    constexpr int kDigits = numext::numeric_limits<Scalar>::digits;
    Packet is_subnormal = pcmp_lt(pabs(x), pset1<Packet>((numext::numeric_limits<Scalar>::min)()));
    lift = pselect(is_subnormal, pset1<Packet>(Scalar(Bits(1) << kDigits)), pset1<Packet>(Scalar(1)));
    scale = inverse_scale(pmul(x, lift), e);
    e = psub(e, pselect(is_subnormal, pset1<Packet>(Scalar(kDigits)), pzero(x)));
  }
};

// The running power of repeated squaring: a double word {hi, lo} times 2^exponent, with the exponent kept as a
// floating-point value that is exact while the result is finite, plus what a zero or infinite base turns into:
// itself, or its reciprocal, with the sign dropped for an even exponent. Such a base makes hi NaN from the input
// scaling on, and a finite nonzero base cannot make hi NaN or zero since the scaled power stays within 2^(+-62),
// so result() substitutes the special value exactly where hi is NaN or zero. (A zero hi would also lose its sign
// in the double-word sums.) NaN needs nothing: it propagates.
template <typename Packet, bool IsComplex = NumTraits<typename unpacket_traits<Packet>::type>::IsComplex>
struct repeated_squaring_ops {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Scaling = binary_exponent_scaling<Packet>;
  using Bound = Packet;
  struct State {
    Packet hi, lo, exponent, special;
  };
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_subnormal(const Packet& x) { return Scaling::any_subnormal(x); }
  // Whether a finite nonzero base has a power r below the smallest normal.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_below_normal(const Packet& x, const Packet& r) {
    Packet abs_x = pabs(x);
    Packet regular = pand(pcmp_lt(pzero(x), abs_x), pcmp_lt(abs_x, pinf<Packet>()));
    return predux_any(pand(regular, pcmp_lt(pabs(r), pset1<Packet>((numext::numeric_limits<Scalar>::min)()))));
  }
  // Whether every lane lies within [1/bound, bound], where the power and its residuals stay normal without scaling.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool in_range(const Packet& x, const Packet& bound) {
    Packet abs_x = pabs(x);
    Packet out = por(pcmp_lt(pmul(abs_x, bound), pset1<Packet>(Scalar(1))), pcmp_lt_or_nan(bound, abs_x));
    return !predux_any(out);
  }
  template <typename Count>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE State base(const Packet& x, bool reciprocal, bool scaled, const Count&) {
    State b;
    b.lo = pzero(x);
    if (!scaled) {
      b.hi = x;
      b.exponent = pzero(x);
      b.special = x;
      return b;
    }
    Packet lift, scale;
    Scaling::input_scale(x, lift, scale, b.exponent);
    b.hi = pmul(pmul(x, lift), scale);
    b.special = reciprocal ? pdiv(pset1<Packet>(Scalar(1)), x) : x;
    return b;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void multiply(State& y, const State& b) {
    fast_twoprod(y.hi, y.lo, b.hi, b.lo, y.hi, y.lo);
    y.exponent = padd(y.exponent, b.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void square(State& y) { multiply(y, y); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void renormalize(State& y) {
    Packet e;
    Packet scale = Scaling::inverse_scale(y.hi, e);
    y.hi = pmul(y.hi, scale);
    y.lo = pmul(y.lo, scale);
    y.exponent = padd(y.exponent, e);
  }
  // 1/(hi + lo) = q + e*q with q = 1/hi and e = 1 - q*(hi + lo), where 1 - p_hi is exact as p_hi is within rounding
  // of 1.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void invert(State& y, bool) {
    Packet cst_pos_one = pset1<Packet>(Scalar(1));
    Packet q = pdiv(cst_pos_one, y.hi);
    Packet p_hi, p_lo;
    twoprod(q, y.hi, p_hi, p_lo);
    Packet e = psub(psub(psub(cst_pos_one, p_hi), p_lo), pmul(q, y.lo));
    fast_twosum(q, pmul(e, q), y.hi, y.lo);
    y.exponent = pnegate(y.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet result(const Packet&, const State& y, const State& b, bool odd,
                                                             bool scaled) {
    if (!scaled) return y.hi;
    Packet use_special = por(pisnan(y.hi), pcmp_eq(y.hi, pzero(y.hi)));
    return pselect(use_special, odd ? b.special : pabs(b.special), Scaling::scale_result(y.hi, y.exponent));
  }
  // Zero, infinite and NaN bases are resolved by the special value in result().
  struct SpecialBases {
    static constexpr bool any = false;
  };
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE SpecialBases special_bases(const Packet&, bool) {
    return SpecialBases();
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet without_special_bases(const Packet& x, const SpecialBases&) {
    return x;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet with_special_bases(const Packet& r, const SpecialBases&, bool) {
    return r;
  }
};

// The real and imaginary parts of a complex value or packet as two values of a real representation R, on which
// the complex algorithm below runs component-wise. For a complex packet R is its interleaved real view with both
// lanes of a pair holding the same component, so every lane operation applies to the pair at once.
template <typename Packet, bool IsScalar = is_scalar<Packet>::value>
struct complex_components {
  using Scalar = typename unpacket_traits<Packet>::type;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using R = typename unpacket_traits<Packet>::as_real;
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R flip(const R& x) { return pcplxflip(Packet(x)).v; }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R odd_lanes() {
    return pcmp_eq(pset1<Packet>(Scalar(0, 1)).v, pset1<R>(RealScalar(1)));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void split(const Packet& z, R& re, R& im) {
    R odd = odd_lanes();
    re = pselect(odd, flip(z.v), z.v);
    im = pselect(odd, z.v, flip(z.v));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet join(const R& re, const R& im) {
    return Packet(pselect(odd_lanes(), im, re));
  }
  // max(|re|, |im|) in both lanes of each pair.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R magnitude(const Packet& z) {
    R abs_z = pabs(z.v);
    return pmax(abs_z, flip(abs_z));
  }
  // min(|re|, |im|) in both lanes of each pair.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R minor_magnitude(const Packet& z) {
    R abs_z = pabs(z.v);
    return pmin(abs_z, flip(abs_z));
  }
  // Whether a component exceeds bound or is NaN, in its own lane: pmax need not propagate NaN.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R exceeds(const Packet& z, const R& bound) {
    return pcmp_lt_or_nan(bound, pabs(z.v));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_zero(const Packet& z) {
    return predux_any(pcmp_eq(z.v, pzero(z.v)));
  }
  // In both lanes of each pair: both components zero; a component infinite; a component NaN and none infinite.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void special_masks(const Packet& z, R& zero, R& inf, R& nan) {
    R zero_lane = pcmp_eq(z.v, pzero(z.v));
    R inf_lane = pcmp_eq(pabs(z.v), pinf<R>());
    R nan_lane = pisnan(z.v);
    zero = pand(zero_lane, flip(zero_lane));
    inf = por(inf_lane, flip(inf_lane));
    nan = pandnot(por(nan_lane, flip(nan_lane)), inf);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet replace(const R& mask, const Scalar& value, const Packet& z) {
    return Packet(pselect(mask, pset1<Packet>(value).v, z.v));
  }
};

template <typename Scalar>
struct complex_components<Scalar, true> {
  using R = typename NumTraits<Scalar>::Real;
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void split(const Scalar& z, R& re, R& im) {
    re = numext::real(z);
    im = numext::imag(z);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar join(const R& re, const R& im) { return Scalar(re, im); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R magnitude(const Scalar& z) {
    return numext::maxi(numext::abs(numext::real(z)), numext::abs(numext::imag(z)));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R minor_magnitude(const Scalar& z) {
    return numext::mini(numext::abs(numext::real(z)), numext::abs(numext::imag(z)));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R exceeds(const Scalar& z, const R& bound) {
    return por(pcmp_lt_or_nan(bound, numext::abs(numext::real(z))),
               pcmp_lt_or_nan(bound, numext::abs(numext::imag(z))));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_zero(const Scalar& z) {
    return numext::real(z) == R(0) || numext::imag(z) == R(0);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void special_masks(const Scalar& z, R& zero, R& inf, R& nan) {
    R re = numext::real(z), im = numext::imag(z);
    bool is_inf = (numext::isinf)(re) || (numext::isinf)(im);
    zero = re == R(0) && im == R(0) ? R(1) : R(0);
    inf = is_inf ? R(1) : R(0);
    nan = !is_inf && ((numext::isnan)(re) || (numext::isnan)(im)) ? R(1) : R(0);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar replace(const R& mask, const Scalar& value, const Scalar& z) {
    return mask != R(0) ? value : z;
  }
};

// Complex bases keep the real and imaginary parts as separate double words sharing one exponent, scaled by the
// larger component: z^2 = (a^2 - b^2) + 2ab i is three products and a product (a + bi)(c + di) four. Either
// component may legitimately be zero. Zero and infinite bases are the two points 0 and infinity of the extended
// complex plane, as std::proj sees it: every value with an infinite component, a NaN one included, is the same
// infinity, +inf + 0i. So a zero base gives +0 + 0i for n > 0 and +inf + 0i for n < 0, an infinite base the reverse,
// whatever the signs of their zeros; a base with a NaN component and no infinite one gives NaN + NaN i. std::pow
// leaves all of these to the implementation, and libstdc++'s follow its evaluation order: 1/0 = inf + nan i,
// (-inf + 2i)^3 = nan + inf i.
template <typename Packet>
struct repeated_squaring_ops<Packet, true> {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Real = typename NumTraits<Scalar>::Real;
  using Components = complex_components<Packet>;
  using R = typename Components::R;
  using Scaling = binary_exponent_scaling<R>;
  using Bound = R;
  // Lanes marked `separated` hold only the larger component L (a, or bi) of z = L (1 + delta); the power is
  // L^n (1 + i c) with i c = n delta, c = (coefficient_hi + coefficient_lo) 2^coefficient_exponent (see base()).
  struct State {
    R re_hi, re_lo, im_hi, im_lo, exponent;
    R separated, coefficient_hi, coefficient_lo, coefficient_exponent;
    bool any_separated;
    bool negative, any_zero;
  };
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_subnormal(const Packet& x) {
    return Scaling::any_subnormal(x.v);
  }
  // A complex power has no single-operation form for the scalar path to round differently.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_below_normal(const Packet&, const Packet&) { return false; }
  // The scaled power never falls below 2 in magnitude, like its base, whose larger component L is in [2, 4), so a
  // smaller component s >= 2^kSeparationExponent keeps normal residuals through the loop and through invert(). Below
  // that the base is separated (see base()): with |s / L| < 2^(kSeparationExponent - 1), first order is exact to within
  // (n s / L)^2 / 2 < u/4 for every n < 2^64.
  static constexpr int kSeparationExponent =
      numext::numeric_limits<Real>::min_exponent + numext::numeric_limits<Real>::digits + 8;
  // Whether every lane's max(|re|, |im|), and min(|re|, |im|) unless zero, lie within [1/bound, bound], where the
  // power and its residuals stay normal without scaling. A zero component stays exactly zero in every power.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool in_range(const Packet& x, const R& bound) {
    R magnitude = Components::magnitude(x);
    R minor = Components::minor_magnitude(x);
    R one = pset1<R>(Real(1));
    R out = por(pcmp_lt(pmul(magnitude, bound), one), Components::exceeds(x, bound));
    out = por(out, pandnot(pcmp_lt(pmul(minor, bound), one), pcmp_eq(minor, pzero(minor))));
    return predux_any(out) == false;
  }
  template <typename Count>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE State base(const Packet& x, bool reciprocal, bool scaled,
                                                          const Count& m) {
    State b;
    b.any_separated = false;
    R re, im;
    Components::split(x, re, im);
    b.negative = reciprocal;
    b.any_zero = Components::any_zero(x);
    b.re_lo = b.im_lo = pzero(re);
    if (!scaled) {
      b.re_hi = re;
      b.im_hi = im;
      b.exponent = pzero(re);
      return b;
    }
    R lift, scale;
    Scaling::input_scale(Components::magnitude(x), lift, scale, b.exponent);
    R wr = pmul(pmul(re, lift), scale), wi = pmul(pmul(im, lift), scale);
    // Both components take the larger one's scale, under which a nonzero smaller component s far below the larger
    // one L would lose its residuals (see kSeparationExponent). Then z = L (1 + delta) with |delta| tiny and
    // z^n = L^n (1 + n delta) to working precision: the power runs on L alone and result() adds L^n n delta, with
    // delta = i b/a, or a/(bi) = -i a/b, and -delta for a negative exponent.
    R separation =
        pset1frombits<R>(typename Scaling::Bits(Scaling::kBias + kSeparationExponent) << Scaling::kMantissaBits);
    R zero = pzero(wr);
    R re_separated = pandnot(pcmp_lt(pabs(wr), separation), pcmp_eq(re, zero));
    R im_separated = pandnot(pcmp_lt(pabs(wi), separation), pcmp_eq(im, zero));
    b.separated = por(re_separated, im_separated);
    b.any_separated = predux_any(b.separated);
    if (b.any_separated) {
      R s_lift, s_scale, s_exponent, count_exponent;
      Scaling::input_scale(pselect(im_separated, im, re), s_lift, s_scale, s_exponent);
      R s = pmul(pmul(pselect(im_separated, im, re), s_lift), s_scale);
      // The count n is a double word too, as Real(n) is inexact beyond 2^digits: its leading digits, which Real
      // holds exactly, and the rest.
      numext::uint64_t n = numext::uint64_t(m);
      numext::uint64_t unit = highest_set_bit(n) >> (numext::numeric_limits<Real>::digits - 1);
      numext::uint64_t n_hi = unit > 1 ? n & ~(unit - 1) : n;
      R count_hi = pset1<R>(Real(n_hi)), count_lo = pset1<R>(Real(n - n_hi));
      R count_scale = Scaling::inverse_scale(count_hi, count_exponent);
      // The coefficient n s / L is a double word so that result() rounds the added component once: the ratio
      // q + (s - q L) / L, where s - q L = (s - p_hi) - p_lo is exact, times the count. The scaled |s / L| is in
      // (1/2, 2) and the scaled count in [2, 4); an eighth keeps |c hi| within 2^62.
      R l = pselect(im_separated, wr, wi);
      R q = pdiv(s, l);
      R p_hi, p_lo, c_hi, c_lo;
      twoprod(q, l, p_hi, p_lo);
      R q_lo = pdiv(psub(psub(s, p_hi), p_lo), l);
      R scaled_count = pmul(count_hi, count_scale);
      R scaled_count_lo = pmul(count_lo, count_scale);
      twoprod(scaled_count, q, c_hi, c_lo);
      fast_twosum(c_hi, pmadd(scaled_count, q_lo, pmadd(scaled_count_lo, q, c_lo)), p_hi, p_lo);
      R sign = pselect(im_separated, pset1<R>(Real(reciprocal ? -0.125 : 0.125)),
                       pset1<R>(Real(reciprocal ? 0.125 : -0.125)));
      b.coefficient_hi = pmul(p_hi, sign);
      b.coefficient_lo = pmul(p_lo, sign);
      b.coefficient_exponent = padd(padd(psub(s_exponent, b.exponent), count_exponent), pset1<R>(Real(3)));
      wr = pselect(re_separated, zero, wr);
      wi = pselect(im_separated, zero, wi);
    }
    b.re_hi = wr;
    b.im_hi = wi;
    return b;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void square(State& y) {
    R a_hi, a_lo, c_hi, c_lo, p_hi, p_lo;
    fast_twoprod(y.re_hi, y.re_lo, y.re_hi, y.re_lo, a_hi, a_lo);
    fast_twoprod(y.im_hi, y.im_lo, y.im_hi, y.im_lo, c_hi, c_lo);
    fast_twoprod(y.re_hi, y.re_lo, y.im_hi, y.im_lo, p_hi, p_lo);
    twodiff(a_hi, a_lo, c_hi, c_lo, y.re_hi, y.re_lo);
    y.im_hi = padd(p_hi, p_hi);
    y.im_lo = padd(p_lo, p_lo);
    y.exponent = padd(y.exponent, y.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void multiply(State& y, const State& b) {
    R ac_hi, ac_lo, bd_hi, bd_lo, ad_hi, ad_lo, bc_hi, bc_lo;
    fast_twoprod(y.re_hi, y.re_lo, b.re_hi, b.re_lo, ac_hi, ac_lo);
    fast_twoprod(y.im_hi, y.im_lo, b.im_hi, b.im_lo, bd_hi, bd_lo);
    fast_twoprod(y.re_hi, y.re_lo, b.im_hi, b.im_lo, ad_hi, ad_lo);
    fast_twoprod(y.im_hi, y.im_lo, b.re_hi, b.re_lo, bc_hi, bc_lo);
    twodiff(ac_hi, ac_lo, bd_hi, bd_lo, y.re_hi, y.re_lo);
    twosum(ad_hi, ad_lo, bc_hi, bc_lo, y.im_hi, y.im_lo);
    y.exponent = padd(y.exponent, b.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void renormalize(State& y) {
    R e;
    R scale = Scaling::inverse_scale(pmax(pabs(y.re_hi), pabs(y.im_hi)), e);
    y.re_hi = pmul(y.re_hi, scale);
    y.re_lo = pmul(y.re_lo, scale);
    y.im_hi = pmul(y.im_hi, scale);
    y.im_lo = pmul(y.im_lo, scale);
    y.exponent = padd(y.exponent, e);
  }
  // 1/y = q + e*q with q = conj(w)/|w|^2 = qr - qi i for w = y_hi, and e = 1 - q*y = er - t i, of order u and formed
  // from exact products. |w|^2 cannot over- or underflow for a renormalized or an unscaled power. Up to terms in y_lo:
  //   er = 1 - (a + c), a = qr*wr >= 0, c = qi*wi >= 0: a + c is within a few ulps of 1, so 1 - s_hi is exact.
  //   t = b - d, b = qr*wi, d = qi*wr: within a factor of 2 of each other or both zero, so b_hi - d_hi is exact.
  // e is the residual of the rounded q, so q must not be fused into the sums that apply the correction.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void invert(State& y, bool scaled) {
    if (scaled) renormalize(y);
    R one = pset1<R>(Real(1)), wr = y.re_hi, wi = y.im_hi;
    R inv = pdiv(one, pmadd(wr, wr, pmul(wi, wi)));
    R qr = unfused_product(wr, inv), qi = unfused_product(wi, inv);
    R a_hi, a_lo, b_hi, b_lo, c_hi, c_lo, d_hi, d_lo, s_hi, s_lo;
    twoprod(qr, wr, a_hi, a_lo);
    twoprod(qi, wi, c_hi, c_lo);
    twoprod(qr, wi, b_hi, b_lo);
    twoprod(qi, wr, d_hi, d_lo);
    fast_twosum(pmax(a_hi, c_hi), pmin(a_hi, c_hi), s_hi, s_lo);
    R er_lo = padd(padd(a_lo, c_lo), pmadd(qr, y.re_lo, pmul(qi, y.im_lo)));
    R t_lo = padd(psub(b_lo, d_lo), pmsub(qr, y.im_lo, pmul(qi, y.re_lo)));
    R er = psub(psub(psub(one, s_hi), s_lo), er_lo);
    R t = padd(psub(b_hi, d_hi), t_lo);
    fast_twosum(qr, pmsub(er, qr, pmul(t, qi)), y.re_hi, y.re_lo);
    fast_twosum(pnegate(qi), pnmsub(er, qi, pmul(t, qr)), y.im_hi, y.im_lo);
    y.exponent = pnegate(y.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet result(const Packet& x, const State& y, const State& b, bool odd,
                                                             bool scaled) {
    if (!scaled) {
      R re = y.re_hi, im = y.im_hi;
      if (b.any_zero) zero_component_signs(x, b.negative, odd, re, im);
      return Components::join(re, im);
    }
    R re = Scaling::scale_result(y.re_hi, y.exponent);
    R im = Scaling::scale_result(y.im_hi, y.exponent);
    if (b.any_separated) {
      // L^n is real or imaginary, and i c L^n fills the component it leaves exactly zero.
      R e = padd(y.exponent, b.coefficient_exponent);
      R zero = pzero(re);
      R re_hi, re_lo, im_hi, im_lo;
      fast_twoprod(b.coefficient_hi, b.coefficient_lo, y.im_hi, y.im_lo, re_hi, re_lo);
      fast_twoprod(b.coefficient_hi, b.coefficient_lo, y.re_hi, y.re_lo, im_hi, im_lo);
      re = pselect(pand(b.separated, pcmp_eq(y.re_hi, zero)), Scaling::scale_result(pnegate(re_hi), e), re);
      im = pselect(pand(b.separated, pcmp_eq(y.im_hi, zero)), Scaling::scale_result(im_hi, e), im);
    }
    if (b.any_zero) zero_component_signs(x, b.negative, odd, re, im);
    return Components::join(re, im);
  }
  // Zero, infinite and NaN bases are replaced by 1 + i before the loop, so that they neither force the scaled loop on
  // their packet nor come back NaN, and their results are set at the end (see the comment above the struct). 1 + i
  // has no zero component, which would take the packet through zero_component_signs. Every one of them fails
  // in_range, so only a packet bound for the scaled loop is checked, and only whether there are any is carried through
  // the loop.
  struct SpecialBases {
    Packet x;
    bool any;
  };
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE SpecialBases special_bases(const Packet& x, bool scaled) {
    SpecialBases special;
    special.x = x;
    special.any = false;
    if (scaled) {
      R zero, inf, nan;
      Components::special_masks(x, zero, inf, nan);
      special.any = predux_any(por(por(zero, inf), nan));
    }
    return special;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet without_special_bases(const Packet& x,
                                                                            const SpecialBases& special) {
    if (!special.any) return x;
    R zero, inf, nan;
    Components::special_masks(x, zero, inf, nan);
    return Components::replace(por(por(zero, inf), nan), Scalar(1, 1), x);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet with_special_bases(const Packet& r, const SpecialBases& special,
                                                                         bool negative) {
    if (!special.any) return r;
    R zero, inf, nan;
    Components::special_masks(special.x, zero, inf, nan);
    Real real_inf = NumTraits<Real>::infinity(), real_nan = NumTraits<Real>::quiet_NaN();
    Packet out = Components::replace(negative ? zero : inf, Scalar(real_inf, Real(0)), r);
    out = Components::replace(negative ? inf : zero, Scalar(0), out);
    return Components::replace(nan, Scalar(real_nan, real_nan), out);
  }
  // A base with one component s = +-0 is the limit of L (1 + i t), with t = s/L for a real L and -s/b for L = bi,
  // so z^n = L^n (1 + i n t): the zero component of the power has the sign of i n t L^n, which the double-word sums
  // lose (-0 + 0 = +0). Sign bits combine by xor; a scalar comparison mask is one rather than all ones, so masks
  // select.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void zero_component_signs(const Packet& x, bool negative, bool odd,
                                                                         R& re, R& im) {
    R zero = pzero(re);
    R x_re, x_im;
    Components::split(x, x_re, x_im);
    R imaginary = pcmp_eq(x_re, zero);
    R one_zero = pxor(imaginary, pcmp_eq(x_im, zero));
    R minus_zero = pset1<R>(Real(-0.0));
    // i^2 = -1 from t for L = bi and from i t L^n for an imaginary power cancel for odd n.
    R power_imaginary = odd ? imaginary : zero;
    R n_sign = negative ? minus_zero : zero;
    R extra = odd ? n_sign : pselect(imaginary, pxor(n_sign, minus_zero), n_sign);
    R sign = pxor(pand(pxor(pxor(x_re, x_im), pselect(power_imaginary, im, re)), minus_zero), extra);
    re = pselect(pand(one_zero, power_imaginary), sign, re);
    im = pselect(pandnot(one_zero, power_imaginary), sign, im);
  }
};

// Plain repeated squaring for the remaining floating-point bases.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_plain(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using ExponentHelper = exponent_helper<ScalarExponent>;
  using AbsExponentType = typename ExponentHelper::safe_abs_type;
  if (exponent == ScalarExponent(0)) return pset1<Packet>(Scalar(1));

  Packet base = exponent_is_negative<ScalarExponent>::run(exponent) ? pdiv(pset1<Packet>(Scalar(1)), x) : x;
  AbsExponentType m = ExponentHelper::safe_abs(exponent);
  Packet y = base;
  for (AbsExponentType bit = highest_set_bit(m) >> 1; bit != 0; bit >>= 1) {
    y = pmul(y, y);
    if ((m & bit) != 0) y = pmul(y, base);
  }
  return y;
}

// Repeated squaring for a binary32 or binary64 base, real or complex, carried in double-word arithmetic. Plain
// repeated squaring doubles the accumulated rounding error at every squaring, so its error grows like n * u for
// x^n. Keeping the running power as an unevaluated sum {hi, lo} bounds each step's relative error by about
// 5 * u^2 (fast_twoprod; measured at most 4.98 * u^2 per squaring), so the result is correctly rounded unless the
// exact power lies within about 5 * n * u^2 of a rounding boundary, and stays within 1 ulp up to
// n = max_squaring_exponent() for float. For a complex base the bound is normwise, relative to |z^n|, as
// a^2 - b^2 and ac - bd can cancel, and the n u^2 term passes u/2 as |n| approaches 1/u: (0.6 + 0.8i)^n in
// complex<float> is 0.2 u off at n = 4096, 0.5 u at 2^24 and 4.2 u at 2^31 - 1. The power is scaled by powers of
// two throughout and only the final pldexp can overflow or underflow.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_double_word(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using ExponentHelper = exponent_helper<ScalarExponent>;
  using AbsExponentType = typename ExponentHelper::safe_abs_type;
  using Ops = repeated_squaring_ops<Packet>;
  if (exponent == ScalarExponent(0)) return pset1<Packet>(Scalar(1));

  bool negative = exponent_is_negative<ScalarExponent>::run(exponent);
  AbsExponentType m = ExponentHelper::safe_abs(exponent);
  bool odd = (m & AbsExponentType(1)) != 0;
  if (m == AbsExponentType(1) && !negative) return x;
  // A real x^-1 and x^2 are a single correctly rounded operation, which is what the double word would produce. On
  // ARMv7 NEON pdiv is a refined reciprocal estimate instead.
  EIGEN_IF_CONSTEXPR (!NumTraits<Scalar>::IsComplex) {
    if (m == AbsExponentType(1) && !flushes_subnormals<Packet>::value) return pdiv(pset1<Packet>(Scalar(1)), x);
    if (m == AbsExponentType(2) && !negative) return pmul(x, x);
  }
  AbsExponentType top = highest_set_bit(m);

  // Bases whose magnitude lies within 2^(+-B) for B = budget / |n| keep every power up to x^n and its residuals
  // normal: |x^n| <= 2^budget < max and u * |x^n| >= 2^(min_exponent - 1), the smallest normal, so the loop
  // needs neither scaling nor exponents and the result is hi itself. A complex base is tested on both nonzero
  // components, as every term a^k b^(n-k) of its power must stay normal too; its magnitude exceeds the larger one
  // by up to sqrt(2), so B is one less to absorb sqrt(2)^n (an exhausted budget therefore admits nothing). Its
  // reciprocal power forms the norm |x^n|^2 <= 2^(2 kNormBudget), and has a smaller component of at least about
  // |s / L| |L|^-n >= 2^(-(n + 2) B), which must keep its residual normal too. Zero, infinity and NaN fail the test.
  using Real = typename NumTraits<Scalar>::Real;
  using RealBits = std::make_unsigned_t<typename make_integer<Real>::type>;
  constexpr int kBudget = -(numext::numeric_limits<Real>::min_exponent + numext::numeric_limits<Real>::digits);
  constexpr int kMantissaBits = numext::numeric_limits<Real>::digits - 1;
  constexpr RealBits kBiasBits = RealBits(numext::numeric_limits<Real>::max_exponent - 1);
  constexpr int kNormBudget = (numext::numeric_limits<Real>::max_exponent - 1) / 2;
  int n = numext::uint64_t(m) > numext::uint64_t(kBudget) ? kBudget + 1 : int(m);
  int b = kBudget / n;
  EIGEN_IF_CONSTEXPR (NumTraits<Scalar>::IsComplex) {
    if (negative) b = numext::mini(kNormBudget / n, kBudget / (n + 2));
    b -= 1;
  }
  // A flushing packet always scales: the budget keeps the unscaled power normal, but not all of its residuals.
  EIGEN_IF_CONSTEXPR (flushes_subnormals<Packet>::value) b = -1;
  typename Ops::Bound bound =
      pset1frombits<typename Ops::Bound>(RealBits(kBiasBits + RealBits(b < 0 ? 0 : b)) << kMantissaBits);
  bool scaled = b < 0 || !Ops::in_range(x, bound);
  // Zero, infinite and NaN bases are never in range, so only a packet bound for the scaled loop can hold one.
  typename Ops::SpecialBases special = Ops::special_bases(x, scaled);
  Packet x_regular = Ops::without_special_bases(x, special);
  if (special.any) scaled = b < 0 || !Ops::in_range(x_regular, bound);

  typename Ops::State base = Ops::base(x_regular, negative, scaled, m);
  typename Ops::State y = base;
  // The scaled base and a renormalized power, whose larger component is in [2, 4), are below 2^c for c = 2, or 2.5 if
  // complex. A step takes |y| < 2^e to |y| < 2^(2 e + c), so four steps keep |y| below 2^62, or 2^78 if complex.
  constexpr int kRenormalizationSteps = 4;
  int steps_since_renormalization = 0;
  for (AbsExponentType bit = top >> 1; bit != 0; bit >>= 1) {
    Ops::square(y);
    if ((m & bit) != 0) Ops::multiply(y, base);
    if (scaled && ++steps_since_renormalization == kRenormalizationSteps) {
      Ops::renormalize(y);
      steps_since_renormalization = 0;
    }
  }
  // Not (1/x)^n, which would multiply the relative error of the double word 1/x, of order u^2, by n.
  if (negative) Ops::invert(y, scaled);
  return Ops::with_special_bases(Ops::result(x_regular, y, base, odd, scaled), special, negative);
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE Packet int_pow_lanewise(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar values[unpacket_traits<Packet>::size];
  pstore(values, x);
  for (Scalar& value : values) value = int_pow_double_word(value, exponent);
  return pload<Packet>(values);
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_double_word(const Packet& x, const ScalarExponent& exponent,
                                                                 false_type) {
  return int_pow_double_word(x, exponent);
}

// A flushing packet is computed lane by lane on scalars, whose arithmetic does not flush, where it holds a subnormal
// base, which the comparisons, magnitudes and scalings of the base would all read as zero, or where a real x^-1 or x^2
// falls below the smallest normal: the scalar path rounds those once, as 1/x and x * x do.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_double_word(const Packet& x, const ScalarExponent& exponent,
                                                                 true_type) {
  using Ops = repeated_squaring_ops<Packet>;
  if (Ops::any_subnormal(x)) return int_pow_lanewise(x, exponent);
  Packet r = int_pow_double_word(x, exponent);
  if (exponent_helper<ScalarExponent>::safe_abs(exponent) <= 2 && Ops::any_below_normal(x, r))
    return int_pow_lanewise(x, exponent);
  return r;
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow(const Packet& x, const ScalarExponent& exponent, true_type) {
#if EIGEN_ARCH_ARM
  return int_pow_double_word(x, exponent, flushes_subnormals<Packet>());
#else
  return int_pow_double_word(x, exponent);
#endif
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow(const Packet& x, const ScalarExponent& exponent, false_type) {
  return int_pow_plain(x, exponent);
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow(const Packet& x, const ScalarExponent& exponent) {
  return int_pow(x, exponent, use_double_word<Packet>());
}

// The largest integer-valued floating-point exponent that repeated squaring handles; beyond it generic_pow takes
// over. Plain squaring is accurate to a few ulps only for small exponents.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool use_repeated_squaring(const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  return use_double_word<Packet>::value ? numext::abs(exponent) <= ScalarExponent(max_squaring_exponent<Scalar>())
                                        : (exponent <= ScalarExponent(7) && exponent >= ScalarExponent(-3));
}

// The same for an exponent of integer type, which repeated squaring handles exactly whatever its size: generic_pow
// only takes over where the exponent converts exactly to the base type.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool use_repeated_squaring_for_integer(const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  constexpr numext::uint64_t kExactLimit = numext::uint64_t(1) << numext::numeric_limits<Scalar>::digits;
  return exponent_helper<ScalarExponent>::safe_abs(exponent) > kExactLimit ||
         use_repeated_squaring<Packet>(static_cast<Scalar>(exponent));
}

#if defined(EIGEN_GPU_COMPILE_PHASE)
// p + e := p * factor + correction, unevaluated.
template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void compensated_multiply(Scalar& p, Scalar& e, const Scalar& factor,
                                                                const Scalar& correction) {
  const Scalar product = p * factor;
  e = twoprod_low_fma(p, factor, product) + correction;
  p = product;
}

// x^n for |n| >= 2 by repeated squaring of an unevaluated sum p + e, where e collects the rounding errors of p:
//   (p + e) * (b + c) = p * b + (e * b + p * c) + e * c.
// Dropping e * c leaves a relative error of about (n * u)^2 / 2 ahead of the single rounding of the last product, so
// x^n is correctly rounded for all but the hardest cases, unless the errors of the products are themselves subnormal.
// S. Graillat, "Accurate Floating-Point Product and Exponentiation", IEEE Trans. Comput. 58(7), 2009;
// P. Kornerup et al., "Computing Correctly Rounded Integer Powers in Floating-Point Arithmetic",
// ACM Trans. Math. Softw. 37(1), 2010.
template <typename Scalar, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar int_pow_compensated(const Scalar& x, const ScalarExponent& exponent) {
  using AbsExponentType = typename exponent_helper<ScalarExponent>::safe_abs_type;
  const AbsExponentType m = exponent_helper<ScalarExponent>::safe_abs(exponent);
  const bool negative = exponent_is_negative<ScalarExponent>::run(exponent);
  const Scalar base = negative ? Scalar(1) / x : x;
  const Scalar base_error = negative ? numext::fma(Scalar(-base), x, Scalar(1)) * base : Scalar(0);
  Scalar p = base, e = base_error, factor, correction;
  for (AbsExponentType bit = highest_set_bit(m) >> 1;; bit >>= 1) {
    factor = p;
    correction = Scalar(2) * p * e;
    if ((m & bit) != 0) {
      compensated_multiply(p, e, factor, correction);
      factor = base;
      correction = e * base;
      if (negative) correction += p * base_error;
    }
    if (bit == 1) break;
    compensated_multiply(p, e, factor, correction);
  }
  // The fma rounds the last product once. The correction is not finite for an infinite or NaN p, and added to a zero
  // product it can lose the product's sign.
  const Scalar product = p * factor;
  return (numext::isfinite)(correction) && product != Scalar(0) ? numext::fma(p, factor, correction) : product;
}

// x^n on a device for a float or double base. CUDA's pow is measured at up to 2.2 ulp for float and 1.5 ulp for double.
// Compensated squaring costs no more than it, on compute capability 7.5 and 8.9, up to n = 31 for float and 1023 for
// double, and at most 2.2 times as much for float up to 1023.
template <typename Scalar, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar device_int_pow(const Scalar& x, const ScalarExponent& exponent) {
  static_assert(is_scalar<Scalar>::value, "device packets are evaluated lane by lane");
  constexpr numext::uint64_t kExactLimit = numext::uint64_t(1) << numext::numeric_limits<Scalar>::digits;
  const numext::uint64_t m = exponent_helper<ScalarExponent>::safe_abs(exponent);
  // 1/x, 1, x and x * x are correctly rounded.
  if (m <= (exponent_is_negative<ScalarExponent>::run(exponent) ? 1u : 2u)) return int_pow_plain(x, exponent);
  if (m < 1024) return int_pow_compensated(x, exponent);
#if defined(EIGEN_CUDA_ARCH) && EIGEN_COMP_CLANG && !EIGEN_COMP_NVCC
  // Clang fuses operations inside CUDA's powf, which is then off by up to 65 ulp.
  EIGEN_IF_CONSTEXPR (std::is_same<Scalar, float>::value) return int_pow_double_word(x, exponent);
#endif
  if (m <= kExactLimit) return numext::pow(x, static_cast<Scalar>(exponent));
  return int_pow_double_word(x, exponent);
}
#endif

template <typename ScalarExponent, std::enable_if_t<NumTraits<ScalarExponent>::IsInteger, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool is_two(const ScalarExponent& exponent) {
  // ScalarExponent(2) is 1 for bool.
  return ScalarExponent(2) != ScalarExponent(1) && exponent == ScalarExponent(2);
}

// Compares the bits: with -ffast-math, NaN == 2 can hold.
template <typename ScalarExponent, std::enable_if_t<!NumTraits<ScalarExponent>::IsInteger, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool is_two(const ScalarExponent& exponent) {
  using Bits = typename numext::get_integer_by_size<sizeof(ScalarExponent)>::unsigned_type;
  return numext::bit_cast<Bits>(exponent) == numext::bit_cast<Bits>(ScalarExponent(2));
}

// Whether x^exponent is x * x correctly rounded. A complex product is not, and a flushing packet loses subnormals.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool squares_directly(const ScalarExponent& exponent) {
  return !NumTraits<typename unpacket_traits<Packet>::type>::IsComplex && !flushes_subnormals<Packet>::value &&
         is_two(exponent);
}

template <typename Packet, typename ScalarExponent,
          std::enable_if_t<NumTraits<typename unpacket_traits<Packet>::type>::IsSigned, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet handle_negative_exponent(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;

  // signed integer base, signed integer exponent case

  // This routine handles negative exponents.
  // The return value is either 0, 1, or -1.
  Packet cst_pos_one = pset1<Packet>(Scalar(1));
  const bool exponent_is_odd = exponent % ScalarExponent(2) != ScalarExponent(0);
  const Packet exp_is_odd = exponent_is_odd ? ptrue<Packet>(x) : pzero<Packet>(x);

  const Packet abs_x = pabs(x);
  const Packet abs_x_is_one = pcmp_eq(abs_x, cst_pos_one);

  Packet result = pselect(exp_is_odd, x, abs_x);
  result = pselect(abs_x_is_one, result, pzero<Packet>(x));
  return result;
}

template <typename Packet, typename ScalarExponent,
          std::enable_if_t<!NumTraits<typename unpacket_traits<Packet>::type>::IsSigned, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet handle_negative_exponent(const Packet& x, const ScalarExponent&) {
  using Scalar = typename unpacket_traits<Packet>::type;

  // unsigned integer base, signed integer exponent case

  // This routine handles negative exponents.
  // The return value is either 0 or 1

  const Scalar pos_one = Scalar(1);

  const Packet cst_pos_one = pset1<Packet>(pos_one);

  const Packet x_is_one = pcmp_eq(x, cst_pos_one);

  return pand(x_is_one, x);
}

}  // end namespace unary_pow

template <typename Packet, typename ScalarExponent, bool ExponentIsSigned>
struct unary_pow_impl<Packet, ScalarExponent, false, false, ExponentIsSigned> {
  using Scalar = typename unpacket_traits<Packet>::type;
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, const ScalarExponent& exponent) {
    if (unary_pow::squares_directly<Packet>(exponent)) return pmul(x, x);
    const bool exponent_is_integer = (numext::isfinite)(exponent) && numext::round(exponent) == exponent;
    return exponent_is_integer && unary_pow::use_repeated_squaring<Packet>(exponent)
               ? unary_pow::int_pow(x, exponent)
               : generic_pow(x, pset1<Packet>(exponent));
  }
};

template <typename Packet, typename ScalarExponent, bool ExponentIsSigned>
struct unary_pow_impl<Packet, ScalarExponent, false, true, ExponentIsSigned> {
  using Scalar = typename unpacket_traits<Packet>::type;
  // Only real float and double bases with double-word support fall back to generic_pow for large exponents:
  // complex bases have no vectorized generic_pow, and the bases left without double-word support (half,
  // bfloat16, the SYCL float and double packets) have no packet generic_pow either, so their squaring loop -- at
  // most 64 steps -- is all there is. CUDA and HIP device code has rules of its own, in device_int_pow.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, const ScalarExponent& exponent) {
    if (unary_pow::squares_directly<Packet>(exponent)) return pmul(x, x);
    return run(x, exponent,
               bool_constant < unary_pow::use_double_word<Packet>::value && !NumTraits<Scalar>::IsComplex > ());
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, const ScalarExponent& exponent, true_type) {
#if defined(EIGEN_GPU_COMPILE_PHASE)
    return unary_pow::device_int_pow(x, exponent);
#else
    return unary_pow::use_repeated_squaring_for_integer<Packet>(exponent)
               ? unary_pow::int_pow(x, exponent)
               : generic_pow(x, pset1<Packet>(static_cast<Scalar>(exponent)));
#endif
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, const ScalarExponent& exponent, false_type) {
    return unary_pow::int_pow(x, exponent);
  }
};

template <typename Packet, typename ScalarExponent>
struct unary_pow_impl<Packet, ScalarExponent, true, true, true> {
  using Scalar = typename unpacket_traits<Packet>::type;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const ScalarExponent& exponent) {
    if (exponent < ScalarExponent(0)) {
      return unary_pow::handle_negative_exponent(x, exponent);
    } else {
      return unary_pow::int_pow_wrapping(x, exponent);
    }
  }
};

template <typename Packet, typename ScalarExponent>
struct unary_pow_impl<Packet, ScalarExponent, true, true, false> {
  using Scalar = typename unpacket_traits<Packet>::type;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const ScalarExponent& exponent) {
    return unary_pow::int_pow_wrapping(x, exponent);
  }
};

}  // end namespace internal
}  // end namespace Eigen

#endif  // EIGEN_ARCH_GENERIC_PACKET_MATH_POW_H
