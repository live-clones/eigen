// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "fp_control.h"

#if defined(EIGEN_HAS_ARM64_FP16_SCALAR_ARITHMETIC) && EIGEN_HAS_ARM64_FP16_SCALAR_ARITHMETIC
EIGEN_DONT_INLINE half fp16_underflow_probe(half normal_min, half one_half) { return normal_min * one_half; }

// Volatile dispatch prevents constant-propagation clones from bypassing the changed FPCR.
using Fp16UnderflowProbe = half (*)(half, half);
static Fp16UnderflowProbe volatile fp16_underflow_probe_runtime = &fp16_underflow_probe;

void scoped_flush_to_zero_fp16() {
  const half normal_min = (std::numeric_limits<half>::min)();
  const half one_half(0.5f);
  const half underflow_before = fp16_underflow_probe_runtime(normal_min, one_half);
  bool flush_to_zero_supported = false;
  {
    Eigen::ScopedFlushToZero flush_to_zero;
    flush_to_zero_supported = flush_to_zero.isSupported();
    VERIFY(flush_to_zero_supported);
    VERIFY_IS_EQUAL(static_cast<float>(fp16_underflow_probe_runtime(normal_min, one_half)), 0.0f);
  }
  VERIFY_IS_EQUAL(static_cast<float>(fp16_underflow_probe_runtime(normal_min, one_half)),
                  static_cast<float>(underflow_before));
}
#endif

template <typename RealScalar>
void stable_normalize_fastmath() {
  using Vector2 = Matrix<RealScalar, 2, 1>;
  using Complex = std::complex<RealScalar>;
  using ComplexVector1 = Matrix<Complex, 1, 1>;
  using std::sqrt;

  const RealScalar highest = (std::numeric_limits<RealScalar>::max)();
  const RealScalar smallest = (std::numeric_limits<RealScalar>::min)();
  const RealScalar inv_sqrt_two = RealScalar(1) / sqrt(RealScalar(2));
  const Vector2 expected = Vector2::Constant(inv_sqrt_two);

  Vector2 large = Vector2::Constant(highest);
  VERIFY_IS_APPROX(large.stableNormalized(), expected);
  large.stableNormalize();
  VERIFY_IS_APPROX(large, expected);

  Vector2 small = Vector2::Constant(smallest);
  VERIFY_IS_APPROX(small.stableNormalized(), expected);
  small.stableNormalize();
  VERIFY_IS_APPROX(small, expected);

  ComplexVector1 complex_large;
  complex_large(0) = Complex(highest, highest);
  const Complex expected_complex(inv_sqrt_two, inv_sqrt_two);
  VERIFY_IS_APPROX(complex_large.stableNormalized()(0), expected_complex);
  complex_large.stableNormalize();
  VERIFY_IS_APPROX(complex_large(0), expected_complex);
}

template <typename RealScalar>
void stable_norm_ftz_boundaries() {
  using Vector2 = Matrix<RealScalar, 2, 1>;
  using VectorX = Matrix<RealScalar, Dynamic, 1>;
  using std::sqrt;

  const RealScalar normal_min = (std::numeric_limits<RealScalar>::min)();
  const RealScalar inv_sqrt_two = RealScalar(1) / sqrt(RealScalar(2));
  const Vector2 expected_normalized = Vector2::Constant(inv_sqrt_two);
  Vector2 reciprocal_boundary = Vector2::Constant(RealScalar(1) / normal_min);

  const Index block_size = 4096;
  const RealScalar large = RealScalar(128) * sqrt(normal_min);
  const RealScalar small = RealScalar(0.5) * sqrt(normal_min);
  VectorX mixed = VectorX::Constant(block_size, small);
  mixed(0) = large;
  const RealScalar expected_norm = large * sqrt(RealScalar(1) + RealScalar(block_size - 1) / RealScalar(65536));

  const RealScalar underflow_before = underflowProbe<RealScalar>();
  bool flush_to_zero_supported = false;
  {
    Eigen::ScopedFlushToZero flush_to_zero;
    flush_to_zero_supported = flush_to_zero.isSupported();
    if (flush_to_zero_supported) VERIFY_IS_EQUAL(underflowProbe<RealScalar>(), RealScalar(0));
    VERIFY_IS_APPROX(reciprocal_boundary.stableNormalized(), expected_normalized);
    reciprocal_boundary.stableNormalize();
    VERIFY_IS_APPROX(reciprocal_boundary, expected_normalized);
    VERIFY_IS_APPROX(mixed.stableNorm(), expected_norm);
  }
  if (flush_to_zero_supported) VERIFY_IS_EQUAL(underflowProbe<RealScalar>(), underflow_before);
}

template <typename RealScalar>
void stable_norm_multiblock_fastmath() {
  using VectorX = Matrix<RealScalar, Dynamic, 1>;
  using std::sqrt;

  const Index block_size = 4096;
  const RealScalar scale = sqrt((std::numeric_limits<RealScalar>::max)());
  VectorX input = VectorX::Zero(2 * block_size);
  input(0) = scale;
  input.tail(block_size).setConstant(scale / RealScalar(128));
  const RealScalar expected = scale * sqrt(RealScalar(1.25));
  VERIFY_IS_APPROX(input.stableNorm(), expected);
}

// lpNorm() near both ends of the range, where fast-math can form a subnormal or an infinite reciprocal.
template <typename RealScalar>
void lp_norm_fastmath() {
  using VectorX = Matrix<RealScalar, Dynamic, 1>;
  using Complex = std::complex<RealScalar>;
  const RealScalar highest = (std::numeric_limits<RealScalar>::max)();
  const RealScalar smallest = (std::numeric_limits<RealScalar>::min)();
  const RealScalar cbrt_nine = std::cbrt(RealScalar(9));
  const RealScalar root_seventeen = std::pow(RealScalar(17), RealScalar(1e-3));
  for (const RealScalar c : {highest * RealScalar(0.4), std::sqrt(highest), std::sqrt(smallest)}) {
    VERIFY_IS_APPROX((VectorX::Constant(9, c).template lpNorm<3>()), c * cbrt_nine);
    VERIFY_IS_APPROX((VectorX::Constant(17, c).template lpNorm<1000>()), c * root_seventeen);
  }
  // Compare multiples of the smallest normal number: near it, FTZ flushes the difference that VERIFY_IS_APPROX takes.
  const RealScalar inv_smallest = RealScalar(1) / smallest;
  VERIFY_IS_APPROX((VectorX::Constant(9, smallest).template lpNorm<3>()) * inv_smallest, cbrt_nine);
  VERIFY_IS_APPROX((VectorX::Constant(17, smallest).template lpNorm<1000>()) * inv_smallest, root_seventeen);
  // Subnormal coefficients, 0.75 smallest, with a normal norm. FTZ would flush the product.
  using Binary = internal::binary_floating_point_traits<RealScalar>;
  const RealScalar subnormal = numext::bit_cast<RealScalar>(Binary::kExponentUnit / 4 * 3);
  VERIFY_IS_APPROX((VectorX::Constant(16, subnormal).template lpNorm<3>()) * inv_smallest,
                   RealScalar(0.75) * std::cbrt(RealScalar(16)));
  // (s / s)^p with a rounded 1 / s is far from 1 for this p.
  for (int k = 64; k < 128; ++k) {
    const RealScalar c = highest / RealScalar(k);
    VERIFY_IS_APPROX((VectorX::Constant(128, c).template lpNorm<(std::numeric_limits<int>::max)() - 1>()), c);
  }
  // The largest coefficient has a subnormal reciprocal, and the others contribute 16 (0.4)^3.
  VectorX x = VectorX::Constant(17, highest * RealScalar(0.28));
  x(5) = highest * RealScalar(0.7);
  VERIFY_IS_APPROX(x.template lpNorm<3>(), highest * RealScalar(0.7) * std::cbrt(RealScalar(2.024)));
  const Matrix<Complex, 2, 1> z(Complex(highest * RealScalar(0.6), highest * RealScalar(0.45)), Complex(1));
  VERIFY_IS_APPROX(z.template lpNorm<3>(), highest * RealScalar(0.75));
  VERIFY_IS_APPROX((Matrix<RealScalar, 2, 1>(highest * RealScalar(0.9), RealScalar(1)).template lpNorm<10>()),
                   highest * RealScalar(0.9));
}

EIGEN_DECLARE_TEST(stable_norm_fastmath) {
  CALL_SUBTEST_1(lp_norm_fastmath<float>());
  CALL_SUBTEST_2(lp_norm_fastmath<double>());
  CALL_SUBTEST_1(stable_normalize_fastmath<float>());
  CALL_SUBTEST_2(stable_normalize_fastmath<double>());
  CALL_SUBTEST_1(stable_norm_multiblock_fastmath<float>());
  CALL_SUBTEST_2(stable_norm_multiblock_fastmath<double>());
  CALL_SUBTEST_1(stable_norm_ftz_boundaries<float>());
  CALL_SUBTEST_2(stable_norm_ftz_boundaries<double>());
#if defined(EIGEN_HAS_ARM64_FP16_SCALAR_ARITHMETIC) && EIGEN_HAS_ARM64_FP16_SCALAR_ARITHMETIC
  CALL_SUBTEST_1(scoped_flush_to_zero_fp16());
#endif
}
