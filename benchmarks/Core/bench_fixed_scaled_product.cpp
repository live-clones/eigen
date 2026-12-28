// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

using namespace Eigen;

template <typename Mat>
struct Operands {
  Mat a = Mat::Random(), b = Mat::Random(), c = Mat::Random(), d = Mat::Random();
};

// Out of line: inlining into the timed loop changes which copies GCC removes.
template <typename Mat>
EIGEN_DONT_INLINE void scaled_product(Mat& dst, const Operands<Mat>& x) {
  using Scalar = typename Mat::Scalar;
  dst = Scalar(2) * (x.a * x.b);
}

template <typename Mat>
EIGEN_DONT_INLINE void scaled_product_sum(Mat& dst, const Operands<Mat>& x) {
  using Scalar = typename Mat::Scalar;
  dst = Scalar(2) * (x.a * x.b.adjoint() * x.c) + Scalar(4) * (x.d * x.a.adjoint() * x.c) + x.b * x.c.adjoint() * x.d;
}

template <typename Mat>
Mat reference_product(const Mat& lhs, const Mat& rhs) {
  Mat result = Mat::Zero();
  for (Index j = 0; j < rhs.cols(); ++j)
    for (Index k = 0; k < rhs.rows(); ++k)
      for (Index i = 0; i < lhs.rows(); ++i) result(i, j) += lhs(i, k) * rhs(k, j);
  return result;
}

template <typename Mat>
bool matches_reference(const Mat& dst, const Operands<Mat>& x, bool sum) {
  using Scalar = typename Mat::Scalar;
  using Real = typename NumTraits<Scalar>::Real;
  const Real a = x.a.norm(), b = x.b.norm(), c = x.c.norm(), d = x.d.norm();
  Mat expected = Scalar(2) * reference_product(x.a, x.b);
  Real magnitude = Real(2) * a * b;
  if (sum) {
    const Mat ah = x.a.adjoint(), bh = x.b.adjoint(), ch = x.c.adjoint();
    expected = Scalar(2) * reference_product(reference_product(x.a, bh), x.c);
    expected += Scalar(4) * reference_product(reference_product(x.d, ah), x.c);
    expected += reference_product(reference_product(x.b, ch), x.d);
    magnitude = Real(2) * a * b * c + Real(4) * d * a * c + b * c * d;
  }
  return (dst - expected).norm() <= Real(16 * Mat::RowsAtCompileTime) * NumTraits<Real>::epsilon() * magnitude;
}

template <typename Scalar, int N, bool Sum>
static void BM_FixedScaledProduct(benchmark::State& state) {
  using Mat = Matrix<Scalar, N, N>;
  Operands<Mat> x;
  Mat dst;
  const auto run = Sum ? scaled_product_sum<Mat> : scaled_product<Mat>;
  run(dst, x);
  if (!matches_reference(dst, x, Sum)) {
    state.SkipWithError("Scaled product disagrees with the scalar reference");
    return;
  }
  for (auto _ : state) {
    benchmark::DoNotOptimize(&x);
    run(dst, x);
    benchmark::DoNotOptimize(dst.data());
    benchmark::ClobberMemory();
  }
}

#define FIXED_SCALED_PRODUCT_SIZES(Scalar, Sum)              \
  BENCHMARK_TEMPLATE(BM_FixedScaledProduct, Scalar, 2, Sum); \
  BENCHMARK_TEMPLATE(BM_FixedScaledProduct, Scalar, 3, Sum); \
  BENCHMARK_TEMPLATE(BM_FixedScaledProduct, Scalar, 4, Sum);

FIXED_SCALED_PRODUCT_SIZES(float, false)
FIXED_SCALED_PRODUCT_SIZES(float, true)
FIXED_SCALED_PRODUCT_SIZES(double, false)
FIXED_SCALED_PRODUCT_SIZES(double, true)
FIXED_SCALED_PRODUCT_SIZES(std::complex<double>, false)
FIXED_SCALED_PRODUCT_SIZES(std::complex<double>, true)

#undef FIXED_SCALED_PRODUCT_SIZES
