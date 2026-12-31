// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Coefficient-wise quotient of a complex and a real operand of the same precision.

#include <benchmark/benchmark.h>
#include <Eigen/Core>

using namespace Eigen;

struct Quotient {
  template <typename Z, typename R>
  static EIGEN_DONT_INLINE void run(Z& out, const Z& z, const R& r) {
    out.array() = z.array() / r.array();
  }
};

struct CwiseQuotient {
  template <typename Z, typename R>
  static EIGEN_DONT_INLINE void run(Z& out, const Z& z, const R& r) {
    out = z.cwiseQuotient(r);
  }
};

template <typename Z, typename R>
static bool check(const Z& out, const Z& z, const R& r) {
  using Real = typename R::Scalar;
  for (Index i = 0; i < out.size(); ++i) {
    const std::complex<Real> expected = z(i) / r(i);
    if (!(numext::abs(out(i) - expected) <= Real(4) * NumTraits<Real>::epsilon() * numext::abs(expected))) return false;
  }
  return true;
}

template <typename Z, typename R, typename Op>
static void run(benchmark::State& state, Index rows, Index cols) {
  using Real = typename R::Scalar;
  const Z z = Z::Random(rows, cols);
  const R r = R::Random(rows, cols).array() * Real(0.5) + Real(1.5);
  Z out(rows, cols);
  Op::run(out, z, r);
  if (!check(out, z, r)) {
    state.SkipWithError("Incorrect result");
    return;
  }
  for (auto _ : state) {
    Op::run(out, z, r);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * out.size());
}

template <typename Real, typename Op>
static void BM_Vector(benchmark::State& state) {
  run<Matrix<std::complex<Real>, Dynamic, 1>, Matrix<Real, Dynamic, 1>, Op>(state, state.range(0), 1);
}

template <typename Real, typename Op>
static void BM_Matrix(benchmark::State& state) {
  run<Matrix<std::complex<Real>, Dynamic, Dynamic>, Matrix<Real, Dynamic, Dynamic>, Op>(state, state.range(0),
                                                                                        state.range(0));
}

// Small sizes, sizes in cache, and sizes past L2.
#define VECTOR_SIZES ->Arg(1)->Arg(3)->Arg(17)->Arg(64)->Arg(1024)->Arg(1 << 20)
#define REGISTER(Real, Op)                              \
  BENCHMARK_TEMPLATE(BM_Vector, Real, Op) VECTOR_SIZES; \
  BENCHMARK_TEMPLATE(BM_Matrix, Real, Op)->Arg(3)->Arg(33)->Arg(1024)
REGISTER(float, Quotient);
REGISTER(float, CwiseQuotient);
REGISTER(double, Quotient);
REGISTER(double, CwiseQuotient);
