// Benchmarks for triangular and selfadjoint products whose dense operand has a Dynamic number of columns (rows, on the
// left), for one column (the vector kernels) and a few (the blocked kernels).
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

using namespace Eigen;

enum ViewProduct { TriangularLeft, TriangularRight, SelfAdjointLeft, SelfAdjointRight };

// Arguments are the size of the view and the number of columns of the operand (rows, on the left).
template <typename Scalar, ViewProduct Kind>
static void BM_OneColumnProduct(benchmark::State& state) {
  const Index n = state.range(0);
  const Index k = state.range(1);
  constexpr bool OnTheLeft = Kind == TriangularLeft || Kind == SelfAdjointLeft;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Mat a = Mat::Random(n, n);
  const Mat b = Mat::Random(OnTheLeft ? n : k, OnTheLeft ? k : n);
  Mat c(b.rows(), b.cols());
  for (auto _ : state) {
    EIGEN_IF_CONSTEXPR (Kind == TriangularLeft) c.noalias() = a.template triangularView<Lower>() * b;
    EIGEN_IF_CONSTEXPR (Kind == TriangularRight) c.noalias() = b * a.template triangularView<Upper>();
    EIGEN_IF_CONSTEXPR (Kind == SelfAdjointLeft) c.noalias() = a.template selfadjointView<Lower>() * b;
    EIGEN_IF_CONSTEXPR (Kind == SelfAdjointRight) c.noalias() = b * a.template selfadjointView<Lower>();
    benchmark::DoNotOptimize(c.data());
    benchmark::ClobberMemory();
  }
}

#define ONE_COLUMN_BENCHMARK(Scalar, Kind)                  \
  BENCHMARK(BM_OneColumnProduct<Scalar, Kind>)              \
      ->ArgsProduct({{4, 8, 16, 64, 256, 1024}, {1, 2, 8}}) \
      ->ArgNames({"n", "k"})

ONE_COLUMN_BENCHMARK(float, TriangularLeft);
ONE_COLUMN_BENCHMARK(float, TriangularRight);
ONE_COLUMN_BENCHMARK(float, SelfAdjointLeft);
ONE_COLUMN_BENCHMARK(float, SelfAdjointRight);
ONE_COLUMN_BENCHMARK(double, TriangularLeft);
ONE_COLUMN_BENCHMARK(double, TriangularRight);
ONE_COLUMN_BENCHMARK(double, SelfAdjointLeft);
ONE_COLUMN_BENCHMARK(double, SelfAdjointRight);
