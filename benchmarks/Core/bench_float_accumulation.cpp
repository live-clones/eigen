// Benchmarks for the reductions of half and bfloat16, which accumulate in float
// and round once: full, fixed-size, strided and partial.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

using namespace Eigen;

template <typename MatrixType>
static MatrixType positive_random(Index rows, Index cols) {
  using Scalar = typename MatrixType::Scalar;
  return ((MatrixXf::Random(rows, cols).array() + 2.f) / 2.f).template cast<Scalar>().matrix();
}

template <typename Scalar>
static void BM_Sum(benchmark::State& state) {
  using Vector = Matrix<Scalar, Dynamic, 1>;
  const Vector x = positive_random<Vector>(state.range(0), 1);
  for (auto _ : state) benchmark::DoNotOptimize(x.sum());
}

template <typename Scalar>
static void BM_Prod(benchmark::State& state) {
  using Vector = Matrix<Scalar, Dynamic, 1>;
  const Vector x = Vector::Ones(state.range(0));
  for (auto _ : state) benchmark::DoNotOptimize(x.prod());
}

template <typename Scalar>
static void BM_Dot(benchmark::State& state) {
  using Vector = Matrix<Scalar, Dynamic, 1>;
  const Vector x = positive_random<Vector>(state.range(0), 1), y = positive_random<Vector>(state.range(0), 1);
  for (auto _ : state) benchmark::DoNotOptimize(x.dot(y));
}

template <typename Scalar>
static void BM_Norm(benchmark::State& state) {
  using Vector = Matrix<Scalar, Dynamic, 1>;
  const Vector x = positive_random<Vector>(state.range(0), 1);
  for (auto _ : state) benchmark::DoNotOptimize(x.norm());
}

// Contiguous, but known to be so only at run time.
template <typename Scalar>
static void BM_StridedSum(benchmark::State& state) {
  using Vector = Matrix<Scalar, Dynamic, 1>;
  const Vector x = positive_random<Vector>(state.range(0), 1);
  Index stride = 1;
  benchmark::DoNotOptimize(stride);
  const Map<const Vector, 0, InnerStride<>> map(x.data(), x.size(), InnerStride<>(stride));
  for (auto _ : state) benchmark::DoNotOptimize(map.sum());
}

template <typename Scalar, int Size>
static void BM_FixedSum(benchmark::State& state) {
  using Vector = Matrix<Scalar, Size, 1>;
  Vector x = positive_random<Vector>(Size, 1);
  for (auto _ : state) {
    benchmark::DoNotOptimize(x.data());
    benchmark::ClobberMemory();
    benchmark::DoNotOptimize(x.sum());
  }
}

template <typename Scalar, int Size>
static void BM_FixedDot(benchmark::State& state) {
  using Vector = Matrix<Scalar, Size, 1>;
  Vector x = positive_random<Vector>(Size, 1), y = positive_random<Vector>(Size, 1);
  for (auto _ : state) {
    benchmark::DoNotOptimize(x.data());
    benchmark::DoNotOptimize(y.data());
    benchmark::ClobberMemory();
    benchmark::DoNotOptimize(x.dot(y));
  }
}

template <typename Scalar>
static void BM_ColwiseSum(benchmark::State& state) {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const MatrixType a = positive_random<MatrixType>(state.range(0), state.range(0));
  Matrix<Scalar, 1, Dynamic> sums(a.cols());
  for (auto _ : state) {
    sums.noalias() = a.colwise().sum();
    benchmark::DoNotOptimize(sums.data());
    benchmark::ClobberMemory();
  }
}

// The columns are contiguous, but known to be so only at run time.
template <typename Scalar>
static void BM_StridedColwiseSum(benchmark::State& state) {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const MatrixType a = positive_random<MatrixType>(state.range(0), state.range(0));
  Index stride = 1;
  benchmark::DoNotOptimize(stride);
  const Map<const MatrixType, 0, Stride<Dynamic, Dynamic>> map(a.data(), a.rows(), a.cols(),
                                                               Stride<Dynamic, Dynamic>(a.outerStride(), stride));
  Matrix<Scalar, 1, Dynamic> sums(a.cols());
  for (auto _ : state) {
    sums.noalias() = map.colwise().sum();
    benchmark::DoNotOptimize(sums.data());
    benchmark::ClobberMemory();
  }
}

template <typename Scalar>
static void BM_RowwiseSum(benchmark::State& state) {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const MatrixType a = positive_random<MatrixType>(state.range(0), state.range(0));
  Matrix<Scalar, Dynamic, 1> sums(a.rows());
  for (auto _ : state) {
    sums.noalias() = a.rowwise().sum();
    benchmark::DoNotOptimize(sums.data());
    benchmark::ClobberMemory();
  }
}

// clang-format off
#define VECTOR_SIZES ->Arg(4)->Arg(16)->Arg(64)->Arg(1024)->Arg(32768)
#define MATRIX_SIZES ->Arg(32)->Arg(256)
#define BENCHMARK_ALL(SCALAR) \
  BENCHMARK(BM_Sum<SCALAR>) VECTOR_SIZES; \
  BENCHMARK(BM_Prod<SCALAR>) VECTOR_SIZES; \
  BENCHMARK(BM_Dot<SCALAR>) VECTOR_SIZES; \
  BENCHMARK(BM_Norm<SCALAR>) VECTOR_SIZES; \
  BENCHMARK(BM_StridedSum<SCALAR>) VECTOR_SIZES; \
  BENCHMARK(BM_FixedSum<SCALAR, 3>); \
  BENCHMARK(BM_FixedSum<SCALAR, 4>); \
  BENCHMARK(BM_FixedSum<SCALAR, 8>); \
  BENCHMARK(BM_FixedDot<SCALAR, 3>); \
  BENCHMARK(BM_FixedDot<SCALAR, 4>); \
  BENCHMARK(BM_FixedDot<SCALAR, 8>); \
  BENCHMARK(BM_ColwiseSum<SCALAR>) MATRIX_SIZES; \
  BENCHMARK(BM_StridedColwiseSum<SCALAR>) MATRIX_SIZES; \
  BENCHMARK(BM_RowwiseSum<SCALAR>) MATRIX_SIZES;
// clang-format on

BENCHMARK_ALL(half)
BENCHMARK_ALL(bfloat16)
