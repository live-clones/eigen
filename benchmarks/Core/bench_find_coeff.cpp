// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace Eigen {
namespace {

struct Abs {
  template <typename Xpr>
  static auto run(const Xpr& x) {
    return x.cwiseAbs();
  }
};
struct Exp {
  template <typename Xpr>
  static auto run(const Xpr& x) {
    return x.array().exp();
  }
};
struct Pow {
  template <typename Xpr>
  static auto run(const Xpr& x) {
    return x.array().abs().pow(typename Xpr::Scalar(1.7));
  }
};

// Calls search(j) for each of `count` inputs, in a new order on every pass. Otherwise the branch predictor memorizes
// the positions.
template <typename Search>
EIGEN_ALWAYS_INLINE void runShuffled(benchmark::State& state, Index count, Search search) {
  std::vector<Index> order(static_cast<std::size_t>(count));
  std::iota(order.begin(), order.end(), Index(0));
  std::mt19937 generator(1);
  for (auto _ : state) {
    state.PauseTiming();
    std::shuffle(order.begin(), order.end(), generator);
    state.ResumeTiming();
    for (Index j : order) search(j);
  }
  state.SetItemsProcessed(state.iterations() * count);
}

// Finds the largest coefficient of an expression of each of many vectors. If the second argument is 1, the position is
// always 0, as in the pivot search of a diagonally dominant matrix. It is not a template parameter, because a second
// caller of the search can keep it from being inlined.
template <typename Scalar, typename Op>
void BM_MaxCoeffIndex(benchmark::State& state) {
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using ConstMap = Map<const VectorType>;
  const Index size = state.range(0);
  const Index count = std::min<Index>(4096, (Index(1) << 20) / (size * Index(sizeof(Scalar))));
  MatrixType input = MatrixType::Random(size, count);
  if (state.range(1) == 1) input.row(0).setConstant(Scalar(2));
  for (Index j = 0; j < count; ++j) {
    const ConstMap x(input.data() + j * size, size);
    const VectorType y = Op::run(x);
    Index index = 0, expected = 0;
    Op::run(x).maxCoeff(&index);
    for (Index i = 1; i < size; ++i)
      if (y(i) > y(expected)) expected = i;
    // Packets and scalars can round differently.
    if (!internal::isApprox(y(index), y(expected))) {
      state.SkipWithError("index does not match the scalar reference");
      return;
    }
  }
  runShuffled(state, count, [&](Index j) {
    const ConstMap x(input.data() + j * size, size);
    Index index;
    Scalar value = Op::run(x).maxCoeff(&index);
    benchmark::DoNotOptimize(value);
    benchmark::DoNotOptimize(index);
  });
}

// The same for blocks of state.range(0) rows and state.range(1) columns, which have no linear access.
template <typename Scalar, typename Op>
void BM_MaxCoeffBlock(benchmark::State& state) {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const Index rows = state.range(0), cols = state.range(1);
  const Index count = std::min<Index>(4096, (Index(1) << 20) / (rows * cols * Index(sizeof(Scalar))));
  const MatrixType input = MatrixType::Random(rows + 1, cols * count);
  for (Index j = 0; j < count; ++j) {
    const auto x = input.block(1, j * cols, rows, cols);
    const MatrixType y = Op::run(x);
    Index row = 0, col = 0;
    Op::run(x).maxCoeff(&row, &col);
    // Packets and scalars can round differently.
    if (!internal::isApprox(y(row, col), y.maxCoeff())) {
      state.SkipWithError("position does not match the reference");
      return;
    }
  }
  runShuffled(state, count, [&](Index j) {
    Index row, col;
    Scalar value = Op::run(input.block(1, j * cols, rows, cols)).maxCoeff(&row, &col);
    benchmark::DoNotOptimize(value);
    benchmark::DoNotOptimize(row);
    benchmark::DoNotOptimize(col);
  });
}

template <int MaxDense>
void absArgs(benchmark::internal::Benchmark* b) {
  for (int first : {0, 1}) {
    for (int size = 1; size <= MaxDense; ++size) b->Args({size, first});
    for (int size : {64, 100, 256, 1000}) b->Args({size, first});
  }
}

void mathArgs(benchmark::internal::Benchmark* b) {
  for (int size : {4, 8, 9, 12, 16, 17, 33, 100}) b->Args({size, 0});
}

BENCHMARK_TEMPLATE(BM_MaxCoeffIndex, float, Abs)->Apply(absArgs<33>);
BENCHMARK_TEMPLATE(BM_MaxCoeffIndex, double, Abs)->Apply(absArgs<17>);
BENCHMARK_TEMPLATE(BM_MaxCoeffIndex, float, Exp)->Apply(mathArgs);
BENCHMARK_TEMPLATE(BM_MaxCoeffIndex, float, Pow)->Apply(mathArgs);

// Inner sizes with and without a remainder of packets and coefficients, and few outer vectors
void blockArgs(benchmark::internal::Benchmark* b) {
  for (int rows : {2, 4, 6, 8, 10, 12, 14, 16, 17, 24, 31, 32, 33, 40, 63, 64, 100}) b->Args({rows, 16});
  for (int cols : {1, 2, 4}) {
    for (int rows : {8, 64, 1000}) b->Args({rows, cols});
  }
}

BENCHMARK_TEMPLATE(BM_MaxCoeffBlock, float, Abs)->Apply(blockArgs);
BENCHMARK_TEMPLATE(BM_MaxCoeffBlock, double, Abs)->Apply(blockArgs);
BENCHMARK_TEMPLATE(BM_MaxCoeffBlock, float, Exp)->Apply(blockArgs);
BENCHMARK_TEMPLATE(BM_MaxCoeffBlock, double, Exp)->Apply(blockArgs);
BENCHMARK_TEMPLATE(BM_MaxCoeffBlock, float, Pow)->Apply(blockArgs);

}  // namespace
}  // namespace Eigen
