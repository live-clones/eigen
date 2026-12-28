// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <contrib/Eigen/Tensor>

template <typename Dims, bool RowMajor>
static void BM_TensorIndex(benchmark::State& state) {
  Dims dims(Eigen::Sizes<2, 3, 5, 7, 11>{});
  Eigen::array<Eigen::Index, 5> pos{{1, 1, 2, 3, 4}};
  auto offset = [&]() { return RowMajor ? dims.IndexOfRowMajor(pos) : dims.IndexOfColMajor(pos); };
  if (offset() != (RowMajor ? 1731 : 945)) {
    state.SkipWithError("Wrong tensor offset");
    return;
  }
  benchmark::DoNotOptimize(&dims);
  for (auto _ : state) {
    benchmark::DoNotOptimize(pos);
    benchmark::ClobberMemory();
    benchmark::DoNotOptimize(offset());
  }
}

using Fixed = Eigen::Sizes<2, 3, 5, 7, 11>;
using Dynamic = Eigen::DSizes<Eigen::Index, 5>;
BENCHMARK_TEMPLATE(BM_TensorIndex, Fixed, false);
BENCHMARK_TEMPLATE(BM_TensorIndex, Fixed, true);
BENCHMARK_TEMPLATE(BM_TensorIndex, Dynamic, false);
BENCHMARK_TEMPLATE(BM_TensorIndex, Dynamic, true);
