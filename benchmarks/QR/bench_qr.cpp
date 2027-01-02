// Benchmarks for QR decompositions.
//
// Tests HouseholderQR, ColPivHouseholderQR, FullPivHouseholderQR, and COD.
// Both square and tall-thin matrix shapes are tested.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/QR>
#include <algorithm>
#include <complex>
#include <numeric>
#include <random>
#include <vector>

using namespace Eigen;

template <typename QR>
EIGEN_DONT_INLINE void do_compute(QR& qr, const typename QR::MatrixType& A) {
  qr.compute(A);
}

// --- HouseholderQR ---

template <typename Scalar>
static void BM_HouseholderQR(benchmark::State& state) {
  const Index rows = state.range(0);
  const Index cols = state.range(1);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  Mat A = Mat::Random(rows, cols);
  HouseholderQR<Mat> qr(rows, cols);
  for (auto _ : state) {
    do_compute(qr, A);
    benchmark::DoNotOptimize(qr.matrixQR().data());
  }
  state.SetItemsProcessed(state.iterations());
}

// --- ColPivHouseholderQR ---

template <typename Scalar>
static void BM_ColPivHouseholderQR(benchmark::State& state) {
  const Index rows = state.range(0);
  const Index cols = state.range(1);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  Mat A = Mat::Random(rows, cols);
  ColPivHouseholderQR<Mat> qr(rows, cols);
  for (auto _ : state) {
    do_compute(qr, A);
    benchmark::DoNotOptimize(qr.matrixQR().data());
  }
  state.SetItemsProcessed(state.iterations());
}

// --- RandColPivHouseholderQR ---

template <typename Scalar>
static void BM_RandColPivHouseholderQR(benchmark::State& state) {
  const Index rows = state.range(0);
  const Index cols = state.range(1);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  Mat A = Mat::Random(rows, cols);
  RandColPivHouseholderQR<Mat> qr(rows, cols);
  qr.setSeed(0xbe9c4);
  for (auto _ : state) {
    do_compute(qr, A);
    benchmark::DoNotOptimize(qr.matrixQR().data());
  }
  state.SetItemsProcessed(state.iterations());
}

// --- FullPivHouseholderQR ---

// Calls compute(j) for each of `count` inputs, in a new order on every pass. Otherwise the branch predictor memorizes
// the pivots of the inputs.
template <typename Compute>
static void run_shuffled(benchmark::State& state, Index count, Compute compute) {
  std::vector<Index> order(static_cast<std::size_t>(count));
  std::iota(order.begin(), order.end(), Index(0));
  std::mt19937 generator(1);
  for (auto _ : state) {
    state.PauseTiming();
    std::shuffle(order.begin(), order.end(), generator);
    state.ResumeTiming();
    for (Index j : order) compute(j);
  }
  state.SetItemsProcessed(state.iterations() * count);
}

// As many inputs as fit into 4 MiB, at least 1 and at most 512.
template <typename Scalar>
static Index input_count(Index size) {
  return std::max<Index>(1, std::min<Index>(512, (Index(1) << 22) / (size * Index(sizeof(Scalar)))));
}

template <typename Scalar>
static void BM_FullPivHouseholderQR(benchmark::State& state) {
  const Index rows = state.range(0);
  const Index cols = state.range(1);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  std::vector<Mat> inputs(static_cast<std::size_t>(input_count<Scalar>(rows * cols)));
  for (Mat& A : inputs) A = Mat::Random(rows, cols);
  FullPivHouseholderQR<Mat> qr(rows, cols);
  run_shuffled(state, static_cast<Index>(inputs.size()), [&](Index j) {
    do_compute(qr, inputs[static_cast<std::size_t>(j)]);
    benchmark::DoNotOptimize(qr.matrixQR().data());
  });
}

// --- CompleteOrthogonalDecomposition (COD) ---

template <typename Scalar>
static void BM_COD(benchmark::State& state) {
  const Index rows = state.range(0);
  const Index cols = state.range(1);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  Mat A = Mat::Random(rows, cols);
  CompleteOrthogonalDecomposition<Mat> cod(rows, cols);
  for (auto _ : state) {
    do_compute(cod, A);
    benchmark::DoNotOptimize(cod.matrixQTZ().data());
  }
  state.SetItemsProcessed(state.iterations());
}

// --- RandCompleteOrthogonalDecomposition (RandCOD) ---

template <typename Scalar>
static void BM_RandCOD(benchmark::State& state) {
  const Index rows = state.range(0);
  const Index cols = state.range(1);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  Mat A = Mat::Random(rows, cols);
  RandCompleteOrthogonalDecomposition<Mat> cod(rows, cols);
  cod.setSeed(0xbe9c4);
  for (auto _ : state) {
    do_compute(cod, A);
    benchmark::DoNotOptimize(cod.matrixQTZ().data());
  }
  state.SetItemsProcessed(state.iterations());
}

// --- QR solve ---

template <typename Scalar>
static void BM_HouseholderQR_Solve(benchmark::State& state) {
  const Index rows = state.range(0);
  const Index cols = state.range(1);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  Mat A = Mat::Random(rows, cols);
  Vec b = Vec::Random(rows);
  HouseholderQR<Mat> qr(A);
  Vec x(cols);
  for (auto _ : state) {
    x = qr.solve(b);
    benchmark::DoNotOptimize(x.data());
  }
  state.SetItemsProcessed(state.iterations());
}

template <typename Scalar>
static void BM_FullPivHouseholderQR_Solve(benchmark::State& state) {
  const Index n = state.range(0);
  const Index nrhs = state.range(1);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  Mat A = Mat::Random(n, n);
  Mat B = Mat::Random(n, nrhs);
  FullPivHouseholderQR<Mat> qr(A);
  Mat X(n, nrhs);
  for (auto _ : state) {
    X = qr.solve(B);
    benchmark::DoNotOptimize(X.data());
  }
  state.SetItemsProcessed(state.iterations());
}

// Fixed sizes, as BM_FullPivLU_SolveFixed.
template <typename Scalar, int N>
static void BM_FullPivHouseholderQR_SolveFixed(benchmark::State& state) {
  using Mat = Matrix<Scalar, N, N>;
  using Vec = Matrix<Scalar, N, 1>;
  const Mat A = Mat::Random();
  const FullPivHouseholderQR<Mat> qr(A);
  Vec b = Vec::Random();
  Vec x;
  benchmark::DoNotOptimize(qr.matrixQR().data());
  benchmark::DoNotOptimize(qr.hCoeffs().data());
  benchmark::DoNotOptimize(qr.colsPermutation().indices().data());
  benchmark::DoNotOptimize(qr.rowsTranspositions().data());
  for (auto _ : state) {
    benchmark::DoNotOptimize(b.data());
    x = qr.solve(b);
    benchmark::DoNotOptimize(x.data());
    benchmark::ClobberMemory();
  }
  if (!(A * x).isApprox(b, Scalar(1e-3))) state.SkipWithError("A x != b");
  state.SetItemsProcessed(state.iterations());
}

// --- Size configurations ---

// clang-format off
// Sizes at which the pivot search is a large part of the time
#define SMALL_QR_SIZES ->Args({2, 2})->Args({4, 4})->Args({8, 8})->Args({12, 12})->Args({16, 16})->Args({24, 24})
// Square sizes + tall-thin sizes + shapes whose last panel leaves a few columns over.
#define QR_SIZES \
    ->Args({32, 32})->Args({64, 64})->Args({80, 80})->Args({128, 128})->Args({256, 256})->Args({512, 512}) \
    ->Args({1024, 1024}) \
    ->Args({1000, 32})->Args({1000, 100})->Args({10000, 32})->Args({10000, 100})->Args({4000, 200}) \
    ->Args({10000, 10})->Args({1800, 18})->Args({26000, 26})->Args({70, 70})->Args({100, 103})

// Register: float
BENCHMARK(BM_HouseholderQR<float>) QR_SIZES ->Name("HouseholderQR_float");
BENCHMARK(BM_ColPivHouseholderQR<float>) QR_SIZES ->Args({1, 32768})->Name("ColPivHouseholderQR_float");
BENCHMARK(BM_RandColPivHouseholderQR<float>) QR_SIZES ->Args({1, 32768})->Name("RandColPivHouseholderQR_float");
BENCHMARK(BM_FullPivHouseholderQR<float>) SMALL_QR_SIZES QR_SIZES ->Name("FullPivHouseholderQR_float");
BENCHMARK(BM_COD<float>) QR_SIZES ->Name("COD_float");
BENCHMARK(BM_RandCOD<float>) QR_SIZES ->Name("RandCOD_float");
BENCHMARK(BM_HouseholderQR_Solve<float>) QR_SIZES ->Name("HouseholderQR_Solve_float");
BENCHMARK(BM_FullPivHouseholderQR_Solve<float>)->ArgsProduct({{2, 4, 8, 32, 128, 512, 1024}, {1, 16, 64}})->Name("FullPivHouseholderQR_Solve_float");
BENCHMARK(BM_FullPivHouseholderQR_SolveFixed<float, 2>)->Name("FullPivHouseholderQR_SolveFixed_float/2");
BENCHMARK(BM_FullPivHouseholderQR_SolveFixed<float, 4>)->Name("FullPivHouseholderQR_SolveFixed_float/4");
BENCHMARK(BM_FullPivHouseholderQR_SolveFixed<float, 8>)->Name("FullPivHouseholderQR_SolveFixed_float/8");

// Register: double
BENCHMARK(BM_HouseholderQR<double>) QR_SIZES ->Name("HouseholderQR_double");
BENCHMARK(BM_ColPivHouseholderQR<double>) QR_SIZES ->Name("ColPivHouseholderQR_double");
BENCHMARK(BM_RandColPivHouseholderQR<double>) QR_SIZES ->Name("RandColPivHouseholderQR_double");
BENCHMARK(BM_FullPivHouseholderQR<double>) SMALL_QR_SIZES QR_SIZES ->Name("FullPivHouseholderQR_double");
BENCHMARK(BM_COD<double>) QR_SIZES ->Name("COD_double");
BENCHMARK(BM_RandCOD<double>) QR_SIZES ->Name("RandCOD_double");
BENCHMARK(BM_HouseholderQR_Solve<double>) QR_SIZES ->Name("HouseholderQR_Solve_double");
BENCHMARK(BM_FullPivHouseholderQR_Solve<double>)->ArgsProduct({{2, 4, 8, 32, 128, 512, 1024}, {1, 16, 64}})->Name("FullPivHouseholderQR_Solve_double");
BENCHMARK(BM_FullPivHouseholderQR_SolveFixed<double, 2>)->Name("FullPivHouseholderQR_SolveFixed_double/2");
BENCHMARK(BM_FullPivHouseholderQR_SolveFixed<double, 4>)->Name("FullPivHouseholderQR_SolveFixed_double/4");
BENCHMARK(BM_FullPivHouseholderQR_SolveFixed<double, 8>)->Name("FullPivHouseholderQR_SolveFixed_double/8");

// Register: complex
BENCHMARK(BM_FullPivHouseholderQR<std::complex<float>>) SMALL_QR_SIZES QR_SIZES ->Name("FullPivHouseholderQR_complex_float");
BENCHMARK(BM_FullPivHouseholderQR<std::complex<double>>) SMALL_QR_SIZES QR_SIZES ->Name("FullPivHouseholderQR_complex_double");

#undef SMALL_QR_SIZES
#undef QR_SIZES
// clang-format on
