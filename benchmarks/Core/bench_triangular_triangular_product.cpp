// Benchmarks for the product of two triangular views of the same side.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

using namespace Eigen;

// C and the reference are two evaluations of n-term inner products; || |A| |B| ||_F <= ||A||_F ||B||_F.
template <typename Mat>
static bool MatchesDenseProduct(benchmark::State& state, const Mat& C, const Mat& A, const Mat& B) {
  using RealScalar = typename Mat::RealScalar;
  const RealScalar bound =
      RealScalar(4) * NumTraits<RealScalar>::epsilon() * RealScalar(A.rows()) * A.norm() * B.norm();
  if (!((C - A * B).norm() <= bound)) {
    state.SkipWithError("triangular product differs from dense product");
    return false;
  }
  return true;
}

// C = A.triangularView<LhsMode>() * B.triangularView<RhsMode>()
template <typename Mat, unsigned int LhsMode, unsigned int RhsMode>
static void BM_TriTri(benchmark::State& state) {
  const Index n = state.range(0);
  const Mat A = Mat::Random(n, n), B = Mat::Random(n, n);
  Mat C(n, n);
  C.noalias() = A.template triangularView<LhsMode>() * B.template triangularView<RhsMode>();
  if (!MatchesDenseProduct(state, C, Mat(A.template triangularView<LhsMode>()),
                           Mat(B.template triangularView<RhsMode>())))
    return;
  for (auto _ : state) {
    benchmark::DoNotOptimize(A.data());
    benchmark::DoNotOptimize(B.data());
    C.noalias() = A.template triangularView<LhsMode>() * B.template triangularView<RhsMode>();
    benchmark::DoNotOptimize(C.data());
    benchmark::ClobberMemory();
  }
}

// C.triangularView<Mode>() = A.triangularView<Mode>() * B.triangularView<Mode>()
template <typename Mat, unsigned int Mode>
static void BM_TriTriToTriangle(benchmark::State& state) {
  const Index n = state.range(0);
  const Mat A = Mat::Random(n, n), B = Mat::Random(n, n);
  Mat C = Mat::Zero(n, n);
  C.template triangularView<Mode>() = A.template triangularView<Mode>() * B.template triangularView<Mode>();
  if (!MatchesDenseProduct(state, C, Mat(A.template triangularView<Mode>()), Mat(B.template triangularView<Mode>())))
    return;
  for (auto _ : state) {
    benchmark::DoNotOptimize(A.data());
    benchmark::DoNotOptimize(B.data());
    C.template triangularView<Mode>() = A.template triangularView<Mode>() * B.template triangularView<Mode>();
    benchmark::DoNotOptimize(C.data());
    benchmark::ClobberMemory();
  }
}

// clang-format off
#define TRI_TRI_SIZES \
  ->Arg(2)->Arg(4)->Arg(6)->Arg(8)->Arg(12)->Arg(16)->Arg(24)->Arg(32)->Arg(48)->Arg(64)->Arg(100)->Arg(128)->Arg(256) \
  ->Arg(512)->Arg(1000)->Arg(2048)
BENCHMARK(BM_TriTri<MatrixXf, Upper, Upper>) TRI_TRI_SIZES;
BENCHMARK(BM_TriTri<MatrixXd, Upper, Upper>) TRI_TRI_SIZES;
BENCHMARK(BM_TriTri<MatrixXd, Lower, Lower>) TRI_TRI_SIZES;
BENCHMARK(BM_TriTri<MatrixXd, UnitLower, UnitLower>) TRI_TRI_SIZES;
BENCHMARK(BM_TriTri<MatrixXcd, Upper, Upper>) TRI_TRI_SIZES;
BENCHMARK(BM_TriTri<Matrix<double, Dynamic, Dynamic, RowMajor>, Upper, Upper>) TRI_TRI_SIZES;
BENCHMARK(BM_TriTriToTriangle<MatrixXd, Upper>) TRI_TRI_SIZES;
#undef TRI_TRI_SIZES
BENCHMARK(BM_TriTri<Matrix3d, Upper, Upper>)->Arg(3);
BENCHMARK(BM_TriTri<Matrix4f, Upper, Upper>)->Arg(4);
BENCHMARK(BM_TriTri<Matrix<double, 8, 8>, Lower, Lower>)->Arg(8);
// clang-format on
