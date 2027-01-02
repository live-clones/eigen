// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_COUNTED_PIVOT_SOLVE_HELPERS_H
#define EIGEN_TEST_COUNTED_PIVOT_SOLVE_HELPERS_H

#include <Eigen/Core>

namespace Eigen {

// A random rows x cols matrix a = X Y + E, with X rows x r, Y r x cols, r in [1, min(rows, cols) - 2] and
//   E = 4 min(rows, cols) eps max|X Y| 10^-t F,  t in [t_min, t_max],  F random,
// so that |E| is near the rank threshold 4 min(rows, cols) eps max|pivot| and negligible and counted pivots interleave.
template <typename MatrixType>
MatrixType random_low_rank_plus_noise(Index rows, Index cols,
                                      typename NumTraits<typename MatrixType::Scalar>::Real t_min = 0,
                                      typename NumTraits<typename MatrixType::Scalar>::Real t_max = 1) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  const Index smalldim = (std::min)(rows, cols);
  const Index r = internal::random<Index>(1, smalldim - 2);
  MatrixType a = MatrixType::Random(rows, r) * MatrixType::Random(r, cols);
  const RealScalar noise = RealScalar(4 * smalldim) * NumTraits<RealScalar>::epsilon() * a.cwiseAbs().maxCoeff() *
                           numext::pow(RealScalar(10), -internal::random<RealScalar>(t_min, t_max));
  a += Scalar(noise) * MatrixType::Random(rows, cols);
  return a;
}

// Checks of a full-pivoting solve that uses only the set S of pivots that rank() counts, with counted(i) = (i in S)
// for the pivots i < counted.size(). For the upper factor U, each equation i in S must hold to within the backward
// error of substitution (Higham, Thm. 8.5), widened by slack_i for the rounding of the c or y that the test recomputes:
//   |(U y)_i - c_i| <= gamma (sum_j |u_ij| |y_j| + |c_i| + slack_i).

template <typename Factor, typename Vector, typename RealVector>
bool counted_upper_rows_solved(const Factor& u, const Array<bool, Dynamic, 1>& counted, const Vector& y,
                               const Vector& c, const RealVector& slack, const typename RealVector::Scalar& gamma) {
  using Scalar = typename Vector::Scalar;
  using RealScalar = typename RealVector::Scalar;
  for (Index i = 0; i < counted.size(); ++i) {
    if (!counted(i)) continue;
    Scalar residual = -c(i);
    RealScalar bound = numext::abs(c(i)) + slack(i);
    for (Index j = i; j < u.cols(); ++j) {
      residual += u(i, j) * y(j);
      bound += numext::abs(u(i, j)) * numext::abs(y(j));
    }
    if (!(numext::isfinite)(bound) || !(numext::abs(residual) <= gamma * bound)) return false;
  }
  return true;
}

template <typename Factor, typename Vector, typename RealVector>
bool counted_upper_adjoint_rows_solved(const Factor& u, const Array<bool, Dynamic, 1>& counted, const Vector& w,
                                       const Vector& c, const RealVector& slack,
                                       const typename RealVector::Scalar& gamma) {
  using Scalar = typename Vector::Scalar;
  using RealScalar = typename RealVector::Scalar;
  for (Index j = 0; j < counted.size(); ++j) {
    if (!counted(j)) continue;
    Scalar residual = -c(j);
    RealScalar bound = numext::abs(c(j)) + slack(j);
    for (Index i = 0; i <= j; ++i) {
      residual += numext::conj(u(i, j)) * w(i);
      bound += numext::abs(u(i, j)) * numext::abs(w(i));
    }
    if (!(numext::isfinite)(bound) || !(numext::abs(residual) <= gamma * bound)) return false;
  }
  return true;
}

}  // namespace Eigen

#endif  // EIGEN_TEST_COUNTED_PIVOT_SOLVE_HELPERS_H
