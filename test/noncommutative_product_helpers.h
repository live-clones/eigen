// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Exact reference values for products of quaternion matrices, computed by coefficient loops that keep the factor order.
// The components are small integers, so every sum is exact.

#ifndef EIGEN_TEST_NONCOMMUTATIVE_PRODUCT_HELPERS_H
#define EIGEN_TEST_NONCOMMUTATIVE_PRODUCT_HELPERS_H

#include "NonCommutativeScalar.h"

namespace noncommutative_product {

using Scalar = noncommutative_scalar::Quaternion;
using DenseQ = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;

inline Scalar random_scalar() {
  const auto part = []() { return double(Eigen::internal::random<int>(-2, 2)); };
  const double r = part(), i = part(), j = part(), k = part();
  return Scalar(r, i, j, k);
}

template <typename MatrixType>
MatrixType random_matrix(Eigen::Index rows, Eigen::Index cols) {
  MatrixType m(rows, cols);
  for (Eigen::Index j = 0; j < cols; ++j)
    for (Eigen::Index i = 0; i < rows; ++i) m(i, j) = random_scalar();
  return m;
}

template <typename Lhs, typename Rhs>
DenseQ product(const Lhs& lhs, const Rhs& rhs) {
  DenseQ result = DenseQ::Constant(lhs.rows(), rhs.cols(), Scalar(0));
  for (Eigen::Index j = 0; j < result.cols(); ++j)
    for (Eigen::Index i = 0; i < result.rows(); ++i)
      for (Eigen::Index k = 0; k < lhs.cols(); ++k) result(i, j) += lhs(i, k) * rhs(k, j);
  return result;
}

template <typename Xpr>
DenseQ scale_left(const Scalar& s, const Xpr& xpr) {
  DenseQ result(xpr.rows(), xpr.cols());
  for (Eigen::Index j = 0; j < result.cols(); ++j)
    for (Eigen::Index i = 0; i < result.rows(); ++i) result(i, j) = s * xpr(i, j);
  return result;
}

template <typename Xpr>
DenseQ scale_right(const Xpr& xpr, const Scalar& s) {
  DenseQ result(xpr.rows(), xpr.cols());
  for (Eigen::Index j = 0; j < result.cols(); ++j)
    for (Eigen::Index i = 0; i < result.rows(); ++i) result(i, j) = xpr(i, j) * s;
  return result;
}

template <int Mode, typename MatrixType>
DenseQ triangular(const MatrixType& m) {
  DenseQ result = DenseQ::Constant(m.rows(), m.cols(), Scalar(0));
  for (Eigen::Index j = 0; j < result.cols(); ++j)
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
      if (i == j && (Mode & Eigen::UnitDiag) != 0)
        result(i, j) = Scalar(1);
      else if (i == j ? (Mode & Eigen::ZeroDiag) == 0 : (i > j) == ((Mode & Eigen::Lower) != 0))
        result(i, j) = m(i, j);
    }
  return result;
}

// Only the real part of the diagonal is used.
template <int UpLo, typename MatrixType>
DenseQ selfadjoint(const MatrixType& m) {
  DenseQ result(m.rows(), m.cols());
  for (Eigen::Index j = 0; j < result.cols(); ++j)
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
      if (i == j)
        result(i, j) = Scalar(m(i, i).r);
      else if ((i > j) == (UpLo == Eigen::Lower))
        result(i, j) = m(i, j);
      else
        result(i, j) = Eigen::numext::conj(m(j, i));
    }
  return result;
}

// dst = xpr, dst += xpr and dst -= xpr.
template <typename Dst, typename Xpr>
void verify_assignments(Dst& dst, const Xpr& xpr, const DenseQ& expected) {
  dst = xpr;
  VERIFY(DenseQ(dst) == expected);
  const DenseQ initial = random_matrix<DenseQ>(expected.rows(), expected.cols());
  dst = initial;
  dst.noalias() += xpr;
  VERIFY(DenseQ(dst) == DenseQ(initial + expected));
  dst = initial;
  dst.noalias() -= xpr;
  VERIFY(DenseQ(dst) == DenseQ(initial - expected));
}

}  // namespace noncommutative_product

#endif
