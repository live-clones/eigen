// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2011 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#if defined EIGEN_TEST_PART_1 || defined EIGEN_TEST_PART_2 || defined EIGEN_TEST_PART_3 || defined EIGEN_TEST_PART_4
#define EIGEN_DONT_ALIGN
#elif defined EIGEN_TEST_PART_5 || defined EIGEN_TEST_PART_6 || defined EIGEN_TEST_PART_7 || defined EIGEN_TEST_PART_8
#define EIGEN_DONT_ALIGN_STATICALLY
#endif

#include "main.h"
#include <Eigen/Dense>

template <typename MatrixType>
void dontalign(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>;
  using SquareMatrixType = Matrix<Scalar, MatrixType::RowsAtCompileTime, MatrixType::RowsAtCompileTime>;

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType a = MatrixType::Random(rows, cols);
  SquareMatrixType square = SquareMatrixType::Random(rows, rows);
  VectorType v = VectorType::Random(rows);

  const VectorType solution = square.colPivHouseholderQr().solve(v);
  // Bound the normwise backward error ||Ax-b||_2 / (||A||_F * ||x||_2 + ||b||_2) by 10*n*epsilon.
  const RealScalar scale = square.norm() * solution.norm() + v.norm();
  const RealScalar bound = RealScalar(10 * rows) * NumTraits<RealScalar>::epsilon() * scale;
  VERIFY((numext::isfinite)(bound));
  VERIFY((square * solution - v).norm() <= bound);
  square = square.inverse().eval();
  a = square * a;
  square = square * square;
  v = square * v;
  v = a.adjoint() * v;
  VERIFY(square.determinant() != Scalar(0));

  // bug 219: MapAligned() was giving an assert with EIGEN_DONT_ALIGN, because Map Flags were miscomputed
  const auto count = static_cast<std::size_t>(rows);
  Scalar* array = internal::aligned_new<Scalar>(count);
  v = VectorType::MapAligned(array, rows);
  internal::aligned_delete(array, count);

  Matrix<Scalar, Dynamic, 1> inner_v = Matrix<Scalar, Dynamic, 1>::Random(rows + 1);
  Matrix<Scalar, Dynamic, 1> inner_rep = inner_v.replicate(4, 1);
  for (Index i = 0; i < 4 * (rows + 1); ++i) VERIFY_IS_EQUAL(inner_rep(i), inner_v(i % (rows + 1)));
  const VectorType static_v = VectorType::Random(rows);
  Matrix<Scalar, Dynamic, 1> static_rep = static_v.colwise().replicate(4);
  for (Index i = 0; i < 4 * rows; ++i) VERIFY_IS_EQUAL(static_rep(i), static_v(i % rows));
}

// A product into a destination without direct access is buffered. Without static alignment, the buffer has extra
// coefficients to align it by hand, which count toward the stack limit.
void buffered_product_at_stack_limit() {
#if EIGEN_STACK_ALLOCATION_LIMIT
  constexpr int Size = EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double);
  const MatrixXd a = MatrixXd::Random(Size, 2);
  const VectorXd x = VectorXd::Random(2), product = a * x;
  VectorXd y = VectorXd::Random(Size);
  Map<Matrix<double, Size, 1>> fixed(y.data());
  fixed.reverse().noalias() = a * x;
  VERIFY_IS_APPROX(y.reverse(), product);
  fixed.reverse().noalias() += a * x;
  VERIFY_IS_APPROX(y.reverse(), 2 * product);
#endif
}

EIGEN_DECLARE_TEST(dontalign) {
#if defined EIGEN_TEST_PART_1 || defined EIGEN_TEST_PART_5
  dontalign(Matrix3d());
  dontalign(Matrix4f());
  buffered_product_at_stack_limit();
#elif defined EIGEN_TEST_PART_2 || defined EIGEN_TEST_PART_6
  dontalign(Matrix3cd());
  dontalign(Matrix4cf());
#elif defined EIGEN_TEST_PART_3 || defined EIGEN_TEST_PART_7
  dontalign(Matrix<float, 32, 32>());
  dontalign(Matrix<std::complex<float>, 32, 32>());
#elif defined EIGEN_TEST_PART_4 || defined EIGEN_TEST_PART_8
  dontalign(MatrixXd(32, 32));
  dontalign(MatrixXcf(32, 32));
#endif
}
