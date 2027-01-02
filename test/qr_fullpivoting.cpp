// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2009 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include <Eigen/QR>
#include "solverbase.h"
#include "qr_test_helpers.h"
#include "counted_pivot_solve_helpers.h"

template <typename MatrixType>
void qr() {
  static const int Rows = MatrixType::RowsAtCompileTime, Cols = MatrixType::ColsAtCompileTime;
  Index max_size = EIGEN_TEST_MAX_SIZE;
  Index min_size = numext::maxi(1, EIGEN_TEST_MAX_SIZE / 10);
  Index rows = Rows == Dynamic ? internal::random<Index>(min_size, max_size) : Rows,
        cols = Cols == Dynamic ? internal::random<Index>(min_size, max_size) : Cols,
        cols2 = Cols == Dynamic ? internal::random<Index>(min_size, max_size) : Cols,
        rank = internal::random<Index>(1, (std::min)(rows, cols) - 1);

  using Scalar = typename MatrixType::Scalar;
  using MatrixQType = Matrix<Scalar, MatrixType::RowsAtCompileTime, MatrixType::RowsAtCompileTime>;
  MatrixType m1;
  createRandomPIMatrixOfRank(rank, rows, cols, m1);
  FullPivHouseholderQR<MatrixType> qr(m1);
  VERIFY_IS_EQUAL(rank, qr.rank());
  VERIFY_IS_EQUAL(cols - qr.rank(), qr.dimensionOfKernel());
  VERIFY(!qr.isInjective());
  VERIFY(!qr.isInvertible());
  VERIFY(!qr.isSurjective());

  MatrixType r = qr.matrixQR();

  MatrixQType q = qr.matrixQ();
  VERIFY_IS_UNITARY(q);

  // FIXME need better way to construct trapezoid
  for (int i = 0; i < rows; i++)
    for (int j = 0; j < cols; j++)
      if (i > j) r(i, j) = Scalar(0);

  MatrixType c = qr.matrixQ() * r * qr.colsPermutation().inverse();

  VERIFY_IS_APPROX(m1, c);

  // stress the ReturnByValue mechanism
  MatrixType tmp;
  VERIFY_IS_APPROX(tmp.noalias() = qr.matrixQ() * r, (qr.matrixQ() * r).eval());

  check_solverbase<MatrixType, MatrixType>(m1, qr, rows, cols, cols2);

  {
    MatrixType m2, m3;
    Index size = rows;
    // Create a random diagonally dominant (thus invertible) matrix.
    m1 = MatrixType::Random(size, size);
    m1.diagonal().array() += Scalar(static_cast<typename MatrixType::RealScalar>(2 * size));
    qr.compute(m1);
    MatrixType m1_inv = qr.inverse();
    m3 = m1 * MatrixType::Random(size, cols2);
    m2 = qr.solve(m3);
    VERIFY_IS_APPROX(m2, m1_inv * m3);
  }
}

template <typename MatrixType>
void qr_invertible() {
  using std::abs;
  using std::log;
  using RealScalar = typename NumTraits<typename MatrixType::Scalar>::Real;
  using Scalar = typename MatrixType::Scalar;

  Index max_size = numext::mini(50, EIGEN_TEST_MAX_SIZE);
  Index min_size = numext::maxi(1, EIGEN_TEST_MAX_SIZE / 10);
  Index size = internal::random<Index>(min_size, max_size);

  MatrixType m1(size, size), m2(size, size), m3(size, size);
  m1 = MatrixType::Random(size, size);

  EIGEN_IF_CONSTEXPR (std::is_same<RealScalar, float>::value) {
    // let's build a matrix more stable to inverse
    MatrixType a = MatrixType::Random(size, size * 2);
    m1 += a * a.adjoint();
  }

  FullPivHouseholderQR<MatrixType> qr(m1);
  VERIFY(qr.isInjective());
  VERIFY(qr.isInvertible());
  VERIFY(qr.isSurjective());

  check_solverbase<MatrixType, MatrixType>(m1, qr, size, size, size);

  // now construct a matrix with prescribed determinant
  m1.setZero();
  setRandomWellConditionedDiagonal(m1);
  Scalar det = m1.diagonal().prod();
  RealScalar absdet = abs(det);
  m3 = qr.matrixQ();  // get a unitary
  m1 = m3 * m1 * m3.adjoint();
  qr.compute(m1);
  VERIFY_IS_APPROX(det, qr.determinant());
  VERIFY_IS_APPROX(absdet, qr.absDeterminant());
  VERIFY_IS_APPROX(log(absdet), qr.logAbsDeterminant());
  VERIFY_IS_APPROX(numext::sign(det), qr.signDeterminant());
}

template <typename MatrixType>
void qr_verify_assert() {
  MatrixType tmp;

  FullPivHouseholderQR<MatrixType> qr;
  VERIFY_RAISES_ASSERT(qr.matrixQR())
  VERIFY_RAISES_ASSERT(qr.solve(tmp))
  VERIFY_RAISES_ASSERT(qr.transpose().solve(tmp))
  VERIFY_RAISES_ASSERT(qr.adjoint().solve(tmp))
  VERIFY_RAISES_ASSERT(qr.matrixQ())
  VERIFY_RAISES_ASSERT(qr.dimensionOfKernel())
  VERIFY_RAISES_ASSERT(qr.isInjective())
  VERIFY_RAISES_ASSERT(qr.isSurjective())
  VERIFY_RAISES_ASSERT(qr.isInvertible())
  VERIFY_RAISES_ASSERT(qr.inverse())
  VERIFY_RAISES_ASSERT(qr.determinant())
  VERIFY_RAISES_ASSERT(qr.absDeterminant())
  VERIFY_RAISES_ASSERT(qr.logAbsDeterminant())
  VERIFY_RAISES_ASSERT(qr.signDeterminant())
}

// A right-hand side without columns, and an empty matrix, give an empty solution of the right size; sanitizer builds
// reported a reference to the first element of an empty workspace.
template <typename Decomposition, typename MatrixType>
void qr_empty_rhs() {
  const MatrixType A = MatrixType::Random(4, 4);
  const Decomposition dec(A);
  const MatrixType empty_rhs(4, 0);
  VERIFY_IS_EQUAL(dec.solve(empty_rhs).rows(), 4);
  VERIFY_IS_EQUAL(dec.solve(empty_rhs).cols(), 0);
  VERIFY_IS_EQUAL(dec.transpose().solve(empty_rhs).rows(), 4);
  VERIFY_IS_EQUAL(dec.transpose().solve(empty_rhs).cols(), 0);
  VERIFY_IS_EQUAL(dec.adjoint().solve(empty_rhs).cols(), 0);
  const MatrixType B = MatrixType::Random(4, 3);
  const MatrixType X = dec.solve(B);
  VERIFY_IS_EQUAL(X.cols(), 3);
  VERIFY_IS_APPROX(A * X, B);

  const Decomposition empty_dec{MatrixType(0, 0)};
  VERIFY_IS_EQUAL(empty_dec.solve(MatrixType(0, 2)).rows(), 0);
  VERIFY_IS_EQUAL(empty_dec.solve(MatrixType(0, 2)).cols(), 2);
  VERIFY_IS_EQUAL(empty_dec.transpose().solve(MatrixType(0, 0)).cols(), 0);
}

// matrixQ() is rows x rows whatever the shape of MatrixType, also when an expression evaluates it into a temporary.
template <typename MatrixType>
void qr_matrixq_in_expression(Index rows, Index cols) {
  using Scalar = typename MatrixType::Scalar;
  using MatrixQXpr = typename FullPivHouseholderQR<MatrixType>::MatrixQReturnType;
  using DynamicMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  STATIC_CHECK(int(MatrixQXpr::ColsAtCompileTime) == int(MatrixType::RowsAtCompileTime));
  STATIC_CHECK(int(MatrixQXpr::MaxColsAtCompileTime) == int(MatrixType::MaxRowsAtCompileTime));

  MatrixType m1 = MatrixType::Random(rows, cols);
  FullPivHouseholderQR<MatrixType> qr(m1);

  // Assigning matrixQ() evaluates it into the destination, without a temporary.
  DynamicMatrix q = qr.matrixQ();
  VERIFY_IS_EQUAL(q.rows(), rows);
  VERIFY_IS_EQUAL(q.cols(), rows);
  VERIFY_IS_UNITARY(q);
  DynamicMatrix r = qr.matrixQR().template triangularView<Upper>();
  VERIFY_IS_APPROX(DynamicMatrix(m1), q * r * qr.colsPermutation().inverse());

  DynamicMatrix m2 = DynamicMatrix::Random(rows, 3);
  VERIFY_IS_APPROX(DynamicMatrix(qr.matrixQ().eval()), q);
  VERIFY_IS_APPROX(DynamicMatrix(qr.matrixQ() * m2), q * m2);
  VERIFY_IS_APPROX(DynamicMatrix(qr.matrixQ().adjoint() * m2), q.adjoint() * m2);
  VERIFY_IS_APPROX(DynamicMatrix(qr.matrixQ().transpose() * m2), q.transpose() * m2);
}

// PermutationIndex bounds the number of columns only: every pivot row here is beyond its range.
template <typename PermutationIndex>
void qr_tall_narrow_index() {
  using QRType = FullPivHouseholderQR<MatrixXd, PermutationIndex>;
  const Index rows = Index(NumTraits<PermutationIndex>::highest()) + 100, cols = 4;
  MatrixXd m = MatrixXd::Random(rows, cols);
  for (Index k = 0; k < cols; ++k) m(rows - 1 - k, k) = 100.0 / double(k + 1);

  QRType qr(m);
  VERIFY_IS_EQUAL(qr.rank(), cols);
  for (Index k = 0; k < cols; ++k) VERIFY_IS_EQUAL(Index(qr.rowsTranspositions()(k)), rows - 1 - k);

  MatrixXd q = qr.matrixQ();
  VERIFY_IS_UNITARY(q);
  MatrixXd r = qr.matrixQR().template triangularView<Upper>();
  VERIFY_IS_APPROX(m, q * r * qr.colsPermutation().inverse());

  MatrixXd b = MatrixXd::Random(rows, 3), c = MatrixXd::Random(cols, 3);
  MatrixXd x = qr.solve(b);
  VERIFY_IS_APPROX(m.adjoint() * (m * x), m.adjoint() * b);
  x = qr.transpose().solve(c);
  VERIFY_IS_APPROX(m.transpose() * x, c);
  x = qr.adjoint().solve(c);
  VERIFY_IS_APPROX(m.adjoint() * x, c);
}

// The pivot search and rank() both compare |x|, which ranks 1.2 above 0.8 + 0.8i. With the threshold below, rank()
// counts the pivots 10 and 1.2, and the solves must use the same ones.
template <typename Scalar>
void qr_complex_pivot_order() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  Matrix<Scalar, 3, 1> diagonal(Scalar(10), Scalar(0.8f, 0.8f), Scalar(1.2f));
  Matrix<Scalar, 3, 3> a = diagonal.asDiagonal();
  Matrix<Scalar, 3, 1> b(Scalar(0), Scalar(0), Scalar(1.2f));
  FullPivHouseholderQR<Matrix<Scalar, 3, 3>> qr(a);
  VERIFY_IS_EQUAL(qr.colsPermutation().indices()(1), 2);
  qr.setThreshold(RealScalar(0.115f));
  VERIFY_IS_EQUAL(qr.rank(), 2);
  VERIFY_IS_APPROX(a * qr.solve(b), b);
  VERIFY_IS_APPROX(a.transpose() * qr.transpose().solve(b), b);
}

// A = [e_0, 0.9 (e_1 + e_2 + e_3)]: full pivoting takes the entry 1 first, so |r_00| = 1 < |r_11| = 0.9 sqrt(3), and
// threshold 0.7 counts only pivot 1. The solves must use it: a solve with the leading block uses only the negligible
// pivot 0, so both solutions are zero.
template <typename Scalar>
void qr_solve_negligible_pivot_before_counted() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  MatrixType a = MatrixType::Zero(4, 2);
  a(0, 0) = Scalar(1);
  a.col(1).tail(3).setConstant(Scalar(RealScalar(0.9)));
  FullPivHouseholderQR<MatrixType> qr(a);
  qr.setThreshold(RealScalar(0.7));
  VERIFY_IS_EQUAL(qr.rank(), 1);
  VERIFY(qr.pivotCoeff(0) < qr.threshold() * qr.maxPivot());

  // b = a e_1 is solved by e_1, and a^* x = 2.7 e_1 by the x of least norm, (0, 1, 1, 1).
  const Vector e1 = Vector::Unit(2, 1);
  VERIFY_IS_APPROX(qr.solve(a * e1).eval(), e1);
  Vector least_norm = Vector::Ones(4);
  least_norm(0) = Scalar(0);
  VERIFY_IS_APPROX(qr.adjoint().solve(a.adjoint() * least_norm).eval(), least_norm);
  VERIFY_IS_APPROX(qr.transpose().solve(a.transpose() * least_norm).eval(), least_norm);
}

// Checks the solves of qr for A x = b and A^* x = b_adjoint, with S = the pivots that counted marks. A P = Q R, so with
// y = P^-1 x, A x = b must solve R_S y_S = (Q^* b)_S with y zero outside S, and with w = Q^* x, A^* x = b_adjoint must
// solve R_S^* w_S = (P^-1 b_adjoint)_S with w zero outside S. The bounds allow gamma ||b|| and gamma ||x|| for the
// recomputed Q^* b and w.
template <typename MatrixType, typename Rhs>
void check_qr_counted_solves(const FullPivHouseholderQR<MatrixType>& qr, const Array<bool, Dynamic, 1>& counted,
                             const Rhs& b, const Rhs& b_adjoint) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  using RealVector = Matrix<RealScalar, Dynamic, 1>;
  const Index rows = qr.rows(), cols = qr.cols(), smalldim = counted.size();
  const auto is_counted = [&](Index i) { return i < smalldim && counted(i); };
  const RealScalar gamma = RealScalar(4 * (std::max)(rows, cols)) * NumTraits<RealScalar>::epsilon();
  const MatrixType q = qr.matrixQ();
  const MatrixType u = qr.matrixQR().template triangularView<Upper>();

  const Rhs solution = qr.solve(b);
  VERIFY(solution.allFinite());
  for (Index k = 0; k < b.cols(); ++k) {
    const Vector y = qr.colsPermutation().inverse() * solution.col(k);
    for (Index i = 0; i < cols; ++i)
      if (!is_counted(i)) VERIFY_IS_EQUAL(y(i), Scalar(0));
    VERIFY(counted_upper_rows_solved(u, counted, y, Vector(q.adjoint() * b.col(k)),
                                     RealVector::Constant(rows, b.col(k).norm()), gamma));
  }

  // transpose() solves with the conjugate: A^T conj(x) = conj(b) is A^* x = b.
  const Rhs adjoint_solution = qr.adjoint().solve(b_adjoint);
  const Rhs transpose_solution = Rhs(qr.transpose().solve(b_adjoint.conjugate())).conjugate();
  for (const Rhs& x : {adjoint_solution, transpose_solution}) {
    VERIFY(x.allFinite());
    for (Index k = 0; k < x.cols(); ++k) {
      const RealScalar x_norm = x.col(k).norm();
      const Vector w = q.adjoint() * x.col(k);
      for (Index i = 0; i < rows; ++i)
        if (!is_counted(i)) VERIFY(numext::abs(w(i)) <= gamma * x_norm);
      VERIFY(counted_upper_adjoint_rows_solved(u, counted, w, Vector(qr.colsPermutation().inverse() * b_adjoint.col(k)),
                                               RealVector(u.adjoint().cwiseAbs() * RealVector::Constant(rows, x_norm)),
                                               gamma));
    }
  }
}

// The solves for a from random_low_rank_plus_noise(), square, tall and wide, each until 8 have a negligible pivot
// before a counted one, with a vector and a 3-column right-hand side as in lu_solve_low_rank_plus_noise. The pivots
// of QR are close to sorted, so they interleave only for noise near the cut: t in [-0.1, 0.15] holds the measured peak
// of the interleaving rate for real (t ~ 0) and complex (t ~ 0.1) scalars.
template <typename MatrixType>
void qr_solve_low_rank_plus_noise() {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  for (int shape = 0; shape < 3; ++shape) {
    int interleaved = 0;
    for (int attempt = 0; attempt < 5000 && interleaved < 8; ++attempt) {
      const Index n = internal::random<Index>(4, 12);
      const Index rows = shape == 1 ? n + 3 : n, cols = shape == 2 ? n + 3 : n;
      const FullPivHouseholderQR<MatrixType> qr(
          random_low_rank_plus_noise<MatrixType>(rows, cols, RealScalar(-0.1), RealScalar(0.15)));
      const RealScalar cut = qr.threshold() * qr.maxPivot();
      Array<bool, Dynamic, 1> counted((std::min)(rows, cols));
      Index end = 0;
      for (Index i = 0; i < counted.size(); ++i) {
        counted(i) = i < qr.nonzeroPivots() && numext::abs(qr.matrixQR()(i, i)) > cut;
        if (counted(i)) end = i + 1;
      }
      VERIFY_IS_EQUAL(Index(counted.count()), qr.rank());
      if (end > qr.rank()) ++interleaved;

      check_qr_counted_solves(qr, counted, Vector(Vector::Random(rows)), Vector(Vector::Random(cols)));
      check_qr_counted_solves(qr, counted, MatrixType(MatrixType::Random(rows, 3)),
                              MatrixType(MatrixType::Random(cols, 3)));
    }
    VERIFY(interleaved >= 8);
  }
}

EIGEN_DECLARE_TEST(qr_fullpivoting) {
  CALL_SUBTEST_4(qr_complex_pivot_order<std::complex<float>>());
  CALL_SUBTEST_3(qr_complex_pivot_order<std::complex<double>>());

  for (int i = 0; i < 1; i++) {
    CALL_SUBTEST_5(qr<Matrix3f>());
    CALL_SUBTEST_6(qr<Matrix3d>());
    CALL_SUBTEST_8(qr<Matrix2f>());
    CALL_SUBTEST_1(qr<MatrixXf>());
    CALL_SUBTEST_2(qr<MatrixXd>());
    CALL_SUBTEST_3(qr<MatrixXcd>());
  }

  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(qr_invertible<MatrixXf>());
    CALL_SUBTEST_2(qr_invertible<MatrixXd>());
    CALL_SUBTEST_4(qr_invertible<MatrixXcf>());
    CALL_SUBTEST_3(qr_invertible<MatrixXcd>());
  }

  CALL_SUBTEST_2((qr_empty_rhs<FullPivHouseholderQR<MatrixXd>, MatrixXd>()));
  CALL_SUBTEST_4((qr_empty_rhs<FullPivHouseholderQR<MatrixXcf>, MatrixXcf>()));
  CALL_SUBTEST_1((qr_empty_rhs<FullPivHouseholderQR<MatrixXf>, MatrixXf>()));
  CALL_SUBTEST_5(qr_verify_assert<Matrix3f>());
  CALL_SUBTEST_6(qr_verify_assert<Matrix3d>());
  CALL_SUBTEST_1(qr_verify_assert<MatrixXf>());
  CALL_SUBTEST_2(qr_verify_assert<MatrixXd>());
  CALL_SUBTEST_4(qr_verify_assert<MatrixXcf>());
  CALL_SUBTEST_3(qr_verify_assert<MatrixXcd>());

  // Test problem size constructors
  CALL_SUBTEST_7(FullPivHouseholderQR<MatrixXf>(10, 20));
  CALL_SUBTEST_7((FullPivHouseholderQR<Matrix<float, 10, 20> >(10, 20)));
  CALL_SUBTEST_7((FullPivHouseholderQR<Matrix<float, 10, 20> >(Matrix<float, 10, 20>::Random())));
  CALL_SUBTEST_7((FullPivHouseholderQR<Matrix<float, 20, 10> >(20, 10)));
  CALL_SUBTEST_7((FullPivHouseholderQR<Matrix<float, 20, 10> >(Matrix<float, 20, 10>::Random())));

  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<double, 5, 3> >(5, 3)));
  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<float, 3, 5, RowMajor> >(3, 5)));
  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<std::complex<double>, 6, 4> >(6, 4)));
  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<double, 5, 1> >(5, 1)));
  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<double, 1, 5> >(1, 5)));
  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<double, Dynamic, Dynamic, ColMajor, 8, 3> >(8, 3)));
  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<double, Dynamic, Dynamic, ColMajor, 8, 3> >(4, 3)));
  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<float, Dynamic, 3, RowMajor> >(6, 3)));
  CALL_SUBTEST_9((qr_matrixq_in_expression<Matrix<std::complex<float>, 4, Dynamic> >(4, 7)));
  CALL_SUBTEST_9(qr_matrixq_in_expression<MatrixXcd>(7, 4));
  CALL_SUBTEST_1(qr_subnormal_tests<FullPivHouseholderQR<MatrixXf>>());
  CALL_SUBTEST_2(qr_subnormal_tests<FullPivHouseholderQR<MatrixXd>>());
  CALL_SUBTEST_3(qr_subnormal_tests<FullPivHouseholderQR<MatrixXcd>>());
  CALL_SUBTEST_1(qr_solve_negligible_pivot_before_counted<float>());
  CALL_SUBTEST_2(qr_solve_negligible_pivot_before_counted<double>());
  CALL_SUBTEST_4(qr_solve_negligible_pivot_before_counted<std::complex<float>>());
  CALL_SUBTEST_3(qr_solve_negligible_pivot_before_counted<std::complex<double>>());
  CALL_SUBTEST_1(qr_solve_low_rank_plus_noise<MatrixXf>());
  CALL_SUBTEST_1((qr_solve_low_rank_plus_noise<Matrix<float, Dynamic, Dynamic, RowMajor>>()));
  CALL_SUBTEST_2(qr_solve_low_rank_plus_noise<MatrixXd>());
  CALL_SUBTEST_2((qr_solve_low_rank_plus_noise<Matrix<double, Dynamic, Dynamic, RowMajor>>()));
  CALL_SUBTEST_4(qr_solve_low_rank_plus_noise<MatrixXcf>());
  CALL_SUBTEST_4((qr_solve_low_rank_plus_noise<Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor>>()));
  CALL_SUBTEST_3(qr_solve_low_rank_plus_noise<MatrixXcd>());
  CALL_SUBTEST_3((qr_solve_low_rank_plus_noise<Matrix<std::complex<double>, Dynamic, Dynamic, RowMajor>>()));
  CALL_SUBTEST_10(qr_tall_narrow_index<signed char>());
  CALL_SUBTEST_10(qr_tall_narrow_index<unsigned char>());
}
