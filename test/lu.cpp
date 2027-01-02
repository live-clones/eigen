// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include <Eigen/LU>
#include <Eigen/QR>
#include "solverbase.h"
#include "fp_control.h"
#include "counted_pivot_solve_helpers.h"
using namespace std;

template <typename MatrixType>
void lu_non_invertible() {
  using RealScalar = typename MatrixType::RealScalar;
  /* this test covers the following files:
     LU.h
  */
  Index rows, cols, cols2;
  EIGEN_IF_CONSTEXPR (MatrixType::RowsAtCompileTime == Dynamic) {
    rows = internal::random<Index>(2, EIGEN_TEST_MAX_SIZE);
  } else {
    rows = MatrixType::RowsAtCompileTime;
  }
  EIGEN_IF_CONSTEXPR (MatrixType::ColsAtCompileTime == Dynamic) {
    cols = internal::random<Index>(2, EIGEN_TEST_MAX_SIZE);
    cols2 = internal::random<int>(2, EIGEN_TEST_MAX_SIZE);
  } else {
    cols2 = cols = MatrixType::ColsAtCompileTime;
  }

  enum { RowsAtCompileTime = MatrixType::RowsAtCompileTime, ColsAtCompileTime = MatrixType::ColsAtCompileTime };
  using KernelMatrixType = typename decltype(std::declval<FullPivLU<MatrixType>>().kernel())::PlainObject;
  using ImageMatrixType =
      typename decltype(std::declval<FullPivLU<MatrixType>>().image(std::declval<const MatrixType&>()))::PlainObject;
  using CMatrixType = Matrix<typename MatrixType::Scalar, ColsAtCompileTime, ColsAtCompileTime>;
  using RMatrixType = Matrix<typename MatrixType::Scalar, RowsAtCompileTime, RowsAtCompileTime>;

  Index rank = internal::random<Index>(1, (std::min)(rows, cols) - 1);

  // The image of the zero matrix should consist of a single (zero) column vector
  VERIFY((MatrixType::Zero(rows, cols).fullPivLu().image(MatrixType::Zero(rows, cols)).cols() == 1));

  // The kernel of the zero matrix is the entire space, and thus is an invertible matrix of dimensions cols.
  KernelMatrixType kernel = MatrixType::Zero(rows, cols).fullPivLu().kernel();
  VERIFY((kernel.fullPivLu().isInvertible()));

  MatrixType m1(rows, cols), m3(rows, cols2);
  CMatrixType m2(cols, cols2);
  createRandomPIMatrixOfRank(rank, rows, cols, m1);

  FullPivLU<MatrixType> lu;

  // The special value 0.01 below works well in tests. Keep in mind that we're only computing the rank
  // of singular values are either 0 or 1.
  // So it's not clear at all that the epsilon should play any role there.
  lu.setThreshold(RealScalar(0.01));
  lu.compute(m1);

  MatrixType u(rows, cols);
  u = lu.matrixLU().template triangularView<Upper>();
  RMatrixType l = RMatrixType::Identity(rows, rows);
  l.block(0, 0, rows, (std::min)(rows, cols)).template triangularView<StrictlyLower>() =
      lu.matrixLU().block(0, 0, rows, (std::min)(rows, cols));

  VERIFY_IS_APPROX(lu.permutationP() * m1 * lu.permutationQ(), l * u);

  KernelMatrixType m1kernel = lu.kernel();
  ImageMatrixType m1image = lu.image(m1);

  VERIFY_IS_APPROX(m1, lu.reconstructedMatrix());
  VERIFY(rank == lu.rank());
  VERIFY(cols - lu.rank() == lu.dimensionOfKernel());
  VERIFY(!lu.isInjective());
  VERIFY(!lu.isInvertible());
  VERIFY(!lu.isSurjective());
  VERIFY_IS_MUCH_SMALLER_THAN((m1 * m1kernel), m1);
  VERIFY(m1image.fullPivLu().rank() == rank);
  VERIFY_IS_APPROX(m1 * m1.adjoint() * m1image, m1image);

  check_solverbase<CMatrixType, MatrixType>(m1, lu, rows, cols, cols2);

  m2 = CMatrixType::Random(cols, cols2);
  m3 = m1 * m2;
  m2 = CMatrixType::Random(cols, cols2);
  // test that the code, which does resize(), may be applied to an xpr
  m2.block(0, 0, m2.rows(), m2.cols()) = lu.solve(m3);
  VERIFY_IS_APPROX(m3, m1 * m2);
}

template <typename MatrixType>
void lu_invertible() {
  /* this test covers the following files:
     FullPivLU.h
  */
  using RealScalar = typename NumTraits<typename MatrixType::Scalar>::Real;
  Index size = MatrixType::RowsAtCompileTime;
  if (size == Dynamic) size = internal::random<Index>(1, EIGEN_TEST_MAX_SIZE);

  MatrixType m1(size, size), m2(size, size), m3(size, size);
  FullPivLU<MatrixType> lu;
  lu.setThreshold(RealScalar(0.01));
  // Create a random diagonally dominant (thus invertible) matrix.
  m1 = MatrixType::Random(size, size);
  m1.diagonal().array() += RealScalar(2 * size);
  lu.compute(m1);

  VERIFY_IS_APPROX(m1, lu.reconstructedMatrix());
  VERIFY(0 == lu.dimensionOfKernel());
  VERIFY(lu.kernel().cols() == 1);  // the kernel() should consist of a single (zero) column vector
  VERIFY(size == lu.rank());
  VERIFY(lu.isInjective());
  VERIFY(lu.isSurjective());
  VERIFY(lu.isInvertible());
  VERIFY(lu.image(m1).fullPivLu().isInvertible());

  check_solverbase<MatrixType, MatrixType>(m1, lu, size, size, size);

  MatrixType m1_inverse = lu.inverse();
  m3 = MatrixType::Random(size, size);
  m2 = lu.solve(m3);
  VERIFY_IS_APPROX(m2, m1_inverse * m3);

  RealScalar rcond = (RealScalar(1) / matrix_l1_norm(m1)) / matrix_l1_norm(m1_inverse);
  const RealScalar rcond_est = lu.rcond();
  // Verify that the estimated condition number is within a factor of 10 of the
  // truth.
  VERIFY(rcond_est > rcond / 10 && rcond_est < rcond * 10);

  // Regression test for Bug 302
  MatrixType m4 = MatrixType::Random(size, size);
  VERIFY_IS_APPROX(lu.solve(m3 * m4), lu.solve(m3) * m4);
}

template <typename MatrixType>
void lu_partial_piv(Index size = MatrixType::ColsAtCompileTime) {
  /* this test covers the following files:
     PartialPivLU.h
  */
  using RealScalar = typename NumTraits<typename MatrixType::Scalar>::Real;

  MatrixType m1(size, size), m2(size, size), m3(size, size);
  m1.setRandom();
  PartialPivLU<MatrixType> plu(m1);

  VERIFY_IS_APPROX(m1, plu.reconstructedMatrix());

  check_solverbase<MatrixType, MatrixType>(m1, plu, size, size, size);

  MatrixType m1_inverse = plu.inverse();
  m3 = MatrixType::Random(size, size);
  m2 = plu.solve(m3);
  VERIFY_IS_APPROX(m2, m1_inverse * m3);

  RealScalar rcond = (RealScalar(1) / matrix_l1_norm(m1)) / matrix_l1_norm(m1_inverse);
  const RealScalar rcond_est = plu.rcond();
  // Verify that the estimate is within a factor of 10 of the truth.
  VERIFY(rcond_est > rcond / 10 && rcond_est < rcond * 10);
}

// solve() writes P * rhs straight into the destination when both are matrices that own their storage, and permutes
// in place when they are the same matrix. Any other rhs that reads the destination's memory (an expression of it, a
// transposed view, an overlapping block) must still be evaluated before the destination is written.
template <typename Scalar, int StorageOrder>
void lu_partial_piv_solve_aliasing() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Mat = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  const Index n = 13;
  // Diagonally dominant with the rows reversed: well conditioned, and P moves every row but the middle one.
  Mat a = Mat::Random(n, n);
  a.diagonal().array() += RealScalar(2 * n);
  a = a.colwise().reverse().eval();
  const PartialPivLU<Mat> plu(a);
  VERIFY_IS_EQUAL(plu.permutationP().indices()(0), n - 1);

  for (Index nrhs : {Index(1), Index(3)}) {
    const Mat b = Mat::Random(n, nrhs);
    Mat x = b;
    x = plu.solve(x);
    VERIFY_IS_APPROX(a * x, b);

    x = b;
    x = plu.solve(Scalar(2) * x);
    VERIFY_IS_APPROX(a * x, Scalar(2) * b);

    x = b;
    x = plu.solve(x.colwise().reverse());
    VERIFY_IS_APPROX(a * x, b.colwise().reverse());

    // A block that is both rhs and destination; the coefficients around it stay as they were.
    const Mat original = Mat::Random(n + 2, nrhs + 2);
    Mat padded = original;
    padded.block(1, 1, n, nrhs) = plu.solve(padded.block(1, 1, n, nrhs));
    VERIFY_IS_APPROX(a * padded.block(1, 1, n, nrhs), original.block(1, 1, n, nrhs));
    padded.block(1, 1, n, nrhs) = original.block(1, 1, n, nrhs);
    VERIFY_IS_EQUAL(padded, original);

    // Blocks of one matrix that overlap in all but one row.
    Mat shifted = Mat::Random(n + 1, nrhs);
    const Mat tail = shifted.bottomRows(n);
    shifted.topRows(n) = plu.solve(shifted.bottomRows(n));
    VERIFY_IS_APPROX(a * shifted.topRows(n), tail);
  }

  // A transposed view has the data pointer and the strides of the matrix it views.
  const Mat c = Mat::Random(n, n);
  Mat y = c;
  y = plu.solve(y.transpose());
  VERIFY_IS_APPROX(a * y, c.transpose());
  y = c;
  y.transpose() = plu.solve(y);
  VERIFY_IS_APPROX(a * y.transpose(), c);
}

// Regression test: FullPivLU took the maximum of an empty column-sum vector when computing its l1 norm,
// so it could not be constructed at all from a matrix with zero columns. PartialPivLU already guarded the
// same reduction. The determinant of an empty matrix is the empty product, 1.
template <typename MatrixType>
void lu_empty() {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  const Index n = 5;

  FullPivLU<MatrixType> lu{MatrixType(0, 0)};
  VERIFY_IS_EQUAL(lu.rank(), Index(0));
  VERIFY(lu.isInvertible());
  VERIFY_IS_EQUAL(lu.determinant(), Scalar(1));
  VERIFY_IS_EQUAL(lu.absDeterminant(), RealScalar(1));
  VERIFY_IS_EQUAL(lu.logAbsDeterminant(), RealScalar(0));
  VERIFY_IS_EQUAL(lu.signDeterminant(), Scalar(1));

  lu.compute(MatrixType(0, n));
  VERIFY_IS_EQUAL(lu.rank(), Index(0));
  VERIFY_IS_EQUAL(lu.dimensionOfKernel(), n);
  VERIFY(!lu.isInjective());

  lu.compute(MatrixType(n, 0));
  VERIFY_IS_EQUAL(lu.rank(), Index(0));
  VERIFY_IS_EQUAL(lu.dimensionOfKernel(), Index(0));
  VERIFY(!lu.isSurjective());

  PartialPivLU<MatrixType> plu{MatrixType(0, 0)};
  VERIFY_IS_EQUAL(plu.determinant(), Scalar(1));
  VERIFY_IS_EQUAL(plu.absDeterminant(), RealScalar(1));
  VERIFY_IS_EQUAL(plu.logAbsDeterminant(), RealScalar(0));
  VERIFY_IS_EQUAL(plu.signDeterminant(), Scalar(1));
}

// A = Q D Q^*, with Q unitary, has det(A) = det(D) because det(Q) det(Q^*) = |det(Q)|^2 = 1.
template <typename MatrixType>
void lu_determinant(Index size) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;

  MatrixType d = MatrixType::Zero(size, size);
  setRandomWellConditionedDiagonal(d);
  const MatrixType q = MatrixType::Random(size, size).householderQr().householderQ();
  const MatrixType a = q * d * q.adjoint();

  const Scalar det = d.diagonal().prod();
  const RealScalar logabsdet = d.diagonal().cwiseAbs().array().log().sum();

  check_determinant(FullPivLU<MatrixType>(a), det, logabsdet);
  check_determinant(PartialPivLU<MatrixType>(a), det, logabsdet);
}

// logAbsDeterminant() exists to survive the range where the determinant itself does not: with n = 200 and
// a diagonal of 10^4, det = 10^800 overflows every supported float type while log|det| = 800 log 10 does not.
template <typename MatrixType>
void lu_determinant_overflow() {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;

  const Index size = 200;
  for (bool overflow : {true, false}) {
    const RealScalar scale = overflow ? RealScalar(1e4) : RealScalar(1e-4);
    const MatrixType a = MatrixType::Identity(size, size) * Scalar(scale);
    const RealScalar logabsdet = RealScalar(size) * numext::log(scale);

    PartialPivLU<MatrixType> plu(a);
    VERIFY(determinant_out_of_range(plu.absDeterminant(), overflow));
    VERIFY_IS_APPROX(plu.logAbsDeterminant(), logabsdet);
    VERIFY_IS_EQUAL(plu.signDeterminant(), Scalar(1));

    FullPivLU<MatrixType> lu(a);
    VERIFY(determinant_out_of_range(lu.absDeterminant(), overflow));
    VERIFY_IS_APPROX(lu.logAbsDeterminant(), logabsdet);
    VERIFY_IS_EQUAL(lu.signDeterminant(), Scalar(1));
  }
}

// A rank-deficient decomposition has no determinant worth reporting, and FullPivLU is the one LU that
// knows it. The three accessors that can express that gate on rank, so they agree with the rank-revealing
// QR decompositions; determinant() keeps its documented behaviour of returning the pivot product.
template <typename MatrixType>
void lu_determinant_rank_deficient(Index size) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;

  const Index rank = internal::random<Index>(1, size - 1);
  MatrixType a(size, size);
  createRandomPIMatrixOfRank(rank, size, size, a);

  // The generated singular values are 0 or 1, so any threshold well inside that gap recovers the rank.
  const RealScalar threshold(0.01);

  FullPivLU<MatrixType> lu;
  lu.setThreshold(threshold);
  lu.compute(a);
  VERIFY_IS_EQUAL(lu.rank(), rank);
  VERIFY(!lu.isInvertible());
  VERIFY_IS_EQUAL(lu.absDeterminant(), RealScalar(0));
  VERIFY_IS_EQUAL(lu.logAbsDeterminant(), -NumTraits<RealScalar>::infinity());
  VERIFY_IS_EQUAL(lu.signDeterminant(), Scalar(0));

  ColPivHouseholderQR<MatrixType> qr;
  qr.setThreshold(threshold);
  qr.compute(a);
  VERIFY_IS_EQUAL(qr.rank(), rank);
  VERIFY_IS_EQUAL(qr.absDeterminant(), lu.absDeterminant());
  VERIFY_IS_EQUAL(qr.logAbsDeterminant(), lu.logAbsDeterminant());
  VERIFY_IS_EQUAL(qr.signDeterminant(), lu.signDeterminant());

  // determinant() is deliberately not gated. Pin that on a matrix whose smallest pivot is below the
  // threshold but nonzero, where the two answers are visibly different rather than both roundoff.
  MatrixType b = MatrixType::Identity(size, size);
  b(size - 1, size - 1) = Scalar(RealScalar(1e-30));
  FullPivLU<MatrixType> blu;
  blu.setThreshold(RealScalar(1e-3));
  blu.compute(b);
  VERIFY_IS_EQUAL(blu.rank(), size - 1);
  VERIFY_IS_EQUAL(blu.absDeterminant(), RealScalar(0));
  VERIFY_IS_EQUAL(blu.logAbsDeterminant(), -NumTraits<RealScalar>::infinity());
  VERIFY_IS_EQUAL(blu.signDeterminant(), Scalar(0));
  VERIFY_IS_APPROX(numext::abs(blu.determinant()), RealScalar(1e-30));
}

template <typename MatrixType>
void lu_verify_assert() {
  MatrixType tmp;

  FullPivLU<MatrixType> lu;
  VERIFY_RAISES_ASSERT(lu.matrixLU())
  VERIFY_RAISES_ASSERT(lu.permutationP())
  VERIFY_RAISES_ASSERT(lu.permutationQ())
  VERIFY_RAISES_ASSERT(lu.kernel())
  VERIFY_RAISES_ASSERT(lu.image(tmp))
  VERIFY_RAISES_ASSERT(lu.solve(tmp))
  VERIFY_RAISES_ASSERT(lu.transpose().solve(tmp.transpose()))
  VERIFY_RAISES_ASSERT(lu.adjoint().solve(tmp.transpose()))
  VERIFY_RAISES_ASSERT(lu.determinant())
  VERIFY_RAISES_ASSERT(lu.absDeterminant())
  VERIFY_RAISES_ASSERT(lu.logAbsDeterminant())
  VERIFY_RAISES_ASSERT(lu.signDeterminant())
  VERIFY_RAISES_ASSERT(lu.rank())
  VERIFY_RAISES_ASSERT(lu.dimensionOfKernel())
  VERIFY_RAISES_ASSERT(lu.isInjective())
  VERIFY_RAISES_ASSERT(lu.isSurjective())
  VERIFY_RAISES_ASSERT(lu.isInvertible())
  VERIFY_RAISES_ASSERT(lu.inverse())

  PartialPivLU<MatrixType> plu;
  VERIFY_RAISES_ASSERT(plu.matrixLU())
  VERIFY_RAISES_ASSERT(plu.permutationP())
  VERIFY_RAISES_ASSERT(plu.solve(tmp))
  VERIFY_RAISES_ASSERT(plu.transpose().solve(tmp.transpose()))
  VERIFY_RAISES_ASSERT(plu.adjoint().solve(tmp.transpose()))
  VERIFY_RAISES_ASSERT(plu.determinant())
  VERIFY_RAISES_ASSERT(plu.absDeterminant())
  VERIFY_RAISES_ASSERT(plu.logAbsDeterminant())
  VERIFY_RAISES_ASSERT(plu.signDeterminant())
  VERIFY_RAISES_ASSERT(plu.inverse())
}

// Rank-deficient matrix returns 0.
// https://gitlab.com/libeigen/eigen/-/issues/2889
void test_2889() {
  Eigen::MatrixXd A =
      Eigen::MatrixXd({{0.0000000000000000, 0.0000000000000000, 1.0000000000000000, 0.0000000000000000,
                        0.34149999916553497, 0.0000000000000000, 0.79877008515664061},
                       {0.0000000000000000, 1.0000000000000000, 0.0000000000000000, 0.29200000315904617,
                        0.0000000000000000, -0.37149999849498272, -0.16425902650844920},
                       {0.0000000000000000, 0.0000000000000000, 1.0000000000000000, 0.0000000000000000,
                        0.34149999916553497, 0.0000000000000000, 0.79877008515664061},
                       {0.0000000000000000, 1.0000000000000000, 0.0000000000000000, 0.040500000119209290,
                        0.0000000000000000, -0.30099999904632568, -0.081170580429391403},
                       {1.0000000000000000, 0.0000000000000000, 0.0000000000000000, 0.0000000000000000,
                        0.0000000000000000, 0.0000000000000000, -0.0000000000000000},
                       {0.0000000000000000, 0.70710689672598170, 0.70710666564709435, 0.027000000700354562,
                        0.025455838867477515, -0.025455847186317101, -0.0068972271572272821},
                       {1.0000000000000000, 0.0000000000000000, 0.0000000000000000, 0.0000000000000000,
                        0.0000000000000000, 0.0000000000000000, -0.0000000000000000}});
  Eigen::FullPivLU<Eigen::MatrixXd> lu_factorization(A);
  double rcond = lu_factorization.rcond();
  VERIFY_IS_EQUAL(rcond, 0.0);
}

// Test LU decomposition at blocking and vectorization boundaries.
// PartialPivLU uses blocks of size max(8, min(size/8 rounded to 16, 256)).
// Sizes near these boundaries exercise transitions between full blocks
// and remainder tails, including pivot propagation across block edges.
template <typename Scalar>
void lu_blocking_boundary() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;

  const Index PS = internal::packet_traits<Scalar>::size;
  const Index sizes[] = {1, 2, 3,  PS - 1, PS, PS + 1, 2 * PS - 1, 2 * PS, 2 * PS + 1, 4 * PS, 4 * PS + 1, 7,
                         8, 9, 15, 16,     17, 31,     32,         33,     63,         64,     65};
  for (Index si = 0; si < Index(sizeof(sizes) / sizeof(sizes[0])); ++si) {
    Index n = sizes[si];
    if (n < 1) continue;

    // Create a diagonally dominant (invertible) matrix.
    MatrixType m = MatrixType::Random(n, n);
    m.diagonal().array() += RealScalar(2 * n);

    // PartialPivLU
    PartialPivLU<MatrixType> plu(m);
    VERIFY_IS_APPROX(m, plu.reconstructedMatrix());
    MatrixType rhs = MatrixType::Random(n, 3);
    MatrixType x = plu.solve(rhs);
    VERIFY_IS_APPROX(m * x, rhs);

    // FullPivLU
    FullPivLU<MatrixType> flu(m);
    VERIFY_IS_APPROX(m, flu.reconstructedMatrix());
    VERIFY(flu.isInvertible());
    x = flu.solve(rhs);
    VERIFY_IS_APPROX(m * x, rhs);
  }

  // Non-square matrices at boundary sizes for FullPivLU.
  const Index rect_sizes[][2] = {{PS, 2 * PS}, {2 * PS, PS}, {15, 33}, {33, 15}, {1, 5}, {5, 1}};
  for (Index si = 0; si < Index(sizeof(rect_sizes) / sizeof(rect_sizes[0])); ++si) {
    Index rows = rect_sizes[si][0];
    Index cols = rect_sizes[si][1];
    MatrixType m = MatrixType::Random(rows, cols);
    FullPivLU<MatrixType> flu(m);
    VERIFY_IS_APPROX(m, flu.reconstructedMatrix());
  }
}

// Test PartialPivLU with RowMajor storage order at blocking boundaries.
template <typename Scalar>
void lu_rowmajor_boundary() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using RowMatrixType = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;

  const Index sizes[] = {7, 8, 9, 15, 16, 17, 31, 32, 33};
  for (Index si = 0; si < Index(sizeof(sizes) / sizeof(sizes[0])); ++si) {
    Index n = sizes[si];
    RowMatrixType m = RowMatrixType::Random(n, n);
    m.diagonal().array() += RealScalar(2 * n);
    PartialPivLU<RowMatrixType> plu(m);
    VERIFY_IS_APPROX(m, plu.reconstructedMatrix());
  }
}

template <typename Scalar, int StorageOrder>
void lu_strided_pivots() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  using RealScalar = typename NumTraits<Scalar>::Real;
  for (Index n : {17, 32, 33, 127, 128, 129, 256, 512}) {
    Mat a = Mat::Random(n, n);
    // A cyclic permutation forces overlapping row swaps across panel boundaries.
    const Index shift = n / 2 + 1;
    a.bottomLeftCorner(n - shift, n - shift).diagonal().array() += RealScalar(2 * n);
    a.topRightCorner(shift, shift).diagonal().array() += RealScalar(2 * n);
    for (Index padding : {0, 7}) {
      const Index stride = n + padding;
      Matrix<Scalar, Dynamic, 1> storage = Matrix<Scalar, Dynamic, 1>::Constant(stride * n + 2, Scalar(7));
      Map<Mat, 0, OuterStride<>> work(storage.data() + 1, n, n, OuterStride<>(stride));
      work = a;
      PartialPivLU<Ref<Mat>> lu(work);
      VERIFY_IS_EQUAL(lu.matrixLU().data(), work.data());
      const RealScalar bound = RealScalar(32 * n) * NumTraits<RealScalar>::epsilon() * a.norm();
      const Mat lower = work.template triangularView<UnitLower>();
      const Mat upper = work.template triangularView<Upper>();
      VERIFY((lu.permutationP() * a - lower * upper).norm() <= bound);
      VERIFY_IS_EQUAL(lu.permutationP().indices()[0], n - shift);
      VERIFY_IS_EQUAL(storage[0], Scalar(7));
      VERIFY_IS_EQUAL(storage[storage.size() - 1], Scalar(7));
      for (Index j = 0; j < n; ++j)
        for (Index i = n; i < stride; ++i) VERIFY_IS_EQUAL(storage[1 + j * stride + i], Scalar(7));
    }
  }
}

// Checks a partial pivoting LU of the N x N matrix a and returns the bound on |P A - L U|, Frobenius norm:
//   |P A - L U| <= gamma_N |L| |U|, gamma_N ~ N eps / 2,   |l_ij| <= 1 up to rounding (complex: sqrt(2)),
//   det(A) = sign(P) prod(u_ii).
// The factor 4 N eps also covers the rounding of the residual, and of solve() in the caller. The determinant and the
// product of the pivots each take N rounded multiplications, whatever the condition number of a.
template <typename Lu, typename MatrixType>
typename MatrixType::RealScalar check_partial_piv_factors(const Lu& lu, const MatrixType& a) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  const RealScalar eps = NumTraits<RealScalar>::epsilon();
  const RealScalar tolerance = RealScalar(4 * a.rows()) * eps;
  const MatrixType lower = lu.matrixLU().template triangularView<UnitLower>();
  const MatrixType upper = lu.matrixLU().template triangularView<Upper>();
  const RealScalar bound = tolerance * (lower.cwiseAbs() * upper.cwiseAbs()).norm();
  VERIFY((numext::isfinite)(bound));
  // Complex pivots maximize |Re x| + |Im x| <= sqrt(2) |x|, so |l_ij| <= sqrt(2).
  const RealScalar largest = NumTraits<Scalar>::IsComplex ? numext::sqrt(RealScalar(2)) : RealScalar(1);
  VERIFY(lower.cwiseAbs().maxCoeff() <= largest + RealScalar(4) * eps);
  VERIFY((lu.permutationP() * a - lower * upper).norm() <= bound);
  const Scalar det = Scalar(RealScalar(lu.permutationP().determinant())) * upper.diagonal().prod();
  VERIFY(numext::abs(lu.determinant() - det) <= tolerance * numext::abs(det));
  return bound;
}

// Fixed sizes up to 12 take the compile-time unrolled elimination; 13-16 take the runtime loop at a fixed size, and a
// dynamic matrix of the same size takes the runtime loop at a runtime size. Both must report the same first
// exactly-zero pivot. Their factors, determinants and pivots are not compared: the kernels round differently, which can
// reorder nearly tied pivot candidates, and the differences grow with the condition number.
template <typename Scalar, int N, int Options>
void lu_partial_piv_fixed() {
  using Fixed = Matrix<Scalar, N, N, Options>;
  using Dyn = Matrix<Scalar, Dynamic, Dynamic, Options>;
  using Vector = Matrix<Scalar, N, 1>;
  using RealScalar = typename NumTraits<Scalar>::Real;
  // Aliases rather than a constexpr local for the storage order: MSVC rejects a local constant used as a template
  // argument inside a capture-less lambda (C3493).
  using FixedImpl = internal::partial_lu_impl<Scalar, (Options & RowMajor) ? RowMajor : ColMajor, int, N>;
  using DynImpl = internal::partial_lu_impl<Scalar, (Options & RowMajor) ? RowMajor : ColMajor, int, Dynamic>;

  // Returns the index of the first exactly-zero pivot, which PartialPivLU discards, after checking that the fixed and
  // the dynamic kernel agree on it.
  auto first_zero_pivot = [](const Fixed& a) {
    Fixed fixed_lu = a;
    Dyn dyn_lu = a;
    Matrix<int, N, 1> fixed_tr;
    Matrix<int, Dynamic, 1> dyn_tr(N);
    int fixed_nb = -1, dyn_nb = -1;
    const Index fixed_zero =
        FixedImpl::blocked_lu(N, N, fixed_lu.data(), fixed_lu.outerStride(), fixed_tr.data(), fixed_nb);
    const Index dyn_zero = DynImpl::blocked_lu(N, N, dyn_lu.data(), dyn_lu.outerStride(), dyn_tr.data(), dyn_nb);
    VERIFY_IS_EQUAL(fixed_zero, dyn_zero);
    return fixed_zero;
  };

  // Checks both kernels and returns the bound of the fixed one.
  auto check = [](const Fixed& a) {
    check_partial_piv_factors(PartialPivLU<Dyn>(a), a);
    return check_partial_piv_factors(PartialPivLU<Fixed>(a), a);
  };

  // Nonsingular random matrices: most steps swap rows, and every step runs a full rank-1 update.
  for (int repeat = 0; repeat < 4; ++repeat) {
    const Fixed a = Fixed::Random();
    const RealScalar bound = check(a);
    VERIFY_IS_EQUAL(first_zero_pivot(a), Index(-1));
    const PartialPivLU<Fixed> lu(a);
    const Vector b = Vector::Random();
    const Vector x = lu.solve(b);
    VERIFY((a * x - b).norm() <= bound * x.norm());
  }

  // A row-permuted upper triangular matrix with diagonal 1, ..., N: partial pivoting recovers U exactly with L = I, so
  // the determinant is exactly sign(perm) N!, which checks the transposition count. N! is exact in float up to N = 13.
  {
    PermutationMatrix<N, N, int> perm;
    perm.setIdentity();
    for (int i = N - 1; i > 0; --i) std::swap(perm.indices()[i], perm.indices()[internal::random<int>(0, i)]);
    Fixed upper = Fixed::Random().template triangularView<Upper>();
    RealScalar factorial(1);
    for (int i = 0; i < N; ++i) {
      upper(i, i) = Scalar(RealScalar(i + 1));
      factorial *= RealScalar(i + 1);
    }
    const Fixed a = perm * upper;
    PartialPivLU<Fixed> lu(a);
    VERIFY_IS_EQUAL(lu.matrixLU(), upper);
    VERIFY_IS_EQUAL(lu.determinant(), Scalar(RealScalar(perm.determinant()) * factorial));
    check(a);
  }

  // Singular: an exactly zero column j stays exactly zero through elimination, so pivot j is exactly zero and every
  // earlier one is not. j = 0 and interior j take the zero branch of the pivot search; j = N - 1 takes the last-row
  // check. The factorization still satisfies P A = L U, and the determinant is exactly zero.
  for (int j : {0, internal::random<int>(0, N - 1), N - 1}) {
    Fixed a = Fixed::Random();
    a.col(j).setZero();
    check(a);
    VERIFY_IS_EQUAL(first_zero_pivot(a), Index(j));
    VERIFY_IS_EQUAL(PartialPivLU<Fixed>(a).determinant(), Scalar(0));
  }
}

template <typename Scalar, int Options>
void lu_subspace_expressions() {
  using Mat = Matrix<Scalar, 4, 4, Options>;
  Mat original = Mat::Zero();
  original(0, 3) = Scalar(8);
  original(2, 1) = Scalar(2);
  original(2, 2) = Scalar(1);
  FullPivLU<Mat, long> lu(original);
  const auto kernel = lu.kernel();
  const auto image = lu.image(original);
  using KernelMatrix = typename decltype(kernel)::PlainObject;
  using ImageMatrix = typename decltype(image)::PlainObject;
  STATIC_CHECK(KernelMatrix::RowsAtCompileTime == 4);
  STATIC_CHECK(KernelMatrix::MaxColsAtCompileTime == 4);
  STATIC_CHECK(ImageMatrix::RowsAtCompileTime == 4);
  STATIC_CHECK(ImageMatrix::MaxColsAtCompileTime == 4);
  STATIC_CHECK(KernelMatrix::IsRowMajor == (Options == RowMajor));
  STATIC_CHECK(ImageMatrix::IsRowMajor == (Options == RowMajor));

  VERIFY_IS_EQUAL(kernel.rows(), 4);
  VERIFY_IS_EQUAL(kernel.cols(), 2);
  VERIFY_IS_EQUAL(image.rows(), 4);
  VERIFY_IS_EQUAL(image.cols(), 2);
  const KernelMatrix nullspace = kernel;
  const ImageMatrix range = image;
  VERIFY_IS_EQUAL(nullspace.fullPivLu().rank(), 2);
  VERIFY_IS_EQUAL((original * kernel).norm(), typename Mat::RealScalar(0));
  VERIFY_IS_APPROX(kernel + kernel, Scalar(2) * nullspace);
  VERIFY_IS_APPROX(image + image, Scalar(2) * range);
  VERIFY_IS_APPROX(range.col(0), original.col(3));
  VERIFY_IS_APPROX(range.col(1), original.col(1));

  Mat destination = Mat::Constant(Scalar(7));
  destination.template leftCols<2>() = kernel;
  destination.template rightCols<2>() = image;
  VERIFY_IS_APPROX(destination.template leftCols<2>(), nullspace);
  VERIFY_IS_APPROX(destination.template rightCols<2>(), range);

  Mat factorStorage = original;
  FullPivLU<Ref<Mat>, long> inplace(factorStorage);
  factorStorage.template middleCols<2>(1) = inplace.image(original);
  VERIFY_IS_APPROX(factorStorage.template middleCols<2>(1), range);
  // kernel() must also read the factorization before it writes a destination in the same storage.
  for (Index first_col : {0, 2}) {
    factorStorage = original;
    FullPivLU<Ref<Mat>, long> inplace_kernel(factorStorage);
    factorStorage.middleCols(first_col, 2) = inplace_kernel.kernel();
    VERIFY_IS_APPROX(factorStorage.middleCols(first_col, 2), nullspace);
  }

  original.setZero();
  lu.compute(original);
  VERIFY_IS_EQUAL(lu.image(original).cols(), 1);
  VERIFY_IS_EQUAL(lu.image(original).eval().norm(), typename Mat::RealScalar(0));
  VERIFY_IS_APPROX(lu.kernel(), Mat::Identity());
  original.setIdentity();
  lu.compute(original);
  VERIFY_IS_EQUAL(lu.kernel().cols(), 1);
  VERIFY_IS_EQUAL(lu.kernel().eval().norm(), typename Mat::RealScalar(0));
  VERIFY_IS_APPROX(lu.image(original), original);

  // The pivots are 8, 1, -2, 0: thresholding must select columns 0 and 2, not a prefix.
  original.setZero();
  original(0, 0) = Scalar(8);
  original.template block<2, 2>(1, 1) << Scalar(1), Scalar(1), Scalar(1), Scalar(-1);
  lu.compute(original).setThreshold(typename Mat::RealScalar(0.1875));
  VERIFY_IS_EQUAL(lu.rank(), 2);
  const ImageMatrix thresholded = lu.image(original);
  VERIFY_IS_APPROX(thresholded.col(0), original.col(0));
  VERIFY_IS_APPROX(thresholded.col(1), original.col(2));
  // U's counted rows (8 0 0 0) and (0 0 -2 0) have the kernel span(e_1, e_3), in the column order of Q. L's multiplier
  // l_21 = 1, stored where row 2 of U is zero, must not enter it.
  using RealVector = Matrix<typename Mat::RealScalar, 4, 1>;
  const auto& q = lu.permutationQ().indices();
  const KernelMatrix thresholded_kernel = lu.kernel();
  VERIFY_IS_EQUAL(thresholded_kernel.cols(), 2);
  VERIFY(thresholded_kernel.col(0).cwiseAbs() == RealVector::Unit(q(1)));
  VERIFY(thresholded_kernel.col(1).cwiseAbs() == RealVector::Unit(q(3)));
  // The solves must use the same pivots, S = {0, 2}, with U_S = diag(8, -2). Then A x0 is solved by x0 when
  // Q^-1 x0 = e_0 + e_2, and A^* x0 by x0 when L^* P x0 = e_0 + e_2. A solve with the leading block divides by the
  // pivot 1 and drops the pivot -2.
  using Vector = Matrix<Scalar, 4, 1>;
  const Vector counted_unit = Vector::Unit(0) + Vector::Unit(2);
  const Vector x0 = lu.permutationQ() * counted_unit;
  VERIFY_IS_APPROX(lu.solve(original * x0).eval(), x0);
  const Vector adjoint_x0 =
      lu.permutationP().inverse() * lu.matrixLU().template triangularView<UnitLower>().adjoint().solve(counted_unit);
  VERIFY_IS_APPROX(lu.adjoint().solve(original.adjoint() * adjoint_x0).eval(), adjoint_x0);
}

// kernel() and image() must select the pivots that rank() counts. For A = diag(big, small, 0), maxpivot * threshold
// is subnormal, so rank() compares at maxpivot's scale. Unscaled, output flushing turns the default threshold's product
// into zero, and the second threshold's product rounds up to small.
template <typename MatrixType>
void lu_rank_pivots_at_subnormal_scale() {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using DynamicMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using RealVector3 = Matrix<RealScalar, 3, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;

  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent - 1;
  const int digits = std::numeric_limits<RealScalar>::digits;
  const int denorm_min_exponent = min_exponent - digits + 1;
  const int big_exponent = min_exponent + digits / 2;
  const RealScalar big = std::ldexp(RealScalar(1), big_exponent);
  struct Case {
    RealScalar small;
    RealScalar threshold;  // zero for the default
  };
  const Case cases[] = {
      {std::ldexp(RealScalar(1), min_exponent - digits / 2 - 8), RealScalar(0)},
      {RealScalar(17) * std::ldexp(RealScalar(1), denorm_min_exponent),
       RealScalar(16.75) * std::ldexp(RealScalar(1), denorm_min_exponent - big_exponent)},
  };
  for (const Case& c : cases) {
    MatrixType a = MatrixType::Zero(3, 3);
    a(0, 0) = Scalar(big);
    a(1, 1) = Scalar(c.small);
    forEachFlushToZeroMode([&](FlushToZeroMode mode) {
      FullPivLU<MatrixType> lu(a);
      if (c.threshold != RealScalar(0)) lu.setThreshold(c.threshold);
      // Flushing can turn the subnormal entry into a zero pivot.
      if (mode == FlushToZeroMode::None) VERIFY_IS_EQUAL(lu.nonzeroPivots(), 2);
      const Index rank = lu.rank();
      const DynamicMatrix kernel = lu.kernel();
      const DynamicMatrix image = lu.image(a);
      VERIFY(rank == 1 || rank == 2);
      VERIFY_IS_EQUAL(kernel.cols(), 3 - rank);
      VERIFY_IS_EQUAL(image.cols(), rank);
      VERIFY(image.col(0) == a.col(0));
      if (rank == 2) VERIFY(image.col(1) == a.col(1));
      // The kernel is spanned by the unit vectors of the columns that rank() rejects.
      VERIFY(kernel.col(kernel.cols() - 1).cwiseAbs() == RealVector3::Unit(2));
      if (rank == 1) VERIFY(kernel.col(0).cwiseAbs() == RealVector3::Unit(1));
    });
  }
}

// a from random_low_rank_plus_noise(), whose negligible and counted pivots interleave. With w = Q^-1 k, U_r w = 0
// and U w is nonzero only at negligible rows, where |u_ij| <= cut; as |l_ij| <= 1, ||a k|| <= n^2 cut ||k||. That bound
// also admits the wrong rows of U near the cut, so also check per entry that |U_r w| <= gamma_n |U_r| |w|, the backward
// error of back substitution (Higham, Thm. 8.5).
template <typename MatrixType>
void lu_kernel_low_rank_plus_noise() {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  int rejected_before_counted = 0;
  for (int attempt = 0; attempt < 5000 && rejected_before_counted < 8; ++attempt) {
    const Index n = internal::random<Index>(4, 12);
    const MatrixType a = random_low_rank_plus_noise<MatrixType>(n, n);

    const FullPivLU<MatrixType> lu(a);
    const RealScalar cut = lu.threshold() * lu.maxPivot();
    Index end = 0;
    for (Index i = 0; i < n; ++i)
      if (numext::abs(lu.matrixLU()(i, i)) > cut) end = i + 1;
    if (end > lu.rank()) ++rejected_before_counted;
    if (lu.rank() == n) continue;

    MatrixType kernel = lu.kernel();
    VERIFY_IS_EQUAL(kernel.cols(), n - lu.rank());
    for (Index j = 0; j < kernel.cols(); ++j)
      VERIFY((a * kernel.col(j)).norm() <= RealScalar(2 * n * n) * cut * kernel.col(j).norm());
    const MatrixType w = lu.permutationQ().inverse() * kernel;
    const MatrixType u = lu.matrixLU().template triangularView<Upper>();
    MatrixType u_r(lu.rank(), n);
    for (Index i = 0, row = 0; i < n; ++i)
      if (numext::abs(lu.matrixLU()(i, i)) > cut) u_r.row(row++) = u.row(i);
    const RealScalar gamma = RealScalar(4 * n) * NumTraits<RealScalar>::epsilon();
    VERIFY(((u_r * w).cwiseAbs().array() <= gamma * (u_r.cwiseAbs() * w.cwiseAbs()).array()).all());
    kernel.colwise().normalize();
    ColPivHouseholderQR<MatrixType> qr(kernel);
    qr.setThreshold(RealScalar(1e-3));
    VERIFY_IS_EQUAL(qr.rank(), kernel.cols());
  }
  VERIFY(rejected_before_counted >= 8);
}

// A user-defined score of a complex type also applies to PartialPivLU.
struct CustomScoreReal {};
namespace Eigen {
namespace internal {
template <>
struct scalar_score_coeff_op<std::complex<CustomScoreReal>> {
  using result_type = int;
};
}  // namespace internal
}  // namespace Eigen

template <typename Scalar>
using partial_pivot_score_is_inherited =
    std::is_base_of<internal::scalar_score_coeff_op<Scalar>, internal::scalar_partial_pivot_score_op<Scalar>>;

// PartialPivLU scores a complex x by |Re x| + |Im x|, which ranks 0.8 + 0.8i above 1.2.
template <typename Scalar>
void lu_partial_piv_complex_score() {
  Matrix<Scalar, 3, 3> a;
  a << Scalar(1.2f), Scalar(0), Scalar(0), Scalar(0), Scalar(0.1f), Scalar(0), Scalar(0.8f, 0.8f), Scalar(0),
      Scalar(0.1f);
  Matrix<Scalar, Dynamic, Dynamic> col_major = a;
  Matrix<Scalar, Dynamic, Dynamic, RowMajor> row_major = a;
  VERIFY_IS_EQUAL(a.partialPivLu().permutationP().indices()[2], 0);
  VERIFY_IS_EQUAL(col_major.partialPivLu().permutationP().indices()[2], 0);
  VERIFY_IS_EQUAL(row_major.partialPivLu().permutationP().indices()[2], 0);

  STATIC_CHECK((!partial_pivot_score_is_inherited<Scalar>::value));
  STATIC_CHECK((partial_pivot_score_is_inherited<typename Scalar::value_type>::value));
  STATIC_CHECK((partial_pivot_score_is_inherited<std::complex<CustomScoreReal>>::value));
}

// The pivot search and rank() of FullPivLU both compare |x|, which ranks 1.2 above 0.8 + 0.8i. With the threshold
// below, rank() counts the pivots 10 and 1.2, and the solves must use the same ones.
template <typename Scalar>
void lu_full_piv_complex_pivot_order() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  Matrix<Scalar, 3, 1> diagonal(Scalar(10), Scalar(0.8f, 0.8f), Scalar(1.2f));
  Matrix<Scalar, 3, 3> a = diagonal.asDiagonal();
  Matrix<Scalar, 3, 1> b(Scalar(0), Scalar(0), Scalar(1.2f));
  FullPivLU<Matrix<Scalar, 3, 3>> lu(a);
  VERIFY_IS_EQUAL(lu.permutationQ().indices()[1], 2);
  lu.setThreshold(RealScalar(0.115f));
  VERIFY_IS_EQUAL(lu.rank(), 2);
  VERIFY_IS_APPROX(a * lu.solve(b), b);
  VERIFY_IS_APPROX(a.transpose() * lu.transpose().solve(b), b);
}

// Checks the solves of lu for A x = b and A^* x = b_adjoint, with S = the pivots that counted marks. PAQ = LU with
// L rows x rows. With y = Q^-1 x, A x = b must solve U_S y_S = (L^-1 P b)_S with y zero outside S. With w = L^* P x,
// A^* x = b_adjoint must solve U_S^* w_S = (Q^-1 b_adjoint)_S with w zero outside S. The bounds allow for the rounding
// of the c and w recomputed here: gamma |L| |c| and gamma |L^*| |P x|.
template <typename MatrixType, typename Rhs>
void check_lu_counted_solves(const FullPivLU<MatrixType>& lu, const Array<bool, Dynamic, 1>& counted, const Rhs& b,
                             const Rhs& b_adjoint) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  using RealVector = Matrix<RealScalar, Dynamic, 1>;
  const Index rows = lu.rows(), cols = lu.cols(), smalldim = counted.size();
  const auto is_counted = [&](Index i) { return i < smalldim && counted(i); };
  const RealScalar gamma = RealScalar(4 * (std::max)(rows, cols)) * NumTraits<RealScalar>::epsilon();
  const MatrixType u = lu.matrixLU().template triangularView<Upper>();
  MatrixType l = MatrixType::Identity(rows, rows);
  l.leftCols(smalldim).template triangularView<StrictlyLower>() = lu.matrixLU().leftCols(smalldim);

  const Rhs solution = lu.solve(b);
  VERIFY(solution.allFinite());
  for (Index k = 0; k < b.cols(); ++k) {
    const Vector y = lu.permutationQ().inverse() * solution.col(k);
    const Vector c = l.template triangularView<UnitLower>().solve(lu.permutationP() * b.col(k));
    for (Index i = 0; i < cols; ++i)
      if (!is_counted(i)) VERIFY_IS_EQUAL(y(i), Scalar(0));
    VERIFY(counted_upper_rows_solved(u, counted, y, c, RealVector(l.cwiseAbs() * c.cwiseAbs()), gamma));
  }

  // transpose() solves with the conjugate: A^T conj(x) = conj(b) is A^* x = b.
  const Rhs adjoint_solution = lu.adjoint().solve(b_adjoint);
  const Rhs transpose_solution = Rhs(lu.transpose().solve(b_adjoint.conjugate())).conjugate();
  for (const Rhs& x : {adjoint_solution, transpose_solution}) {
    VERIFY(x.allFinite());
    for (Index k = 0; k < x.cols(); ++k) {
      const Vector px = lu.permutationP() * x.col(k);
      const Vector w = l.adjoint() * px;
      const RealVector w_err = l.adjoint().cwiseAbs() * px.cwiseAbs();
      for (Index i = 0; i < rows; ++i)
        if (!is_counted(i)) VERIFY(numext::abs(w(i)) <= gamma * w_err(i));
      VERIFY(counted_upper_adjoint_rows_solved(u, counted, w, Vector(lu.permutationQ().inverse() * b_adjoint.col(k)),
                                               RealVector(u.adjoint().cwiseAbs() * w_err), gamma));
    }
  }
}

// The solves for a from random_low_rank_plus_noise(), square, tall and wide, each until 8 have a negligible pivot
// before a counted one. A vector right-hand side updates after each run of pivots with a matrix-vector product, a
// 3-column one with a matrix-matrix product.
template <typename MatrixType>
void lu_solve_low_rank_plus_noise() {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  for (int shape = 0; shape < 3; ++shape) {
    int interleaved = 0;
    for (int attempt = 0; attempt < 5000 && interleaved < 8; ++attempt) {
      const Index n = internal::random<Index>(4, 12);
      const Index rows = shape == 1 ? n + 3 : n, cols = shape == 2 ? n + 3 : n;
      const FullPivLU<MatrixType> lu(random_low_rank_plus_noise<MatrixType>(rows, cols));
      const RealScalar cut = lu.threshold() * lu.maxPivot();
      Array<bool, Dynamic, 1> counted((std::min)(rows, cols));
      Index end = 0;
      for (Index i = 0; i < counted.size(); ++i) {
        counted(i) = numext::abs(lu.matrixLU()(i, i)) > cut;
        if (counted(i)) end = i + 1;
      }
      VERIFY_IS_EQUAL(Index(counted.count()), lu.rank());
      if (end > lu.rank()) ++interleaved;

      check_lu_counted_solves(lu, counted, Vector(Vector::Random(rows)), Vector(Vector::Random(cols)));
      check_lu_counted_solves(lu, counted, MatrixType(MatrixType::Random(rows, 3)),
                              MatrixType(MatrixType::Random(cols, 3)));
    }
    VERIFY(interleaved >= 8);
  }
}

EIGEN_DECLARE_TEST(lu) {
  CALL_SUBTEST_5(lu_full_piv_complex_pivot_order<std::complex<float>>());
  CALL_SUBTEST_6(lu_full_piv_complex_pivot_order<std::complex<double>>());
  CALL_SUBTEST_5(lu_partial_piv_complex_score<std::complex<float>>());
  CALL_SUBTEST_6(lu_partial_piv_complex_score<std::complex<double>>());

  CALL_SUBTEST_16((lu_subspace_expressions<float, ColMajor>()));
  CALL_SUBTEST_16((lu_subspace_expressions<double, RowMajor>()));
  CALL_SUBTEST_16((lu_subspace_expressions<std::complex<float>, RowMajor>()));
  CALL_SUBTEST_16((lu_subspace_expressions<std::complex<double>, ColMajor>()));

  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(lu_non_invertible<Matrix3f>());
    CALL_SUBTEST_1(lu_invertible<Matrix3f>());
    CALL_SUBTEST_1(lu_verify_assert<Matrix3f>());
    CALL_SUBTEST_1(lu_partial_piv<Matrix3f>());

    CALL_SUBTEST_2((lu_non_invertible<Matrix<double, 4, 6> >()));
    CALL_SUBTEST_2((lu_verify_assert<Matrix<double, 4, 6> >()));
    CALL_SUBTEST_2(lu_partial_piv<Matrix2d>());
    CALL_SUBTEST_2(lu_partial_piv<Matrix4d>());
    CALL_SUBTEST_2((lu_partial_piv<Matrix<double, 6, 6> >()));

    CALL_SUBTEST_3(lu_non_invertible<MatrixXf>());
    CALL_SUBTEST_3(lu_invertible<MatrixXf>());
    CALL_SUBTEST_3(lu_verify_assert<MatrixXf>());
    CALL_SUBTEST_3(lu_determinant<MatrixXf>(internal::random<int>(1, 30)));

    CALL_SUBTEST_4(lu_non_invertible<MatrixXd>());
    CALL_SUBTEST_4(lu_invertible<MatrixXd>());
    CALL_SUBTEST_4(lu_partial_piv<MatrixXd>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE)));
    CALL_SUBTEST_4(lu_verify_assert<MatrixXd>());
    CALL_SUBTEST_4(lu_empty<MatrixXd>());
    CALL_SUBTEST_4(lu_determinant<MatrixXd>(internal::random<int>(1, 30)));
    CALL_SUBTEST_4(lu_determinant_rank_deficient<MatrixXd>(internal::random<int>(2, 30)));
    CALL_SUBTEST_3(lu_determinant_overflow<MatrixXf>());
    CALL_SUBTEST_3(lu_rank_pivots_at_subnormal_scale<MatrixXf>());
    CALL_SUBTEST_6(lu_rank_pivots_at_subnormal_scale<MatrixXcd>());

    CALL_SUBTEST_5(lu_non_invertible<MatrixXcf>());
    CALL_SUBTEST_5(lu_invertible<MatrixXcf>());
    CALL_SUBTEST_5(lu_verify_assert<MatrixXcf>());
    CALL_SUBTEST_5(lu_determinant<MatrixXcf>(internal::random<int>(1, 30)));

    CALL_SUBTEST_6(lu_non_invertible<MatrixXcd>());
    CALL_SUBTEST_6(lu_invertible<MatrixXcd>());
    CALL_SUBTEST_6(lu_partial_piv<MatrixXcd>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE)));
    CALL_SUBTEST_6(lu_verify_assert<MatrixXcd>());
    CALL_SUBTEST_6(lu_empty<MatrixXcd>());
    CALL_SUBTEST_6(lu_determinant<MatrixXcd>(internal::random<int>(1, 30)));
    CALL_SUBTEST_6(lu_determinant_rank_deficient<MatrixXcd>(internal::random<int>(2, 30)));

    CALL_SUBTEST_7((lu_non_invertible<Matrix<float, Dynamic, 16> >()));

    // Test problem size constructors
    CALL_SUBTEST_8(PartialPivLU<MatrixXf>(10));
    CALL_SUBTEST_8(FullPivLU<MatrixXf>(10, 20););

    CALL_SUBTEST_9(test_2889());

    CALL_SUBTEST_3(lu_kernel_low_rank_plus_noise<MatrixXf>());
    CALL_SUBTEST_4(lu_kernel_low_rank_plus_noise<MatrixXd>());
    CALL_SUBTEST_5(lu_kernel_low_rank_plus_noise<MatrixXcf>());
    CALL_SUBTEST_6(lu_kernel_low_rank_plus_noise<MatrixXcd>());
    CALL_SUBTEST_21(lu_solve_low_rank_plus_noise<MatrixXf>());
    CALL_SUBTEST_21((lu_solve_low_rank_plus_noise<Matrix<float, Dynamic, Dynamic, RowMajor>>()));
    CALL_SUBTEST_22(lu_solve_low_rank_plus_noise<MatrixXd>());
    CALL_SUBTEST_22((lu_solve_low_rank_plus_noise<Matrix<double, Dynamic, Dynamic, RowMajor>>()));
    CALL_SUBTEST_23(lu_solve_low_rank_plus_noise<MatrixXcf>());
    CALL_SUBTEST_23((lu_solve_low_rank_plus_noise<Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor>>()));
    CALL_SUBTEST_24(lu_solve_low_rank_plus_noise<MatrixXcd>());
    CALL_SUBTEST_24((lu_solve_low_rank_plus_noise<Matrix<std::complex<double>, Dynamic, Dynamic, RowMajor>>()));
  }

  CALL_SUBTEST_10((lu_strided_pivots<float, ColMajor>()));
  CALL_SUBTEST_11((lu_strided_pivots<double, ColMajor>()));
  CALL_SUBTEST_12((lu_strided_pivots<std::complex<float>, ColMajor>()));
  CALL_SUBTEST_13((lu_strided_pivots<std::complex<double>, ColMajor>()));
  CALL_SUBTEST_14((lu_strided_pivots<double, RowMajor>()));
  CALL_SUBTEST_15((lu_strided_pivots<std::complex<double>, RowMajor>()));

  CALL_SUBTEST_20((lu_partial_piv_solve_aliasing<double, ColMajor>()));
  CALL_SUBTEST_20((lu_partial_piv_solve_aliasing<std::complex<float>, ColMajor>()));
  CALL_SUBTEST_20((lu_partial_piv_solve_aliasing<double, RowMajor>()));
  CALL_SUBTEST_20((lu_partial_piv_solve_aliasing<std::complex<double>, RowMajor>()));

  // Blocking and vectorization boundary tests (deterministic, outside g_repeat).
  CALL_SUBTEST_3(lu_blocking_boundary<float>());
  CALL_SUBTEST_4(lu_blocking_boundary<double>());
  CALL_SUBTEST_5(lu_blocking_boundary<std::complex<float> >());
  CALL_SUBTEST_6(lu_blocking_boundary<std::complex<double> >());
  CALL_SUBTEST_4(lu_rowmajor_boundary<double>());
  CALL_SUBTEST_5(lu_rowmajor_boundary<std::complex<float> >());

  CALL_SUBTEST_17((lu_partial_piv_fixed<float, 1, ColMajor>()));
  CALL_SUBTEST_17((lu_partial_piv_fixed<float, 5, ColMajor>()));
  CALL_SUBTEST_17((lu_partial_piv_fixed<float, 12, RowMajor>()));
  CALL_SUBTEST_17((lu_partial_piv_fixed<float, 13, RowMajor>()));
  CALL_SUBTEST_17((lu_partial_piv_fixed<double, 5, ColMajor>()));
  CALL_SUBTEST_17((lu_partial_piv_fixed<double, 7, ColMajor>()));
  CALL_SUBTEST_18((lu_partial_piv_fixed<double, 8, ColMajor>()));
  CALL_SUBTEST_18((lu_partial_piv_fixed<double, 12, ColMajor>()));
  CALL_SUBTEST_18((lu_partial_piv_fixed<double, 13, ColMajor>()));
  CALL_SUBTEST_18((lu_partial_piv_fixed<double, 10, RowMajor>()));
  CALL_SUBTEST_18((lu_partial_piv_fixed<double, 11, RowMajor>()));
  CALL_SUBTEST_19((lu_partial_piv_fixed<std::complex<double>, 7, ColMajor>()));
  CALL_SUBTEST_19((lu_partial_piv_fixed<std::complex<float>, 9, RowMajor>()));
  CALL_SUBTEST_19((lu_partial_piv_fixed<std::complex<double>, 12, RowMajor>()));
  CALL_SUBTEST_19((lu_partial_piv_fixed<std::complex<float>, 11, ColMajor>()));
}
