// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2010,2012 Jitse Niesen <jitse@maths.leeds.ac.uk>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "fp_control.h"
#include <limits>
#include <Eigen/Eigenvalues>

template <typename MatrixType>
void verifyIsQuasiTriangular(const MatrixType& T) {
  const Index size = T.cols();
  using Scalar = typename MatrixType::Scalar;

  // Check T is lower Hessenberg
  for (int row = 2; row < size; ++row) {
    for (int col = 0; col < row - 1; ++col) {
      VERIFY_IS_EQUAL(T(row, col), Scalar(0));
    }
  }

  // Check that any non-zero on the subdiagonal is followed by a zero and is
  // part of a 2x2 diagonal block with imaginary eigenvalues.
  for (int row = 1; row < size; ++row) {
    if (!numext::is_exactly_zero(T(row, row - 1))) {
      VERIFY(row == size - 1 || numext::is_exactly_zero(T(row + 1, row)));
      // The test RealSchur::splitOffTwoRows keeps a block on: q = p^2 + bc < 0 with p = (a-d)/2.
      // tr^2 - 4*det would cancel the common diagonal shift.
      const Scalar half_difference = (T(row - 1, row - 1) - T(row, row)) / Scalar(2);
      VERIFY(half_difference * half_difference + T(row - 1, row) * T(row, row - 1) < Scalar(0));
    }
  }
}

template <typename MatrixType>
void schur(int size = MatrixType::ColsAtCompileTime) {
  // Test basic functionality: T is quasi-triangular and A = U T U*
  for (int counter = 0; counter < g_repeat; ++counter) {
    MatrixType A = MatrixType::Random(size, size);
    RealSchur<MatrixType> schurOfA(A);
    VERIFY_IS_EQUAL(schurOfA.info(), Success);
    const MatrixType& U = schurOfA.matrixU();
    const MatrixType& T = schurOfA.matrixT();
    verifyIsQuasiTriangular(T);
    VERIFY_IS_APPROX(A, U * T * U.transpose());
    VERIFY_RAISES_ASSERT(RealSchur<MatrixType>(A, {}).matrixU());  // {} is computeU = false
  }

  // Test asserts when not initialized
  RealSchur<MatrixType> rsUninitialized;
  VERIFY_RAISES_ASSERT(rsUninitialized.matrixT());
  VERIFY_RAISES_ASSERT(rsUninitialized.matrixU());
  VERIFY_RAISES_ASSERT(rsUninitialized.info());

  // Test whether compute() and constructor returns same result
  MatrixType A = MatrixType::Random(size, size);
  RealSchur<MatrixType> rs1;
  rs1.compute(A);
  RealSchur<MatrixType> rs2(A);
  VERIFY_IS_EQUAL(rs1.info(), Success);
  VERIFY_IS_EQUAL(rs2.info(), Success);
  VERIFY_IS_EQUAL(rs1.matrixT(), rs2.matrixT());
  VERIFY_IS_EQUAL(rs1.matrixU(), rs2.matrixU());

  // Test maximum number of iterations
  RealSchur<MatrixType> rs3;
  rs3.setMaxIterations(RealSchur<MatrixType>::m_maxIterationsPerRow * size).compute(A);
  VERIFY_IS_EQUAL(rs3.info(), Success);
  VERIFY_IS_EQUAL(rs3.matrixT(), rs1.matrixT());
  VERIFY_IS_EQUAL(rs3.matrixU(), rs1.matrixU());
  if (size > 2) {
    rs3.setMaxIterations(1).compute(A);
    VERIFY_IS_EQUAL(rs3.info(), NoConvergence);
    VERIFY_IS_EQUAL(rs3.getMaxIterations(), 1);
  }

  MatrixType Atriangular = A;
  Atriangular.template triangularView<StrictlyLower>().setZero();
  rs3.setMaxIterations(1).compute(Atriangular);  // triangular matrices do not need any iterations
  VERIFY_IS_EQUAL(rs3.info(), Success);
  VERIFY_IS_APPROX(rs3.matrixT(), Atriangular);  // approx because of scaling...
  VERIFY_IS_EQUAL(rs3.matrixU(), MatrixType::Identity(size, size));

  // Test computation of only T, not U
  RealSchur<MatrixType> rsOnlyT(A, false);
  VERIFY_IS_EQUAL(rsOnlyT.info(), Success);
  VERIFY_IS_EQUAL(rs1.matrixT(), rsOnlyT.matrixT());
  VERIFY_RAISES_ASSERT(rsOnlyT.matrixU());

  if (size > 2 && size < 20) {
    // Test matrix with NaN
    A(0, 0) = std::numeric_limits<typename MatrixType::Scalar>::quiet_NaN();
    RealSchur<MatrixType> rsNaN(A);
    VERIFY_IS_EQUAL(rsNaN.info(), NoConvergence);
  }
}

// Structured inputs larger than one window of the Francis step's deferred left updates (32 reflectors). The
// permutation, companion and Jordan matrices give reflectors with exactly zero bulges (tau == 0), which the deferred
// path must skip as the immediate one does.
template <typename Scalar>
void real_schur_structured_windows() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  for (Index n : {Index(40), Index(70)}) {
    const MatrixType identity = MatrixType::Identity(n, n);
    // Backward stable: ||A - U T U^T|| and ||U^T U - I|| are O(n eps) relative to ||A|| and 1.
    const Scalar bound = Scalar(10 * n) * NumTraits<Scalar>::epsilon();
    MatrixType cyclic = MatrixType::Zero(n, n);
    for (Index i = 0; i < n; ++i) cyclic(i, (i + 1) % n) = Scalar(1);
    MatrixType companion = MatrixType::Zero(n, n);
    companion.diagonal(-1).setOnes();
    companion.col(n - 1).setRandom();
    MatrixType jordan = MatrixType::Identity(n, n) * Scalar(2);
    jordan.diagonal(1).setOnes();
    MatrixType decoupled = MatrixType::Random(n, n).template triangularView<Upper>();
    decoupled.diagonal(-1).setRandom();
    decoupled(n / 2, n / 2 - 1) = Scalar(0);
    for (const MatrixType* a : {&cyclic, &companion, &jordan, &decoupled}) {
      RealSchur<MatrixType> rs(*a);
      VERIFY_IS_EQUAL(rs.info(), Success);
      const MatrixType& T = rs.matrixT();
      const MatrixType& U = rs.matrixU();
      verifyIsQuasiTriangular(T);
      VERIFY((*a - U * T * U.transpose()).norm() <= bound * a->norm());
      VERIFY((U.transpose() * U - identity).norm() <= bound);
    }
  }
}

template <typename = void>
void test_bug2633() {
  Eigen::MatrixXd A(4, 4);
  A << 0, 0, 0, -2, 1, 0, 0, -0, 0, 1, 0, 2, 0, 0, 2, -0;
  RealSchur<Eigen::MatrixXd> schur(A);
  VERIFY(schur.info() == Eigen::Success);
}

template <typename = void>
void real_schur_power_of_two_scaling() {
  // Reciprocal scaling rounds the smaller diagonal entry up by one ULP.
  Matrix2f matrix = Matrix2f::Zero();
  matrix(0, 0) = numext::bit_cast<float>(numext::uint32_t(0x58f6aaed));
  matrix(0, 1) = numext::bit_cast<float>(numext::uint32_t(0x52123456));
  matrix(1, 1) = numext::bit_cast<float>(numext::uint32_t(0x537dcf0e));

  const RealSchur<Matrix2f> schur(matrix);
  VERIFY_IS_EQUAL(schur.info(), Success);
  VERIFY_IS_EQUAL(schur.matrixT(), matrix);

  // Probe arithmetic, not just loads: FTZ can preserve an input yet flush a subnormal result.
  volatile float normalMinInput = (std::numeric_limits<float>::min)();
  volatile float epsilonInput = std::numeric_limits<float>::epsilon();
  const float denormMin = normalMinInput * epsilonInput;
  if (!(denormMin > 0.0f)) return;
  matrix.setZero();
  matrix.diagonal() << 1.5f, denormMin;
  const RealSchur<Matrix2f> tailSchur(matrix);
  VERIFY_IS_EQUAL(tailSchur.matrixT()(1, 1), denormMin);
}

template <typename MatrixType>
void real_schur_subnormal_restoration(Index n = MatrixType::RowsAtCompileTime) {
  using Scalar = typename MatrixType::Scalar;
  using Bits = typename numext::get_integer_by_size<sizeof(Scalar)>::unsigned_type;
  const Scalar normal_min = (std::numeric_limits<Scalar>::min)();
  const Bits half_min_bits = numext::bit_cast<Bits>(normal_min) >> 1;
  MatrixType matrix = MatrixType::Zero(n, n);
  matrix(0, 0) = normal_min;
  matrix(1, 1) = numext::bit_cast<Scalar>(half_min_bits);
  const ScopedFlushToZero flush;
  for (bool compute_u : {false, true}) {
    const RealSchur<MatrixType> schur(matrix, compute_u);
    VERIFY_IS_EQUAL(schur.info(), Success);
    // Compare representations: DAZ can make an erroneous zero compare equal to a subnormal.
    VERIFY_IS_EQUAL(numext::bit_cast<Bits>(schur.matrixT()(1, 1)), half_min_bits);
    VERIFY_IS_EQUAL(numext::bit_cast<Bits>(schur.matrixT()(0, 0)), numext::bit_cast<Bits>(normal_min));
  }
}

template <typename Scalar, int StorageOrder>
void schur_workspace_stride() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  // The middle size selects the padded workspace for both float and double; its neighbours do not.
  const Index strideSize = 1024 / sizeof(Scalar);
  for (Index n : {strideSize - 1, strideSize, strideSize + 1}) {
    const Mat identity = Mat::Identity(n, n);
    Mat a = Mat::Random(n, n);
    const Scalar bound = Scalar(64 * n) * NumTraits<Scalar>::epsilon();
    RealSchur<Mat> solver(n);
    solver.compute(a);
    VERIFY_IS_EQUAL(solver.info(), Success);
    const Mat u = solver.matrixU(), t = solver.matrixT();
    verifyIsQuasiTriangular(t);
    VERIFY((a - u * t * u.transpose()).norm() <= bound * a.norm());
    VERIFY((u.transpose() * u - identity).norm() <= bound);

    solver.compute(a, false);
    VERIFY_IS_EQUAL(solver.info(), Success);
    VERIFY_IS_EQUAL(solver.matrixT(), t);

    HessenbergDecomposition<Mat> hess(a);
    const Mat h = hess.matrixH(), q = hess.matrixQ();
    solver.computeFromHessenberg(h, q, true);
    VERIFY_IS_EQUAL(solver.info(), Success);
    VERIFY((a - solver.matrixU() * solver.matrixT() * solver.matrixU().transpose()).norm() <= bound * a.norm());

    solver.setMaxIterations(1).computeFromHessenberg(h, q, true);
    VERIFY_IS_EQUAL(solver.info(), NoConvergence);
    // Partial results must be copied out of the workspace too.
    VERIFY((a - solver.matrixU() * solver.matrixT() * solver.matrixU().transpose()).norm() <= bound * a.norm());
    solver.setMaxIterations(-1);

    // A decoupled trailing block exercises active windows smaller than the padded matrix.
    a.bottomLeftCorner(n / 2, n - n / 2).setZero();
    EigenSolver<Mat> eig(a);
    VERIFY_IS_EQUAL(eig.info(), Success);
    VERIFY((a * eig.pseudoEigenvectors() - eig.pseudoEigenvectors() * eig.pseudoEigenvalueMatrix()).norm() <=
           bound * a.norm() * eig.pseudoEigenvectors().norm());
    solver.compute(identity);
    VERIFY_IS_EQUAL(solver.info(), Success);
    VERIFY_IS_EQUAL(solver.matrixT(), identity);
    VERIFY_IS_EQUAL(solver.matrixU(), identity);

    // Exercise subnormal restoration across the padded-workspace boundary too.
    real_schur_subnormal_restoration<Mat>(n);

    a.setZero();
    for (Scalar nonfinite : {NumTraits<Scalar>::quiet_NaN(), NumTraits<Scalar>::infinity()}) {
      a(n - 1, n - 1) = nonfinite;
      solver.compute(a);
      VERIFY_IS_EQUAL(solver.info(), NoConvergence);
      VERIFY(!(numext::isfinite)(solver.matrixT()(n - 1, n - 1)));
      VERIFY_RAISES_ASSERT(solver.matrixU());
      eig.compute(a, false);
      VERIFY_IS_EQUAL(eig.info(), NumericalIssue);
    }
  }
}

template <typename Scalar, int StorageOrder>
void schur_workspace_ref() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  using StridedRef = Ref<Mat, 0, Stride<Dynamic, Dynamic>>;
  const Index strideSize = 1024 / sizeof(Scalar);
  for (Index n : {strideSize - 1, strideSize}) {
    const Mat a = Mat::Random(n, n);
    const Mat identity = Mat::Identity(n, n);
    const Scalar bound = Scalar(64 * n) * NumTraits<Scalar>::epsilon();
    HessenbergDecomposition<Mat> hess(a);
    const Mat h = hess.matrixH(), q = hess.matrixQ();
    for (Index inner : {Index(1), Index(2)}) {
      for (Index extra : {Index(0), Index(1)}) {
        const Index outer = n * inner + extra;
        Matrix<Scalar, Dynamic, 1> storage = Matrix<Scalar, Dynamic, 1>::Constant(n * outer + 2, Scalar(17));
        Map<Mat, 0, Stride<Dynamic, Dynamic>> matrix(storage.data() + 1, n, n, Stride<Dynamic, Dynamic>(outer, inner));
        matrix = a;
        RealSchur<StridedRef> solver(matrix);
        VERIFY_IS_EQUAL(solver.info(), Success);
        VERIFY(internal::is_same_dense(matrix, solver.matrixT()));
        VERIFY((a - solver.matrixU() * matrix * solver.matrixU().transpose()).norm() <= bound * a.norm());
        VERIFY((solver.matrixU().transpose() * solver.matrixU() - identity).norm() <= bound);

        const Mat input = a * Scalar(8);
        solver.compute(input, false);
        VERIFY_IS_EQUAL(solver.info(), Success);
        VERIFY_IS_EQUAL(input, a * Scalar(8));
        VERIFY_RAISES_ASSERT(solver.matrixU());
        for (Index maxIters : {Index(1), Index(-1)}) {
          solver.setMaxIterations(maxIters).compute(input);
          VERIFY_IS_EQUAL(solver.info(), maxIters == -1 ? Success : NoConvergence);
          VERIFY((input - solver.matrixU() * matrix * solver.matrixU().transpose()).norm() <= bound * input.norm());
          solver.computeFromHessenberg(h, q, true);
          VERIFY_IS_EQUAL(solver.info(), maxIters == -1 ? Success : NoConvergence);
          VERIFY((a - solver.matrixU() * matrix * solver.matrixU().transpose()).norm() <= bound * a.norm());
        }
        // Exercise aliased input with an already suitable stride as well as a cache-conflicting one.
        matrix = h;
        solver.computeFromHessenberg(matrix, q, true);
        VERIFY_IS_EQUAL(solver.info(), Success);
        VERIFY((a - solver.matrixU() * matrix * solver.matrixU().transpose()).norm() <= bound * a.norm());
        solver.compute(Mat::Zero(n, n));
        VERIFY_IS_EQUAL(solver.info(), Success);
        VERIFY_IS_EQUAL(matrix, Mat::Zero(n, n));
        VERIFY_IS_EQUAL(solver.matrixU(), identity);
        VERIFY(internal::is_same_dense(matrix, solver.matrixT()));
        for (Index i = 0; i < storage.size(); ++i) {
          const Index offset = i - 1;
          const bool inMatrix =
              offset >= 0 && offset / outer < n && offset % outer < n * inner && offset % outer % inner == 0;
          if (!inMatrix) VERIFY_IS_EQUAL(storage(i), Scalar(17));
        }
      }
    }
  }
}

// Reordering keeps A = U T U^T while moving the selected eigenvalues into the leading diagonal blocks, so that the
// leading columns of U span their invariant subspace.
template <typename MatrixType>
void schur_reorder(Index size = MatrixType::ColsAtCompileTime) {
  using Scalar = typename MatrixType::Scalar;
  using ComplexScalar = std::complex<Scalar>;
  using DynamicMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  const auto negativeRealPart = [](const ComplexScalar& lambda) { return lambda.real() < Scalar(0); };
  const MatrixType identity = MatrixType::Identity(size, size);
  for (int counter = 0; counter < g_repeat; ++counter) {
    const MatrixType a = MatrixType::Random(size, size);
    const Scalar bound = Scalar(500 * size) * NumTraits<Scalar>::epsilon() * a.norm();
    const Scalar orthogonalBound = Scalar(500 * size) * NumTraits<Scalar>::epsilon();

    // reorder() decides on the eigenvalues of T, so take the reference from A and skip the comparison when an
    // eigenvalue sits close enough to the selection boundary for the two to disagree.
    const EigenSolver<MatrixType> eigenvalues(a);
    Index expected = 0;
    bool ambiguous = false;
    for (Index i = 0; i < size; ++i) {
      const ComplexScalar lambda = eigenvalues.eigenvalues()(i);
      if (negativeRealPart(lambda)) ++expected;
      if (numext::abs(lambda.real()) <= bound) ambiguous = true;
    }

    RealSchur<MatrixType> schur(a);
    VERIFY_IS_EQUAL(schur.info(), Success);
    const Index selected = schur.reorder(negativeRealPart);
    const MatrixType& t = schur.matrixT();
    const MatrixType& u = schur.matrixU();
    verifyIsQuasiTriangular(t);
    VERIFY((a - u * t * u.transpose()).norm() <= bound * Scalar(size));
    VERIFY((u.transpose() * u - identity).norm() <= orthogonalBound * Scalar(size));
    if (!ambiguous) VERIFY_IS_EQUAL(selected, expected);

    // The leading block holds exactly the selected eigenvalues and spans an invariant subspace of A.
    if (selected > 0) {
      const EigenSolver<DynamicMatrix> leading(t.topLeftCorner(selected, selected));
      for (Index i = 0; i < selected; ++i) VERIFY(leading.eigenvalues()(i).real() < bound);
      const DynamicMatrix basis = u.leftCols(selected);
      VERIFY((a * basis - basis * t.topLeftCorner(selected, selected)).norm() <= bound * Scalar(size));
    }

    // Selecting everything or nothing moves nothing, and reordering a second time is a no-op.
    const MatrixType before = t;
    VERIFY_IS_EQUAL(schur.reorder([](const ComplexScalar&) { return true; }), size);
    VERIFY_IS_EQUAL(schur.matrixT(), before);
    VERIFY_IS_EQUAL(schur.reorder([](const ComplexScalar&) { return false; }), Index(0));
    VERIFY_IS_EQUAL(schur.matrixT(), before);
    if (!ambiguous) {
      VERIFY_IS_EQUAL(schur.reorder(negativeRealPart), selected);
      VERIFY_IS_EQUAL(schur.matrixT(), before);
    }
  }
}

// Every eigenvalue of a block diagonal of rotations is a complex pair, so the swaps have to move whole 2x2 blocks,
// including a 2x2 block past another 2x2 block.
template <typename Scalar>
void schur_reorder_complex_pairs() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using ComplexScalar = std::complex<Scalar>;
  const Index size = 8;
  const Scalar angles[4] = {Scalar(0.3), Scalar(2.5), Scalar(1.2), Scalar(2.9)};
  MatrixType diagonal = MatrixType::Zero(size, size);
  Index expected = 0;
  for (int block = 0; block < 4; ++block) {
    const Scalar cosine = std::cos(angles[block]), sine = std::sin(angles[block]);
    diagonal(2 * block, 2 * block) = cosine;
    diagonal(2 * block, 2 * block + 1) = -sine;
    diagonal(2 * block + 1, 2 * block) = sine;
    diagonal(2 * block + 1, 2 * block + 1) = cosine;
    if (cosine < Scalar(0)) expected += 2;
  }
  // Spread the blocks with an orthogonal similarity so that T starts from a dense matrix.
  const MatrixType orthogonal = RealSchur<MatrixType>(MatrixType::Random(size, size)).matrixU();
  const MatrixType a = orthogonal * diagonal * orthogonal.transpose();
  const Scalar bound = Scalar(500 * size) * NumTraits<Scalar>::epsilon() * a.norm();

  RealSchur<MatrixType> schur(a);
  VERIFY_IS_EQUAL(schur.info(), Success);
  bool isComplexSelection = true;
  const Index selected = schur.reorder([&isComplexSelection](const ComplexScalar& lambda) {
    isComplexSelection = isComplexSelection && lambda.imag() != Scalar(0);
    return lambda.real() < Scalar(0);
  });
  VERIFY(isComplexSelection);
  VERIFY_IS_EQUAL(selected, expected);
  const MatrixType& t = schur.matrixT();
  const MatrixType& u = schur.matrixU();
  verifyIsQuasiTriangular(t);
  VERIFY((a - u * t * u.transpose()).norm() <= bound * Scalar(size));
  const MatrixType basis = u.leftCols(selected);
  VERIFY((a * basis - basis * t.topLeftCorner(selected, selected)).norm() <= bound * Scalar(size));
  for (Index i = 0; i < selected; i += 2) {
    VERIFY(!numext::is_exactly_zero(t(i + 1, i)));
    const Scalar halfDifference = (t(i, i) - t(i + 1, i + 1)) / 2;
    VERIFY(halfDifference * halfDifference + t(i, i + 1) * t(i + 1, i) < Scalar(0));
  }
}

// Equal eigenvalues cannot be separated in floating point: such a reordering must leave the matrix in a valid Schur
// form, with every eigenvalue it reports as leading really selected.
template <typename Scalar>
void schur_reorder_repeated() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using ComplexScalar = std::complex<Scalar>;
  const Index size = 5;
  MatrixType a = MatrixType::Zero(size, size);
  a.diagonal() << Scalar(1), Scalar(1), Scalar(-1), Scalar(-1), Scalar(-2);
  a(0, 2) = Scalar(1);
  a(0, 3) = Scalar(-2);
  a(1, 4) = Scalar(1);
  const auto negativeRealPart = [](const ComplexScalar& lambda) { return lambda.real() < Scalar(0); };
  const Scalar bound = Scalar(500 * size) * NumTraits<Scalar>::epsilon() * a.norm();

  for (bool computeU : {true, false}) {
    RealSchur<MatrixType> schur(a, computeU);
    VERIFY_IS_EQUAL(schur.info(), Success);
    const Scalar traceBefore = schur.matrixT().diagonal().sum();
    const Index selected = schur.reorder(negativeRealPart);
    const MatrixType& t = schur.matrixT();
    verifyIsQuasiTriangular(t);
    // The similarity keeps the trace and the size of the reordered block. The two equal -1 entries never have to
    // pass each other, so all three negative eigenvalues can lead.
    VERIFY(numext::abs(t.diagonal().sum() - traceBefore) <= bound);
    VERIFY_IS_EQUAL(selected, 3);
    if (selected > 0) {
      const EigenSolver<MatrixType> leading(t.topLeftCorner(selected, selected));
      for (Index i = 0; i < selected; ++i) VERIFY(leading.eigenvalues()(i).real() < bound);
    }
    if (computeU) {
      const MatrixType& u = schur.matrixU();
      VERIFY((a - u * t * u.transpose()).norm() <= bound * Scalar(size));
      if (selected > 0) {
        const MatrixType basis = u.leftCols(selected);
        VERIFY((a * basis - basis * t.topLeftCorner(selected, selected)).norm() <= bound * Scalar(size));
      }
    } else {
      VERIFY_RAISES_ASSERT(schur.matrixU());
    }
  }
}

// A swap whose blocks cannot be separated must be rejected, and the count must stop short of the blocks that did not
// move. Two identical 2x2 blocks with a selector that accepts only the later one is the smallest such case.
template <typename Scalar>
void schur_reorder_rejected() {
  using MatrixType = Matrix<Scalar, 4, 4>;
  using ComplexScalar = std::complex<Scalar>;
  MatrixType a = MatrixType::Zero();
  for (int block = 0; block < 2; ++block) {
    a(2 * block, 2 * block) = Scalar(1);
    a(2 * block, 2 * block + 1) = Scalar(2);
    a(2 * block + 1, 2 * block) = Scalar(-2);
    a(2 * block + 1, 2 * block + 1) = Scalar(1);
  }

  RealSchur<MatrixType> schur;
  schur.computeFromHessenberg(a, MatrixType::Identity(), true);
  VERIFY_IS_EQUAL(schur.info(), Success);
  int calls = 0;
  const Index selected = schur.reorder([&calls](const ComplexScalar&) { return ++calls == 2; });
  VERIFY_IS_EQUAL(selected, 0);
  VERIFY_IS_EQUAL((schur.matrixT() - a).cwiseAbs().maxCoeff(), Scalar(0));

  // With another eigenvalue in between, the later block stops halfway. No block may be visited twice.
  using MatrixX = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixX b = MatrixX::Zero(5, 5);
  b.topLeftCorner(2, 2) = a.topLeftCorner(2, 2);
  b(2, 2) = Scalar(5);
  b.bottomRightCorner(2, 2) = a.topLeftCorner(2, 2);
  RealSchur<MatrixX> halfway;
  halfway.computeFromHessenberg(b, MatrixX::Identity(5, 5), true);
  VERIFY_IS_EQUAL(halfway.info(), Success);
  calls = 0;
  VERIFY_IS_EQUAL(halfway.reorder([&calls](const ComplexScalar&) { return ++calls == 3; }), 0);
  VERIFY_IS_EQUAL(calls, 3);
  VERIFY_IS_EQUAL(halfway.matrixT()(4, 4), Scalar(5));

  // The last two eigenvalues can pass each other but not the first one, which made them swap forever.
  const Scalar eps = NumTraits<Scalar>::epsilon();
  Matrix<Scalar, 3, 3> c;
  c << Scalar(1), Scalar(0.5), Scalar(0.5), Scalar(0), Scalar(1) - 2 * eps, Scalar(0.5), Scalar(0), Scalar(0),
      Scalar(1) + 2 * eps;
  RealSchur<Matrix<Scalar, 3, 3>> clustered(c);
  VERIFY_IS_EQUAL(clustered.reorder([](const ComplexScalar& lambda) { return lambda.real() != Scalar(1); }), 0);
}

// Swaps of two complex pairs with small imaginary parts in blocks far from normal. The vectors that span the invariant
// subspace are nearly parallel then, and the swap must be backward stable or rejected.
template <typename Scalar>
void schur_reorder_stability() {
  using MatrixType = Matrix<Scalar, 4, 4>;
  using ComplexScalar = std::complex<Scalar>;
  Scalar digits = numext::log10(NumTraits<Scalar>::epsilon());
  for (int i = 0; i < 2000; ++i) {
    MatrixType a = MatrixType::Zero();
    a.template topRightCorner<2, 2>().setRandom();
    for (int k = 0; k < 4; k += 2) {
      a(k, k + 1) = Scalar(1);
      a(k + 1, k) = -numext::pow(Scalar(10), internal::random<Scalar>(digits, Scalar(0)));
      JacobiRotation<Scalar> rotation;
      rotation.makeGivens(internal::random<Scalar>(), Scalar(1));
      a.applyOnTheLeft(k, k + 1, rotation.adjoint());
      a.applyOnTheRight(k, k + 1, rotation);
    }
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(a, MatrixType::Identity(), true);
    VERIFY_IS_EQUAL(schur.info(), Success);
    int calls = 0;
    schur.reorder([&calls](const ComplexScalar&) { return ++calls == 2; });
    const MatrixType& u = schur.matrixU();
    VERIFY((a - u * schur.matrixT() * u.transpose()).norm() <= Scalar(100) * NumTraits<Scalar>::epsilon() * a.norm());
  }
}

// Pairs with clearly different real parts in blocks far from normal must be swapped, and not only left in a valid form.
template <typename Scalar>
void schur_reorder_far_from_normal() {
  using MatrixType = Matrix<Scalar, 4, 4>;
  using ComplexScalar = std::complex<Scalar>;
  auto verifySwap = [](const MatrixType& a) {
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(a, MatrixType::Identity(), true);
    VERIFY_IS_EQUAL(schur.info(), Success);
    VERIFY_IS_EQUAL(schur.reorder([](const ComplexScalar& lambda) { return lambda.real() < Scalar(0); }), 2);
    const MatrixType& t = schur.matrixT();
    const MatrixType& u = schur.matrixU();
    verifyIsQuasiTriangular(t);
    VERIFY(t(0, 0) + t(1, 1) < Scalar(0));
    VERIFY((a - u * t * u.transpose()).norm() <= Scalar(100) * NumTraits<Scalar>::epsilon() * a.norm());
  };
  MatrixType a;
  a << Scalar(0.544), Scalar(0.272), Scalar(0.296), Scalar(-0.203),    //
      Scalar(-0.729), Scalar(-0.344), Scalar(-0.164), Scalar(-0.824),  //
      Scalar(0), Scalar(0), Scalar(-0.557), Scalar(0.702),             //
      Scalar(0), Scalar(0), Scalar(-0.299), Scalar(0.357);
  verifySwap(a);
  for (int i = 0; i < 1000; ++i) {
    a.setZero();
    a.template topRightCorner<2, 2>().setRandom();
    for (int k = 0; k < 4; k += 2) {
      a(k, k) = a(k + 1, k + 1) = Scalar(k == 0 ? 0.1 : -0.1);
      a(k, k + 1) = Scalar(1);
      a(k + 1, k) = Scalar(-0.001);
      JacobiRotation<Scalar> rotation;
      rotation.makeGivens(internal::random<Scalar>(), Scalar(1));
      a.applyOnTheLeft(k, k + 1, rotation.adjoint());
      a.applyOnTheRight(k, k + 1, rotation);
    }
    verifySwap(a);
  }
}

// The pivots of the Sylvester equation span many orders of magnitude, but the swap is still backward stable.
template <typename Scalar>
void schur_reorder_graded() {
  using MatrixType = Matrix<Scalar, 3, 3>;
  using ComplexScalar = std::complex<Scalar>;
  for (Scalar b = Scalar(1); b * b * NumTraits<Scalar>::epsilon() <= Scalar(1024); b *= Scalar(8)) {
    MatrixType a;
    a << Scalar(1), Scalar(1), Scalar(1),  //
        Scalar(0), Scalar(0), b,           //
        Scalar(0), Scalar(-1) / b, Scalar(0);
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(a, MatrixType::Identity(), true);
    if (numext::is_exactly_zero(schur.matrixT()(2, 1))) break;
    VERIFY_IS_EQUAL(schur.reorder([](const ComplexScalar& lambda) { return lambda.real() < Scalar(0.5); }), 2);
    const MatrixType& u = schur.matrixU();
    VERIFY((a - u * schur.matrixT() * u.transpose()).norm() <= Scalar(100) * NumTraits<Scalar>::epsilon() * a.norm());
  }
}

// Subnormal blocks in a T that is not tiny itself: the swaps work on T at its own scale.
template <typename Scalar>
void schur_reorder_subnormal() {
  using MatrixType = Matrix<Scalar, 5, 5>;
  using ComplexScalar = std::complex<Scalar>;
  Scalar smallest = (std::numeric_limits<Scalar>::min)();
  // Flushing to zero, in scalar or packet arithmetic, leaves no blocks to swap.
  if (numext::is_exactly_zero(underflowProbe<Scalar>()) || packet_path_flushes_subnormals<Scalar>()) return;
  for (int i = 0; i < 100; ++i) {
    MatrixType a = MatrixType::Zero();
    a.template topRightCorner<2, 3>().setRandom();
    for (int k = 0; k < 4; k += 2) {
      a(k, k) = a(k + 1, k + 1) = Scalar(k == 0 ? 0.5 : -0.5);
      a(k, k + 1) = internal::random<Scalar>(Scalar(0.5), Scalar(1));
      a(k + 1, k) = internal::random<Scalar>(Scalar(-1), Scalar(-0.5));
    }
    a *= smallest / Scalar(256);
    // reorder() would scale a T with a smaller largest entry.
    a(4, 4) = Scalar(2) * smallest / NumTraits<Scalar>::epsilon();
    RealSchur<MatrixType> schur(a);
    VERIFY_IS_EQUAL(schur.info(), Success);
    VERIFY_IS_EQUAL(schur.reorder([](const ComplexScalar& lambda) { return lambda.real() < Scalar(0); }), 2);
    // The products in the check would underflow.
    verifyIsQuasiTriangular(MatrixType(schur.matrixT() / smallest));
  }
}

// Finite input near the scalar limits must not turn the decomposition into NaN.
template <typename Scalar>
void schur_reorder_overflow() {
  using MatrixType = Matrix<Scalar, 2, 2>;
  using ComplexScalar = std::complex<Scalar>;
  const Scalar highest = NumTraits<Scalar>::highest();

  {
    // The via-Sylvester solution is highest/4, whose squared norm overflows.
    MatrixType a;
    a << Scalar(1), highest / 4, Scalar(0), Scalar(2);
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(a, MatrixType::Identity(), true);
    const Index selected = schur.reorder([](const ComplexScalar& lambda) { return lambda.real() > Scalar(1.5); });
    VERIFY_IS_EQUAL(selected, 1);
    VERIFY(schur.matrixT().allFinite());
    VERIFY(schur.matrixU().allFinite());
    VERIFY_IS_APPROX(schur.matrixT()(0, 0), Scalar(2));
    VERIFY_IS_APPROX(schur.matrixT()(1, 1), Scalar(1));
  }

  {
    // The eigenvalue difference overflows, so the uncoupled pair must take the Givens path.
    MatrixType a = MatrixType::Zero();
    a(0, 0) = highest;
    a(1, 1) = -highest;
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(a, MatrixType::Identity(), true);
    const Index selected = schur.reorder([](const ComplexScalar& lambda) { return lambda.real() < Scalar(0); });
    VERIFY_IS_EQUAL(selected, 1);
    VERIFY(schur.matrixT().allFinite());
    VERIFY_IS_APPROX(schur.matrixT()(0, 0), -highest);
    VERIFY_IS_APPROX(schur.matrixT()(1, 1), highest);
  }

  const auto isNegative = [](const ComplexScalar& lambda) { return lambda.real() < Scalar(0); };
  {
    // The coupling of the swapped blocks is highest, up to rounding, which can make it overflow.
    MatrixType a;
    a << highest, highest, Scalar(0), -highest / 2;
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(a, MatrixType::Identity(), true);
    const Index selected = schur.reorder(isNegative);
    VERIFY(schur.matrixT().allFinite());
    if (selected == 0) VERIFY_IS_CWISE_EQUAL(schur.matrixT(), a);
  }

  {
    // The rotation to equal diagonal entries turns 0.8 highest into 1.5 highest, so the swap must be refused.
    Matrix<Scalar, 3, 3> a;
    a << Scalar(0.5), 0, 0, 0, Scalar(0.45), Scalar(0.8), 0, Scalar(-0.8), Scalar(-0.95);
    a *= highest;
    RealSchur<Matrix<Scalar, 3, 3>> schur(a);
    VERIFY_IS_CWISE_EQUAL(schur.matrixT(), a);
    VERIFY_IS_EQUAL(schur.reorder(isNegative), 0);
    VERIFY_IS_CWISE_EQUAL(schur.matrixT(), a);
  }

  // The discriminant must be formed without squaring the off-diagonal entries: highest/4 squares to infinity, and
  // the selector must still see the finite 10^154-sized eigenvalue rather than (0, inf).
  const Scalar magnitude = highest / Scalar(4);
  {
    MatrixType a = MatrixType::Zero();
    a(0, 1) = -magnitude;
    a(1, 0) = magnitude;
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(a, MatrixType::Identity(), true);
    const Index selected = schur.reorder([magnitude](const ComplexScalar& lambda) {
      return lambda.imag() > Scalar(0) && lambda.imag() <= magnitude;
    });
    VERIFY_IS_EQUAL(selected, 2);
    VERIFY(schur.matrixT().allFinite());
  }
}

// The swaps must not overflow where the reordered T is representable.
template <typename MatrixType>
void verify_schur_reorder_huge(const MatrixType& t, const typename MatrixType::Scalar& scale) {
  using Scalar = typename MatrixType::Scalar;
  const Index size = t.rows();
  RealSchur<MatrixType> schur(scale * t);
  VERIFY_IS_EQUAL(schur.info(), Success);
  VERIFY_IS_EQUAL(schur.reorder([](const std::complex<Scalar>& lambda) { return lambda.real() > Scalar(0); }),
                  size / 2);
  VERIFY(schur.matrixT().allFinite());
  const MatrixType reordered = schur.matrixT() / scale;
  verifyIsQuasiTriangular(reordered);
  VERIFY_IS_UNITARY(schur.matrixU());
  const Scalar bound = Scalar(8 * size) * NumTraits<Scalar>::epsilon();
  VERIFY((t - schur.matrixU() * reordered * schur.matrixU().transpose()).norm() <= bound * t.norm());
  VERIFY(reordered.topLeftCorner(size / 2, size / 2).trace() > Scalar(0));
}

// reorder() moves the last block of 2^k t exactly like that of t.
template <typename MatrixType>
void verify_schur_reorder_scale_invariance(const MatrixType& t, int exponent) {
  using Scalar = typename MatrixType::Scalar;
  const Index size = t.rows();
  const Scalar scale = std::ldexp(Scalar(1), exponent);
  RealSchur<MatrixType> reference(t), schur(t * scale);
  VERIFY_IS_CWISE_EQUAL(reference.matrixT(), t);
  VERIFY_IS_CWISE_EQUAL(schur.matrixT(), (t * scale).eval());
  const std::complex<Scalar> last(t(size - 1, size - 1), numext::sqrt(-t(size - 1, size - 2) * t(size - 2, size - 1)));
  const Index expected = reference.reorder([&](const std::complex<Scalar>& lambda) { return lambda == last; });
  VERIFY_IS_EQUAL(expected, 2);
  VERIFY_IS_EQUAL(schur.reorder([&](const std::complex<Scalar>& lambda) { return lambda / scale == last; }), expected);
  VERIFY_IS_CWISE_EQUAL((schur.matrixT() / scale).eval(), reference.matrixT());
  VERIFY_IS_CWISE_EQUAL(schur.matrixU(), reference.matrixU());
}

template <typename Scalar>
void schur_reorder_huge() {
  const Scalar highest = NumTraits<Scalar>::highest();
  // The coefficients of the reordered T are those of t up to signs.
  Matrix<Scalar, 2, 2> real_pair;
  real_pair << -1, 1, 0, 1;
  verify_schur_reorder_huge(real_pair, Scalar(Scalar(0.99) * highest));
  real_pair << Scalar(-0.125), Scalar(0.375), 0, 1;
  verify_schur_reorder_huge(real_pair, highest);
  // No coefficient of a reordered T exceeds the Frobenius norm of t.
  Matrix<Scalar, 4, 4> complex_pairs;
  complex_pairs << -1, 1, 1, 1, -1, -1, 1, 1, 0, 0, 1, 1, 0, 0, -1, 1;
  verify_schur_reorder_huge(complex_pairs, Scalar(Scalar(0.99) * highest / complex_pairs.norm()));
  // On both sides of the scaling threshold.
  for (const Scalar& scale : {Scalar(highest / 64), Scalar(highest / 8)}) {
    verify_schur_reorder_huge(real_pair, scale);
    verify_schur_reorder_huge(complex_pairs, scale);
  }
}

// A 2x2 block with a tiny subdiagonal moves past two eigenvalues that are equal to working precision: the solution of
// the Sylvester equation is about 1 / eps, and the vectors that span the subspace have very different lengths.
template <typename Scalar>
void schur_reorder_nearly_defective() {
  using Limits = std::numeric_limits<Scalar>;
  const Scalar low = std::ldexp(Scalar(1), -2 * Limits::digits), eps = NumTraits<Scalar>::epsilon();
  Matrix<Scalar, 4, 4> t;
  t << low, Scalar(-0.875), Scalar(0.0385), Scalar(-0.705),              //
      0, low * (1 + Scalar(0.0234375)), Scalar(-0.757), Scalar(-0.095),  //
      0, 0, low, Scalar(-0.494),                                         //
      0, 0, eps, low;
  for (int margin : {Limits::digits, Limits::digits - 1, 8, 1})
    verify_schur_reorder_scale_invariance(t, Limits::max_exponent - margin);
}

// A graded T keeps its small eigenvalues, and a moved real eigenvalue is exact.
template <typename Scalar>
void schur_reorder_graded_eigenvalues() {
  using MatrixType = Matrix<Scalar, 3, 3>;
  using Limits = std::numeric_limits<Scalar>;
  const Scalar low = Scalar(64) * (Limits::min)();
  for (const int exponent : {Limits::max_exponent - 1, Limits::max_exponent - 2 * Limits::digits}) {
    const Scalar high = std::ldexp(Scalar(1), exponent);
    MatrixType t = Matrix<Scalar, 3, 1>(high, Scalar(1.5) * low, low).asDiagonal();
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(t, MatrixType::Identity(), true);
    VERIFY_IS_EQUAL(schur.reorder([low](const std::complex<Scalar>& lambda) { return lambda.real() == low; }), 1);
    VERIFY_IS_CWISE_EQUAL(schur.matrixT().diagonal(), (Matrix<Scalar, 3, 1>(low, high, Scalar(1.5) * low)));
  }
  // T must not change if the selected blocks lead already.
  Matrix<Scalar, 2, 2> extremes;
  extremes << NumTraits<Scalar>::highest(), 0, 0, Limits::denorm_min();
  RealSchur<Matrix<Scalar, 2, 2>> ordered;
  ordered.computeFromHessenberg(extremes, Matrix<Scalar, 2, 2>::Identity(), true);
  VERIFY_IS_EQUAL(ordered.reorder([](const std::complex<Scalar>& lambda) { return lambda.real() > Scalar(1); }), 1);
  VERIFY_IS_EQUAL(ordered.matrixT()(0, 0), NumTraits<Scalar>::highest());
  VERIFY(!numext::is_exactly_zero_no_flush(ordered.matrixT()(1, 1)));

  const Scalar large = Scalar(1) / NumTraits<Scalar>::epsilon();
  Matrix<Scalar, 2, 2> coupled;
  coupled << large, Scalar(0.7) * large, 0, 1;
  RealSchur<Matrix<Scalar, 2, 2>> schur;
  schur.computeFromHessenberg(coupled, Matrix<Scalar, 2, 2>::Identity(), true);
  VERIFY_IS_EQUAL(schur.reorder([](const std::complex<Scalar>& lambda) { return lambda.real() == Scalar(1); }), 1);
  VERIFY_IS_EQUAL(schur.matrixT()(0, 0), Scalar(1));
  VERIFY_IS_EQUAL(schur.matrixT()(1, 1), large);
}

// An empty Hessenberg matrix comes with an empty workspace, which has no first coefficient to take the address of.
template <typename MatrixType>
void schur_empty_hessenberg() {
  const MatrixType empty(0, 0);
  RealSchur<MatrixType> solver;
  for (Index maxIters : {Index(-1), Index(0), Index(1)}) {
    solver.setMaxIterations(maxIters).computeFromHessenberg(empty, empty, true);
    VERIFY_IS_EQUAL(solver.info(), Success);
    VERIFY_IS_EQUAL(solver.matrixT().size(), 0);
    VERIFY_IS_EQUAL(solver.matrixU().size(), 0);
  }
}

// Checks A = U T U^T in long double, whose arithmetic is scalar: ARMv7 NEON flushes subnormals in every mode.
using WideMatrix = Matrix<long double, Dynamic, Dynamic>;
template <typename Scalar>
EIGEN_DONT_INLINE void verify_wide_schur(const WideMatrix& A, const WideMatrix& U, const WideMatrix& T,
                                         long double bound) {
  const Index size = A.rows();
  // The decomposition tests its 2x2 blocks at normal scale and in Scalar, so do the same here.
  const long double largest = T.cwiseAbs().maxCoeff();
  const int exponent = largest > 0.0L ? std::ilogb(largest) : 0;
  verifyIsQuasiTriangular(
      T.unaryExpr([exponent](const long double& x) { return static_cast<Scalar>(std::ldexp(x, -exponent)); }).eval());
  const long double orthogonalBound = 10 * size * static_cast<long double>(NumTraits<Scalar>::epsilon());
  const WideMatrix gram = U * U.transpose(), residual = A - U * T * U.transpose();
  VERIFY((gram - WideMatrix::Identity(size, size)).cwiseAbs().maxCoeff<PropagateNaN>() <= orthogonalBound);
  VERIFY(residual.cwiseAbs().maxCoeff<PropagateNaN>() <= bound);
}

// Rounding can leave a pair that reorder() moves as a 2x2 block with two real eigenvalues, which reorder() must split.
// It does so in about 1 of 75 of these reorderings.
template <typename Scalar>
void schur_reorder_nearly_real_pair() {
  using MatrixType = Matrix<Scalar, 6, 6>;
  const Scalar unit = NumTraits<Scalar>::epsilon() / 16;
  const auto quarters = [](int low, int high) { return Scalar(internal::random<int>(low, high)) / 4; };
  for (int i = 0; i < 1000; ++i) {
    MatrixType a =
        MatrixType::NullaryExpr([&](Index row, Index col) { return row < col ? quarters(-8, 8) : Scalar(0); });
    a.diagonal() << -1, -1, -1, -1, 1, 1;
    for (Index k = 0; k < 6; k += 2) a(k, k + 1) = quarters(1, 8);
    a(1, 0) = Scalar(-1.5);
    a(3, 2) = Scalar(-1.75);
    a(5, 4) = -Scalar(internal::random<int>(33, 64)) * unit;
    RealSchur<MatrixType> schur;
    schur.computeFromHessenberg(a, MatrixType::Identity(), true);
    VERIFY_IS_EQUAL(schur.info(), Success);
    VERIFY_IS_EQUAL(schur.reorder([](const std::complex<Scalar>& lambda) { return lambda.real() > Scalar(0); }), 2);
    const MatrixType& t = schur.matrixT();
    VERIFY((t.diagonal().template head<2>().array() > Scalar(0)).all());
    verify_wide_schur<Scalar>(
        a.template cast<long double>(), schur.matrixU().template cast<long double>(), t.template cast<long double>(),
        20 * 6 * static_cast<long double>(NumTraits<Scalar>::epsilon() * a.cwiseAbs().maxCoeff()));
  }
}

// A matrix whose coefficients are all subnormal is not the zero matrix.
template <typename MatrixType>
void schur_subnormal_scale(Index size) {
  using Scalar = typename MatrixType::Scalar;
  const auto widen = [](const MatrixType& m) -> WideMatrix { return m.template cast<long double>(); };

  const Scalar normalMin = (std::numeric_limits<Scalar>::min)();
  // T rounds to multiples of denorm_min, so the error bound is absolute.
  const long double bound = 4 * size * size * static_cast<long double>(std::numeric_limits<Scalar>::denorm_min());

  for (const Scalar scale : {normalMin / 2, normalMin / 1024, Scalar(0)}) {
    const MatrixType A = MatrixType::Random(size, size) * scale;
    const MatrixType upper = A.template triangularView<Upper>();
    const WideMatrix wideA = widen(A);

    forEachFlushToZeroMode([&](FlushToZeroMode) {
      const RealSchur<MatrixType> full(A), onlyT(A, false), ofUpper(upper);
      MatrixType storage = A;
      const RealSchur<Ref<MatrixType>> inPlace(storage);
      const ScopedFlushToZero gradual(FlushToZeroMode::None);  // for the checks

      VERIFY_IS_EQUAL(full.info(), Success);
      verify_wide_schur<Scalar>(wideA, widen(full.matrixU()), widen(full.matrixT()), bound);
      VERIFY_IS_EQUAL(inPlace.info(), Success);
      verify_wide_schur<Scalar>(wideA, widen(inPlace.matrixU()), widen(storage), bound);
      VERIFY_IS_EQUAL(onlyT.info(), Success);
      VERIFY_IS_EQUAL(widen(onlyT.matrixT()), widen(full.matrixT()));

      // A triangular matrix is its own Schur form and power-of-two scaling is exact.
      VERIFY_IS_EQUAL(ofUpper.info(), Success);
      VERIFY_IS_EQUAL(ofUpper.matrixU(), MatrixType::Identity(size, size));
      VERIFY_IS_EQUAL(widen(ofUpper.matrixT()), widen(upper));
    });
  }
}

// Rounding T to multiples of denorm_min must not leave a 2x2 block with real eigenvalues, also below a larger leading
// coefficient. It does so for about 1 in 35 of these matrices.
template <typename Scalar>
void schur_subnormal_rounded_pair() {
  using MatrixType = Matrix<Scalar, 5, 5>;
  const Scalar denorm = std::numeric_limits<Scalar>::denorm_min();
  const long double unit = static_cast<long double>(denorm);
  const Scalar threshold = (std::numeric_limits<Scalar>::min)() / NumTraits<Scalar>::epsilon();
  for (const Scalar leading : {denorm, threshold, Scalar(2 * threshold)}) {
    // In units of denorm_min, because long double can be double. T is rounded once before a split and once after it:
    // |G^T E G| + |E| <= 1.5 per coefficient.
    const long double bound = 2 + 20 * 5 * static_cast<long double>(NumTraits<Scalar>::epsilon()) *
                                      (static_cast<long double>(leading) / unit);
    for (int i = 0; i < 500; ++i) {
      MatrixType a = MatrixType::Zero();
      a(0, 0) = leading;
      for (Index col = 1; col < 5; ++col)
        for (Index row = 1; row < 5; ++row) a(row, col) = Scalar(Scalar(internal::random<int>(-3, 3)) * denorm);
      forEachFlushToZeroMode([&](FlushToZeroMode) {
        const RealSchur<MatrixType> schur(a);
        const ScopedFlushToZero gradual(FlushToZeroMode::None);  // for the checks
        VERIFY_IS_EQUAL(schur.info(), Success);
        const WideMatrix wideA = a.template cast<long double>() / unit;
        const WideMatrix u = schur.matrixU().template cast<long double>();
        const WideMatrix t = schur.matrixT().template cast<long double>() / unit;
        verify_wide_schur<Scalar>(wideA, u, t, 5 * bound);
        VERIFY((u.transpose() * wideA * u - t).cwiseAbs().maxCoeff() <= bound);
      });
    }
  }
}

// reorder() moves the same blocks at every scale, down to small multiples of denorm_min, and passes the rounded
// eigenvalues to select.
template <typename Scalar>
void schur_reorder_subnormal_scales() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using ComplexScalar = std::complex<Scalar>;
  const Scalar denorm = std::numeric_limits<Scalar>::denorm_min();
  // Scalar products: ARMv7 NEON flushes subnormals in every mode.
  const auto scaled = [](const MatrixType& m, const Scalar& scale) -> MatrixType {
    return m.unaryExpr([scale](const Scalar& x) { return Scalar(x * scale); });
  };

  const Index size = 7;
  // Eigenvalues 3, 1 +- 2i, -2, -3 +- 4i, -6: the last four move ahead of the first three.
  MatrixType a = MatrixType::Zero(size, size);
  a.template triangularView<StrictlyUpper>().setOnes();
  a.diagonal() << Scalar(3), Scalar(1), Scalar(1), Scalar(-2), Scalar(-3), Scalar(-3), Scalar(-6);
  a(1, 2) = Scalar(2);
  a(2, 1) = Scalar(-2);
  a(4, 5) = Scalar(4);
  a(5, 4) = Scalar(-4);
  for (const Scalar scale : {denorm * Scalar(16), denorm * Scalar(256), Scalar(1)}) {
    const MatrixType scaledA = scaled(a, scale);
    forEachFlushToZeroMode([&](FlushToZeroMode) {
      RealSchur<MatrixType> schur(scaledA);
      const Index count = schur.reorder([](const ComplexScalar& lambda) {
        return internal::is_negative_preserving_subnormals(numext::real(lambda));
      });
      const ScopedFlushToZero gradual(FlushToZeroMode::None);  // for the checks
      VERIFY_IS_EQUAL(schur.info(), Success);
      VERIFY_IS_EQUAL(count, 4);
      const WideMatrix t = schur.matrixT().template cast<long double>() / static_cast<long double>(scale);
      // compute() and reorder() each round T once to multiples of denorm_min.
      const long double bound = 2 * size * (static_cast<long double>(denorm) / static_cast<long double>(scale)) +
                                20 * size * static_cast<long double>(NumTraits<Scalar>::epsilon());
      verify_wide_schur<Scalar>(a.template cast<long double>(), schur.matrixU().template cast<long double>(), t, bound);
      const EigenSolver<WideMatrix> leading(t.topLeftCorner(count, count), EigenvaluesOnly);
      VERIFY((leading.eigenvalues().real().array() < 0.0L).all());
    });
  }

  // Half of a coefficient or of the trace is not a multiple of denorm_min.
  const auto checkSelected = [&](const MatrixType& block, long double expectedReal, long double expectedImag) {
    const MatrixType pair = scaled(block, denorm);
    forEachFlushToZeroMode([&](FlushToZeroMode) {
      RealSchur<MatrixType> schur(pair);
      ComplexScalar seen;
      const Index count = schur.reorder([&seen](const ComplexScalar& lambda) {
        seen = lambda;
        return true;
      });
      const ScopedFlushToZero gradual(FlushToZeroMode::None);  // for the checks
      VERIFY_IS_EQUAL(count, 2);
      const long double unit = static_cast<long double>(denorm);
      VERIFY(std::abs(static_cast<long double>(seen.real()) / unit - expectedReal) <= 0.5L);
      VERIFY(std::abs(static_cast<long double>(seen.imag()) / unit - expectedImag) <= 0.5L);
    });
  };
  checkSelected((MatrixType(2, 2) << 1, 1, -1, 1).finished(), 1.0L, 1.0L);
  checkSelected((MatrixType(2, 2) << 1000, 1000, -1000, -999).finished(), 0.5L, std::sqrt(999.75L));
}

EIGEN_DECLARE_TEST(schur_real) {
  // RealSchur keeps these blocks (|c| > eps*(|a|+|d|)), but tr^2 and 4*det round to the same value.
  Matrix2f small_imaginary_float;
  small_imaginary_float << 1, 0.1f, -3e-7f, 1;
  CALL_SUBTEST_1(verifyIsQuasiTriangular(RealSchur<Matrix2f>(small_imaginary_float).matrixT()));
  Matrix2d small_imaginary_double;
  small_imaginary_double << 1, 0.1, -5e-16, 1;
  CALL_SUBTEST_2(verifyIsQuasiTriangular(RealSchur<Matrix2d>(small_imaginary_double).matrixT()));

  CALL_SUBTEST_1((schur<Matrix4f>()));
  CALL_SUBTEST_2((schur<MatrixXd>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 4))));
  CALL_SUBTEST_3((schur<Matrix<float, 1, 1> >()));
  CALL_SUBTEST_4((schur<Matrix<double, 3, 3, Eigen::RowMajor> >()));
  CALL_SUBTEST_25((schur<Matrix<float, Dynamic, Dynamic, RowMajor>>(17)));
  CALL_SUBTEST_2((schur<Matrix<double, Dynamic, Dynamic, RowMajor>>(17)));

  // Test problem size constructors
  CALL_SUBTEST_5(RealSchur<MatrixXf>(10));

  CALL_SUBTEST_6((test_bug2633<>()));
  CALL_SUBTEST_6((real_schur_power_of_two_scaling<>()));
  CALL_SUBTEST_6(real_schur_subnormal_restoration<Matrix2f>());
  CALL_SUBTEST_6(real_schur_subnormal_restoration<Matrix2d>());
  CALL_SUBTEST_6(schur_empty_hessenberg<MatrixXf>());
  CALL_SUBTEST_6(schur_empty_hessenberg<MatrixXd>());
  CALL_SUBTEST_7((schur_workspace_stride<float, ColMajor>()));
  CALL_SUBTEST_8((schur_workspace_stride<double, ColMajor>()));
  CALL_SUBTEST_9((schur_workspace_stride<float, RowMajor>()));
  CALL_SUBTEST_10((schur_workspace_stride<double, RowMajor>()));
  CALL_SUBTEST_11((schur_workspace_ref<float, ColMajor>()));
  CALL_SUBTEST_12((schur_workspace_ref<double, ColMajor>()));
  CALL_SUBTEST_13((schur_workspace_ref<float, RowMajor>()));
  CALL_SUBTEST_14((schur_workspace_ref<double, RowMajor>()));
  CALL_SUBTEST_15((real_schur_structured_windows<float>()));
  CALL_SUBTEST_15((real_schur_structured_windows<double>()));

  CALL_SUBTEST_16((schur_reorder<Matrix4f>()));
  CALL_SUBTEST_16((schur_reorder<MatrixXd>(internal::random<int>(2, EIGEN_TEST_MAX_SIZE / 4))));
  CALL_SUBTEST_16((schur_reorder<Matrix<double, Dynamic, Dynamic, RowMajor>>(9)));
  CALL_SUBTEST_17(schur_reorder_complex_pairs<float>());
  CALL_SUBTEST_17(schur_reorder_complex_pairs<double>());
  CALL_SUBTEST_18(schur_reorder_repeated<float>());
  CALL_SUBTEST_18(schur_reorder_repeated<double>());
  CALL_SUBTEST_19(schur_reorder_rejected<float>());
  CALL_SUBTEST_26(schur_reorder_rejected<double>());
  CALL_SUBTEST_21(schur_reorder_stability<float>());
  CALL_SUBTEST_21(schur_reorder_stability<double>());
  CALL_SUBTEST_21(schur_reorder_far_from_normal<float>());
  CALL_SUBTEST_21(schur_reorder_far_from_normal<double>());
  CALL_SUBTEST_19(schur_reorder_graded<float>());
  CALL_SUBTEST_26(schur_reorder_graded<double>());
  CALL_SUBTEST_19(schur_reorder_subnormal<float>());
  CALL_SUBTEST_26(schur_reorder_subnormal<double>());
  CALL_SUBTEST_19(schur_reorder_nearly_real_pair<float>());
  CALL_SUBTEST_26(schur_reorder_nearly_real_pair<double>());
  CALL_SUBTEST_20(schur_reorder_overflow<float>());
  CALL_SUBTEST_27(schur_reorder_overflow<double>());
  CALL_SUBTEST_20(schur_reorder_huge<float>());
  CALL_SUBTEST_27(schur_reorder_huge<double>());
  CALL_SUBTEST_20(schur_reorder_nearly_defective<float>());
  CALL_SUBTEST_27(schur_reorder_nearly_defective<double>());
  CALL_SUBTEST_20(schur_reorder_graded_eigenvalues<float>());
  CALL_SUBTEST_27(schur_reorder_graded_eigenvalues<double>());

  CALL_SUBTEST_21((schur_subnormal_scale<Matrix4d>(4)));
  CALL_SUBTEST_22((schur_subnormal_scale<MatrixXf>(8)));
  CALL_SUBTEST_23((schur_subnormal_scale<Matrix<double, Dynamic, Dynamic, RowMajor>>(17)));
  CALL_SUBTEST_24(schur_subnormal_rounded_pair<float>());
  CALL_SUBTEST_28(schur_subnormal_rounded_pair<double>());
  CALL_SUBTEST_24(schur_reorder_subnormal_scales<float>());
  CALL_SUBTEST_28(schur_reorder_subnormal_scales<double>());
}
