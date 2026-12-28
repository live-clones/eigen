// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "sparse.h"
#include <Eigen/SparseQR>

// Column norms near both ends of the range. Fast-math turns a division into a multiplication by the reciprocal, which
// overflows for a subnormal divisor, and folds comparisons with highest().
template <typename Scalar>
void sparseqr_extreme_columns_fastmath() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  using Solver = SparseQR<SparseMatrix<Scalar>, NaturalOrdering<int>>;
  const RealScalar tiny = (std::numeric_limits<RealScalar>::min)();
  const RealScalar huge = (std::numeric_limits<RealScalar>::max)();

  // A subnormal column is negligible beside an ordinary one.
  Dense a = Dense::Zero(4, 2);
  a(0, 0) = Scalar(1);
  a.col(1).setConstant(Scalar(tiny / RealScalar(64)));
  VERIFY_IS_EQUAL(Solver(a.sparseView()).rank(), 1);

  // A multiple of the identity has full rank.
  for (RealScalar scale : {tiny * RealScalar(16), RealScalar(1), huge / RealScalar(16)}) {
    VERIFY_IS_EQUAL(Solver((Dense::Identity(3, 3) * Scalar(scale)).sparseView()).rank(), 3);
  }

  // The default threshold is proportional to the largest column norm, up to highest().
  EIGEN_IF_CONSTEXPR (sizeof(RealScalar) >= sizeof(float)) {
    a = Dense::Identity(2, 2) * Scalar(huge * RealScalar(0.75));
    a(1, 1) *= Scalar(RealScalar(64) * NumTraits<RealScalar>::epsilon());
    VERIFY_IS_EQUAL(Solver(a.sparseView()).rank(), 1);
  }

  // The reflector stays unitary where its squares overflow, nearly overflow, or underflow.
  for (RealScalar x : {huge / RealScalar(4), RealScalar(0.49f) * numext::sqrt(huge),
                       RealScalar(0.24f) * numext::sqrt(huge), tiny * RealScalar(4)}) {
    const Solver qr(Dense::Constant(2, 1, Scalar(x)).sparseView());
    const Dense q = qr.matrixQ() * Dense::Identity(2, 2);
    VERIFY((q.adjoint() * q - Dense::Identity(2, 2)).cwiseAbs().maxCoeff() <=
           RealScalar(40) * NumTraits<RealScalar>::epsilon());
  }

  // A column whose norm is within rounding of highest() either overflows or has rank 1.
  for (int n = 2; n <= 200; ++n) {
    const Solver qr(Dense::Constant(n, 1, Scalar(huge / numext::sqrt(RealScalar(n)))).sparseView());
    VERIFY(qr.info() == NumericalIssue || qr.rank() == 1);
  }
}

EIGEN_DECLARE_TEST(sparseqr_fastmath) {
  CALL_SUBTEST_1(sparseqr_extreme_columns_fastmath<float>());
  CALL_SUBTEST_1(sparseqr_extreme_columns_fastmath<double>());
  CALL_SUBTEST_1(sparseqr_extreme_columns_fastmath<bfloat16>());
  CALL_SUBTEST_1(sparseqr_extreme_columns_fastmath<std::complex<float>>());
  CALL_SUBTEST_1(sparseqr_extreme_columns_fastmath<std::complex<double>>());
}
