// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "fp_control.h"
#include <Eigen/Eigenvalues>

// Whether |x| <= bound, from its bits: under fast-math a comparison with a NaN can be true.
template <typename RealScalar>
bool is_at_most(const RealScalar& x, const RealScalar& bound) {
  using Binary = internal::binary_floating_point_traits<RealScalar>;
  return Binary::magnitude(x) <= Binary::magnitude(bound);
}

// Equal eigenvalues are replaced by a difference of eps |T|, which a fast-math complex division squares. The square
// must neither underflow nor overflow at any scale, and no matrix may be flushed to zero.
template <typename RealScalar>
void complex_eigensolver_equal_eigenvalues() {
  using ComplexScalar = std::complex<RealScalar>;
  using MatrixType = Matrix<ComplexScalar, Dynamic, Dynamic>;
  using Limits = std::numeric_limits<RealScalar>;
  const ScopedFlushToZero gradual(FlushToZeroMode::None);
  const RealScalar bound = RealScalar(10) * NumTraits<RealScalar>::epsilon();
  const MatrixType identity = MatrixType::Identity(3, 3);
  VERIFY(is_at_most((ComplexEigenSolver<MatrixType>(MatrixType::Zero(3, 3)).eigenvectors() - identity).norm(), bound));
  for (int exponent = Limits::min_exponent - Limits::digits; exponent < Limits::max_exponent; ++exponent) {
    const ComplexScalar scale(std::ldexp(RealScalar(1), exponent));
    MatrixType diagonal = MatrixType::Zero(3, 3);
    diagonal.diagonal().setConstant(scale);
    MatrixType jordan = diagonal.topLeftCorner(2, 2);
    jordan(0, 1) = scale;
    forEachFlushToZeroMode([&](FlushToZeroMode) {
      VERIFY(is_at_most((ComplexEigenSolver<MatrixType>(diagonal).eigenvectors() - identity).norm(), bound));
      // The eigenvectors of a Jordan block are parallel to e_1 up to eps.
      VERIFY(is_at_most(ComplexEigenSolver<MatrixType>(jordan).eigenvectors().row(1).norm(), bound));
    });
  }
}

EIGEN_DECLARE_TEST(eigensolver_complex_fastmath) {
  CALL_SUBTEST_1(complex_eigensolver_equal_eigenvalues<float>());
  CALL_SUBTEST_2(complex_eigensolver_equal_eigenvalues<double>());
}
