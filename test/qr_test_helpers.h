// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_QR_TEST_HELPERS_H
#define EIGEN_TEST_QR_TEST_HELPERS_H

#include <Eigen/SVD>
#include "fp_control.h"

template <typename QRType>
void qr_configure_blocking(QRType&) {}
template <typename MatrixType>
void qr_configure_blocking(RandColPivHouseholderQR<MatrixType>& qr) {
  qr.setBlockSize(4).setSeed(0x5ca1e);
}

// The randomized QR takes its blocked path, with at least two panels, for 0 < b <= m / 2, m = min(rows, cols), and its
// unblocked path otherwise: a block size drawn from [0, m] is blocked with probability floor(m / 2) / (m + 1), about
// 40% for the sizes of these tests.
template <typename QRType>
void qr_randomize_block_size(QRType&, Index, Index) {}
template <typename MatrixType>
void qr_randomize_block_size(RandColPivHouseholderQR<MatrixType>& qr, Index rows, Index cols) {
  qr.setBlockSize(internal::random<Index>(0, (std::min)(rows, cols))).setSeed(0x5ca1e);
}
template <typename MatrixType>
void qr_randomize_block_size(RandCompleteOrthogonalDecomposition<MatrixType>& cod, Index rows, Index cols) {
  cod.setBlockSize(internal::random<Index>(0, (std::min)(rows, cols))).setSeed(0x5ca1e);
}

// R, or the complete orthogonal decomposition's T, in the upper triangle.
template <typename QRType>
const typename QRType::MatrixType& qr_stored_factor(const QRType& qr) {
  return qr.matrixQR();
}
template <typename MatrixType>
const MatrixType& qr_stored_factor(const CompleteOrthogonalDecomposition<MatrixType>& cod) {
  return cod.matrixT();
}
template <typename MatrixType>
const MatrixType& qr_stored_factor(const RandCompleteOrthogonalDecomposition<MatrixType>& cod) {
  return cod.matrixT();
}

// The triangular factor with the singular values of A: R, or T_11 for the complete orthogonal decompositions, whose T
// also holds the Householder vectors of Z.
template <typename QRType>
typename QRType::MatrixType qr_triangular_factor(const QRType& qr) {
  const Index size = qr.matrixQR().diagonalSize();
  return qr.matrixQR().topRows(size).template triangularView<Upper>();
}
template <typename MatrixType>
MatrixType qr_triangular_factor(const CompleteOrthogonalDecomposition<MatrixType>& cod) {
  return cod.matrixT().topLeftCorner(cod.rank(), cod.rank()).template triangularView<Upper>();
}
template <typename MatrixType>
MatrixType qr_triangular_factor(const RandCompleteOrthogonalDecomposition<MatrixType>& cod) {
  return cod.matrixT().topLeftCorner(cod.rank(), cod.rank()).template triangularView<Upper>();
}

template <typename QRType>
struct qr_is_complete_orthogonal : std::false_type {};
template <typename MatrixType>
struct qr_is_complete_orthogonal<CompleteOrthogonalDecomposition<MatrixType>> : std::true_type {};
template <typename MatrixType>
struct qr_is_complete_orthogonal<RandCompleteOrthogonalDecomposition<MatrixType>> : std::true_type {};

// The row pivots of the first rank steps, for the decompositions that pivot rows.
template <typename QRType>
void qr_verify_same_row_pivots(const QRType&, const QRType&, Index) {}
template <typename MatrixType>
void qr_verify_same_row_pivots(const FullPivHouseholderQR<MatrixType>& qr, const FullPivHouseholderQR<MatrixType>& ref,
                               Index rank) {
  VERIFY(qr.rowsTranspositions().head(rank) == ref.rowsTranspositions().head(rank));
}

template <typename Scalar>
Scalar qr_integer_scalar(/*is_complex=*/std::false_type) {
  return Scalar(internal::random<int>(-8, 8));
}
template <typename Scalar>
Scalar qr_integer_scalar(/*is_complex=*/std::true_type) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  return Scalar(RealScalar(internal::random<int>(-8, 8)), RealScalar(internal::random<int>(-8, 8)));
}

// Entries with integer real and imaginary parts in [-8, 8], so that the product of two such matrices of inner size at
// most 20 has integer parts below 2^12 and is exact.
template <typename MatrixType>
MatrixType qr_integer_matrix(Index rows, Index cols) {
  using Scalar = typename MatrixType::Scalar;
  return MatrixType::NullaryExpr(
      rows, cols, [] { return qr_integer_scalar<Scalar>(internal::bool_constant<NumTraits<Scalar>::IsComplex>()); });
}

template <typename QRType>
void qr_zero_matrix() {
  using MatrixType = typename QRType::MatrixType;
  const Index rows = internal::random<Index>(1, 40);
  const Index cols = internal::random<Index>(1, 40);
  QRType qr;
  qr_randomize_block_size(qr, rows, cols);
  qr.compute(MatrixType::Zero(rows, cols));
  VERIFY_IS_EQUAL(qr.rank(), Index(0));
  VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(0));
  const MatrixType x = qr.solve(MatrixType::Random(rows, 2));
  VERIFY_IS_EQUAL(x.rows(), cols);
  VERIFY(x.isZero(0));
  VERIFY(MatrixType(qr.adjoint().solve(MatrixType::Random(cols, 2))).isZero(0));
}

template <typename QRType>
void qr_subnormal_matrix() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar s = std::ldexp((std::numeric_limits<RealScalar>::denorm_min)(), 14);
  const Index rows = internal::random<Index>(2, 20);
  const Index cols = internal::random<Index>(2, 20);
  Matrix<Index, Dynamic, 1> p(rows), q(cols);
  for (Index i = 0; i < rows; ++i) p[i] = i;
  for (Index j = 0; j < cols; ++j) q[j] = j;
  for (Index i = rows - 1; i > 0; --i) std::swap(p[i], p[internal::random<Index>(0, i)]);
  for (Index j = cols - 1; j > 0; --j) std::swap(q[j], q[internal::random<Index>(0, j)]);
  MatrixType a = MatrixType::Zero(rows, cols);
  // Every count of nonzeros, so that the first zero pivot falls in each panel and in the unblocked tail.
  for (Index nonzeros = 1; nonzeros < (std::min)(rows, cols); ++nonzeros) {
    const Index n = nonzeros - 1;
    a(p[n], q[n]) = Scalar((internal::random<bool>() ? s : -s) * (RealScalar(1) - RealScalar(n) / RealScalar(128)));
    QRType qr;
    qr_randomize_block_size(qr, rows, cols);
    qr.compute(a);
    VERIFY_IS_EQUAL(qr.rank(), nonzeros);
    VERIFY_IS_EQUAL(qr.nonzeroPivots(), nonzeros);
    // A x = A e_q(i) and A^* y = A^* e_p(i) have the exact solutions e_q(i) and e_p(i).
    const Index i = internal::random<Index>(0, nonzeros - 1);
    const VectorType b = a.col(q[i]);
    const VectorType x = qr.solve(b);
    VERIFY(x.allFinite());
    VERIFY((a * x - b).isZero(RealScalar(0)));
    const VectorType c = a.row(p[i]).adjoint();
    const VectorType y = qr.adjoint().solve(c);
    VERIFY(y.allFinite());
    VERIFY((a.adjoint() * y - c).isZero(RealScalar(0)));

    // Right-hand sides s * ones are outside the range, so that no triangular solve can skip the rows of the zero pivots
    // as zero entries of the right-hand side. The least-squares solutions are s / a(p(k), q(k)) at q(k), and
    // s / conj(a(p(k), q(k))) at p(k), for k < nonzeros; the basic solutions are 0 elsewhere.
    const VectorType x_ls = qr.solve(VectorType::Constant(rows, Scalar(s)));
    const VectorType y_ls = qr.adjoint().solve(VectorType::Constant(cols, Scalar(s)));
    VERIFY(x_ls.allFinite());
    VERIFY(y_ls.allFinite());
    VectorType x_expected = VectorType::Zero(cols), y_expected = VectorType::Zero(rows);
    for (Index k = 0; k < nonzeros; ++k) {
      x_expected(q[k]) = Scalar(s) / a(p[k], q[k]);
      y_expected(p[k]) = Scalar(s) / numext::conj(a(p[k], q[k]));
    }
    VERIFY_IS_APPROX(x_ls, x_expected);
    VERIFY_IS_APPROX(y_ls, y_expected);
  }
}

// Scaling A by 2^e must not change its factorization: the first rank() steps for 2^e A have the same pivots and
// Householder reflectors as those for A, and R_e = 2^e R up to rounding. A = B C with small integer B and C, so 2^e A
// is exact both where its entries are normal but the rank threshold is subnormal, and deep in the subnormal range. The
// later steps pivot on rounding residuals, which the scale can change, so for them only the pivot count is bounded.
// QR decompositions only: matrixQR() holds R and the reflectors.
template <typename QRType>
void qr_underflow_scaling() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const Index rows = internal::random<Index>(2, 20);
  const Index cols = internal::random<Index>(2, 20);
  const Index r = internal::random<Index>(1, (std::min)(rows, cols));
  const MatrixType a = qr_integer_matrix<MatrixType>(rows, r) * qr_integer_matrix<MatrixType>(r, cols);
  QRType qr;
  qr_randomize_block_size(qr, rows, cols);
  qr.compute(a);
  const Index rank = qr.rank();
  // R in the original column order, so that the pivots after rank() do not reorder its columns.
  const MatrixType r_a =
      MatrixType(qr.matrixQR().template triangularView<Upper>()).topRows(rank) * qr.colsPermutation().transpose();
  const MatrixType householder_a = MatrixType(qr.matrixQR().template triangularView<StrictlyLower>()).leftCols(rank);
  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent;
  const std::array<int, 2> exponents = {
      min_exponent + 3,  // matrix entries stay normal, but rank threshold is subnormal
      min_exponent - std::numeric_limits<RealScalar>::digits + 13  // entries are subnormal
  };
  for (const int e : exponents) {
    const MatrixType a_e = a * std::ldexp(RealScalar(1), e);
    // copy qr to use the same block size and the seed.
    QRType qr_e = qr;
    qr_e.compute(a_e);
    qr_verify_same_row_pivots(qr_e, qr, rank);
    VERIFY(qr_e.colsPermutation().indices().head(rank) == qr.colsPermutation().indices().head(rank));
    VERIFY(MatrixType(qr_e.matrixQR().template triangularView<StrictlyLower>()).leftCols(rank) == householder_a);
    VERIFY(qr_e.hCoeffs().head(rank) == qr.hCoeffs().head(rank));
    const MatrixType r_e =
        MatrixType(qr_e.matrixQR().template triangularView<Upper>()).topRows(rank) * qr_e.colsPermutation().transpose();
    // ldexp is exact, where the reciprocal of 2^e can overflow. Storing the scaled result rounds each component by
    // up to one subnormal spacing.
    const auto normalize = [e](RealScalar value) { return std::ldexp(value, -e); };
    // Each of the first rank reflectors uses dot products of length at most rows. Allow roundoff in both factors.
    const RealScalar roundoff_bound =
        RealScalar(4) * NumTraits<RealScalar>::epsilon() * RealScalar(rows * rank) * a.colwise().norm().maxCoeff();
    const RealScalar error_bound = roundoff_bound + normalize((std::numeric_limits<RealScalar>::denorm_min)());
    VERIFY(((r_e.real().unaryExpr(normalize) - r_a.real()).array().abs() <= error_bound).all());
    EIGEN_IF_CONSTEXPR (NumTraits<typename MatrixType::Scalar>::IsComplex) {
      VERIFY(((r_e.imag().unaryExpr(normalize) - r_a.imag()).array().abs() <= error_bound).all());
    }
    VERIFY(qr_e.nonzeroPivots() <= qr.nonzeroPivots());
    for (Index i = 0; i < qr_e.nonzeroPivots(); ++i) VERIFY(!numext::is_exactly_zero(qr_e.matrixQR().coeff(i, i)));
  }
}

// A = denorm_min * u * v^T with small integer-valued u and v, so A is exactly rank one. In subnormal arithmetic,
// the residuals after the first pivot are a few denorm_min rather than 0, and must not count as pivots. The solution of
// A x = A e_j is accurate to denorm_min / |r_00|, the subnormal spacing relative to the stored pivot.
template <typename QRType>
void qr_rank_one_denorm_min() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<RealScalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar denorm_min = (std::numeric_limits<RealScalar>::denorm_min)();
  const auto sample_nonzero_vector = [](Index size) {
    VectorType vector;
    do {
      vector = qr_integer_matrix<VectorType>(size, 1);
    } while (vector.isZero(RealScalar(0)));
    return vector;
  };
  for (int trial = 0; trial < 200; ++trial) {
    const Index rows = internal::random<Index>(6, 10), cols = 3;
    const VectorType u = sample_nonzero_vector(rows);
    const VectorType v = sample_nonzero_vector(cols);
    const MatrixType uv = u * v.transpose();
    const MatrixType a = uv * denorm_min;
    const QRType qr(a);
    VERIFY_IS_EQUAL(qr.rank(), Index(1));
    VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(1));
    Index j;
    v.cwiseAbs().maxCoeff(&j);
    const VectorType x = qr.solve(a.col(j));
    VERIFY(x.allFinite());
    // The residual of the integer problem u v^T x = u v_j.
    VERIFY((uv * x - uv.col(j)).norm() <=
           RealScalar(4 * rows) * denorm_min / numext::abs(qr_stored_factor(qr).coeff(0, 0)) * uv.col(j).norm());
  }
}

template <typename QRType>
void qr_solve_in_flush_to_zero_modes() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar normal_min = (std::numeric_limits<RealScalar>::min)();
  // Each matrix is factored under gradual underflow and solved in every flush mode.
  QRType qr;

  for (const Index size : {1, 2}) {
    MatrixType a = MatrixType::Zero(size, size);
    a(0, 0) = Scalar(normal_min / RealScalar(2));
    if (size == 2) a(1, 1) = Scalar(normal_min * RealScalar(8));
    const VectorType rhs = VectorType::Constant(size, Scalar(normal_min));
    // A rank-deficient matrix first, so that a complete orthogonal decomposition holds Z coefficients that the
    // factorization of a does not use.
    qr.compute(MatrixType::Ones(size, size));
    qr.compute(a);
    VERIFY_IS_EQUAL(qr.nonzeroPivots(), size);
    VERIFY_IS_EQUAL(qr.rank(), size);
    forEachFlushToZeroMode([&](FlushToZeroMode mode) {
      VectorType expected(size);
      expected(0) = flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs) ? Scalar(0) : Scalar(2);
      if (size == 2) expected(1) = Scalar(RealScalar(1) / RealScalar(8));
      VERIFY_IS_APPROX(VectorType(qr.solve(rhs)), expected);
      VERIFY_IS_APPROX(VectorType(qr.transpose().solve(rhs)), expected);
      VERIFY_IS_APPROX(VectorType(qr.adjoint().solve(rhs)), expected);
    });
  }

  // The first column has the largest entry but a subnormal norm; the second has smaller entries but a normal norm.
  // Full pivoting picks the first, so input flushing can make the first pivot unusable while the second is not.
  MatrixType a = MatrixType::Zero(3, 2);
  a(0, 0) = Scalar(RealScalar(0.9));
  a.col(1).tail(2).setConstant(Scalar(RealScalar(0.8)));
  a *= Scalar(normal_min);
  VectorType rhs = VectorType::Zero(a.rows());
  rhs(0) = Scalar(normal_min);
  const VectorType transposed_rhs = rhs.head(a.cols());
  qr.compute(a);
  VERIFY_IS_EQUAL(qr.nonzeroPivots(), a.cols());
  VERIFY_IS_EQUAL(qr.rank(), a.cols());
  forEachFlushToZeroMode([&](FlushToZeroMode mode) {
    const auto check_solution = [&](const auto& solution) {
      const VectorType x = solution;
      VERIFY(x.allFinite());
      // Results-only flushing can drop subnormal intermediates when applying Q to the right-hand side.
      if (mode == FlushToZeroMode::None) {
        VectorType expected = VectorType::Zero(x.size());
        expected(0) = Scalar(RealScalar(1) / RealScalar(0.9));
        VERIFY_IS_APPROX(x, expected);
      } else if (flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs)) {
        VERIFY_IS_APPROX(x, VectorType::Zero(x.size()));
      }
    };
    check_solution(qr.solve(rhs));
    check_solution(qr.transpose().solve(transposed_rhs));
    check_solution(qr.adjoint().solve(transposed_rhs));
  });

  // A generalized permutation matrix g(p(k), q(k)) = d_k, with |d_k| = normal_min 2^(digits/4 - k step) straddling
  // normal_min and zero columns where rank < cols. For right-hand sides +-normal_min 2^(digits/4), the factorization
  // and every solve are exact: only the pivots are subnormal, and the solutions are powers of two. Input flushing
  // zeroes the solution from the first subnormal pivot on, in pivot order.
  const int digits = std::numeric_limits<RealScalar>::digits;
  const RealScalar unit = std::ldexp(normal_min, digits / 4);
  const Index rows = internal::random<Index>(2, 12);
  const Index cols = internal::random<Index>(2, 12);
  const Index rank = internal::random<Index>(1, (std::min)(rows, cols));
  const int step = (std::max)(1, digits / 2 / (std::max)(1, int(rank) - 1));
  Matrix<Index, Dynamic, 1> p, q;
  randomPermutationVector(p, rows);
  randomPermutationVector(q, cols);
  MatrixType g = MatrixType::Zero(rows, cols);
  VectorType b = VectorType::Zero(rows), c = VectorType::Zero(cols);
  VectorType x_expected = VectorType::Zero(cols), y_expected = VectorType::Zero(rows);
  for (Index k = 0; k < rank; ++k) {
    const Scalar d =
        Scalar(std::ldexp(internal::random<bool>() ? normal_min : -normal_min, digits / 4 - int(k) * step));
    g(p(k), q(k)) = d;
    b(p(k)) = Scalar(internal::random<bool>() ? unit : -unit);
    c(q(k)) = Scalar(internal::random<bool>() ? unit : -unit);
    x_expected(q(k)) = b(p(k)) / d;
    y_expected(p(k)) = c(q(k)) / d;
  }
  qr_randomize_block_size(qr, rows, cols);
  qr.compute(g);
  VERIFY_IS_EQUAL(qr.rank(), rank);
  Matrix<Index, Dynamic, 1> position(cols);
  for (Index j = 0; j < cols; ++j) position(Index(qr.colsPermutation().indices()(j))) = j;
  Index first_subnormal = cols;
  for (Index k = 0; k < rank; ++k)
    if (digits / 4 - int(k) * step < 0) first_subnormal = (std::min)(first_subnormal, position(q(k)));
  VectorType x_flushed = x_expected, y_flushed = y_expected;
  for (Index k = 0; k < rank; ++k) {
    if (position(q(k)) < first_subnormal) continue;
    x_flushed(q(k)) = Scalar(0);
    y_flushed(p(k)) = Scalar(0);
  }
  forEachFlushToZeroMode([&](FlushToZeroMode mode) {
    const bool flush_inputs = flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs);
    VERIFY_IS_CWISE_EQUAL(VectorType(qr.solve(b)), flush_inputs ? x_flushed : x_expected);
    VERIFY_IS_CWISE_EQUAL(VectorType(qr.transpose().solve(c)), flush_inputs ? y_flushed : y_expected);
    VERIFY_IS_CWISE_EQUAL(VectorType(qr.adjoint().solve(c)), flush_inputs ? y_flushed : y_expected);
  });
}

template <typename QRType>
void qr_rank_of_scaled_rank_deficient_matrices() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;

  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent;
  const int digits = std::numeric_limits<RealScalar>::digits;
  const std::array<int, 5> exponents = {
      min_exponent + digits - 14,  // -115 for float, -982 for double
      min_exponent + digits - 21,  // -122 for float, -989 for double
      min_exponent - 1, min_exponent - 9,
      min_exponent - digits  // denorm exponent
  };
  for (int trial = 0; trial < 32; ++trial) {
    const Index rows = internal::random<Index>(8, 20);
    const Index cols = internal::random<Index>(8, 20);
    const Index rank = internal::random<Index>(1, (std::min)(rows, cols) / 2);
    const MatrixType b = qr_integer_matrix<MatrixType>(rows, rank);
    const MatrixType c = qr_integer_matrix<MatrixType>(rank, cols);
    const MatrixType a = b * c;

    for (const int e : exponents) {
      const MatrixType scaled = a * std::ldexp(RealScalar(1), e);
      forEachFlushToZeroMode([&](FlushToZeroMode mode) {
        // Where 2^e is subnormal, input flushing can remove entries and change the numerical rank.
        if (e < min_exponent - 1 && flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs)) return;
        QRType qr;
        qr_randomize_block_size(qr, rows, cols);
        qr.compute(scaled);
        VERIFY_IS_EQUAL(qr.rank(), rank);
      });
    }
  }
}

// Scaling A by 2^e must not change the singular values of R (T_11 for the complete orthogonal decompositions). A =
// U diag(s) V^* with orthonormal U and V, s_i = 2^-i and rank r <= min(rows, cols) / 2, so ||A||_2 = 1. Factoring
// 2^e A and scaling R back by 2^-e gives sigma_i(R) = s_i for i < r and 0 beyond, within
//   4 min(rows, cols) eps + sqrt(rows cols) denorm_min 2^-e:
// the backward error of the factorization (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
// Thm. 19.4), and, by Weyl's inequality, the rounding of 2^e A to multiples of denorm_min. rank() is checked only
// where 2^e A is exact.
template <typename QRType>
void qr_known_singular_values() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using RealVectorType = Matrix<RealScalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;

  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent;
  const int digits = std::numeric_limits<RealScalar>::digits;
  const RealScalar eps = NumTraits<RealScalar>::epsilon();
  const RealScalar denorm_min = (std::numeric_limits<RealScalar>::denorm_min)();
  // Two factors, each finite where 2^k is not; only the second rounds.
  const auto scale_by_power_of_two = [](const MatrixType& m, int k) -> MatrixType {
    return m * std::ldexp(RealScalar(1), k / 2) * std::ldexp(RealScalar(1), k - k / 2);
  };
  for (int trial = 0; trial < 8; ++trial) {
    const Index rows = internal::random<Index>(8, 20);
    const Index cols = internal::random<Index>(8, 20);
    const Index size = (std::min)(rows, cols);
    const Index rank = internal::random<Index>(1, size / 2);
    const MatrixType u = generateRandomUnitaryMatrix<MatrixType>(rows).leftCols(rank);
    const MatrixType v = generateRandomUnitaryMatrix<MatrixType>(cols).leftCols(rank);
    RealVectorType s(rank);
    for (Index i = 0; i < rank; ++i) s(i) = std::ldexp(RealScalar(1), -int(i));
    const MatrixType a = u * s.template cast<Scalar>().asDiagonal() * v.adjoint();

    // Unscaled; on either side of the scaling trigger eps ||a_j|| / sqrt(rows) < normal_min; entries at most
    // normal_min; and entries with about half of their bits.
    for (const int e :
         {0, min_exponent + digits + 5, min_exponent + digits - 7, min_exponent - 1, min_exponent - 1 - digits / 2}) {
      const MatrixType scaled = scale_by_power_of_two(a, e);
      const bool scaling_is_exact = scale_by_power_of_two(scaled, -e) == a;
      const RealScalar tolerance =
          RealScalar(4 * size) * eps + numext::sqrt(RealScalar(rows * cols)) * std::ldexp(denorm_min, -e);
      forEachFlushToZeroMode([&](FlushToZeroMode mode) {
        // Input flushing replaces the subnormal entries of 2^e A by zero.
        if (e < min_exponent && flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs)) return;
        QRType qr;
        qr_randomize_block_size(qr, rows, cols);
        qr.compute(scaled);
        if (scaling_is_exact) VERIFY_IS_EQUAL(qr.rank(), rank);

        const MatrixType r = scale_by_power_of_two(qr_triangular_factor(qr), -e);
        VERIFY(r.allFinite());
        const RealVectorType sigma = JacobiSVD<MatrixType>(r).singularValues();
        for (Index i = 0; i < sigma.size(); ++i) {
          const RealScalar expected = i < rank ? s(i) : RealScalar(0);
          VERIFY(numext::abs(sigma(i) - expected) <= tolerance);
        }
      });
    }
  }
}

// Scaling a system by 2^e, from the normal range down to deep in the subnormal range, must not change its solution or
// log|det|. Solves are checked only under gradual underflow: flushed intermediates have no error bound.
template <typename QRType>
void qr_solve_of_scaled_matrices() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  using RealVectorType = Matrix<RealScalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;

  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent;
  const int max_exponent = std::numeric_limits<RealScalar>::max_exponent;
  const int digits = std::numeric_limits<RealScalar>::digits;
  const RealScalar eps = NumTraits<RealScalar>::epsilon();
  const RealScalar denorm_min = (std::numeric_limits<RealScalar>::denorm_min)();
  // Two factors, each finite where 2^k is not; only the second rounds.
  const auto scale_by_power_of_two = [](const MatrixType& m, int k) -> MatrixType {
    return m * std::ldexp(RealScalar(1), k / 2) * std::ldexp(RealScalar(1), k - k / 2);
  };
  const auto configured = [](const MatrixType& m) {
    QRType qr;
    qr_randomize_block_size(qr, m.rows(), m.cols());
    qr.compute(m);
    return qr;
  };
  for (int trial = 0; trial < 8; ++trial) {
    const Index n = internal::random<Index>(8, 20);
    RealVectorType s(n);
    int exponent_sum = 0;
    for (Index i = 0; i < n; ++i) {
      const int k = internal::random<int>(0, 3);
      s(i) = std::ldexp(RealScalar(1), -k);
      exponent_sum += k;
    }
    // ||A||_2 <= 1 and kappa(A) <= 8.
    const MatrixType a = generateRandomUnitaryMatrix<MatrixType>(n) * s.template cast<Scalar>().asDiagonal() *
                         generateRandomUnitaryMatrix<MatrixType>(n).adjoint();
    const VectorType x0 = VectorType::Random(n);

    const Index rows = internal::random<Index>(8, 20);
    const Index cols = internal::random<Index>(8, 20);
    const Index rank = internal::random<Index>(1, (std::min)(rows, cols) / 2);
    // D of rank r, with ||D^+||_2 <= 8.
    RealVectorType sd(rank);
    for (Index i = 0; i < rank; ++i) sd(i) = std::ldexp(RealScalar(1), -int(i % 4));
    const MatrixType vd = generateRandomUnitaryMatrix<MatrixType>(cols).leftCols(rank);
    const MatrixType d = generateRandomUnitaryMatrix<MatrixType>(rows).leftCols(rank) *
                         sd.template cast<Scalar>().asDiagonal() * vd.adjoint();
    // Of unit norm, so that ||b|| >= ||y0|| / 8 and the rounding of b is small relative to it.
    const VectorType y0 = (vd * VectorType::Random(rank)).normalized();

    for (const int e :
         {0, min_exponent + digits + 5, min_exponent + digits - 7, min_exponent - 1, min_exponent - 1 - digits / 2}) {
      const RealScalar rounding = std::ldexp(denorm_min, -e);
      const MatrixType scaled = scale_by_power_of_two(a, e);
      const QRType qr = configured(scaled);

      // The forward error is at most kappa(A) times the backward error, 4 n eps from the factorization plus
      // n denorm_min 2^-e from rounding 2^e A and 2^e b (Higham, Accuracy and Stability of Numerical Algorithms,
      // 2nd ed., Thms. 7.2 and 19.4).
      const RealScalar bound = RealScalar(8) * (RealScalar(4 * n) * eps + RealScalar(n) * rounding);
      VERIFY((VectorType(qr.solve(VectorType(scaled * x0))) - x0).norm() <= bound * x0.norm());
      VERIFY((VectorType(qr.transpose().solve(VectorType(scaled.transpose() * x0))) - x0).norm() <= bound * x0.norm());
      // b of order one, whose solution 2^-e x0 is representable.
      if (-e < max_exponent - 5) {
        const VectorType x = scale_by_power_of_two(VectorType(qr.solve(VectorType(a * x0))), e);
        VERIFY((x - x0).norm() <= bound * x0.norm());
      }

      // log|det(2^e A)| = (n e - sum k_i) log 2, in every flush mode. A perturbation E moves it by at most
      // n ||A^-1||_2 ||E||_2, with E as for the solves, but rounding to normal_min where subnormal inputs flush; the
      // sum of n logarithms adds n eps |log|det||.
      const RealScalar expected_log_det = RealScalar(int(n) * e - exponent_sum) * numext::log(RealScalar(2));
      forEachFlushToZeroMode([&](FlushToZeroMode mode) {
        const bool flush_inputs = flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs);
        // Input flushing replaces the subnormal entries of 2^e A by zero.
        if (e < min_exponent && flush_inputs) return;
        const RealScalar rounding_unit = flush_inputs ? (std::numeric_limits<RealScalar>::min)() : denorm_min;
        const RealScalar tolerance =
            RealScalar(8 * n) * (RealScalar(4 * n) * eps + RealScalar(n) * std::ldexp(rounding_unit, -e)) +
            RealScalar(n) * eps * numext::abs(expected_log_det);
        VERIFY(numext::abs(configured(scaled).logAbsDeterminant() - expected_log_det) <= tolerance);
      });

      // For b = D y0 the residual is at most the backward error, and the complete orthogonal decompositions return the
      // minimum-norm solution y0.
      const RealScalar bound_d = RealScalar(8) * (RealScalar(4 * (std::min)(rows, cols)) * eps +
                                                  RealScalar((std::max)(rows, cols)) * rounding);
      const MatrixType scaled_d = scale_by_power_of_two(d, e);
      const VectorType b = scaled_d * y0;
      const VectorType x = configured(scaled_d).solve(b);
      VERIFY(x.allFinite());
      const VectorType b_unscaled = scale_by_power_of_two(b, -e);
      VERIFY((d * x - b_unscaled).norm() <= bound_d * (d.norm() * x.norm() + b_unscaled.norm()));
      // Where 2^e is subnormal, rounding D raises its numerical rank, and the minimum-norm solution moves.
      if (qr_is_complete_orthogonal<QRType>::value && e >= min_exponent - 1)
        VERIFY((x - y0).norm() <= bound_d * y0.norm());
    }
  }
}

// A = denorm_min * [3 2^m, 2; 4 2^m, 3] with m = digits / 2 - 2: the first column has norm 5 * 2^m * denorm_min and
// det(A) = 2^m * denorm_min^2, so that r_11 = denorm_min / 5. Scaled, r_11 is above the absolute threshold for
// negligible pivots and counts as a pivot, but scaled back it rounds to 0, and must leave nonzeroPivots() before any
// division.
template <typename QRType>
void qr_pivot_unscaled_to_zero() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar denorm_min = (std::numeric_limits<RealScalar>::denorm_min)();
  const RealScalar p = std::ldexp(RealScalar(1), std::numeric_limits<RealScalar>::digits / 2 - 2);
  const MatrixType a = MatrixType{{3 * p, 2}, {4 * p, 3}} * denorm_min;
  const QRType qr(a);
  VERIFY(numext::is_exactly_zero(qr_stored_factor(qr).coeff(1, 1)));
  VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(1));
  VERIFY_IS_EQUAL(qr.rank(), Index(1));
  VERIFY(MatrixType(qr.solve(a.col(0))).allFinite());
}

// The complete orthogonal decompositions take rank() from their QR, and have no matrixQR().
// Complex scalars change only the component magnitudes in the scaling and the conjugation in the solves.
template <typename QRType>
void qr_subnormal_real_tests(/*is_complex=*/std::false_type) {
  qr_zero_matrix<QRType>();
  qr_subnormal_matrix<QRType>();
  qr_rank_one_denorm_min<QRType>();
  qr_pivot_unscaled_to_zero<QRType>();
  qr_known_singular_values<QRType>();
}
template <typename QRType>
void qr_subnormal_real_tests(/*is_complex=*/std::true_type) {}

template <typename QRType>
void qr_subnormal_qr_tests(/*is_cod=*/std::false_type, /*is_complex=*/std::false_type) {
  qr_underflow_scaling<QRType>();
  qr_rank_of_scaled_rank_deficient_matrices<QRType>();
  qr_solve_in_flush_to_zero_modes<QRType>();
}
template <typename QRType>
void qr_subnormal_qr_tests(/*is_cod=*/std::false_type, /*is_complex=*/std::true_type) {
  qr_underflow_scaling<QRType>();
  qr_solve_in_flush_to_zero_modes<QRType>();
}
template <typename QRType, typename IsComplex>
void qr_subnormal_qr_tests(/*is_cod=*/std::true_type, IsComplex) {
  qr_solve_in_flush_to_zero_modes<QRType>();
}

template <typename QRType>
void qr_subnormal_tests() {
  using IsComplex = internal::bool_constant<NumTraits<typename QRType::MatrixType::Scalar>::IsComplex>;
  qr_subnormal_real_tests<QRType>(IsComplex());
  qr_subnormal_qr_tests<QRType>(qr_is_complete_orthogonal<QRType>(), IsComplex());
  qr_solve_of_scaled_matrices<QRType>();
}

#endif  // EIGEN_TEST_QR_TEST_HELPERS_H
