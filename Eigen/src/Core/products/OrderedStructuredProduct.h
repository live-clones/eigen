// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_ORDERED_STRUCTURED_PRODUCT_H
#define EIGEN_ORDERED_STRUCTURED_PRODUCT_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

// Triangular and selfadjoint products of noncommutative scalars. Their kernels evaluate a row-major destination as
// (A B)^T = B^T A^T and move scalar factors across coefficients, so here the structured operand is copied to a dense
// matrix and the order-preserving general product does the work.

namespace Eigen {

namespace internal {

// A dense, diagonal or sparse operand is used as it is.
template <typename Xpr, typename Shape>
struct ordered_product_operand {
  // The caller's operand outlives the reference.
  static const Xpr& run(const Xpr& xpr) { return xpr; }  // NOLINT(bugprone-return-const-ref-from-parameter)
  static bool hasZeroScalarFactor(const Xpr&) { return false; }
};

// blas_traits takes dense expressions only.
template <typename Xpr>
struct ordered_product_operand<Xpr, DenseShape> : ordered_product_operand<Xpr, void> {
  static bool hasZeroScalarFactor(const Xpr& xpr) { return blas_traits<Xpr>::hasZeroScalarFactor(xpr); }
};

template <typename MatrixType, unsigned int Mode>
struct ordered_product_operand<TriangularView<MatrixType, Mode>, TriangularShape> {
  using DenseType = typename gemm_product_workspace<remove_all_t<MatrixType>>::type;
  static DenseType run(const TriangularView<MatrixType, Mode>& xpr) {
    DenseType dense(xpr.rows(), xpr.cols());
    dense = xpr;
    return dense;
  }
};

// The dense form of matrix.selfadjointView<UpLo>(). As in the kernels, a constant factor s of the nested expression
// scales the whole view: s * S(A) or S(A) * s. The view of s * A would instead hold conj(A_ji) conj(s) in its
// unstored triangle. The specializations below cover the expressions that blas_traits takes a factor out of.
template <typename MatrixType, unsigned int UpLo>
struct ordered_selfadjoint_operand {
  using DenseType = typename gemm_product_workspace<MatrixType>::type;
  static DenseType run(const MatrixType& matrix) {
    // Copy first: the dense form of a view of an expression may itself move a factor of that expression.
    const DenseType plain(matrix);
    DenseType dense(matrix.rows(), matrix.cols());
    dense = plain.template selfadjointView<UpLo>();
    return dense;
  }
};

// conj(s * S(A)) = S(conj(A)) * conj(s).
template <typename Scalar, typename NestedXpr, unsigned int UpLo>
struct ordered_selfadjoint_operand<CwiseUnaryOp<scalar_conjugate_op<Scalar>, NestedXpr>, UpLo> {
  using Nested = ordered_selfadjoint_operand<remove_all_t<NestedXpr>, UpLo>;
  using DenseType = typename Nested::DenseType;
  static DenseType run(const CwiseUnaryOp<scalar_conjugate_op<Scalar>, NestedXpr>& xpr) {
    return Nested::run(xpr.nestedExpression()).conjugate();
  }
};

template <typename Scalar, typename NestedXpr, unsigned int UpLo>
struct ordered_selfadjoint_operand<CwiseUnaryOp<scalar_opposite_op<Scalar>, NestedXpr>, UpLo> {
  using Nested = ordered_selfadjoint_operand<remove_all_t<NestedXpr>, UpLo>;
  using DenseType = typename Nested::DenseType;
  static DenseType run(const CwiseUnaryOp<scalar_opposite_op<Scalar>, NestedXpr>& xpr) {
    return -Nested::run(xpr.nestedExpression());
  }
};

// The lower triangle of A^T is the upper one of A.
template <typename NestedXpr, unsigned int UpLo>
struct ordered_selfadjoint_operand<Transpose<NestedXpr>, UpLo> {
  using Nested = ordered_selfadjoint_operand<remove_all_t<NestedXpr>, (UpLo == Lower ? Upper : Lower)>;
  using DenseType = typename Nested::DenseType;
  static DenseType run(const Transpose<NestedXpr>& xpr) { return Nested::run(xpr.nestedExpression()).transpose(); }
};

template <typename NestedXpr, unsigned int UpLo>
struct ordered_selfadjoint_operand<NestByValue<NestedXpr>, UpLo> {
  using Nested = ordered_selfadjoint_operand<remove_all_t<NestedXpr>, UpLo>;
  using DenseType = typename Nested::DenseType;
  static DenseType run(const NestByValue<NestedXpr>& xpr) { return Nested::run(xpr.nestedExpression()); }
};

template <typename Scalar, typename Plain, typename NestedXpr, unsigned int UpLo>
struct ordered_selfadjoint_operand<
    CwiseBinaryOp<scalar_product_op<Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>, NestedXpr>,
    UpLo> {
  using XprType =
      CwiseBinaryOp<scalar_product_op<Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>, NestedXpr>;
  using Nested = ordered_selfadjoint_operand<remove_all_t<NestedXpr>, UpLo>;
  using DenseType = typename Nested::DenseType;
  static DenseType run(const XprType& xpr) { return xpr.lhs().functor().m_other * Nested::run(xpr.rhs()); }
};

template <typename Scalar, typename NestedXpr, typename Plain, unsigned int UpLo>
struct ordered_selfadjoint_operand<
    CwiseBinaryOp<scalar_product_op<Scalar>, NestedXpr, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>>,
    UpLo> {
  using XprType =
      CwiseBinaryOp<scalar_product_op<Scalar>, NestedXpr, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>>;
  using Nested = ordered_selfadjoint_operand<remove_all_t<NestedXpr>, UpLo>;
  using DenseType = typename Nested::DenseType;
  static DenseType run(const XprType& xpr) { return Nested::run(xpr.lhs()) * xpr.rhs().functor().m_other; }
};

// Constant * Constant matches both specializations above; take the left factor, as blas_traits does.
template <typename Scalar, typename Plain1, typename Plain2, unsigned int UpLo>
struct ordered_selfadjoint_operand<
    CwiseBinaryOp<scalar_product_op<Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain1>,
                  const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain2>>,
    UpLo> {
  using XprType = CwiseBinaryOp<scalar_product_op<Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain1>,
                                const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain2>>;
  using Nested = ordered_selfadjoint_operand<CwiseNullaryOp<scalar_constant_op<Scalar>, Plain2>, UpLo>;
  using DenseType = typename Nested::DenseType;
  static DenseType run(const XprType& xpr) { return xpr.lhs().functor().m_other * Nested::run(xpr.rhs()); }
};

template <typename MatrixType, unsigned int UpLo>
struct ordered_product_operand<SelfAdjointView<MatrixType, UpLo>, SelfAdjointShape> {
  using Impl = ordered_selfadjoint_operand<remove_all_t<MatrixType>, UpLo>;
  static typename Impl::DenseType run(const SelfAdjointView<MatrixType, UpLo>& xpr) {
    return Impl::run(xpr.nestedExpression());
  }
  static bool hasZeroScalarFactor(const SelfAdjointView<MatrixType, UpLo>& xpr) {
    return blas_traits<remove_all_t<MatrixType>>::hasZeroScalarFactor(xpr.nestedExpression());
  }
};

// Returns true when a zero factor settles the update, in which case the coefficients it multiplies are not read.
template <typename Lhs, typename Rhs, typename LhsShape = typename evaluator_traits<Lhs>::Shape,
          typename RhsShape = typename evaluator_traits<Rhs>::Shape>
struct ordered_product_zero_scale {
  template <typename Dest, typename Scalar>
  static bool run(Dest&, const Lhs& lhs, const Rhs& rhs, const Scalar&) {
    return ordered_product_operand<Lhs>::hasZeroScalarFactor(lhs) ||
           ordered_product_operand<Rhs>::hasZeroScalarFactor(rhs);
  }
};

// A unit diagonal survives a zero factor.
template <typename Lhs, typename Rhs, typename RhsShape>
struct ordered_product_zero_scale<Lhs, Rhs, TriangularShape, RhsShape> {
  template <typename Dest, typename Scalar>
  static bool run(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    return triangular_product_zero_scale<Lhs::Mode, true>(dst, lhs.nestedExpression(), rhs, alpha);
  }
};

template <typename Lhs, typename Rhs>
struct ordered_product_zero_scale<Lhs, Rhs, DenseShape, TriangularShape> {
  template <typename Dest, typename Scalar>
  static bool run(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    return triangular_product_zero_scale<Rhs::Mode, false>(dst, lhs, rhs.nestedExpression(), alpha);
  }
};

// dst += alpha * (lhs * rhs), keeping the factor order.
template <typename Dest, typename Lhs, typename Rhs, typename Scalar>
void ordered_structured_product(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
  if (numext::is_exactly_zero(alpha) || ordered_product_zero_scale<Lhs, Rhs>::run(dst, lhs, rhs, alpha)) return;
  const auto& actualLhs = ordered_product_operand<Lhs>::run(lhs);
  const auto& actualRhs = ordered_product_operand<Rhs>::run(rhs);
  if (numext::is_exactly_one(alpha))
    dst.matrix().noalias() += actualLhs * actualRhs;
  else
    dst.matrix().noalias() += alpha * (actualLhs * actualRhs);
}

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_ORDERED_STRUCTURED_PRODUCT_H
