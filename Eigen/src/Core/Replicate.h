// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009-2010 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_REPLICATE_H
#define EIGEN_REPLICATE_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {
template <typename MatrixType, int RowFactor, int ColFactor>
struct traits<Replicate<MatrixType, RowFactor, ColFactor> > : traits<MatrixType> {
  using Scalar = typename MatrixType::Scalar;
  using StorageKind = typename traits<MatrixType>::StorageKind;
  using XprKind = typename traits<MatrixType>::XprKind;
  using MatrixTypeNested = typename ref_selector<MatrixType>::type;
  using MatrixTypeNested_ = std::remove_reference_t<MatrixTypeNested>;
  enum {
    RowsAtCompileTime = RowFactor == Dynamic || int(MatrixType::RowsAtCompileTime) == Dynamic
                            ? Dynamic
                            : RowFactor * MatrixType::RowsAtCompileTime,
    ColsAtCompileTime = ColFactor == Dynamic || int(MatrixType::ColsAtCompileTime) == Dynamic
                            ? Dynamic
                            : ColFactor * MatrixType::ColsAtCompileTime,
    // FIXME: propagate MaxRowsAtCompileTime and MaxColsAtCompileTime.
    MaxRowsAtCompileTime = RowsAtCompileTime,
    MaxColsAtCompileTime = ColsAtCompileTime,
    IsRowMajor = MaxRowsAtCompileTime == 1 && MaxColsAtCompileTime != 1   ? 1
                 : MaxColsAtCompileTime == 1 && MaxRowsAtCompileTime != 1 ? 0
                 : (MatrixType::Flags & RowMajorBit)                      ? 1
                                                                          : 0,

    // FIXME: consider enabling DirectAccess with negative strides.
    Flags = IsRowMajor ? RowMajorBit : 0
  };
};
}  // namespace internal

/**
 * \class Replicate
 * \ingroup Core_Module
 *
 * \brief Expression of the multiple replication of a matrix or vector
 *
 * \tparam MatrixType the type of the object we are replicating
 * \tparam RowFactor number of repetitions at compile time along the vertical direction, can be Dynamic.
 * \tparam ColFactor number of repetitions at compile time along the horizontal direction, can be Dynamic.
 *
 * This class represents an expression of the multiple replication of a matrix or vector.
 * It is the return type of DenseBase::replicate() and most of the time
 * this is the only way it is used.
 *
 * \sa DenseBase::replicate()
 */
template <typename MatrixType, int RowFactor, int ColFactor>
class Replicate : public internal::dense_xpr_base<Replicate<MatrixType, RowFactor, ColFactor> >::type {
  using MatrixTypeNested = typename internal::traits<Replicate>::MatrixTypeNested;
  using MatrixTypeNested_ = typename internal::traits<Replicate>::MatrixTypeNested_;

 public:
  using Base = typename internal::dense_xpr_base<Replicate>::type;
  EIGEN_DENSE_PUBLIC_INTERFACE(Replicate)
  using NestedExpression = internal::remove_all_t<MatrixType>;

  template <typename OriginalMatrixType>
  EIGEN_DEVICE_FUNC constexpr inline explicit Replicate(const OriginalMatrixType& matrix)
      : m_matrix(matrix), m_rowFactor(RowFactor), m_colFactor(ColFactor) {
    EIGEN_STATIC_ASSERT((std::is_same<std::remove_const_t<MatrixType>, OriginalMatrixType>::value),
                        THE_MATRIX_OR_EXPRESSION_THAT_YOU_PASSED_DOES_NOT_HAVE_THE_EXPECTED_TYPE)
    eigen_assert(RowFactor != Dynamic && ColFactor != Dynamic);
  }

  template <typename OriginalMatrixType>
  EIGEN_DEVICE_FUNC constexpr inline Replicate(const OriginalMatrixType& matrix, Index rowFactor, Index colFactor)
      : m_matrix(matrix), m_rowFactor(rowFactor), m_colFactor(colFactor) {
    EIGEN_STATIC_ASSERT((std::is_same<std::remove_const_t<MatrixType>, OriginalMatrixType>::value),
                        THE_MATRIX_OR_EXPRESSION_THAT_YOU_PASSED_DOES_NOT_HAVE_THE_EXPECTED_TYPE)
  }

  EIGEN_DEVICE_FUNC constexpr Index rows() const { return m_matrix.rows() * m_rowFactor.value(); }
  EIGEN_DEVICE_FUNC constexpr Index cols() const { return m_matrix.cols() * m_colFactor.value(); }

  EIGEN_DEVICE_FUNC constexpr const MatrixTypeNested_& nestedExpression() const { return m_matrix; }

 protected:
  MatrixTypeNested m_matrix;
  const internal::variable_if_dynamic<Index, RowFactor> m_rowFactor;
  const internal::variable_if_dynamic<Index, ColFactor> m_colFactor;
};

/**
 * \return an expression of the replication of \c *this
 *
 * Example: \include MatrixBase_replicate.cpp
 * Output: \verbinclude MatrixBase_replicate.out
 *
 * \sa VectorwiseOp::replicate(), DenseBase::replicate(Index,Index) const,
 * DenseBase::replicate(NRowsType,NColsType) const, class Replicate
 */
template <typename Derived>
template <int RowFactor, int ColFactor>
EIGEN_DEVICE_FUNC const Replicate<Derived, RowFactor, ColFactor> DenseBase<Derived>::replicate() const {
  return Replicate<Derived, RowFactor, ColFactor>(derived());
}

/**
 * \return an expression of the replication of each column (or row) of \c *this
 *
 * Example: \include DirectionWise_replicate_int.cpp
 * Output: \verbinclude DirectionWise_replicate_int.out
 *
 * \sa VectorwiseOp::replicate(), VectorwiseOp::replicate(NFactorType) const, DenseBase::replicate(), class Replicate
 */
template <typename ExpressionType, int Direction>
EIGEN_DEVICE_FUNC const typename VectorwiseOp<ExpressionType, Direction>::ReplicateReturnType
VectorwiseOp<ExpressionType, Direction>::replicate(Index factor) const {
  return typename VectorwiseOp<ExpressionType, Direction>::ReplicateReturnType(
      _expression(), Direction == Vertical ? factor : 1, Direction == Horizontal ? factor : 1);
}

namespace internal {

// Selects a loop over the copies of a replicated fixed-size vector, which saves computing index % size for each
// coefficient. It pays only if the ordinary assignment is not unrolled, a copy has more than two coefficients, and
// the destination has direct access (so per-copy blocks do not copy an index vector or proxy state on each iteration).
// An argument without direct access is first evaluated into a fixed-size object, which must fit on the stack.
template <typename Dst, typename Src, typename Functor>
struct assign_copy_by_copy
    : bool_constant<Dst::IsVectorAtCompileTime && has_direct_access<Dst>::value &&
                    (Src::NestedExpression::SizeAtCompileTime > 2) &&
                    (has_direct_access<typename evaluator<Src>::ArgTypeNestedCleaned>::value ||
                     gemm_product_workspace<typename Src::NestedExpression>::Fits) &&
                    copy_using_evaluator_traits<evaluator<Dst>, evaluator<Src>, Functor>::Unrolling == NoUnrolling> {};

template <typename Dst, typename ArgType, int RowFactor, int ColFactor, typename Functor>
struct Assignment<
    Dst, Replicate<ArgType, RowFactor, ColFactor>, Functor, Dense2Dense,
    std::enable_if_t<assign_copy_by_copy<Dst, Replicate<ArgType, RowFactor, ColFactor>, Functor>::value>> {
  using Src = Replicate<ArgType, RowFactor, ColFactor>;
  static constexpr int Rows = ArgType::RowsAtCompileTime;
  static constexpr int Cols = ArgType::ColsAtCompileTime;

  EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE constexpr void run(Dst& dst, const Src& src, const Functor& func) {
    if (is_constant_evaluated())
      call_dense_assignment_loop(dst, src, func);
    else
      run_copies(dst, src, func);
  }

  EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE void run_copies(Dst& dst, const Src& src, const Functor& func) {
    using ArgTypeNested = typename evaluator<Src>::ArgTypeNested;
    // Materialize expressions without direct access once: evaluators such as Homogeneous or a nested Replicate compute
    // a temporary on construction without setting EvalBeforeNestingBit, so re-evaluating per copy would recompute them.
    const std::conditional_t<has_direct_access<remove_all_t<ArgTypeNested>>::value, ArgTypeNested,
                             typename plain_object_eval<ArgType>::type>
        arg(src.nestedExpression());
    resize_if_allowed(dst, src, func);
    for (Index i = 0; i < dst.size(); i += Rows * Cols) {
      Block<Dst, Rows, Cols> copy(dst, Rows == 1 ? 0 : i, Cols == 1 ? 0 : i);
      call_assignment_no_alias(copy, arg, func);
    }
  }
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_REPLICATE_H
