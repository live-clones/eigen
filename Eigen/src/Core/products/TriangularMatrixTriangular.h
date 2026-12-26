// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TRIANGULAR_MATRIX_TRIANGULAR_H
#define EIGEN_TRIANGULAR_MATRIX_TRIANGULAR_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

/** \internal
 * dst += alpha * A * B for two triangular or trapezoidal factors stored in the same part UpLo. Only the UpLo part of
 * dst is read or written. Splitting upper factors as
 *
 *   [A11 A12] [B11 B12]   [A11 B11   A11 B12 + A12 B22]
 *   [  0 A22] [  0 B22] = [   0           A22 B22     ]
 *
 * leaves two products of a triangular by a dense block and two products of half the size, n^3/6 multiply-adds in total
 * for large n x n factors. Lower factors are the mirror image. LhsDiag and RhsDiag are 0, UnitDiag or ZeroDiag.
 */
template <typename Scalar, unsigned int UpLo, unsigned int LhsDiag, bool ConjLhs, unsigned int RhsDiag, bool ConjRhs>
struct triangular_triangular_product {
  static constexpr bool IsUpper = UpLo == Upper;
  // Up to this size the coefficient-based loop beats a further split.
  static constexpr Index LeafSize = 8;
  // Up to this size, copying a triangle for GEMM and multiplying its zero half costs less than packing it for TRMM.
  static constexpr int SmallTriangleSize = NumTraits<Scalar>::IsComplex ? 16 : 32;
  static constexpr int SmallTriangleCapacity =
      EIGEN_STACK_ALLOCATION_LIMIT == 0 ||
              SmallTriangleSize * SmallTriangleSize * sizeof(Scalar) <= EIGEN_STACK_ALLOCATION_LIMIT
          ? SmallTriangleSize
          : Dynamic;

  template <typename Dst, typename Lhs, typename Rhs, std::enable_if_t<has_direct_access<Dst>::value, bool> = true>
  static void run(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    // Strip the zero rows and columns: rows <= depth <= cols for upper factors, rows >= depth >= cols for lower ones.
    const Index depth = (numext::mini)(lhs.cols(), IsUpper ? rhs.cols() : lhs.rows());
    const Index rows = IsUpper ? (numext::mini)(lhs.rows(), depth) : lhs.rows();
    const Index cols = IsUpper ? rhs.cols() : (numext::mini)(rhs.cols(), depth);
    if (rows == 0 || cols == 0) return;
    // The loop also keeps an Inf in a small product away from the zeros of a copied triangle.
    if ((numext::maxi)(rows, cols) <= LeafSize || rows + depth + cols < EIGEN_GEMM_TO_COEFFBASED_THRESHOLD) {
      leaf(dst, lhs, rhs, alpha, 0, rows, depth, cols);
      return;
    }
    const Index size = IsUpper ? rows : cols;
    square(dst, lhs, rhs, alpha, 0, size);
    if ((numext::maxi)(rows, cols) > size) offDiagonal(dst, lhs, rhs, alpha, 0, size, rows, depth, cols);
  }

  // The products in offDiagonal() need direct access to their destination.
  template <typename Dst, typename Lhs, typename Rhs, std::enable_if_t<!has_direct_access<Dst>::value, bool> = true>
  static void run(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    using Plain = typename gemm_product_workspace<Dst>::type;
    Plain tmp = Plain::Zero(dst.rows(), dst.cols());
    run(tmp, lhs, rhs, alpha);
    dst.matrix().template triangularView<UpLo>() += tmp;
  }

  // run() for small factors. Neither they nor dst need direct access.
  template <typename Dst, typename Lhs, typename Rhs>
  static void runCoeffBased(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    leaf(dst, lhs, rhs, alpha, 0, lhs.rows(), lhs.cols(), rhs.cols());
  }

 private:
  // The diagonal block [begin, begin + size)^2, to which only the same diagonal block of each factor contributes.
  template <typename Dst, typename Lhs, typename Rhs>
  static void square(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha, Index begin, Index size) {
    const Index end = begin + size;
    if (size <= LeafSize) {
      leaf(dst, lhs, rhs, alpha, begin, end, end, end);
      return;
    }
    const Index half = numext::div_ceil(size, 2 * LeafSize) * LeafSize;
    square(dst, lhs, rhs, alpha, begin, half);
    offDiagonal(dst, lhs, rhs, alpha, begin, half, end, end, end);
    square(dst, lhs, rhs, alpha, begin + half, size - half);
  }

  // The off-diagonal block of the split of [begin, rows) x [begin, depth) x [begin, cols) after size indices.
  template <typename Dst, typename Lhs, typename Rhs>
  static void offDiagonal(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha, Index begin, Index size,
                          Index rows, Index depth, Index cols) {
    const Index mid = begin + size;
    EIGEN_IF_CONSTEXPR (IsUpper) {
      auto block = dst.matrix().block(begin, mid, size, cols - mid);
      addProduct(block, lhsView(lhs.block(begin, begin, size, size)),
                 alpha * rhs.block(begin, mid, size, cols - mid).template conjugateIf<ConjRhs>());
      if (depth > mid)
        addProduct(block, alpha * lhs.block(begin, mid, size, depth - mid).template conjugateIf<ConjLhs>(),
                   rhsView(rhs.block(mid, mid, depth - mid, cols - mid)));
    } else {
      auto block = dst.matrix().block(mid, begin, rows - mid, size);
      addProduct(block, alpha * lhs.block(mid, begin, rows - mid, size).template conjugateIf<ConjLhs>(),
                 rhsView(rhs.block(begin, begin, size, size)));
      if (depth > mid)
        addProduct(block, lhsView(lhs.block(mid, mid, rows - mid, depth - mid)),
                   alpha * rhs.block(mid, begin, depth - mid, size).template conjugateIf<ConjRhs>());
    }
  }

  template <typename Block>
  static auto lhsView(const Block& block) {
    return block.template conjugateIf<ConjLhs>().template triangularView<(UpLo | LhsDiag)>();
  }
  template <typename Block>
  static auto rhsView(const Block& block) {
    return block.template conjugateIf<ConjRhs>().template triangularView<(UpLo | RhsDiag)>();
  }

  // A triangular block as a dense matrix, in the storage order that lets GEMM skip packing for a destination like Dst.
  template <typename Dst>
  using SmallTriangle = Matrix<Scalar, Dynamic, Dynamic, Dst::IsRowMajor ? RowMajor : ColMajor, SmallTriangleCapacity,
                               SmallTriangleCapacity>;
  template <typename View>
  static bool isSmall(const View& view) {
    return view.rows() <= SmallTriangleSize && view.cols() <= SmallTriangleSize;
  }

  template <typename Dst, typename MatrixType, unsigned int Mode, typename Rhs>
  static void addProduct(Dst& dst, const TriangularView<MatrixType, Mode>& lhs, const Rhs& rhs) {
    if (isSmall(lhs))
      dst.noalias() += SmallTriangle<Dst>(lhs) * rhs;
    else
      dst.noalias() += lhs * rhs;
  }
  template <typename Dst, typename Lhs, typename MatrixType, unsigned int Mode>
  static void addProduct(Dst& dst, const Lhs& lhs, const TriangularView<MatrixType, Mode>& rhs) {
    if (isSmall(rhs))
      dst.noalias() += lhs * SmallTriangle<Dst>(rhs);
    else
      dst.noalias() += lhs * rhs;
  }

  // dst(i, j) += alpha * sum_k A(i, k) B(k, j) over the k between i and j.
  template <typename Dst, typename Lhs, typename Rhs>
  static void leaf(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha, Index begin, Index rows, Index depth,
                   Index cols) {
    // Offsets of the first and past-the-end k that drop an implicit diagonal from the sum.
    constexpr Index skipFirst = (IsUpper ? LhsDiag : RhsDiag) != 0;
    constexpr Index skipLast = (IsUpper ? RhsDiag : LhsDiag) != 0;
    const conj_if<ConjLhs> conjLhs;
    const conj_if<ConjRhs> conjRhs;
    const evaluator<Lhs> a(lhs);
    const evaluator<Rhs> b(rhs);
    for (Index j = begin; j < cols; ++j) {
      const Index iEnd = IsUpper ? (numext::mini)(j + 1, rows) : rows;
      for (Index i = IsUpper ? begin : j; i < iEnd; ++i) {
        const Index first = IsUpper ? i : j, last = IsUpper ? j : i;
        const Index kEnd = (numext::mini)(last + 1 - skipLast, depth);
        Scalar sum(0);
        for (Index k = first + skipFirst; k < kEnd; ++k) sum += conjLhs(a.coeff(i, k)) * conjRhs(b.coeff(k, j));
        EIGEN_IF_CONSTEXPR (LhsDiag == UnitDiag) {
          if (i < depth && (i != j || RhsDiag == 0)) sum += conjRhs(b.coeff(i, j));
        }
        EIGEN_IF_CONSTEXPR (RhsDiag == UnitDiag) {
          if (j < depth && (i != j || LhsDiag == 0)) sum += conjLhs(a.coeff(i, j));
        }
        EIGEN_IF_CONSTEXPR (LhsDiag == UnitDiag && RhsDiag == UnitDiag) {
          if (i < depth && i == j) sum += Scalar(1);
        }
        dst.coeffRef(i, j) += Scalar(alpha * sum);
      }
    }
  }
};

// Whether to evaluate all of Xpr, not only the triangle that a view of it with this Mode owns: a dense product, unless
// triangular_product_to_triangular_selector computes that triangle. The general assignment of a product to a triangular
// view does not support every operand, and it sums half and bfloat16 in their own precision, where GEMM sums in float.
template <typename Xpr, unsigned int Mode>
struct evaluate_product_whole : std::false_type {};
template <typename Lhs, typename Rhs, unsigned int Mode>
struct evaluate_product_whole<Product<Lhs, Rhs, DefaultProduct>, Mode>
    : bool_constant<triangular_product_side<Lhs, Rhs>::value != Mode> {};

/** \internal
 * A triangular view as triangular_triangular_product reads it: a matrix with direct access, whether to conjugate it,
 * and a scalar factor. The view is copied, with the scalar factor applied, if
 *  - the nested expression has no direct access with a unit inner stride,
 *  - the diagonal is implicit, so that the factor does not scale the whole view,
 *  - the factor does not commute with the coefficients, or
 *  - ApplyFactor is set.
 */
template <typename View, bool ApplyFactor>
struct triangular_product_factor {
  using Scalar = typename View::Scalar;
  using Nested = typename View::NestedExpression;
  using Traits = blas_traits<Nested>;
  static constexpr unsigned int Diag = unsigned(View::Mode) & unsigned(UnitDiag | ZeroDiag);
  static constexpr bool Copy =
      !bool(Traits::HasUsableDirectAccess) ||
      (bool(Traits::HasScalarFactor) &&
       (Diag == UnitDiag || ApplyFactor || !functor_is_commutative<scalar_product_op<Scalar, Scalar>>::value));
  static constexpr bool IsScaled = bool(Traits::HasScalarFactor) && !Copy;
  static constexpr bool Conjugate = bool(Traits::NeedToConjugate) && !Copy;
  using MatrixType = std::conditional_t<Copy, const typename Nested::PlainObject,
                                        add_const_on_value_type_t<typename Traits::DirectLinearAccessType>>;

  // A zero factor annihilates the stored coefficients without reading them.
  static bool isZero(const View& view) {
    return Diag != UnitDiag && Traits::hasZeroScalarFactor(view.nestedExpression());
  }
  static Scalar scale(const View& view) {
    return IsScaled ? Scalar(Traits::extractScalarFactor(view.nestedExpression())) : Scalar(1);
  }
  static MatrixType matrix(const View& view) {
    return matrix(view, bool_constant<Copy>(), evaluate_product_whole<Nested, View::Mode>());
  }

 private:
  static MatrixType matrix(const View& view, std::false_type, std::false_type) {
    return Traits::extract(view.nestedExpression());
  }
  static MatrixType matrix(const View& view, std::true_type, std::true_type) {
    return typename Nested::PlainObject(view.nestedExpression());
  }
  static MatrixType matrix(const View& view, std::true_type, std::false_type) {
    // The coefficients that view does not own need not be readable.
    constexpr unsigned int Stored = (unsigned(View::Mode) & unsigned(Upper | Lower)) | (Diag != 0 ? ZeroDiag : 0);
    typename Nested::PlainObject copy(view.rows(), view.cols());
    auto stored = copy.template triangularView<Stored>();
    if (Traits::hasZeroScalarFactor(view.nestedExpression()))
      stored.setZero();
    else
      stored = view.nestedExpression();
    return copy;
  }
};

template <typename Lhs, typename Rhs>
struct triangular_triangular_product_impl
    : generic_product_impl_base<Lhs, Rhs, triangular_triangular_product_impl<Lhs, Rhs>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  using LhsFactor = triangular_product_factor<Lhs, false>;
  // A * (t * B) as t * (A * B) could overflow in A * B, and (s * A) * (t * B) as (s * t) * (A * B) in s * t.
  using RhsFactor = triangular_product_factor<Rhs, true>;
  static constexpr unsigned int UpLo = triangular_product_side<Lhs, Rhs>::value;
  using Kernel = triangular_triangular_product<Scalar, UpLo, LhsFactor::Diag, LhsFactor::Conjugate, RhsFactor::Diag,
                                               RhsFactor::Conjugate>;

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    if (is_identically_zero(alpha) || LhsFactor::isZero(lhs) || RhsFactor::isZero(rhs)) return;
    typename RhsFactor::MatrixType b = RhsFactor::matrix(rhs);
    if (runSmallScaled(dst, lhs, b, alpha, bool_constant<LhsFactor::IsScaled>())) return;
    typename LhsFactor::MatrixType a = LhsFactor::matrix(lhs);
    Kernel::run(dst, a, b, Scalar(alpha * LhsFactor::scale(lhs)));
  }

 private:
  // Like the other products, a small one applies the scalar factor of lhs to its coefficients, not to the sums.
  template <typename Dest, typename RhsMatrix>
  static bool runSmallScaled(Dest& dst, const Lhs& lhs, const RhsMatrix& b, const Scalar& alpha, std::true_type) {
    if (lhs.rows() + b.rows() + b.cols() >= EIGEN_GEMM_TO_COEFFBASED_THRESHOLD) return false;
    triangular_triangular_product<Scalar, UpLo, LhsFactor::Diag, false, RhsFactor::Diag,
                                  RhsFactor::Conjugate>::runCoeffBased(dst, lhs.nestedExpression(), b, alpha);
    return true;
  }
  template <typename Dest, typename RhsMatrix>
  static bool runSmallScaled(Dest&, const Lhs&, const RhsMatrix&, const Scalar&, std::false_type) {
    return false;
  }
};

// The kernel above is host-only. Device code evaluates the product as for two views of different parts.
#ifdef EIGEN_GPU_COMPILE_PHASE
static constexpr bool kHasTriangularTriangularKernel = false;
#else
static constexpr bool kHasTriangularTriangularKernel = true;
#endif

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, TriangularShape, TriangularShape, ProductTag>
    : std::conditional_t<kHasTriangularTriangularKernel && triangular_product_side<Lhs, Rhs>::value != 0,
                         triangular_triangular_product_impl<Lhs, Rhs>,
                         structured_view_product_impl<Lhs, Rhs, TriangularShape, TriangularShape, ProductTag, true>> {};

}  // end namespace internal

// The part of mat that prod fills becomes alpha * prod, plus its previous value if beta is set. The factors may refer
// to mat, as in T = T * U.
template <typename MatrixType, typename ProductType>
struct triangular_product_to_triangular_selector {
  static void run(MatrixType& mat, const ProductType& prod, const typename MatrixType::Scalar& alpha, bool beta) {
    using Scalar = typename ProductType::Scalar;
    // Scalar factors are applied to the operands, as in a general product assigned to a square triangle.
    using LhsFactor = internal::triangular_product_factor<typename ProductType::Lhs, true>;
    using RhsFactor = internal::triangular_product_factor<typename ProductType::Rhs, true>;
    using LhsMatrix = typename LhsFactor::MatrixType;
    using RhsMatrix = typename RhsFactor::MatrixType;
    constexpr unsigned int UpLo =
        internal::triangular_product_side<typename ProductType::Lhs, typename ProductType::Rhs>::value;
    using Kernel = internal::triangular_triangular_product<Scalar, UpLo, LhsFactor::Diag, LhsFactor::Conjugate,
                                                           RhsFactor::Diag, RhsFactor::Conjugate>;

    auto triangle = mat.template triangularView<UpLo>();
    if (LhsFactor::isZero(prod.lhs()) || RhsFactor::isZero(prod.rhs())) {
      if (!beta) triangle.setZero();
      return;
    }
    // A factor without direct access is evaluated here, before mat is written.
    LhsMatrix a = LhsFactor::matrix(prod.lhs());
    RhsMatrix b = RhsFactor::matrix(prod.rhs());
    if (internal::storage_may_overlap<MatrixType, internal::remove_all_t<LhsMatrix>>::run(mat, a) ||
        internal::storage_may_overlap<MatrixType, internal::remove_all_t<RhsMatrix>>::run(mat, b)) {
      using PlainObject = typename ProductType::PlainObject;
      PlainObject tmp = PlainObject::Zero(mat.rows(), mat.cols());
      Kernel::run(tmp, a, b, alpha);
      if (beta)
        triangle += tmp;
      else
        triangle = tmp;
      return;
    }
    if (!beta) triangle.setZero();
    Kernel::run(mat, a, b, alpha);
  }
};

}  // end namespace Eigen

#endif  // EIGEN_TRIANGULAR_MATRIX_TRIANGULAR_H
