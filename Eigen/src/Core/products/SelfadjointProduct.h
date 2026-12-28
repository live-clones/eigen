// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SELFADJOINT_PRODUCT_H
#define EIGEN_SELFADJOINT_PRODUCT_H

/**********************************************************************
 * This file implements a self adjoint product: C += A A^T updating only
 * half of the selfadjoint matrix C.
 * It corresponds to the level 3 SYRK and level 2 SYR Blas routines.
 **********************************************************************/

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {
// By value where a copy is trivial, so that the kernel does not read alpha again after each write to the matrix.
template <typename Scalar>
using selfadjoint_rank1_alpha_t = std::conditional_t<std::is_trivially_copyable<Scalar>::value, Scalar, const Scalar&>;
}  // namespace internal

template <typename Scalar, typename Index, int UpLo, bool ConjLhs, bool ConjRhs>
struct selfadjoint_rank1_update<Scalar, Index, ColMajor, UpLo, ConjLhs, ConjRhs> {
  EIGEN_GCC15_NO_SLP static void run(Index size, Scalar* mat, Index stride, const Scalar* vecX, const Scalar* vecY,
                                     internal::selfadjoint_rank1_alpha_t<Scalar> alpha) {
    using Packet = typename internal::packet_traits<Scalar>::type;
    const Index PacketSize = internal::unpacket_traits<Packet>::size;

    internal::conj_if<ConjRhs> cjy;
    internal::conj_if<ConjLhs> cjx;
    internal::conj_helper<Packet, Packet, ConjLhs, false> pcj;

    // Process 2 columns at a time to share vecX loads and reduce loop overhead.
    Index j = 0;
    for (; j + 1 < size; j += 2) {
      Scalar s0 = alpha * cjy(vecY[j]);
      Scalar s1 = alpha * cjy(vecY[j + 1]);
      Packet ps0 = internal::pset1_computed<Packet>(s0);
      Packet ps1 = internal::pset1_computed<Packet>(s1);

      EIGEN_IF_CONSTEXPR (UpLo == Lower) {
        Scalar* EIGEN_RESTRICT col0 = mat + stride * j + j;
        Scalar* EIGEN_RESTRICT col1 = mat + stride * (j + 1) + (j + 1);

        // Diagonal and cross-diagonal scalar elements
        col0[0] += s0 * cjx(vecX[j]);
        col0[1] += s0 * cjx(vecX[j + 1]);
        col1[0] += s1 * cjx(vecX[j + 1]);

        // Shared vectorized loop for rows j+2..size-1
        Index len = size - j - 2;
        const Scalar* EIGEN_RESTRICT xp = vecX + j + 2;
        Scalar* EIGEN_RESTRICT d0 = col0 + 2;
        Scalar* EIGEN_RESTRICT d1 = col1 + 1;

        Index k = 0;
        Index vectorizedEnd = (len / PacketSize) * PacketSize;
        for (; k < vectorizedEnd; k += PacketSize) {
          Packet xi = internal::ploadu<Packet>(xp + k);
          Packet m0 = internal::ploadu<Packet>(d0 + k);
          m0 = pcj.pmadd(xi, ps0, m0);
          internal::pstoreu(d0 + k, m0);
          Packet m1 = internal::ploadu<Packet>(d1 + k);
          m1 = pcj.pmadd(xi, ps1, m1);
          internal::pstoreu(d1 + k, m1);
        }
        for (; k < len; ++k) {
          Scalar cx = cjx(xp[k]);
          d0[k] += s0 * cx;
          d1[k] += s1 * cx;
        }
      } else {
        // UpLo == Upper
        Scalar* EIGEN_RESTRICT col0 = mat + stride * j;
        Scalar* EIGEN_RESTRICT col1 = mat + stride * (j + 1);

        // Shared vectorized loop for rows 0..j-1
        const Scalar* EIGEN_RESTRICT xp = vecX;
        Index len = j;
        Index k = 0;
        Index vectorizedEnd = (len / PacketSize) * PacketSize;
        for (; k < vectorizedEnd; k += PacketSize) {
          Packet xi = internal::ploadu<Packet>(xp + k);
          Packet m0 = internal::ploadu<Packet>(col0 + k);
          Packet m1 = internal::ploadu<Packet>(col1 + k);
          m0 = pcj.pmadd(xi, ps0, m0);
          m1 = pcj.pmadd(xi, ps1, m1);
          internal::pstoreu(col0 + k, m0);
          internal::pstoreu(col1 + k, m1);
        }
        for (; k < len; ++k) {
          Scalar cx = cjx(xp[k]);
          col0[k] += s0 * cx;
          col1[k] += s1 * cx;
        }

        // Diagonal and cross-diagonal scalar elements
        col0[j] += s0 * cjx(vecX[j]);
        col1[j] += s1 * cjx(vecX[j]);
        col1[j + 1] += s1 * cjx(vecX[j + 1]);
      }
    }

    // Handle last column if size is odd
    if (j < size) {
      Scalar s = alpha * cjy(vecY[j]);
      Packet ps = internal::pset1_computed<Packet>(s);
      Index start = UpLo == Lower ? j : 0;
      Index len = UpLo == Lower ? size - j : j + 1;
      Scalar* EIGEN_RESTRICT dst = mat + stride * j + start;
      const Scalar* EIGEN_RESTRICT xp = vecX + start;

      Index k = 0;
      Index vectorizedEnd = (len / PacketSize) * PacketSize;
      for (; k < vectorizedEnd; k += PacketSize) {
        Packet xi = internal::ploadu<Packet>(xp + k);
        Packet di = internal::ploadu<Packet>(dst + k);
        di = pcj.pmadd(xi, ps, di);
        internal::pstoreu(dst + k, di);
      }
      for (; k < len; ++k) {
        dst[k] += s * cjx(xp[k]);
      }
    }
  }
};

template <typename Scalar, typename Index, int UpLo, bool ConjLhs, bool ConjRhs>
struct selfadjoint_rank1_update<Scalar, Index, RowMajor, UpLo, ConjLhs, ConjRhs> {
  static void run(Index size, Scalar* mat, Index stride, const Scalar* vecX, const Scalar* vecY,
                  internal::selfadjoint_rank1_alpha_t<Scalar> alpha) {
    selfadjoint_rank1_update<Scalar, Index, ColMajor, UpLo == Lower ? Upper : Lower, ConjRhs, ConjLhs>::run(
        size, mat, stride, vecY, vecX, alpha);
  }
};

template <typename MatrixType, typename OtherType, int UpLo, bool OtherIsVector = OtherType::IsVectorAtCompileTime>
struct selfadjoint_product_selector;

#ifdef EIGEN_GPU_COMPILE_PHASE
// Device code cannot run the kernels of the host. It adds alpha * other * other^* to the triangle one coefficient at a
// time.
template <typename MatrixType, typename OtherType, int UpLo, bool OtherIsVector>
struct selfadjoint_product_selector {
  static EIGEN_DEVICE_FUNC void run(MatrixType& mat, const OtherType& other, const typename MatrixType::Scalar& alpha) {
    using Scalar = typename MatrixType::Scalar;
    if (internal::is_identically_zero(alpha) || internal::blas_traits<OtherType>::hasZeroScalarFactor(other)) return;
    // A row vector u updates a 1x1 matrix by u u^*, and a larger matrix as the column u^T.
    const bool transposed = OtherType::RowsAtCompileTime == 1 && mat.rows() != 1;
    const Index size = mat.cols();
    const Index depth = transposed ? 1 : other.cols();
    eigen_assert((transposed ? other.cols() : other.rows()) == size);
    if (depth == 0) return;  // alpha * 0 is NaN for an infinite alpha.
    const internal::evaluator<OtherType> u(other);
    for (Index j = 0; j < size; ++j) {
      const Index end = (UpLo & Lower) ? size : j + 1;
      for (Index i = (UpLo & Lower) ? j : 0; i < end; ++i) {
        Scalar sum(0);
        // No compound assignment: in device code, MSVC rejects it for std::complex. See arch/GPU/Complex.h.
        for (Index k = 0; k < depth; ++k)
          sum = sum + (transposed ? u.coeff(k, i) * numext::conj(u.coeff(k, j))
                                  : u.coeff(i, k) * numext::conj(u.coeff(j, k)));
        mat.coeffRef(i, j) = mat.coeff(i, j) + alpha * sum;
      }
    }
  }
};
#else
template <typename MatrixType, typename OtherType, int UpLo>
struct selfadjoint_product_selector<MatrixType, OtherType, UpLo, true> {
  static void run(MatrixType& mat, const OtherType& other, const typename MatrixType::Scalar& alpha) {
    using Scalar = typename MatrixType::Scalar;
    if (internal::is_identically_zero(alpha)) return;
    using OtherBlasTraits = internal::blas_traits<OtherType>;
    // (s w) (s w)^* = s conj(s) w w^*
    const Scalar otherFactor = OtherBlasTraits::extractScalarFactor(other.derived());
    if (OtherBlasTraits::hasZeroScalarFactor(other.derived())) return;
    // One coefficient x. |x|^2 or |otherFactor|^2 alone can overflow or underflow where alpha |x|^2 does not.
    if (mat.rows() == 1 && other.size() == 1) {
      const Scalar x = other.coeff(0, 0);
      mat.coeffRef(0, 0) += (alpha * x) * numext::conj(x);
      return;
    }
    // A row vector u updates a 1x1 matrix by u u^*, and a larger matrix as the column u^T.
    if (OtherType::RowsAtCompileTime == 1 && mat.rows() == 1) {
      mat.coeffRef(0, 0) += alpha * Scalar(other.squaredNorm());
      return;
    }
    eigen_assert(other.size() == mat.rows() && "the size of the vector must match the size of the matrix");
    // The rank-1 kernel below addresses mat with a unit inner stride and reorders scalar products.
    constexpr bool Commutative = internal::blas_product_is_commutative<Scalar, Scalar>::value;
    if (!Commutative || (MatrixType::InnerStrideAtCompileTime != 1 && mat.innerStride() != 1)) {
      const Matrix<Scalar, Dynamic, 1> u = other.reshaped();
      mat.template triangularView<UpLo>() +=
          typename internal::gemm_product_workspace<MatrixType>::type(alpha * u * u.adjoint());
      return;
    }
    Scalar actualAlpha = alpha * otherFactor * numext::conj(otherFactor);
    using ActualOtherType = typename OtherBlasTraits::DirectLinearAccessType;
    using ActualOtherType_ = internal::remove_all_t<ActualOtherType>;
    internal::add_const_on_value_type_t<ActualOtherType> actualOther = OtherBlasTraits::extract(other.derived());

    enum {
      StorageOrder = (internal::traits<MatrixType>::Flags & RowMajorBit) ? RowMajor : ColMajor,
      UseOtherDirectly = ActualOtherType_::InnerStrideAtCompileTime == 1
    };
    internal::gemv_static_vector_if<Scalar, OtherType::SizeAtCompileTime, OtherType::MaxSizeAtCompileTime,
                                    !UseOtherDirectly>
        static_other;

    ei_declare_aligned_stack_constructed_variable(
        Scalar, actualOtherPtr, other.size(),
        (UseOtherDirectly ? const_cast<Scalar*>(actualOther.data()) : static_other.data()));

    EIGEN_IF_CONSTEXPR (!UseOtherDirectly) {
      Map<typename ActualOtherType_::PlainObject>(actualOtherPtr, actualOther.size()) = actualOther;
    }

    selfadjoint_rank1_update<
        Scalar, Index, StorageOrder, UpLo, OtherBlasTraits::NeedToConjugate && NumTraits<Scalar>::IsComplex,
        (!OtherBlasTraits::NeedToConjugate) && NumTraits<Scalar>::IsComplex>::run(other.size(), mat.data(),
                                                                                  mat.outerStride(), actualOtherPtr,
                                                                                  actualOtherPtr, actualAlpha);
  }
};

template <typename MatrixType, typename OtherType, int UpLo>
struct selfadjoint_product_selector<MatrixType, OtherType, UpLo, false> {
  static void run(MatrixType& mat, const OtherType& other, const typename MatrixType::Scalar& alpha) {
    if (internal::is_identically_zero(alpha) || internal::blas_traits<OtherType>::hasZeroScalarFactor(other.derived()))
      return;
    EIGEN_INTERNAL_ASSERT_PRODUCT_SHAPE(mat, other);
    if (mat.cols() == 0 || other.cols() == 0) return;
    // The kernel reorders scalar products.
    constexpr bool Commutative =
        internal::blas_product_is_commutative<typename MatrixType::Scalar, typename MatrixType::Scalar>::value;
    EIGEN_IF_CONSTEXPR (!Commutative) {
      mat.template triangularView<UpLo>() +=
          typename internal::gemm_product_workspace<MatrixType>::type(alpha * other * other.adjoint());
      return;
    }
    run_packed(mat, other, alpha);
  }

 private:
  template <typename Dest, std::enable_if_t<!internal::has_direct_access<Dest>::value, bool> = true>
  static void run_packed(Dest& mat, const OtherType& other, const typename Dest::Scalar& alpha) {
    internal::run_on_plain_triangle_copy<UpLo>(mat, [&](auto& plain) { run_packed(plain, other, alpha); });
  }

  template <typename Dest, std::enable_if_t<internal::has_direct_access<Dest>::value, bool> = true>
  static EIGEN_ALWAYS_INLINE void run_packed(Dest& mat, const OtherType& other, const typename Dest::Scalar& alpha) {
    using Scalar = typename Dest::Scalar;
    using OtherBlasTraits = internal::blas_traits<OtherType>;
    using ActualOtherType = typename OtherBlasTraits::DirectLinearAccessType;
    using ActualOtherType_ = internal::remove_all_t<ActualOtherType>;

    // (s W) (s W)^* = s conj(s) W W^*
    const Scalar otherFactor = OtherBlasTraits::extractScalarFactor(other.derived());
    Scalar actualAlpha = alpha * otherFactor * numext::conj(otherFactor);
    internal::add_const_on_value_type_t<ActualOtherType> actualOther = OtherBlasTraits::extract(other.derived());

    enum {
      IsRowMajor = (internal::traits<Dest>::Flags & RowMajorBit) ? 1 : 0,
      OtherIsRowMajor = ActualOtherType_::Flags & RowMajorBit ? 1 : 0
    };

    Index size = mat.cols();
    Index depth = actualOther.cols();

    using BlockingType =
        internal::gemm_blocking_space<IsRowMajor ? RowMajor : ColMajor, Scalar, Scalar, Dest::MaxColsAtCompileTime,
                                      Dest::MaxColsAtCompileTime, ActualOtherType_::MaxColsAtCompileTime>;

    BlockingType blocking(size, size, depth, 1, false);

    internal::general_matrix_matrix_triangular_product<
        Index, Scalar, OtherIsRowMajor ? RowMajor : ColMajor,
        OtherBlasTraits::NeedToConjugate && NumTraits<Scalar>::IsComplex, Scalar, OtherIsRowMajor ? ColMajor : RowMajor,
        (!OtherBlasTraits::NeedToConjugate) && NumTraits<Scalar>::IsComplex, IsRowMajor ? RowMajor : ColMajor,
        Dest::InnerStrideAtCompileTime, UpLo>::run(size, depth, actualOther.data(), actualOther.outerStride(),
                                                   actualOther.data(), actualOther.outerStride(), mat.data(),
                                                   mat.innerStride(), mat.outerStride(), actualAlpha, blocking);
  }
};

#endif  // EIGEN_GPU_COMPILE_PHASE

// high level API

template <typename MatrixType, unsigned int UpLo>
template <typename DerivedU>
EIGEN_DEVICE_FUNC SelfAdjointView<MatrixType, UpLo>& SelfAdjointView<MatrixType, UpLo>::rankUpdate(
    const MatrixBase<DerivedU>& u, const Scalar& alpha) {
  selfadjoint_product_selector<MatrixType, DerivedU, static_cast<int>(UpLo)>::run(nestedExpression(), u.derived(),
                                                                                  alpha);

  return *this;
}

}  // end namespace Eigen

#endif  // EIGEN_SELFADJOINT_PRODUCT_H
