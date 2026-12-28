// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SELFADJOINTRANK2UPDATE_H
#define EIGEN_SELFADJOINTRANK2UPDATE_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

/* Optimized selfadjoint matrix += alpha * uv' + conj(alpha)*vu'
 * It corresponds to the Level2 syr2 BLAS routine
 */

template <typename Scalar, typename Index, int UpLo>
struct selfadjoint_rank2_update_selector;

template <typename Scalar, typename Index>
struct selfadjoint_rank2_update_selector<Scalar, Index, Lower> {
  EIGEN_DEVICE_FUNC static void run(Index size, Scalar* mat, Index stride, const Scalar* u, const Scalar* v,
                                    const Scalar& alpha) {
    using Packet = typename packet_traits<Scalar>::type;
    const Index PacketSize = unpacket_traits<Packet>::size;
    const Scalar cAlpha = numext::conj(alpha);

    // Process 2 columns at a time to share u/v loads and reduce loop overhead.
    Index j = 0;
    for (; j + 1 < size; j += 2) {
      // Scale factors: col[j:] += s0u * v[j:] + s0v * u[j:]
      Scalar s0u = cAlpha * numext::conj(u[j]);
      Scalar s0v = alpha * numext::conj(v[j]);
      Scalar s1u = cAlpha * numext::conj(u[j + 1]);
      Scalar s1v = alpha * numext::conj(v[j + 1]);

      Packet ps0u = pset1_computed<Packet>(s0u);
      Packet ps0v = pset1_computed<Packet>(s0v);
      Packet ps1u = pset1_computed<Packet>(s1u);
      Packet ps1v = pset1_computed<Packet>(s1v);

      Scalar* EIGEN_RESTRICT col0 = mat + stride * j + j;
      Scalar* EIGEN_RESTRICT col1 = mat + stride * (j + 1) + (j + 1);

      // Diagonal and cross-diagonal scalar elements
      col0[0] += s0u * v[j] + s0v * u[j];
      col0[1] += s0u * v[j + 1] + s0v * u[j + 1];
      col1[0] += s1u * v[j + 1] + s1v * u[j + 1];

      // Shared vectorized loop for rows j+2..size-1
      Index len = size - j - 2;
      const Scalar* EIGEN_RESTRICT up = u + j + 2;
      const Scalar* EIGEN_RESTRICT vp = v + j + 2;
      Scalar* EIGEN_RESTRICT d0 = col0 + 2;
      Scalar* EIGEN_RESTRICT d1 = col1 + 1;

      Index k = 0;
      Index vectorizedEnd = (len / PacketSize) * PacketSize;
      for (; k < vectorizedEnd; k += PacketSize) {
        Packet ui = ploadu<Packet>(up + k);
        Packet vi = ploadu<Packet>(vp + k);
        Packet m0 = ploadu<Packet>(d0 + k);
        m0 = pmadd(vi, ps0u, m0);
        m0 = pmadd(ui, ps0v, m0);
        pstoreu(d0 + k, m0);
        Packet m1 = ploadu<Packet>(d1 + k);
        m1 = pmadd(vi, ps1u, m1);
        m1 = pmadd(ui, ps1v, m1);
        pstoreu(d1 + k, m1);
      }
      for (; k < len; ++k) {
        d0[k] += s0u * vp[k] + s0v * up[k];
        d1[k] += s1u * vp[k] + s1v * up[k];
      }
    }

    // Handle last column if size is odd
    if (j < size) {
      Scalar su = cAlpha * numext::conj(u[j]);
      Scalar sv = alpha * numext::conj(v[j]);
      Packet psu = pset1_computed<Packet>(su);
      Packet psv = pset1_computed<Packet>(sv);

      Scalar* EIGEN_RESTRICT dst = mat + stride * j + j;
      const Scalar* EIGEN_RESTRICT up = u + j;
      const Scalar* EIGEN_RESTRICT vp = v + j;
      Index len = size - j;

      Index k = 0;
      Index vectorizedEnd = (len / PacketSize) * PacketSize;
      for (; k < vectorizedEnd; k += PacketSize) {
        Packet ui = ploadu<Packet>(up + k);
        Packet vi = ploadu<Packet>(vp + k);
        Packet di = ploadu<Packet>(dst + k);
        di = pmadd(vi, psu, di);
        di = pmadd(ui, psv, di);
        pstoreu(dst + k, di);
      }
      for (; k < len; ++k) {
        dst[k] += su * vp[k] + sv * up[k];
      }
    }
  }
};

template <typename Scalar, typename Index>
struct selfadjoint_rank2_update_selector<Scalar, Index, Upper> {
  EIGEN_DEVICE_FUNC static void run(Index size, Scalar* mat, Index stride, const Scalar* u, const Scalar* v,
                                    const Scalar& alpha) {
    using Packet = typename packet_traits<Scalar>::type;
    const Index PacketSize = unpacket_traits<Packet>::size;
    const Scalar cAlpha = numext::conj(alpha);

    // Process 2 columns at a time to share u/v loads and reduce loop overhead.
    Index j = 0;
    for (; j + 1 < size; j += 2) {
      Scalar s0u = cAlpha * numext::conj(u[j]);
      Scalar s0v = alpha * numext::conj(v[j]);
      Scalar s1u = cAlpha * numext::conj(u[j + 1]);
      Scalar s1v = alpha * numext::conj(v[j + 1]);

      Packet ps0u = pset1_computed<Packet>(s0u);
      Packet ps0v = pset1_computed<Packet>(s0v);
      Packet ps1u = pset1_computed<Packet>(s1u);
      Packet ps1v = pset1_computed<Packet>(s1v);

      Scalar* EIGEN_RESTRICT col0 = mat + stride * j;
      Scalar* EIGEN_RESTRICT col1 = mat + stride * (j + 1);

      // Shared vectorized loop for rows 0..j-1
      Index len = j;
      Index k = 0;
      Index vectorizedEnd = (len / PacketSize) * PacketSize;
      for (; k < vectorizedEnd; k += PacketSize) {
        Packet ui = ploadu<Packet>(u + k);
        Packet vi = ploadu<Packet>(v + k);
        Packet m0 = ploadu<Packet>(col0 + k);
        m0 = pmadd(vi, ps0u, m0);
        m0 = pmadd(ui, ps0v, m0);
        pstoreu(col0 + k, m0);
        Packet m1 = ploadu<Packet>(col1 + k);
        m1 = pmadd(vi, ps1u, m1);
        m1 = pmadd(ui, ps1v, m1);
        pstoreu(col1 + k, m1);
      }
      for (; k < len; ++k) {
        col0[k] += s0u * v[k] + s0v * u[k];
        col1[k] += s1u * v[k] + s1v * u[k];
      }

      // Diagonal and cross-diagonal scalar elements
      col0[j] += s0u * v[j] + s0v * u[j];
      col1[j] += s1u * v[j] + s1v * u[j];
      col1[j + 1] += s1u * v[j + 1] + s1v * u[j + 1];
    }

    // Handle last column if size is odd
    if (j < size) {
      Scalar su = cAlpha * numext::conj(u[j]);
      Scalar sv = alpha * numext::conj(v[j]);
      Packet psu = pset1_computed<Packet>(su);
      Packet psv = pset1_computed<Packet>(sv);

      Scalar* EIGEN_RESTRICT dst = mat + stride * j;
      Index len = j + 1;

      Index k = 0;
      Index vectorizedEnd = (len / PacketSize) * PacketSize;
      for (; k < vectorizedEnd; k += PacketSize) {
        Packet ui = ploadu<Packet>(u + k);
        Packet vi = ploadu<Packet>(v + k);
        Packet di = ploadu<Packet>(dst + k);
        di = pmadd(vi, psu, di);
        di = pmadd(ui, psv, di);
        pstoreu(dst + k, di);
      }
      for (; k < len; ++k) {
        dst[k] += su * v[k] + sv * u[k];
      }
    }
  }
};

// Whether the coefficients of x, a vector at compile time or at run time only, are contiguous. In the second case x is
// one inner vector, or a sequence of inner vectors of one coefficient, which are an outer stride apart.
template <typename Xpr>
EIGEN_DEVICE_FUNC constexpr bool has_contiguous_vector_access(const Xpr& x) {
  return Xpr::InnerStrideAtCompileTime == 1 &&
         (Xpr::IsVectorAtCompileTime || x.outerSize() == 1 || x.outerStride() == 1);
}

// Storage for a contiguous copy of such a vector. Its length is at most max(MaxRows, MaxCols), not MaxRows * MaxCols.
template <typename Xpr>
using vector_copy_buffer = plain_copy_buffer<
    Matrix<typename Xpr::Scalar, max_size_prefer_dynamic(Xpr::MaxRowsAtCompileTime, Xpr::MaxColsAtCompileTime), 1>>;

}  // end namespace internal

template <typename MatrixType, unsigned int UpLo>
template <typename DerivedU, typename DerivedV>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE SelfAdjointView<MatrixType, UpLo>& SelfAdjointView<MatrixType, UpLo>::rankUpdate(
    const MatrixBase<DerivedU>& u, const MatrixBase<DerivedV>& v, const Scalar& alpha) {
  EIGEN_INTERNAL_ASSERT_VECTOR(u);
  EIGEN_INTERNAL_ASSERT_VECTOR(v);
  EIGEN_INTERNAL_ASSERT_SIZE_MATCHES_ROWS(u, *this);
  EIGEN_INTERNAL_ASSERT_SIZE_MATCHES_ROWS(v, *this);
  if (internal::is_identically_zero(alpha)) return *this;
  using UBlasTraits = internal::blas_traits<DerivedU>;
  using VBlasTraits = internal::blas_traits<DerivedV>;
  const Scalar uFactor = UBlasTraits::extractScalarFactor(u.derived());
  const Scalar vFactor = VBlasTraits::extractScalarFactor(v.derived());
  if (UBlasTraits::hasZeroScalarFactor(u.derived()) || VBlasTraits::hasZeroScalarFactor(v.derived())) return *this;

  // The rank-2 kernel below reorders scalar products.
  constexpr bool Commutative = internal::blas_product_is_commutative<Scalar, Scalar>::value;
  EIGEN_IF_CONSTEXPR (!Commutative) {
    nestedExpression().template triangularView<UpLo>() += typename internal::gemm_product_workspace<MatrixType>::type(
        alpha * u.reshaped() * v.reshaped().adjoint() + numext::conj(alpha) * v.reshaped() * u.reshaped().adjoint());
    return *this;
  }

  // The rank-2 kernel below addresses the matrix with a unit inner stride.
  if (MatrixType::InnerStrideAtCompileTime != 1 && nestedExpression().innerStride() != 1) {
    nestedExpression().template triangularView<UpLo>() += typename internal::gemm_product_workspace<MatrixType>::type(
        alpha * u * v.adjoint() + numext::conj(alpha) * v * u.adjoint());
    return *this;
  }
  Scalar actualAlpha = alpha * uFactor * numext::conj(vFactor);
  using ActualUType = typename UBlasTraits::DirectLinearAccessType;
  using ActualUType_ = internal::remove_all_t<ActualUType>;
  internal::add_const_on_value_type_t<ActualUType> actualU = UBlasTraits::extract(u.derived());

  using ActualVType = typename VBlasTraits::DirectLinearAccessType;
  using ActualVType_ = internal::remove_all_t<ActualVType>;
  internal::add_const_on_value_type_t<ActualVType> actualV = VBlasTraits::extract(v.derived());

  // If MatrixType is row major, then we use the routine for lower triangular in the upper triangular case and
  // vice versa, and take the complex conjugate of all coefficients and vector entries.
  enum {
    IsRowMajor = (internal::traits<MatrixType>::Flags & RowMajorBit) ? 1 : 0,
    // Only need to conjugate if complex and the condition triggers
    NeedConjU = (int(IsRowMajor) ^ int(UBlasTraits::NeedToConjugate)) && NumTraits<Scalar>::IsComplex,
    NeedConjV = (int(IsRowMajor) ^ int(VBlasTraits::NeedToConjugate)) && NumTraits<Scalar>::IsComplex,
    MayCopyU = NeedConjU || !ActualUType_::IsVectorAtCompileTime || ActualUType_::InnerStrideAtCompileTime != 1,
    MayCopyV = NeedConjV || !ActualVType_::IsVectorAtCompileTime || ActualVType_::InnerStrideAtCompileTime != 1
  };

  EIGEN_IF_CONSTEXPR (IsRowMajor) {
    actualAlpha = numext::conj(actualAlpha);
  }

  const Index size = u.size();

  // Copy u to a contiguous buffer if it is not contiguous or needs conjugation.
  const bool copyU = MayCopyU && (NeedConjU || !internal::has_contiguous_vector_access(actualU));
  std::conditional_t<MayCopyU, internal::vector_copy_buffer<ActualUType_>,
                     internal::gemv_static_vector_if<Scalar, Dynamic, Dynamic, false>>
      static_u;
  ei_declare_aligned_stack_constructed_variable_if(copyU, Scalar, uBuffer, size, static_u.data());
  const Scalar* uPtr = copyU ? uBuffer : actualU.data();
  EIGEN_IF_CONSTEXPR (NeedConjU) {
    Map<typename ActualUType_::PlainObject>(uBuffer, actualU.rows(), actualU.cols()) = actualU.conjugate();
  } else if (copyU) {
    Map<typename ActualUType_::PlainObject>(uBuffer, actualU.rows(), actualU.cols()) = actualU;
  }

  // Copy v to a contiguous buffer if it is not contiguous or needs conjugation.
  const bool copyV = MayCopyV && (NeedConjV || !internal::has_contiguous_vector_access(actualV));
  std::conditional_t<MayCopyV, internal::vector_copy_buffer<ActualVType_>,
                     internal::gemv_static_vector_if<Scalar, Dynamic, Dynamic, false>>
      static_v;
  ei_declare_aligned_stack_constructed_variable_if(copyV, Scalar, vBuffer, size, static_v.data());
  const Scalar* vPtr = copyV ? vBuffer : actualV.data();
  EIGEN_IF_CONSTEXPR (NeedConjV) {
    Map<typename ActualVType_::PlainObject>(vBuffer, actualV.rows(), actualV.cols()) = actualV.conjugate();
  } else if (copyV) {
    Map<typename ActualVType_::PlainObject>(vBuffer, actualV.rows(), actualV.cols()) = actualV;
  }

  using Selector =
      internal::selfadjoint_rank2_update_selector<Scalar, Index,
                                                  (IsRowMajor ? int(UpLo == Upper ? Lower : Upper) : UpLo)>;
#if EIGEN_GCC15_FMADDSUB_BUG && defined(__ASSOCIATIVE_MATH__)
  // PR 124802 breaks a complex update only with -fassociative-math, which -ffast-math implies.
  EIGEN_IF_CONSTEXPR (NumTraits<Scalar>::IsComplex)
    internal::gcc15_run_without_slp<Selector>(size, nestedExpression().data(), nestedExpression().outerStride(), uPtr,
                                              vPtr, actualAlpha);
  else
#endif
    Selector::run(size, nestedExpression().data(), nestedExpression().outerStride(), uPtr, vPtr, actualAlpha);

  return *this;
}

}  // end namespace Eigen

#endif  // EIGEN_SELFADJOINTRANK2UPDATE_H
