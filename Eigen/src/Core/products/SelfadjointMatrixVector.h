// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SELFADJOINT_MATRIX_VECTOR_H
#define EIGEN_SELFADJOINT_MATRIX_VECTOR_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

// The kernels compute res += alpha * A * rhs from one triangle of A: the rows [0, j] of column j if IsUpper, and
// [j, size) otherwise. They process 4 columns at once to reduce the number of loads and stores of the result vector.
// In each block, t = alpha * rhs, res += A t and d = A^* rhs.

// The diagonal block of the columns [j, j + 4): sets y to its product with t, where the diagonal is real, and adds the
// products of the conjugate transpose of its strict triangle with rhs to d.
template <bool IsUpper, bool ConjA, bool ConjAt, bool ConjRhs, typename Scalar, typename Index>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void symv_diagonal_block(const Scalar* const* A, Index j, const Scalar* t,
                                                               const Scalar* rhs, Scalar* y, Scalar* d) {
  conj_helper<Scalar, Scalar, ConjA, false> cj0;
  conj_helper<Scalar, Scalar, ConjAt, ConjRhs> cj1;
  conj_helper<typename NumTraits<Scalar>::Real, Scalar, false, false> cjd;
  y[0] = cjd.pmul(numext::real(A[0][j]), t[0]);
  y[1] = cjd.pmul(numext::real(A[1][j + 1]), t[1]);
  y[2] = cjd.pmul(numext::real(A[2][j + 2]), t[2]);
  y[3] = cjd.pmul(numext::real(A[3][j + 3]), t[3]);
  auto addPair = [&](int k, int l) EIGEN_LAMBDA_ALWAYS_INLINE {
    int row = IsUpper ? k : l, col = IsUpper ? l : k;
    y[row] = cj0.pmadd(A[col][j + row], t[col], y[row]);
    d[col] = cj1.pmadd(A[col][j + row], rhs[j + row], d[col]);
  };
  addPair(0, 1);
  addPair(0, 2);
  addPair(0, 3);
  addPair(1, 2);
  addPair(1, 3);
  addPair(2, 3);
}

// The kernel for real numbers, and for all others without packets of real and imaginary parts.
template <typename Scalar, typename Index, bool IsUpper, bool ConjA, bool ConjAt, bool ConjRhs, bool ComplexPacket>
struct symv_kernel {
  using Packet = typename packet_traits<Scalar>::type;
  using RealScalar = typename NumTraits<Scalar>::Real;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;

  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void run(Index size, const Scalar* lhs, Index lhsStride,
                                                        const Scalar* rhs, Scalar* res, Scalar alpha) {
    conj_helper<Scalar, Scalar, ConjA, false> cj0;
    conj_helper<Scalar, Scalar, ConjAt, ConjRhs> cj1;
    conj_helper<RealScalar, Scalar, false, false> cjd;
    conj_helper<Packet, Packet, ConjA, false> pcj0;
    conj_helper<Packet, Packet, ConjAt, ConjRhs> pcj1;
    conj_if<ConjRhs> cjx;

    Index blocksEnd = numext::round_down(size, 4);
    for (Index j = 0; j < blocksEnd; j += 4) {
      const Scalar* A[4] = {lhs + j * lhsStride, lhs + (j + 1) * lhsStride, lhs + (j + 2) * lhsStride,
                            lhs + (j + 3) * lhsStride};
      Scalar t[4] = {pmul(alpha, cjx(rhs[j])), pmul(alpha, cjx(rhs[j + 1])), pmul(alpha, cjx(rhs[j + 2])),
                     pmul(alpha, cjx(rhs[j + 3]))};

      Scalar y[4], d[4] = {Scalar(0), Scalar(0), Scalar(0), Scalar(0)};
      symv_diagonal_block<IsUpper, ConjA, ConjAt, ConjRhs>(A, j, t, rhs, y, d);

      // The rows above or below the diagonal block.
      Index i = IsUpper ? 0 : j + 4;
      Index end = IsUpper ? j : size;
      auto scalarRows = [&](Index stop) EIGEN_LAMBDA_ALWAYS_INLINE {
        for (; i < stop; ++i) {
          Scalar a0 = A[0][i], a1 = A[1][i], a2 = A[2][i], a3 = A[3][i], x = rhs[i];
          res[i] = cj0.pmadd(a3, t[3], cj0.pmadd(a2, t[2], cj0.pmadd(a1, t[1], cj0.pmadd(a0, t[0], res[i]))));
          d[0] = cj1.pmadd(a0, x, d[0]);
          d[1] = cj1.pmadd(a1, x, d[1]);
          d[2] = cj1.pmadd(a2, x, d[2]);
          d[3] = cj1.pmadd(a3, x, d[3]);
        }
      };
      // In long columns, align the result, and with it often the matrix and rhs.
      if (end - i >= 16 * PacketSize) scalarRows(i + first_default_aligned(res + i, end - i));
      Packet t0 = pset1<Packet>(t[0]), t1 = pset1<Packet>(t[1]), t2 = pset1<Packet>(t[2]), t3 = pset1<Packet>(t[3]);
      Packet d0 = pset1<Packet>(Scalar(0)), d1 = d0, d2 = d0, d3 = d0;
      for (; i + PacketSize <= end; i += PacketSize) {
        // One column at a time takes 11 registers, and all four at once 14: Clang then spills with the 16 of AVX2.
        Packet x = ploadu<Packet>(rhs + i), r = ploadu<Packet>(res + i);
        Packet a = ploadu<Packet>(A[0] + i);
        r = pcj0.pmadd(a, t0, r);
        d0 = pcj1.pmadd(a, x, d0);
        a = ploadu<Packet>(A[1] + i);
        r = pcj0.pmadd(a, t1, r);
        d1 = pcj1.pmadd(a, x, d1);
        a = ploadu<Packet>(A[2] + i);
        r = pcj0.pmadd(a, t2, r);
        d2 = pcj1.pmadd(a, x, d2);
        a = ploadu<Packet>(A[3] + i);
        r = pcj0.pmadd(a, t3, r);
        d3 = pcj1.pmadd(a, x, d3);
        pstoreu(res + i, r);
      }
      d[0] += predux(d0);
      d[1] += predux(d1);
      d[2] += predux(d2);
      d[3] += predux(d3);
      scalarRows(end);

      res[j] += pmadd(alpha, d[0], y[0]);
      res[j + 1] += pmadd(alpha, d[1], y[1]);
      res[j + 2] += pmadd(alpha, d[2], y[2]);
      res[j + 3] += pmadd(alpha, d[3], y[3]);
    }

    // The remaining columns.
    for (Index j = blocksEnd; j < size; ++j) {
      const Scalar* A0 = lhs + j * lhsStride;
      Scalar t = pmul(alpha, cjx(rhs[j]));
      Index i = IsUpper ? 0 : j + 1;
      Index end = IsUpper ? j : size;
      Packet t0 = pset1<Packet>(t), d0 = pset1<Packet>(Scalar(0));
      for (; i + PacketSize <= end; i += PacketSize) {
        Packet a0 = ploadu<Packet>(A0 + i);
        d0 = pcj1.pmadd(a0, ploadu<Packet>(rhs + i), d0);
        pstoreu(res + i, pcj0.pmadd(a0, t0, ploadu<Packet>(res + i)));
      }
      Scalar d = predux(d0);
      for (; i < end; ++i) {
        res[i] = cj0.pmadd(A0[i], t, res[i]);
        d = cj1.pmadd(A0[i], rhs[i], d);
      }
      res[j] += pmadd(alpha, d, cjd.pmul(numext::real(A0[j]), t));
    }
  }
};

// The kernel for packets of complex numbers. It sums products of real packets, and combines the sums at the end:
//   u = a real(t), v = a imag(t)  give  a t = u + i v and conj(a) t = conj(u) + i conj(v),
//   p = a x, q = a flip(x), by coefficients,  give the real and imaginary parts of the sum of a x or conj(a) x.
// The partial sums can overflow where those of the complex products would not.
template <typename Scalar, typename Index, bool IsUpper, bool ConjA, bool ConjAt, bool ConjRhs>
struct symv_kernel<Scalar, Index, IsUpper, ConjA, ConjAt, ConjRhs, true> {
  using Packet = typename packet_traits<Scalar>::type;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using RealPacket = typename unpacket_traits<Packet>::as_real;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;

  // res + a t from u, which started at conj(res) if ConjA and at res otherwise, and v.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet combine(const RealPacket& u, const RealPacket& v) {
    Packet flipped = pcplxflip(Packet(v));
    return ConjA ? padd(pconj(Packet(u)), flipped) : psub(Packet(u), pconj(flipped));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar reduce(const RealPacket& p, const RealPacket& q) {
    Scalar r = predux(Packet(p)), s = predux(Packet(q));
    return ConjAt ? Scalar(numext::real(r) + numext::imag(r), numext::real(s) - numext::imag(s))
                  : Scalar(numext::real(r) - numext::imag(r), numext::real(s) + numext::imag(s));
  }

  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void run(Index size, const Scalar* lhs, Index lhsStride,
                                                        const Scalar* rhs, Scalar* res, Scalar alpha) {
    conj_helper<Scalar, Scalar, ConjA, false> cj0;
    conj_helper<Scalar, Scalar, ConjAt, ConjRhs> cj1;
    conj_helper<RealScalar, Scalar, false, false> cjd;
    conj_if<ConjA> cjr;
    conj_if<ConjRhs> cjx;
    const RealPacket zero = pset1<RealPacket>(RealScalar(0));

    Index blocksEnd = numext::round_down(size, 4);
    for (Index j = 0; j < blocksEnd; j += 4) {
      const Scalar* A[4] = {lhs + j * lhsStride, lhs + (j + 1) * lhsStride, lhs + (j + 2) * lhsStride,
                            lhs + (j + 3) * lhsStride};
      Scalar t[4] = {pmul(alpha, cjx(rhs[j])), pmul(alpha, cjx(rhs[j + 1])), pmul(alpha, cjx(rhs[j + 2])),
                     pmul(alpha, cjx(rhs[j + 3]))};

      // The rows above or below the diagonal block.
      Index i = IsUpper ? 0 : j + 4;
      Index end = IsUpper ? j : size;
      RealPacket tr0 = pset1<RealPacket>(numext::real(t[0])), ti0 = pset1<RealPacket>(numext::imag(t[0]));
      RealPacket tr1 = pset1<RealPacket>(numext::real(t[1])), ti1 = pset1<RealPacket>(numext::imag(t[1]));
      RealPacket tr2 = pset1<RealPacket>(numext::real(t[2])), ti2 = pset1<RealPacket>(numext::imag(t[2]));
      RealPacket tr3 = pset1<RealPacket>(numext::real(t[3])), ti3 = pset1<RealPacket>(numext::imag(t[3]));
      RealPacket p0 = zero, p1 = zero, p2 = zero, p3 = zero, q0 = zero, q1 = zero, q2 = zero, q3 = zero;
      for (; i + PacketSize <= end; i += PacketSize) {
        RealPacket a0 = ploadu<Packet>(A[0] + i).v, a1 = ploadu<Packet>(A[1] + i).v;
        RealPacket a2 = ploadu<Packet>(A[2] + i).v, a3 = ploadu<Packet>(A[3] + i).v;
        Packet px = cjx.pconj(ploadu<Packet>(rhs + i));
        RealPacket x = px.v, xf = pcplxflip(px).v;
        RealPacket u = cjr.pconj(ploadu<Packet>(res + i)).v, v = pmul(a0, ti0);
        u = pmadd(a0, tr0, u);
        u = pmadd(a1, tr1, u);
        v = pmadd(a1, ti1, v);
        u = pmadd(a2, tr2, u);
        v = pmadd(a2, ti2, v);
        u = pmadd(a3, tr3, u);
        v = pmadd(a3, ti3, v);
        p0 = pmadd(a0, x, p0);
        q0 = pmadd(a0, xf, q0);
        p1 = pmadd(a1, x, p1);
        q1 = pmadd(a1, xf, q1);
        p2 = pmadd(a2, x, p2);
        q2 = pmadd(a2, xf, q2);
        p3 = pmadd(a3, x, p3);
        q3 = pmadd(a3, xf, q3);
        pstoreu(res + i, combine(u, v));
      }
      // The last rows, with partial packets where there can be more than one row.
      if (PacketSize > 2 && has_packet_segment<Packet>::value && i < end) {
        RealPacket a0 = ploaduSegment<Packet>(A[0] + i, 0, end - i).v,
                   a1 = ploaduSegment<Packet>(A[1] + i, 0, end - i).v;
        RealPacket a2 = ploaduSegment<Packet>(A[2] + i, 0, end - i).v,
                   a3 = ploaduSegment<Packet>(A[3] + i, 0, end - i).v;
        Packet px = cjx.pconj(ploaduSegment<Packet>(rhs + i, 0, end - i));
        RealPacket x = px.v, xf = pcplxflip(px).v;
        RealPacket u = cjr.pconj(ploaduSegment<Packet>(res + i, 0, end - i)).v, v = pmul(a0, ti0);
        u = pmadd(a0, tr0, u);
        u = pmadd(a1, tr1, u);
        v = pmadd(a1, ti1, v);
        u = pmadd(a2, tr2, u);
        v = pmadd(a2, ti2, v);
        u = pmadd(a3, tr3, u);
        v = pmadd(a3, ti3, v);
        p0 = pmadd(a0, x, p0);
        q0 = pmadd(a0, xf, q0);
        p1 = pmadd(a1, x, p1);
        q1 = pmadd(a1, xf, q1);
        p2 = pmadd(a2, x, p2);
        q2 = pmadd(a2, xf, q2);
        p3 = pmadd(a3, x, p3);
        q3 = pmadd(a3, xf, q3);
        pstoreuSegment(res + i, combine(u, v), 0, end - i);
        i = end;
      }
      Scalar d[4] = {reduce(p0, q0), reduce(p1, q1), reduce(p2, q2), reduce(p3, q3)};
      for (; i < end; ++i) {
        Scalar a0 = A[0][i], a1 = A[1][i], a2 = A[2][i], a3 = A[3][i], x = rhs[i];
        res[i] = cj0.pmadd(a3, t[3], cj0.pmadd(a2, t[2], cj0.pmadd(a1, t[1], cj0.pmadd(a0, t[0], res[i]))));
        d[0] = cj1.pmadd(a0, x, d[0]);
        d[1] = cj1.pmadd(a1, x, d[1]);
        d[2] = cj1.pmadd(a2, x, d[2]);
        d[3] = cj1.pmadd(a3, x, d[3]);
      }

      Scalar y[4];
      symv_diagonal_block<IsUpper, ConjA, ConjAt, ConjRhs>(A, j, t, rhs, y, d);
      res[j] += pmadd(alpha, d[0], y[0]);
      res[j + 1] += pmadd(alpha, d[1], y[1]);
      res[j + 2] += pmadd(alpha, d[2], y[2]);
      res[j + 3] += pmadd(alpha, d[3], y[3]);
    }

    // The remaining columns.
    for (Index j = blocksEnd; j < size; ++j) {
      const Scalar* A0 = lhs + j * lhsStride;
      Scalar t = pmul(alpha, cjx(rhs[j]));
      Index i = IsUpper ? 0 : j + 1;
      Index end = IsUpper ? j : size;
      RealPacket tr = pset1<RealPacket>(numext::real(t)), ti = pset1<RealPacket>(numext::imag(t)), p = zero, q = zero;
      for (; i + PacketSize <= end; i += PacketSize) {
        RealPacket a = ploadu<Packet>(A0 + i).v;
        Packet x = cjx.pconj(ploadu<Packet>(rhs + i));
        p = pmadd(a, x.v, p);
        q = pmadd(a, pcplxflip(x).v, q);
        pstoreu(res + i, combine(pmadd(a, tr, cjr.pconj(ploadu<Packet>(res + i)).v), pmul(a, ti)));
      }
      Scalar d = reduce(p, q);
      for (; i < end; ++i) {
        res[i] = cj0.pmadd(A0[i], t, res[i]);
        d = cj1.pmadd(A0[i], rhs[i], d);
      }
      res[j] += pmadd(alpha, d, cjd.pmul(numext::real(A0[j]), t));
    }
  }
};

template <typename Scalar, typename Index, int StorageOrder, int UpLo, bool ConjugateLhs, bool ConjugateRhs,
          int Version = Specialized>
struct selfadjoint_matrix_vector_product {
  static EIGEN_DONT_INLINE EIGEN_DEVICE_FUNC void run(Index size, const Scalar* lhs, Index lhsStride, const Scalar* rhs,
                                                      Scalar* res, Scalar alpha) {
    constexpr bool IsComplex = NumTraits<Scalar>::IsComplex;
    constexpr bool IsRowMajor = StorageOrder == RowMajor;
    // A packet of complex numbers holds a packet `v` of their real and imaginary parts.
    constexpr bool ComplexPacket = IsComplex && !is_scalar<typename packet_traits<Scalar>::type>::value;
    symv_kernel<Scalar, Index, IsRowMajor == (UpLo == Lower), IsComplex && logical_xor(ConjugateLhs, IsRowMajor),
                IsComplex && logical_xor(ConjugateLhs, !IsRowMajor), ConjugateRhs, ComplexPacket>::run(size, lhs,
                                                                                                       lhsStride, rhs,
                                                                                                       res, alpha);
  }
};

}  // end namespace internal

/***************************************************************************
 * Wrapper to product_selfadjoint_vector
 ***************************************************************************/

namespace internal {

template <typename Lhs, int LhsMode, typename Rhs>
struct selfadjoint_product_impl<Lhs, LhsMode, false, Rhs, 0, true> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  using LhsBlasTraits = internal::blas_traits<Lhs>;
  using ActualLhsType = typename LhsBlasTraits::DirectLinearAccessType;
  using ActualLhsTypeCleaned = internal::remove_all_t<ActualLhsType>;

  using RhsBlasTraits = internal::blas_traits<Rhs>;
  using ActualRhsType = typename RhsBlasTraits::DirectLinearAccessType;

  enum { LhsUpLo = LhsMode & (Upper | Lower) };

  // Verify that the Rhs is a vector in the correct orientation.
  // Otherwise, we break the assumption that we are multiplying
  // MxN * Nx1.
  static_assert(Rhs::ColsAtCompileTime == 1 || Rhs::ColsAtCompileTime == Dynamic, "The RHS must have one column.");

  template <typename Dest>
  static EIGEN_DEVICE_FUNC void run(Dest& dest, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha) {
#ifdef EIGEN_GPU_COMPILE_PHASE
    // Device code computes one coefficient at a time, as for a matrix.
    selfadjoint_product_impl<Lhs, LhsMode, false, Rhs, 0, false>::run(dest, a_lhs, a_rhs, alpha);
#else
    using ResScalar = typename Dest::Scalar;
    using RhsScalar = typename Rhs::Scalar;

    EIGEN_INTERNAL_ASSERT_SAME_ROWS(dest, a_lhs);
    EIGEN_INTERNAL_ASSERT_SAME_COLS(dest, a_rhs);

    if (is_identically_zero(alpha) || LhsBlasTraits::hasZeroScalarFactor(a_lhs) ||
        RhsBlasTraits::hasZeroScalarFactor(a_rhs))
      return;
    Scalar actualAlpha = combine_scalar_factors(alpha, a_lhs, a_rhs);

    add_const_on_value_type_t<ActualLhsType> lhs = LhsBlasTraits::extract(a_lhs);
    add_const_on_value_type_t<ActualRhsType> actualRhs = RhsBlasTraits::extract(a_rhs);
    const auto& rhs = as_vector<Vertical>(actualRhs);
    using ActualRhsTypeCleaned = internal::remove_all_t<decltype(rhs)>;

    // Empty product, return early.  Otherwise, we get `nullptr` use errors below when we try to access
    // coeffRef(0,0).
    if (lhs.size() == 0) return;

    // make sure Dest is a compile-time vector type (bug 1166)
    using ActualDest = std::conditional_t<Dest::IsVectorAtCompileTime, Dest, typename Dest::ColXpr>;

    enum {
      EvalToDest = (ActualDest::InnerStrideAtCompileTime == 1),
      UseRhs = (ActualRhsTypeCleaned::InnerStrideAtCompileTime == 1)
    };

    internal::gemv_static_vector_if<ResScalar, ActualDest::SizeAtCompileTime, ActualDest::MaxSizeAtCompileTime,
                                    !EvalToDest>
        static_dest;
    internal::gemv_static_vector_if<RhsScalar, ActualRhsTypeCleaned::SizeAtCompileTime,
                                    ActualRhsTypeCleaned::MaxSizeAtCompileTime, !UseRhs>
        static_rhs;

    ei_declare_aligned_stack_constructed_variable(ResScalar, actualDestPtr, dest.size(),
                                                  EvalToDest ? dest.data() : static_dest.data());

    ei_declare_aligned_stack_constructed_variable_if(!UseRhs, RhsScalar, rhsBuffer, rhs.size(), static_rhs.data());
    const RhsScalar* actualRhsPtr = UseRhs ? rhs.data() : rhsBuffer;

    internal::gemv_prepare_destination<EvalToDest>(dest, actualDestPtr);
    internal::gemv_prepare_rhs<UseRhs>(rhs, rhsBuffer);

    internal::selfadjoint_matrix_vector_product<
        Scalar, Index, (internal::traits<ActualLhsTypeCleaned>::Flags & RowMajorBit) ? RowMajor : ColMajor,
        int(LhsUpLo), bool(LhsBlasTraits::NeedToConjugate),
        bool(RhsBlasTraits::NeedToConjugate)>::run(lhs.rows(),                              // size
                                                   &lhs.coeffRef(0, 0), lhs.outerStride(),  // lhs info
                                                   actualRhsPtr,                            // rhs info
                                                   actualDestPtr,                           // result info
                                                   actualAlpha                              // scale factor
    );

    internal::gemv_copy_destination<EvalToDest>(dest, actualDestPtr);
#endif
  }
};

template <typename Lhs, typename Rhs, int RhsMode>
struct selfadjoint_product_impl<Lhs, 0, true, Rhs, RhsMode, false> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  enum { RhsUpLo = RhsMode & (Upper | Lower) };

  template <typename Dest>
  static EIGEN_DEVICE_FUNC void run(Dest& dest, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha) {
    // let's simply transpose the product
    Transpose<Dest> destT(dest);
    selfadjoint_product_impl<Transpose<const Rhs>, int(RhsUpLo) == Upper ? Lower : Upper, false, Transpose<const Lhs>,
                             0, true>::run(destT, a_rhs.transpose(), a_lhs.transpose(), alpha);
  }
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_SELFADJOINT_MATRIX_VECTOR_H
