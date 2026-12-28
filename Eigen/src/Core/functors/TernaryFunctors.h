// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2016 Eugene Brevdo <ebrevdo@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TERNARY_FUNCTORS_H
#define EIGEN_TERNARY_FUNCTORS_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

//---------- associative ternary functors ----------

template <typename ThenScalar, typename ElseScalar, typename ConditionScalar>
struct scalar_boolean_select_op {
  static constexpr bool ThenElseAreSame =
      std::is_same<std::remove_const_t<ThenScalar>, std::remove_const_t<ElseScalar>>::value;
  EIGEN_STATIC_ASSERT(ThenElseAreSame, THEN AND ELSE MUST BE SAME TYPE)
  using Scalar = ThenScalar;
  using result_type = Scalar;
  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Scalar operator()(const ThenScalar& a, const ElseScalar& b,
                                                                    const ConditionScalar& cond) const {
    return cond == ConditionScalar(false) ? b : a;
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a, const Packet& b, const Packet& cond) const {
    return pselect(pcmp_eq(cond, pzero(cond)), b, a);
  }
};

template <typename ThenScalar, typename ElseScalar, typename ConditionScalar>
struct functor_traits<scalar_boolean_select_op<ThenScalar, ElseScalar, ConditionScalar>> {
  using Scalar = ThenScalar;
  enum {
    Cost = 1,
    PacketAccess = std::is_same<ThenScalar, ElseScalar>::value && std::is_same<ConditionScalar, Scalar>::value &&
                   packet_traits<Scalar>::HasCmp
  };
};

// Whether madd() rounds a coefficient once: as the packets of its type do or, without packets, where fma is an
// instruction. The scalar pmadd need not agree with the packets: it follows EIGEN_SCALAR_MADD_USE_FMA.
template <typename Scalar>
struct madd_is_fused : bool_constant<is_fused_madd<typename packet_traits<Scalar>::type>::value ||
                                     (has_fast_fma<Scalar>::value &&
                                      !(packet_traits<Scalar>::Vectorizable && ActualPacketAccessBit != 0))> {};

// One coefficient of madd().
template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar scalar_madd(const Scalar& a, const Scalar& b, const Scalar& c) {
  return internal::pmadd<Scalar>(a, b, c);
}
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE float scalar_madd(const float& a, const float& b, const float& c) {
  return madd_is_fused<float>::value ? numext::fma(a, b, c) : padd(pmul(a, b), c);
}
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE double scalar_madd(const double& a, const double& b, const double& c) {
  return madd_is_fused<double>::value ? numext::fma(a, b, c) : padd(pmul(a, b), c);
}
// Packets of bfloat16, and of half without native arithmetic, compute in float.
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE half scalar_madd(const half& a, const half& b, const half& c) {
  return madd_is_fused<half>::value ? numext::fma(a, b, c) : half(scalar_madd(float(a), float(b), float(c)));
}
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bfloat16 scalar_madd(const bfloat16& a, const bfloat16& b, const bfloat16& c) {
  return bfloat16(scalar_madd(float(a), float(b), float(c)));
}

/** \internal
 * \brief Template functor to compute the multiply-add a * b + c, see ArrayBase::madd()
 */
template <typename Scalar>
struct scalar_madd_op {
  using result_type = Scalar;
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar operator()(const Scalar& a, const Scalar& b, const Scalar& c) const {
    return internal::scalar_madd(a, b, c);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a, const Packet& b, const Packet& c) const {
    return internal::pmadd(a, b, c);
  }
};

template <typename Scalar>
struct functor_traits<scalar_madd_op<Scalar>> {
  static constexpr int Cost = int(NumTraits<Scalar>::MulCost) + int(NumTraits<Scalar>::AddCost);
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasMul && packet_traits<Scalar>::HasAdd;
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_TERNARY_FUNCTORS_H
