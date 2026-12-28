// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2016 Eugene Brevdo <ebrevdo@gmail.com>
// Copyright (C) 2016 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SPECIALFUNCTIONS_FUNCTORS_H
#define EIGEN_SPECIALFUNCTIONS_FUNCTORS_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

/** \internal
 * \brief Template functor to compute the incomplete gamma function igamma(a, x)
 *
 * \sa class CwiseBinaryOp, Cwise::igamma
 */
template <typename Scalar>
struct scalar_igamma_op : binary_op_base<Scalar, Scalar> {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& a, const Scalar& x) const {
    return numext::igamma(a, x);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Packet packetOp(const Packet& a, const Packet& x) const {
    return internal::pigamma(a, x);
  }
};
template <typename Scalar>
struct functor_traits<scalar_igamma_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasIGamma;
  static constexpr int Cost = math_function_cost<Scalar>({0, 240, 0}, {0, 530, 0});
};

/** \internal
 * \brief Template functor to compute the derivative of the incomplete gamma
 * function igamma_der_a(a, x)
 *
 * \sa class CwiseBinaryOp, Cwise::igamma_der_a
 */
template <typename Scalar>
struct scalar_igamma_der_a_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& a, const Scalar& x) const {
    return numext::igamma_der_a(a, x);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Packet packetOp(const Packet& a, const Packet& x) const {
    return internal::pigamma_der_a(a, x);
  }
};
template <typename Scalar>
struct functor_traits<scalar_igamma_der_a_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasIGammaDerA;
  static constexpr int Cost = math_function_cost<Scalar>({0, 360, 0}, {0, 740, 0});
};

/** \internal
 * \brief Template functor to compute the derivative of the sample
 * of a Gamma(alpha, 1) random variable with respect to the parameter alpha
 * gamma_sample_der_alpha(alpha, sample)
 *
 * \sa class CwiseBinaryOp, Cwise::gamma_sample_der_alpha
 */
template <typename Scalar>
struct scalar_gamma_sample_der_alpha_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& alpha, const Scalar& sample) const {
    return numext::gamma_sample_der_alpha(alpha, sample);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Packet packetOp(const Packet& alpha, const Packet& sample) const {
    return internal::pgamma_sample_der_alpha(alpha, sample);
  }
};
template <typename Scalar>
struct functor_traits<scalar_gamma_sample_der_alpha_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasGammaSampleDerAlpha;
  static constexpr int Cost = math_function_cost<Scalar>({0, 360, 0}, {0, 740, 0});
};

/** \internal
 * \brief Template functor to compute the complementary incomplete gamma function igammac(a, x)
 *
 * \sa class CwiseBinaryOp, Cwise::igammac
 */
template <typename Scalar>
struct scalar_igammac_op : binary_op_base<Scalar, Scalar> {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& a, const Scalar& x) const {
    return numext::igammac(a, x);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Packet packetOp(const Packet& a, const Packet& x) const {
    return internal::pigammac(a, x);
  }
};
template <typename Scalar>
struct functor_traits<scalar_igammac_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasIGammac;
  static constexpr int Cost = math_function_cost<Scalar>({0, 240, 0}, {0, 530, 0});
};

/** \internal
 * \brief Template functor to compute the incomplete beta integral betainc(a, b, x)
 *
 */
template <typename Scalar>
struct scalar_betainc_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& x, const Scalar& a,
                                                                const Scalar& b) const {
    return numext::betainc(x, a, b);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Packet packetOp(const Packet& x, const Packet& a, const Packet& b) const {
    return internal::pbetainc(x, a, b);
  }
};
template <typename Scalar>
struct functor_traits<scalar_betainc_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasBetaInc;
  static constexpr int Cost = math_function_cost<Scalar>({0, 560, 0}, {0, 1100, 0});
};

/** \internal
 * \brief Template functor to compute the natural log of the absolute
 * value of Gamma of a scalar
 * \sa class CwiseUnaryOp, Cwise::lgamma()
 */
template <typename Scalar>
struct scalar_lgamma_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& a) const { return numext::lgamma(a); }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a) const {
    return internal::plgamma(a);
  }
};
template <typename Scalar>
struct functor_traits<scalar_lgamma_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasLGamma;
  static constexpr int Cost = math_function_cost<Scalar>({0, 60, 0}, {0, 120, 0});
};

/** \internal
 * \brief Template functor to compute psi, the derivative of lgamma of a scalar.
 * \sa class CwiseUnaryOp, Cwise::digamma()
 */
template <typename Scalar>
struct scalar_digamma_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& a) const { return numext::digamma(a); }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a) const {
    return internal::pdigamma(a);
  }
};
template <typename Scalar>
struct functor_traits<scalar_digamma_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasDiGamma;
  static constexpr int Cost = math_function_cost<Scalar>({0, 80, 0}, {0, 90, 0});
};

/** \internal
 * \brief Template functor to compute the Riemann Zeta function of two arguments.
 * \sa class CwiseUnaryOp, Cwise::zeta()
 */
template <typename Scalar>
struct scalar_zeta_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& x, const Scalar& q) const {
    return numext::zeta(x, q);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& x, const Packet& q) const {
    return internal::pzeta(x, q);
  }
};
template <typename Scalar>
struct functor_traits<scalar_zeta_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasZeta;
  static constexpr int Cost = math_function_cost<Scalar>({0, 700, 0}, {0, 1300, 0});
};

/** \internal
 * \brief Template functor to compute the polygamma function.
 * \sa class CwiseUnaryOp, Cwise::polygamma()
 */
template <typename Scalar>
struct scalar_polygamma_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& n, const Scalar& x) const {
    return numext::polygamma(n, x);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& n, const Packet& x) const {
    return internal::ppolygamma(n, x);
  }
};
template <typename Scalar>
struct functor_traits<scalar_polygamma_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasPolygamma;
  static constexpr int Cost = math_function_cost<Scalar>({0, 750, 0}, {0, 1500, 0});
};

/** \internal
 * \brief Template functor to compute the error function of a scalar
 * \sa class CwiseUnaryOp, ArrayBase::erf()
 */
template <typename Scalar>
struct scalar_erf_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& a) const { return numext::erf(a); }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& x) const {
    return perf(x);
  }
};
template <typename Scalar>
struct functor_traits<scalar_erf_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasErf;
  static constexpr int Cost = math_function_cost<Scalar>({10, 14, 1}, {37, 40, 4});
};

/** \internal
 * \brief Template functor to compute the Complementary Error Function
 * of a scalar
 * \sa class CwiseUnaryOp, Cwise::erfc()
 */
template <typename Scalar>
struct scalar_erfc_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& a) const { return numext::erfc(a); }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a) const {
    return internal::perfc(a);
  }
};
template <typename Scalar>
struct functor_traits<scalar_erfc_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasErfc;
  static constexpr int Cost = math_function_cost<Scalar>({25, 38, 1}, {38, 38, 4});
};

/** \internal
 * \brief Template functor to compute the Inverse of the normal distribution
 * function of a scalar
 * \sa class CwiseUnaryOp, Cwise::ndtri()
 */
template <typename Scalar>
struct scalar_ndtri_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar operator()(const Scalar& a) const { return numext::ndtri(a); }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a) const {
    return internal::pndtri(a);
  }
};
template <typename Scalar>
struct functor_traits<scalar_ndtri_op<Scalar> > {
  static constexpr bool PacketAccess = packet_traits<Scalar>::HasNdtri;
  static constexpr int Cost = math_function_cost<Scalar>({66, 51, 5}, {68, 70, 8});
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_SPECIALFUNCTIONS_FUNCTORS_H
