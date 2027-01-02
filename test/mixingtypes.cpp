// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2015 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2008 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// Subtests 1, 2, 3, 8 and 9 build without vectorization; 4, 5, 6, 10 and 11 are their
// vectorized counterparts.
#if defined(EIGEN_TEST_PART_1) || defined(EIGEN_TEST_PART_2) || defined(EIGEN_TEST_PART_3) || \
    defined(EIGEN_TEST_PART_8) || defined(EIGEN_TEST_PART_9)

#ifndef EIGEN_DONT_VECTORIZE
#define EIGEN_DONT_VECTORIZE
#endif

#endif

static bool g_called;
#define EIGEN_SCALAR_BINARY_OP_PLUGIN \
  { g_called |= (!std::is_same<LhsScalar, RhsScalar>::value); }

#include "main.h"

using namespace std;

#define VERIFY_MIX_SCALAR(XPR, REF) \
  g_called = false;                 \
  VERIFY_IS_APPROX(XPR, REF);       \
  VERIFY(g_called&& #XPR " not properly optimized");

// Scalar and coefficient-wise mixed-type operations, and compound assignment.
template <int SizeAtCompileType>
void mixingtypes_scalar(int size = SizeAtCompileType) {
  using CF = std::complex<float>;
  using CD = std::complex<double>;
  using Mat_f = Matrix<float, SizeAtCompileType, SizeAtCompileType>;
  using Mat_d = Matrix<double, SizeAtCompileType, SizeAtCompileType>;
  using Mat_cf = Matrix<std::complex<float>, SizeAtCompileType, SizeAtCompileType>;
  using Mat_cd = Matrix<std::complex<double>, SizeAtCompileType, SizeAtCompileType>;
  using Vec_f = Matrix<float, SizeAtCompileType, 1>;
  using Vec_d = Matrix<double, SizeAtCompileType, 1>;
  using Vec_cf = Matrix<std::complex<float>, SizeAtCompileType, 1>;
  using Vec_cd = Matrix<std::complex<double>, SizeAtCompileType, 1>;

  Mat_f mf = Mat_f::Random(size, size);
  Mat_d md = mf.template cast<double>();
  // Mat_d rd    = md;
  Mat_cf mcf = Mat_cf::Random(size, size);
  Mat_cd mcd = mcf.template cast<complex<double> >();
  Mat_cd rcd = mcd;
  Vec_f vf = Vec_f::Random(size, 1);
  Vec_d vd = vf.template cast<double>();
  Vec_cf vcf = Vec_cf::Random(size, 1);
  Vec_cd vcd = vcf.template cast<complex<double> >();
  float sf = internal::random<float>();
  double sd = internal::random<double>();
  complex<float> scf = internal::random<complex<float> >();
  complex<double> scd = internal::random<complex<double> >();

  mf + mf;

  float epsf = std::sqrt(std::numeric_limits<float>::min EIGEN_EMPTY());
  double epsd = std::sqrt(std::numeric_limits<double>::min EIGEN_EMPTY());

  if (std::abs(sf) < epsf) sf = 1.0f;
  if (std::abs(sd) < epsd) sd = 1.0;
  if (std::abs(scf) < epsf) scf = CF(1);
  if (std::abs(scd) < epsd) scd = CD(1);

  // check scalar products
  VERIFY_MIX_SCALAR(vcf * sf, vcf * complex<float>(sf));
  VERIFY_MIX_SCALAR(sd * vcd, complex<double>(sd) * vcd);
  VERIFY_MIX_SCALAR(vf * scf, vf.template cast<complex<float> >() * scf);
  VERIFY_MIX_SCALAR(scd * vd, scd * vd.template cast<complex<double> >());

  VERIFY_MIX_SCALAR(vcf * 2, vcf * complex<float>(2));
  VERIFY_MIX_SCALAR(vcf * 2.1, vcf * complex<float>(2.1f));
  VERIFY_MIX_SCALAR(2 * vcf, vcf * complex<float>(2));
  VERIFY_MIX_SCALAR(2.1 * vcf, vcf * complex<float>(2.1f));

  // check scalar quotients
  VERIFY_MIX_SCALAR(vcf / sf, vcf / complex<float>(sf));
  VERIFY_MIX_SCALAR(vf / scf, vf.template cast<complex<float> >() / scf);
  VERIFY_MIX_SCALAR(vf.array() / scf, vf.template cast<complex<float> >().array() / scf);
  VERIFY_MIX_SCALAR(scd / vd.array(), scd / vd.template cast<complex<double> >().array());

  // check scalar increment
  VERIFY_MIX_SCALAR(vcf.array() + sf, vcf.array() + complex<float>(sf));
  VERIFY_MIX_SCALAR(sd + vcd.array(), complex<double>(sd) + vcd.array());
  VERIFY_MIX_SCALAR(vf.array() + scf, vf.template cast<complex<float> >().array() + scf);
  VERIFY_MIX_SCALAR(scd + vd.array(), scd + vd.template cast<complex<double> >().array());

  // check scalar subtractions
  VERIFY_MIX_SCALAR(vcf.array() - sf, vcf.array() - complex<float>(sf));
  VERIFY_MIX_SCALAR(sd - vcd.array(), complex<double>(sd) - vcd.array());
  VERIFY_MIX_SCALAR(vf.array() - scf, vf.template cast<complex<float> >().array() - scf);
  VERIFY_MIX_SCALAR(scd - vd.array(), scd - vd.template cast<complex<double> >().array());

  // check scalar powers
  // NOTE: scalar exponents use a unary op.
  VERIFY_IS_APPROX(pow(vcf.array(), sf), Eigen::pow(vcf.array(), complex<float>(sf)));
  VERIFY_IS_APPROX(vcf.array().pow(sf), Eigen::pow(vcf.array(), complex<float>(sf)));
  VERIFY_MIX_SCALAR(pow(sd, vcd.array()), Eigen::pow(complex<double>(sd), vcd.array()));
  VERIFY_IS_APPROX(Eigen::pow(vf.array(), scf), Eigen::pow(vf.template cast<complex<float> >().array(), scf));
  VERIFY_IS_APPROX(vf.array().pow(scf), Eigen::pow(vf.template cast<complex<float> >().array(), scf));
  VERIFY_MIX_SCALAR(Eigen::pow(scd, vd.array()), Eigen::pow(scd, vd.template cast<complex<double> >().array()));
  // The complex-exponent functor has no packetOp, so this assignment must not vectorize.
  Vec_cf powcf = vf.array().pow(scf).matrix();
  VERIFY_IS_APPROX(powcf.array(), Eigen::pow(vf.template cast<complex<float> >().array(), scf));

  // check dot product
  vf.dot(vf);
  VERIFY_IS_APPROX(vcf.dot(vf), vcf.dot(vf.template cast<complex<float> >()));

  // check diagonal product
  VERIFY_IS_APPROX(vf.asDiagonal() * mcf, vf.template cast<complex<float> >().asDiagonal() * mcf);
  VERIFY_IS_APPROX(vcd.asDiagonal() * md, vcd.asDiagonal() * md.template cast<complex<double> >());
  VERIFY_IS_APPROX(mcf * vf.asDiagonal(), mcf * vf.template cast<complex<float> >().asDiagonal());
  VERIFY_IS_APPROX(md * vcd.asDiagonal(), md.template cast<complex<double> >() * vcd.asDiagonal());

  // check inner product
  VERIFY_IS_APPROX((vf.transpose() * vcf).value(), (vf.template cast<complex<float> >().transpose() * vcf).value());

  // check outer product
  VERIFY_IS_APPROX((vf * vcf.transpose()).eval(), (vf.template cast<complex<float> >() * vcf.transpose()).eval());

  rcd.setZero();
  VERIFY_IS_APPROX(Mat_cd(rcd.template triangularView<Upper>() = sd * mcd * md),
                   Mat_cd((sd * mcd * md.template cast<CD>().eval()).template triangularView<Upper>()));
  VERIFY_IS_APPROX(Mat_cd(rcd.template triangularView<Upper>() = sd * md * mcd),
                   Mat_cd((sd * md.template cast<CD>().eval() * mcd).template triangularView<Upper>()));
  VERIFY_IS_APPROX(Mat_cd(rcd.template triangularView<Upper>() = scd * mcd * md),
                   Mat_cd((scd * mcd * md.template cast<CD>().eval()).template triangularView<Upper>()));
  VERIFY_IS_APPROX(Mat_cd(rcd.template triangularView<Upper>() = scd * md * mcd),
                   Mat_cd((scd * md.template cast<CD>().eval() * mcd).template triangularView<Upper>()));

  VERIFY_IS_APPROX(md.array() * mcd.array(), md.template cast<CD>().eval().array() * mcd.array());
  VERIFY_IS_APPROX(mcd.array() * md.array(), mcd.array() * md.template cast<CD>().eval().array());

  VERIFY_IS_APPROX(md.array() + mcd.array(), md.template cast<CD>().eval().array() + mcd.array());
  VERIFY_IS_APPROX(mcd.array() + md.array(), mcd.array() + md.template cast<CD>().eval().array());

  VERIFY_IS_APPROX(md.array() - mcd.array(), md.template cast<CD>().eval().array() - mcd.array());
  VERIFY_IS_APPROX(mcd.array() - md.array(), mcd.array() - md.template cast<CD>().eval().array());

  if (mcd.array().abs().minCoeff() > epsd) {
    VERIFY_IS_APPROX(md.array() / mcd.array(), md.template cast<CD>().eval().array() / mcd.array());
  }
  if (md.array().abs().minCoeff() > epsd) {
    VERIFY_IS_APPROX(mcd.array() / md.array(), mcd.array() / md.template cast<CD>().eval().array());
  }

  // Norm-based comparisons require finite powers; zero bases are checked separately below.
  const Mat_d power_base_d = (md.array().abs() > epsd).select(md.array(), 1.0);
  const Mat_cd power_base_cd = (mcd.array().abs() > epsd).select(mcd.array(), CD(1));
  VERIFY_IS_APPROX(power_base_d.array().pow(mcd.array()),
                   power_base_d.template cast<CD>().eval().array().pow(mcd.array()));
  VERIFY_IS_APPROX(power_base_cd.array().pow(md.array()),
                   power_base_cd.array().pow(md.template cast<CD>().eval().array()));

  VERIFY_IS_APPROX(pow(power_base_d.array(), mcd.array()),
                   power_base_d.template cast<CD>().eval().array().pow(mcd.array()));
  VERIFY_IS_APPROX(pow(power_base_cd.array(), md.array()),
                   power_base_cd.array().pow(md.template cast<CD>().eval().array()));

  rcd = mcd;
  VERIFY_IS_APPROX(rcd = md, md.template cast<CD>().eval());
  rcd = mcd;
  VERIFY_IS_APPROX(rcd += md, mcd + md.template cast<CD>().eval());
  rcd = mcd;
  VERIFY_IS_APPROX(rcd -= md, mcd - md.template cast<CD>().eval());
  rcd = mcd;
  VERIFY_IS_APPROX(rcd.array() *= md.array(), mcd.array() * md.template cast<CD>().eval().array());
  rcd = mcd;
  if (md.array().abs().minCoeff() > epsd) {
    VERIFY_IS_APPROX(rcd.array() /= md.array(), mcd.array() / md.template cast<CD>().eval().array());
  }

  rcd = mcd;
  VERIFY_IS_APPROX(rcd.noalias() += md + mcd * md,
                   mcd + (md.template cast<CD>().eval()) + mcd * (md.template cast<CD>().eval()));

  VERIFY_IS_APPROX(rcd.noalias() = md * md, ((md * md).eval().template cast<CD>()));
  rcd = mcd;
  VERIFY_IS_APPROX(rcd.noalias() += md * md, mcd + ((md * md).eval().template cast<CD>()));
  rcd = mcd;
  VERIFY_IS_APPROX(rcd.noalias() -= md * md, mcd - ((md * md).eval().template cast<CD>()));

  VERIFY_IS_APPROX(rcd.noalias() = mcd + md * md, mcd + ((md * md).eval().template cast<CD>()));
  rcd = mcd;
  VERIFY_IS_APPROX(rcd.noalias() += mcd + md * md, mcd + mcd + ((md * md).eval().template cast<CD>()));
  rcd = mcd;
  VERIFY_IS_APPROX(rcd.noalias() -= mcd + md * md, -((md * md).eval().template cast<CD>()));
}

// Mixed-type products in the float / complex<float> family. Split from the double
// family because each carries its own GEMM and GEMV instantiations; together they made
// the two Dynamic subtests the slowest units in the official test suite.
template <int SizeAtCompileType>
void mixingtypes_product_f(int size = SizeAtCompileType) {
  using CF = std::complex<float>;
  using Mat_f = Matrix<float, SizeAtCompileType, SizeAtCompileType>;
  using Mat_cf = Matrix<std::complex<float>, SizeAtCompileType, SizeAtCompileType>;
  using Vec_f = Matrix<float, SizeAtCompileType, 1>;
  using Vec_cf = Matrix<std::complex<float>, SizeAtCompileType, 1>;

  Mat_f mf = Mat_f::Random(size, size);
  Mat_cf mcf = Mat_cf::Random(size, size);
  Vec_f vf = Vec_f::Random(size, 1);
  Vec_cf vcf = Vec_cf::Random(size, 1);
  float sf = internal::random<float>();
  complex<float> scf = internal::random<complex<float> >();

  float epsf = std::sqrt(std::numeric_limits<float>::min EIGEN_EMPTY());

  if (std::abs(sf) < epsf) sf = 1.0f;
  if (std::abs(scf) < epsf) scf = CF(1);

  // check matrix-matrix, matrix-vector and compound products
  VERIFY_IS_APPROX(sf * mf * mcf, sf * mf.template cast<CF>() * mcf);
  VERIFY_IS_APPROX(sf * mcf * mf, sf * mcf * mf.template cast<CF>());
  VERIFY_IS_APPROX(scf * mf * mcf, scf * mf.template cast<CF>() * mcf);
  VERIFY_IS_APPROX(scf * mcf * mf, scf * mcf * mf.template cast<CF>());

  VERIFY_IS_APPROX(sf * mf.adjoint() * mcf, (sf * mf).template cast<CF>().eval().adjoint() * mcf);
  VERIFY_IS_APPROX(sf * mcf.adjoint() * mf, sf * mcf.adjoint() * mf.template cast<CF>());
  VERIFY_IS_APPROX(sf * mf.adjoint() * mcf.adjoint(), (sf * mf).template cast<CF>().eval().adjoint() * mcf.adjoint());
  VERIFY_IS_APPROX(sf * mcf.adjoint() * mf.adjoint(), sf * mcf.adjoint() * mf.template cast<CF>().adjoint());

  // A complex factor stays outside, so that the kernel conjugates the left operand.
  VERIFY_IS_APPROX(scf * mcf.adjoint() * mf, scf * mcf.adjoint() * mf.template cast<CF>());
  VERIFY_IS_APPROX(scf * mcf.adjoint() * mf.adjoint(), scf * mcf.adjoint() * mf.template cast<CF>().adjoint());

  VERIFY_IS_APPROX(sf * mf * mcf.adjoint(), (sf * mf).template cast<CF>().eval() * mcf.adjoint());
  VERIFY_IS_APPROX(sf * mcf * mf.adjoint(), sf * mcf * mf.template cast<CF>().adjoint());

  // Mixed-type fixed-size compound products (noalias() += / -=) must fall back to the generic
  // (scalar) path: the small-fixed packet cascade only engages when lhs and rhs share a scalar
  // type, otherwise it would read a wrong-width packet out of an operand. See
  // product_packet_cascade_traits::Enable (this previously failed to compile for fixed sizes).
  {
    Mat_cf acc = Mat_cf::Random(size, size), refcf = acc;
    acc.noalias() += mf * mcf;
    refcf += mf.template cast<CF>().eval() * mcf;
    VERIFY_IS_APPROX(acc, refcf);
    acc.noalias() -= mcf * mf;
    refcf -= mcf * mf.template cast<CF>().eval();
    VERIFY_IS_APPROX(acc, refcf);
  }

  VERIFY_IS_APPROX(sf * mf * vcf, (sf * mf).template cast<CF>().eval() * vcf);
  VERIFY_IS_APPROX(scf * mf * vcf, (scf * mf.template cast<CF>()).eval() * vcf);
  VERIFY_IS_APPROX(sf * mcf * vf, sf * mcf * vf.template cast<CF>());
  VERIFY_IS_APPROX(scf * mcf * vf, scf * mcf * vf.template cast<CF>());

  VERIFY_IS_APPROX(sf * vcf.adjoint() * mf, sf * vcf.adjoint() * mf.template cast<CF>().eval());
  VERIFY_IS_APPROX(scf * vcf.adjoint() * mf, scf * vcf.adjoint() * mf.template cast<CF>().eval());
  VERIFY_IS_APPROX(sf * vf.adjoint() * mcf, sf * vf.adjoint().template cast<CF>().eval() * mcf);
  VERIFY_IS_APPROX(scf * vf.adjoint() * mcf, scf * vf.adjoint().template cast<CF>().eval() * mcf);
}

// Mixed-type products in the double / complex<double> family.
template <int SizeAtCompileType>
void mixingtypes_product_d(int size = SizeAtCompileType) {
  using CD = std::complex<double>;
  using Mat_f = Matrix<float, SizeAtCompileType, SizeAtCompileType>;
  using Mat_d = Matrix<double, SizeAtCompileType, SizeAtCompileType>;
  using Mat_cf = Matrix<std::complex<float>, SizeAtCompileType, SizeAtCompileType>;
  using Mat_cd = Matrix<std::complex<double>, SizeAtCompileType, SizeAtCompileType>;
  using Vec_f = Matrix<float, SizeAtCompileType, 1>;
  using Vec_d = Matrix<double, SizeAtCompileType, 1>;
  using Vec_cf = Matrix<std::complex<float>, SizeAtCompileType, 1>;
  using Vec_cd = Matrix<std::complex<double>, SizeAtCompileType, 1>;

  Mat_f mf = Mat_f::Random(size, size);
  Mat_d md = mf.template cast<double>();
  Mat_cf mcf = Mat_cf::Random(size, size);
  Mat_cd mcd = mcf.template cast<complex<double> >();
  Vec_f vf = Vec_f::Random(size, 1);
  Vec_d vd = vf.template cast<double>();
  Vec_cf vcf = Vec_cf::Random(size, 1);
  Vec_cd vcd = vcf.template cast<complex<double> >();
  double sd = internal::random<double>();
  complex<double> scd = internal::random<complex<double> >();

  double epsd = std::sqrt(std::numeric_limits<double>::min EIGEN_EMPTY());

  if (std::abs(sd) < epsd) sd = 1.0;
  if (std::abs(scd) < epsd) scd = CD(1);

  // check matrix-matrix, matrix-vector and compound products
  VERIFY_IS_APPROX(sd * md * mcd, (sd * md).template cast<CD>().eval() * mcd);
  VERIFY_IS_APPROX(sd * mcd * md, sd * mcd * md.template cast<CD>());
  VERIFY_IS_APPROX(scd * md * mcd, scd * md.template cast<CD>().eval() * mcd);
  VERIFY_IS_APPROX(scd * mcd * md, scd * mcd * md.template cast<CD>());

  VERIFY_IS_APPROX(sd * md.adjoint() * mcd, (sd * md).template cast<CD>().eval().adjoint() * mcd);
  VERIFY_IS_APPROX(sd * mcd.adjoint() * md, sd * mcd.adjoint() * md.template cast<CD>());
  VERIFY_IS_APPROX(sd * md.adjoint() * mcd.adjoint(), (sd * md).template cast<CD>().eval().adjoint() * mcd.adjoint());
  VERIFY_IS_APPROX(sd * mcd.adjoint() * md.adjoint(), sd * mcd.adjoint() * md.template cast<CD>().adjoint());
  VERIFY_IS_APPROX(scd * mcd.adjoint() * md, scd * mcd.adjoint() * md.template cast<CD>());
  VERIFY_IS_APPROX(scd * mcd.adjoint() * md.adjoint(), scd * mcd.adjoint() * md.template cast<CD>().adjoint());
  VERIFY_IS_APPROX(sd * md * mcd.adjoint(), (sd * md).template cast<CD>().eval() * mcd.adjoint());
  VERIFY_IS_APPROX(sd * mcd * md.adjoint(), sd * mcd * md.template cast<CD>().adjoint());

  {
    Mat_cd acc = Mat_cd::Random(size, size), refcd = acc;
    acc.noalias() += md * mcd;
    refcd += md.template cast<CD>().eval() * mcd;
    VERIFY_IS_APPROX(acc, refcd);
    acc.noalias() -= mcd * md;
    refcd -= mcd * md.template cast<CD>().eval();
    VERIFY_IS_APPROX(acc, refcd);
  }

  VERIFY_IS_APPROX(sd * md * vcd, (sd * md).template cast<CD>().eval() * vcd);
  VERIFY_IS_APPROX(scd * md * vcd, (scd * md.template cast<CD>()).eval() * vcd);
  VERIFY_IS_APPROX(sd * mcd * vd, sd * mcd * vd.template cast<CD>().eval());
  VERIFY_IS_APPROX(scd * mcd * vd, scd * mcd * vd.template cast<CD>().eval());

  VERIFY_IS_APPROX(sd * vcd.adjoint() * md, sd * vcd.adjoint() * md.template cast<CD>().eval());
  VERIFY_IS_APPROX(scd * vcd.adjoint() * md, scd * vcd.adjoint() * md.template cast<CD>().eval());
  VERIFY_IS_APPROX(sd * vd.adjoint() * mcd, sd * vd.adjoint().template cast<CD>().eval() * mcd);
  VERIFY_IS_APPROX(scd * vd.adjoint() * mcd, scd * vd.adjoint().template cast<CD>().eval() * mcd);

  VERIFY_IS_APPROX(sd * vcd.adjoint() * md.template triangularView<Upper>(),
                   sd * vcd.adjoint() * md.template cast<CD>().eval().template triangularView<Upper>());
  VERIFY_IS_APPROX(scd * vcd.adjoint() * md.template triangularView<Lower>(),
                   scd * vcd.adjoint() * md.template cast<CD>().eval().template triangularView<Lower>());
  VERIFY_IS_APPROX(sd * vcd.adjoint() * md.transpose().template triangularView<Upper>(),
                   sd * vcd.adjoint() * md.transpose().template cast<CD>().eval().template triangularView<Upper>());
  VERIFY_IS_APPROX(scd * vcd.adjoint() * md.transpose().template triangularView<Lower>(),
                   scd * vcd.adjoint() * md.transpose().template cast<CD>().eval().template triangularView<Lower>());
  VERIFY_IS_APPROX(sd * vd.adjoint() * mcd.template triangularView<Lower>(),
                   sd * vd.adjoint().template cast<CD>().eval() * mcd.template triangularView<Lower>());
  VERIFY_IS_APPROX(scd * vd.adjoint() * mcd.template triangularView<Upper>(),
                   scd * vd.adjoint().template cast<CD>().eval() * mcd.template triangularView<Upper>());
  VERIFY_IS_APPROX(sd * vd.adjoint() * mcd.transpose().template triangularView<Lower>(),
                   sd * vd.adjoint().template cast<CD>().eval() * mcd.transpose().template triangularView<Lower>());
  VERIFY_IS_APPROX(scd * vd.adjoint() * mcd.transpose().template triangularView<Upper>(),
                   scd * vd.adjoint().template cast<CD>().eval() * mcd.transpose().template triangularView<Upper>());

  // Not supported yet: trmm
  //   VERIFY_IS_APPROX(sd*mcd*md.template triangularView<Lower>(),  sd*mcd*md.template cast<CD>().eval().template
  //   triangularView<Lower>()); VERIFY_IS_APPROX(scd*mcd*md.template triangularView<Upper>(), scd*mcd*md.template
  //   cast<CD>().eval().template triangularView<Upper>()); VERIFY_IS_APPROX(sd*md*mcd.template triangularView<Lower>(),
  //   sd*md.template cast<CD>().eval()*mcd.template triangularView<Lower>()); VERIFY_IS_APPROX(scd*md*mcd.template
  //   triangularView<Upper>(), scd*md.template cast<CD>().eval()*mcd.template triangularView<Upper>());

  // Not supported yet: symv
  //   VERIFY_IS_APPROX(sd*vcd.adjoint()*md.template selfadjointView<Upper>(),  sd*vcd.adjoint()*md.template
  //   cast<CD>().eval().template selfadjointView<Upper>()); VERIFY_IS_APPROX(scd*vcd.adjoint()*md.template
  //   selfadjointView<Lower>(), scd*vcd.adjoint()*md.template cast<CD>().eval().template selfadjointView<Lower>());
  //   VERIFY_IS_APPROX(sd*vd.adjoint()*mcd.template selfadjointView<Lower>(),  sd*vd.adjoint().template
  //   cast<CD>().eval()*mcd.template selfadjointView<Lower>()); VERIFY_IS_APPROX(scd*vd.adjoint()*mcd.template
  //   selfadjointView<Upper>(), scd*vd.adjoint().template cast<CD>().eval()*mcd.template selfadjointView<Upper>());

  // Not supported yet: symm
  //   VERIFY_IS_APPROX(sd*vcd.adjoint()*md.template selfadjointView<Upper>(),  sd*vcd.adjoint()*md.template
  //   cast<CD>().eval().template selfadjointView<Upper>()); VERIFY_IS_APPROX(scd*vcd.adjoint()*md.template
  //   selfadjointView<Upper>(), scd*vcd.adjoint()*md.template cast<CD>().eval().template selfadjointView<Upper>());
  //   VERIFY_IS_APPROX(sd*vd.adjoint()*mcd.template selfadjointView<Upper>(),  sd*vd.adjoint().template
  //   cast<CD>().eval()*mcd.template selfadjointView<Upper>()); VERIFY_IS_APPROX(scd*vd.adjoint()*mcd.template
  //   selfadjointView<Upper>(), scd*vd.adjoint().template cast<CD>().eval()*mcd.template selfadjointView<Upper>());
}

template <typename Real>
void mixingtypes_zero_power() {
  using Complex = std::complex<Real>;
  // Runtime inputs avoid compiler folding of 0^0 that differs from the library call.
  volatile Real zero = 0;
  volatile Real exponents[5][2] = {{2, 0}, {0, 0}, {-1, 0}, {Real(-0.329765), Real(0.755738)}, {Real(0.5), Real(0.25)}};
  const Array<Real, 5, 1> real_bases = Array<Real, 5, 1>::Constant(Real(zero));
  const Array<Complex, 5, 1> complex_bases = Array<Complex, 5, 1>::Constant(Complex(Real(zero)));
  Array<Complex, 5, 1> complex_exponents;
  for (Index i = 0; i < real_bases.size(); ++i)
    complex_exponents[i] = Complex(Real(exponents[i][0]), Real(exponents[i][1]));
  const Array<Real, 5, 1> real_exponents = complex_exponents.real();
  Array<Complex, 5, 2> expected, member_power, free_power;
  for (Index i = 0; i < real_bases.size(); ++i) {
    // The real/complex std::pow overloads can differ at zero; compare each component, including NaN and Inf.
    expected(i, 0) = std::pow(real_bases[i], complex_exponents[i]);
    expected(i, 1) = std::pow(complex_bases[i], real_exponents[i]);
  }
  member_power.col(0) = real_bases.pow(complex_exponents);
  member_power.col(1) = complex_bases.pow(real_exponents);
  free_power.col(0) = Eigen::pow(real_bases, complex_exponents);
  free_power.col(1) = Eigen::pow(complex_bases, real_exponents);
  VERIFY_IS_CWISE_EQUAL(member_power.real(), expected.real());
  VERIFY_IS_CWISE_EQUAL(member_power.imag(), expected.imag());
  VERIFY_IS_CWISE_EQUAL(free_power.real(), expected.real());
  VERIFY_IS_CWISE_EQUAL(free_power.imag(), expected.imag());
  VERIFY_IS_EQUAL(member_power(0, 0), Complex(0));
  VERIFY_IS_EQUAL(member_power(0, 1), Complex(0));
}

template <typename MatrixType>
MatrixType small_integers() {
  return MatrixType::NullaryExpr([] { return typename MatrixType::Scalar(internal::random<int>(-4, 4)); });
}

// GCC 15.1 and 15.2 with FMA miscompiled small expressions in which one complex product scales several real
// coefficients; see EIGEN_GCC15_NO_SLP. The operands are small integers, so every result is exact however it is
// evaluated, and the reference uses only real arithmetic on separate real and imaginary parts.
template <typename Real, int Rows, int Depth, int Cols>
struct repeated_complex_product {
  using Complex = std::complex<Real>;
  using RealLhs = Matrix<Real, Rows, Depth>;
  using RealRhs = Matrix<Real, Depth, Cols>;
  using ComplexLhs = Matrix<Complex, Rows, Depth>;
  using ComplexRhs = Matrix<Complex, Depth, Cols>;
  using Result = Matrix<Complex, Rows, Cols>;
  using RealResult = Matrix<Real, Rows, Cols>;

  static EIGEN_DONT_INLINE void eval(const Complex& a, const Complex& b, const ComplexLhs& cl, const ComplexRhs& cr,
                                     const RealLhs& rl, const RealRhs& rr, Result* res) {
    res[0] = a * cl * rr;
    res[1] = rl * (a * cr);
    res[2] = (a * b) * rl * rr;
    res[3] = numext::conj(a) * b * (rl * rr);
  }

  static void check(const Result& res, const RealResult& re, const RealResult& im) {
    VERIFY_IS_CWISE_EQUAL(res.real().eval(), re);
    VERIFY_IS_CWISE_EQUAL(res.imag().eval(), im);
  }

  static void run() {
    const RealLhs cl_re = small_integers<RealLhs>(), cl_im = small_integers<RealLhs>(), rl = small_integers<RealLhs>();
    const RealRhs cr_re = small_integers<RealRhs>(), cr_im = small_integers<RealRhs>(), rr = small_integers<RealRhs>();
    const Matrix<Real, 2, 2> ab = small_integers<Matrix<Real, 2, 2>>();
    const Real a_re = ab(0, 0), a_im = ab(1, 0), b_re = ab(0, 1), b_im = ab(1, 1);
    ComplexLhs cl;
    cl.real() = cl_re;
    cl.imag() = cl_im;
    ComplexRhs cr;
    cr.real() = cr_re;
    cr.imag() = cr_im;
    Result res[4];
    eval(Complex(a_re, a_im), Complex(b_re, b_im), cl, cr, rl, rr, res);

    check(res[0], (a_re * cl_re - a_im * cl_im) * rr, (a_re * cl_im + a_im * cl_re) * rr);
    check(res[1], rl * (a_re * cr_re - a_im * cr_im), rl * (a_re * cr_im + a_im * cr_re));
    check(res[2], (a_re * b_re - a_im * b_im) * rl * rr, (a_re * b_im + a_im * b_re) * rl * rr);
    check(res[3], (a_re * b_re + a_im * b_im) * rl * rr, (a_re * b_im - a_im * b_re) * rl * rr);
  }
};

template <typename Real>
void mixingtypes_repeated_complex_product() {
  repeated_complex_product<Real, 1, 2, 4>::run();
  repeated_complex_product<Real, 1, 3, 2>::run();
  repeated_complex_product<Real, 1, 3, 4>::run();
  repeated_complex_product<Real, 2, 2, 1>::run();
  repeated_complex_product<Real, 2, 3, 4>::run();
  repeated_complex_product<Real, 3, 1, 3>::run();
  repeated_complex_product<Real, 4, 3, 1>::run();
}

// Real matrices stored as complex ones have imaginary parts +0. If a product returned -0 there, sqrt, log and arg of
// its negative coefficients would come from the other side of the branch cut.
template <typename RealScalar>
void mixingtypes_zero_imaginary_parts(Index n) {
  using Scalar = std::complex<RealScalar>;
  using RealMatrix = Matrix<RealScalar, Dynamic, Dynamic>;
  using ColMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using RowMatrix = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  const auto verify = [](const auto& x) {
    for (Index j = 0; j < x.cols(); ++j)
      for (Index i = 0; i < x.rows(); ++i) {
        const RealScalar im = numext::imag(x(i, j));
        VERIFY(im == RealScalar(0) && !(std::signbit)(im));
      }
  };
  const RealMatrix b_real = RealMatrix::Random(n, n);
  const ColMatrix a = RealMatrix::Random(n, n).template cast<Scalar>(), b = b_real.template cast<Scalar>();
  const RowMatrix a_row = a;
  const Vector v = b.col(0);

  verify(ColMatrix(a.adjoint() * b_real));
  verify(ColMatrix(a_row.adjoint() * b_real));
  verify(ColMatrix(a.adjoint() * b));
  verify(Vector(a.adjoint() * v));
  verify(Vector(a_row.adjoint() * v));

  ColMatrix c = ColMatrix::Zero(n, n);
  c.template selfadjointView<Lower>().rankUpdate(v.conjugate());
  c.template selfadjointView<Upper>().rankUpdate(v.conjugate());
  verify(c);
  RowMatrix r = RowMatrix::Zero(n, n);
  r.template selfadjointView<Lower>().rankUpdate(v);
  r.template selfadjointView<Upper>().rankUpdate(v);
  verify(r);
}

template <int SizeAtCompileType>
void mixingtypes(int size = SizeAtCompileType) {
  mixingtypes_scalar<SizeAtCompileType>(size);
  mixingtypes_product_f<SizeAtCompileType>(size);
  mixingtypes_product_d<SizeAtCompileType>(size);
}

EIGEN_DECLARE_TEST(mixingtypes) {
  g_called = false;  // Silence -Wunneeded-internal-declaration and set_but_not_used.
  VERIFY(true || g_called);
  CALL_SUBTEST_3(mixingtypes_zero_power<float>());
  CALL_SUBTEST_3(mixingtypes_zero_power<double>());
  CALL_SUBTEST_6(mixingtypes_zero_power<float>());
  CALL_SUBTEST_6(mixingtypes_zero_power<double>());
  for (int i = 0; i < g_repeat; i++) {
    // The fixed sizes stay whole. Only the Dynamic cases are worth three units each: they
    // are the ones that instantiate the full GEMM and GEMV machinery.
    CALL_SUBTEST_1(mixingtypes<3>());
    CALL_SUBTEST_1(mixingtypes_repeated_complex_product<float>());
    CALL_SUBTEST_1(mixingtypes_repeated_complex_product<double>());
    CALL_SUBTEST_2(mixingtypes<4>());
    CALL_SUBTEST_3(mixingtypes_scalar<Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE)));
    CALL_SUBTEST_8(mixingtypes_product_f<Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE)));
    CALL_SUBTEST_9(mixingtypes_product_d<Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE)));

    CALL_SUBTEST_4(mixingtypes<3>());
    CALL_SUBTEST_4(mixingtypes_repeated_complex_product<float>());
    CALL_SUBTEST_4(mixingtypes_repeated_complex_product<double>());
    CALL_SUBTEST_5(mixingtypes<4>());
    CALL_SUBTEST_6(mixingtypes_scalar<Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE)));
    CALL_SUBTEST_10(mixingtypes_product_f<Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE)));
    CALL_SUBTEST_11(mixingtypes_product_d<Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE)));
    CALL_SUBTEST_10(mixingtypes_zero_imaginary_parts<float>(40));
    CALL_SUBTEST_10(mixingtypes_zero_imaginary_parts<float>(41));
    CALL_SUBTEST_11(mixingtypes_zero_imaginary_parts<double>(40));
    CALL_SUBTEST_11(mixingtypes_zero_imaginary_parts<double>(41));
  }
}
