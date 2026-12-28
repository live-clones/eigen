// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2010-2017 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "noncommutative_product_helpers.h"

#define CHECK_MMTR(DEST, TRI, OP)                                              \
  {                                                                            \
    ref3 = DEST;                                                               \
    ref2 = ref1 = DEST;                                                        \
    DEST.template triangularView<TRI>() OP;                                    \
    ref1 OP;                                                                   \
    ref2.template triangularView<TRI>() = ref1.template triangularView<TRI>(); \
    VERIFY_IS_APPROX(DEST, ref2);                                              \
                                                                               \
    DEST = ref3;                                                               \
    ref3 = ref2;                                                               \
    ref3.diagonal() = DEST.diagonal();                                         \
    DEST.template triangularView<TRI | ZeroDiag>() OP;                         \
    VERIFY_IS_APPROX(DEST, ref3);                                              \
  }

template <typename Scalar>
void mmtr(int size) {
  using MatrixColMaj = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using MatrixRowMaj = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;

  DenseIndex othersize = internal::random<DenseIndex>(1, 200);

  MatrixColMaj matc = MatrixColMaj::Zero(size, size);
  MatrixRowMaj matr = MatrixRowMaj::Zero(size, size);
  MatrixColMaj ref1(size, size), ref2(size, size), ref3(size, size);

  MatrixColMaj soc(size, othersize);
  soc.setRandom();
  MatrixColMaj osc(othersize, size);
  osc.setRandom();
  MatrixRowMaj sor(size, othersize);
  sor.setRandom();
  MatrixRowMaj osr(othersize, size);
  osr.setRandom();
  MatrixColMaj sqc(size, size);
  sqc.setRandom();
  MatrixRowMaj sqr(size, size);
  sqr.setRandom();

  Scalar s = internal::random<Scalar>();

  CHECK_MMTR(matc, Lower, = s * soc * sor.adjoint());
  CHECK_MMTR(matc, Upper, = s * (soc * soc.adjoint()));
  CHECK_MMTR(matr, Lower, = s * soc * soc.adjoint());
  CHECK_MMTR(matr, Upper, = soc * (s * sor.adjoint()));

  CHECK_MMTR(matc, Lower, += s * soc * soc.adjoint());
  CHECK_MMTR(matc, Upper, += s * (soc * sor.transpose()));
  CHECK_MMTR(matr, Lower, += s * sor * soc.adjoint());
  CHECK_MMTR(matr, Upper, += soc * (s * soc.adjoint()));

  CHECK_MMTR(matc, Lower, -= s * soc * soc.adjoint());
  CHECK_MMTR(matc, Upper, -= s * (osc.transpose() * osc.conjugate()));
  CHECK_MMTR(matr, Lower, -= s * soc * soc.adjoint());
  CHECK_MMTR(matr, Upper, -= soc * (s * soc.adjoint()));

  CHECK_MMTR(matc, Lower, -= s * sqr * sqc.template triangularView<Upper>());
  CHECK_MMTR(matc, Upper, = s * sqc * sqr.template triangularView<Upper>());
  CHECK_MMTR(matc, Lower, += s * sqr * sqc.template triangularView<Lower>());
  CHECK_MMTR(matc, Upper, = s * sqc * sqc.template triangularView<Lower>());

  CHECK_MMTR(matc, Lower, = (s * sqr).template triangularView<Upper>() * sqc);
  CHECK_MMTR(matc, Upper, -= (s * sqc).template triangularView<Upper>() * sqc);
  CHECK_MMTR(matc, Lower, = (s * sqr).template triangularView<Lower>() * sqc);
  CHECK_MMTR(matc, Upper, += (s * sqc).template triangularView<Lower>() * sqc);

  // check aliasing
  ref2 = ref1 = matc;
  ref1 = sqc.adjoint() * matc * sqc;
  ref2.template triangularView<Upper>() = ref1.template triangularView<Upper>();
  matc.template triangularView<Upper>() = sqc.adjoint() * matc * sqc;
  VERIFY_IS_APPROX(matc, ref2);

  ref2 = ref1 = matc;
  ref1 = sqc * matc * sqc.adjoint();
  ref2.template triangularView<Lower>() = ref1.template triangularView<Lower>();
  matc.template triangularView<Lower>() = sqc * matc * sqc.adjoint();
  VERIFY_IS_APPROX(matc, ref2);

  // destination with a non-default inner-stride
  // see bug 1741
  {
    using MatrixX = Matrix<Scalar, Dynamic, Dynamic>;
    MatrixX buffer(2 * size, 2 * size);
    Map<MatrixColMaj, 0, Stride<Dynamic, Dynamic> > map1(buffer.data(), size, size,
                                                         Stride<Dynamic, Dynamic>(2 * size, 2));
    buffer.setZero();
    CHECK_MMTR(map1, Lower, = s * soc * sor.adjoint());
  }
}

// A 1x1 destination makes a vector with a non-unit inner stride a factor of the rank-k kernel.
template <typename Scalar>
void mmtr_strided_vector() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  const Index n = internal::random<Index>(2, 100);
  const Dense big = Dense::Random(3, n);
  const auto row = big.row(1);
  const Dense plainRow = row;
  const Dense b = Dense::Random(n, 1), a = Dense::Random(1, n);
  const Dense c = Dense::Random(1, 1);
  // Two evaluations of c + x y, which can cancel: each has an error of at most about (n + 1) eps (|c| + |x| |y|).
  const auto close = [&](const Dense& actual, const Dense& expected, const Dense& c0, const Dense& x, const Dense& y) {
    const RealScalar bound =
        2 * RealScalar(n + 1) * NumTraits<Scalar>::epsilon() * (numext::abs(c0(0, 0)) + x.norm() * y.norm());
    return numext::abs(actual(0, 0) - expected(0, 0)) <= bound;
  };

  Dense res = c;
  res.template triangularView<Lower>() = row * b;
  VERIFY(close(res, plainRow.lazyProduct(b), Dense::Zero(1, 1), plainRow, b));
  res = c;
  res.template triangularView<Upper>() += a * row.transpose();
  VERIFY(close(res, c + a.lazyProduct(plainRow.transpose()), c, a, plainRow));
  res = c;
  res.template triangularView<Lower>() -= row * row.adjoint();
  VERIFY(close(res, c - plainRow.lazyProduct(plainRow.adjoint()), c, plainRow, plainRow));
}

template <typename MatrixType>
void mmtr_empty_product(Index size) {
  using Scalar = typename MatrixType::Scalar;
  using LhsType = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using RhsType = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;

  LhsType lhs(size, 0);
  RhsType rhs(0, size);

  MatrixType dst = MatrixType::Random(size, size);
  MatrixType ref = dst;

  dst.template triangularView<Lower>() += lhs * rhs;
  VERIFY_IS_APPROX(dst, ref);

  dst.template triangularView<Upper>() -= lhs * rhs;
  VERIFY_IS_APPROX(dst, ref);

  dst.template triangularView<Lower>() = lhs * rhs;
  ref.template triangularView<Lower>().setZero();
  VERIFY_IS_APPROX(dst, ref);

  dst = MatrixType::Random(size, size);
  ref = dst;
  dst.template selfadjointView<Lower>() = lhs * rhs;
  ref.template triangularView<Lower>().setZero();
  VERIFY_IS_APPROX(dst, ref);
}

// See syrk_noncommutative in product_syrk.cpp.
template <int Mode, int Order, int OtherOrder>
void mmtr_noncommutative(Index size, Index depth) {
  using namespace noncommutative_product;
  using Dst = Matrix<Scalar, Dynamic, Dynamic, Order>;
  using Other = Matrix<Scalar, Dynamic, Dynamic, OtherOrder>;
  const Other a = random_matrix<Other>(size, depth), b = random_matrix<Other>(depth, size);
  const Dst initial = random_matrix<Dst>(size, size);
  const Scalar s = random_scalar();
  // Sign 0 assigns the update to the triangle, +1 adds it and -1 subtracts it.
  const auto verify = [&](const Dst& actual, const DenseQ& update, int sign) {
    DenseQ expected = initial;
    for (Index j = 0; j < size; ++j)
      for (Index i = 0; i < size; ++i) {
        if (i == j ? (Mode & ZeroDiag) != 0 : (i > j) != ((Mode & Lower) != 0)) continue;
        expected(i, j) = sign == 0  ? update(i, j)
                         : sign > 0 ? initial(i, j) + update(i, j)
                                    : initial(i, j) - update(i, j);
      }
    VERIFY(DenseQ(actual) == expected);
  };
  const DenseQ ab = product(a, b);

  Dst c = initial;
  c.template triangularView<Mode>() = a * b;
  verify(c, ab, 0);
  c = initial;
  c.template triangularView<Mode>() += a * b;
  verify(c, ab, 1);
  c = initial;
  c.template triangularView<Mode>() -= a * b;
  verify(c, ab, -1);
  c = initial;
  c.template triangularView<Mode>() += s * (a * b);
  verify(c, scale_left(s, ab), 1);
  c = initial;
  c.template triangularView<Mode>() = (s * a) * b;
  verify(c, product(scale_left(s, a), b), 0);
  c = initial;
  c.template triangularView<Mode>() = a * (b * s);
  verify(c, scale_right(ab, s), 0);
}

template <int Mode>
void mmtr_noncommutative_orders() {
  for (Index size : {4, 40})
    for (Index depth : {Index(1), size + 3}) {
      mmtr_noncommutative<Mode, ColMajor, ColMajor>(size, depth);
      mmtr_noncommutative<Mode, ColMajor, RowMajor>(size, depth);
      mmtr_noncommutative<Mode, RowMajor, ColMajor>(size, depth);
      mmtr_noncommutative<Mode, RowMajor, RowMajor>(size, depth);
    }
}

EIGEN_DECLARE_TEST(product_mmtr) {
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((mmtr<float>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_2((mmtr<double>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_3((mmtr<std::complex<float> >(internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2))));
    CALL_SUBTEST_4((mmtr<std::complex<double> >(internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2))));

    CALL_SUBTEST_8(mmtr_strided_vector<float>());
    CALL_SUBTEST_8(mmtr_strided_vector<double>());
    CALL_SUBTEST_8(mmtr_strided_vector<std::complex<double>>());
    CALL_SUBTEST_5((mmtr_empty_product<MatrixXd>(48)));
    CALL_SUBTEST_6((mmtr_empty_product<Matrix<double, Dynamic, Dynamic, RowMajor> >(48)));
  }
  CALL_SUBTEST_7(mmtr_noncommutative_orders<Lower>());
  CALL_SUBTEST_7(mmtr_noncommutative_orders<Upper>());
  CALL_SUBTEST_7(mmtr_noncommutative_orders<StrictlyLower>());
  CALL_SUBTEST_7(mmtr_noncommutative_orders<StrictlyUpper>());
}
