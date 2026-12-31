// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// cwiseQuotient() with a complex dividend and a divisor of its real type divides both parts by the divisor.

#include "main.h"
#include <Eigen/Sparse>

// Bit for bit, except that any NaN matches any NaN. Value-changing optimizations allow neither, so allow rounding
// there.
template <typename Real>
bool same_value(Real a, Real b) {
#ifdef __FAST_MATH__
  return numext::abs(a - b) <= Real(4) * NumTraits<Real>::epsilon() * numext::abs(b);
#else
  if ((numext::isnan)(b)) return (numext::isnan)(a);
  return a == b && std::signbit(a) == std::signbit(b);
#endif
}

template <typename Actual, typename Z, typename R>
void verify_parts_divided(const Actual& actual, const Z& z, const R& r) {
  VERIFY_IS_EQUAL(actual.rows(), z.rows());
  VERIFY_IS_EQUAL(actual.cols(), z.cols());
  for (Index j = 0; j < z.cols(); ++j) {
    for (Index i = 0; i < z.rows(); ++i) {
      VERIFY(same_value(numext::real(actual.coeff(i, j)), numext::real(z.coeff(i, j)) / r.coeff(i, j)));
      VERIFY(same_value(numext::imag(actual.coeff(i, j)), numext::imag(z.coeff(i, j)) / r.coeff(i, j)));
    }
  }
}

template <typename Real>
void cwise_quotient_shapes() {
  using Complex = std::complex<Real>;
  using MatrixXc = Matrix<Complex, Dynamic, Dynamic>;
  using MatrixXr = Matrix<Real, Dynamic, Dynamic>;

  const Index rows = internal::random<Index>(1, 40);
  const Index cols = internal::random<Index>(1, 40);
  const MatrixXc z = MatrixXc::Random(rows, cols);
  const MatrixXr r = MatrixXr::Random(rows, cols).array().abs() + Real(0.5);

  // The expression type is that of a complex divisor.
  STATIC_CHECK((std::is_same<std::decay_t<decltype(z.cwiseQuotient(r).functor())>,
                             internal::scalar_quotient_op<Complex>>::value));
  // Divisors of other types still convert to complex.
  const internal::scalar_quotient_op<Complex> op{};
  VERIFY_IS_APPROX(op(Complex(2, 4), 2), Complex(1, 2));
  VERIFY_IS_APPROX(op(Complex(2, 4), Complex(0, 2)), Complex(2, -1));

  verify_parts_divided(MatrixXc(z.cwiseQuotient(r)), z, r);
  verify_parts_divided(MatrixXc(z.col(0).cwiseQuotient(r.col(0).cwiseAbs())), z.col(0), r.col(0));
  verify_parts_divided(z.array().cwiseQuotient(r.array()).eval(), z, r);

  // Sparse operands with the same pattern.
  const SparseMatrix<Complex> sparse_z = z.sparseView();
  const SparseMatrix<Real> sparse_r = r.sparseView();
  const SparseMatrix<Complex> sparse_q = sparse_z.cwiseQuotient(sparse_r);
  VERIFY_IS_EQUAL(sparse_q.nonZeros(), sparse_z.nonZeros());
  verify_parts_divided(MatrixXc(sparse_q), z, r);
}

#ifndef __FAST_MATH__
// Zeros, infinities, NaNs, the ends of the range and subnormals in every position.
template <typename Real>
void cwise_quotient_special_values() {
  using Complex = std::complex<Real>;
  const Real inf = NumTraits<Real>::infinity();
  const Real nan = NumTraits<Real>::quiet_NaN();
  const Real highest = NumTraits<Real>::highest();
  const Real tiny = (std::numeric_limits<Real>::min)();
  const Real denorm = std::numeric_limits<Real>::denorm_min();
  const Real values[] = {Real(0),    Real(1),  Real(3),  highest,  tiny,  denorm,  inf, nan,
                         Real(-0.0), Real(-1), Real(-3), -highest, -tiny, -denorm, -inf};
  constexpr Index kValues = sizeof(values) / sizeof(values[0]);
  Array<Complex, Dynamic, 1> z(kValues * kValues * kValues);
  Array<Real, Dynamic, 1> r(z.size());
  Index k = 0;
  for (Index a = 0; a < kValues; ++a) {
    for (Index b = 0; b < kValues; ++b) {
      for (Index c = 0; c < kValues; ++c, ++k) {
        z(k) = Complex(values[a], values[b]);
        r(k) = values[c];
      }
    }
  }
  verify_parts_divided(z.matrix().cwiseQuotient(r.matrix()).eval(), z, r);
}
#endif

EIGEN_DECLARE_TEST(cwise_complex_real) {
  for (int i = 0; i < g_repeat; ++i) {
    CALL_SUBTEST_1(cwise_quotient_shapes<float>());
    CALL_SUBTEST_2(cwise_quotient_shapes<double>());
  }
#ifndef __FAST_MATH__
  CALL_SUBTEST_1(cwise_quotient_special_values<float>());
  CALL_SUBTEST_2(cwise_quotient_special_values<double>());
#endif
}
