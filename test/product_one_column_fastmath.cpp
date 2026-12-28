// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "product_one_column_helpers.h"

// Under -ffinite-math-only the compiler assumes that sums stay finite, so a floating-point test for an overflow can be
// compiled away, or miss an infinity next to a NaN.
template <typename Scalar>
void product_one_column_fastmath() {
  check_one_column_overflowing_sum<Scalar>();
  check_one_column_finite_like_matrix_kernel<Scalar>();
}

EIGEN_DECLARE_TEST(product_one_column_fastmath) {
  CALL_SUBTEST(product_one_column_fastmath<float>());
  CALL_SUBTEST(product_one_column_fastmath<double>());
  CALL_SUBTEST(product_one_column_fastmath<std::complex<float>>());
  CALL_SUBTEST(product_one_column_fastmath<std::complex<double>>());
}
