// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// A backend whose blocked kernels need a larger stack panel may raise Eigen's own default limit --
// see the SVE and RVV blocks in ConfigureVectorization.h -- but an explicit EIGEN_STACK_ALLOCATION_LIMIT
// is a caller policy on stack safety and must reach DenseStorage.h and Memory.h unchanged. Rewriting
// one upward turns OBJECT_ALLOCATED_ON_STACK_IS_TOO_BIG off for objects the caller wanted rejected and
// switches internal buffers from the heap back to alloca.
//
// 1 is below anything a backend could derive, so this never passes vacuously, and nothing here
// allocates a fixed-size Eigen object that the limit would then reject.
#define EIGEN_STACK_ALLOCATION_LIMIT 1
#define EIGEN_RUNTIME_NO_MALLOC
#include "main.h"

static_assert(EIGEN_STACK_ALLOCATION_LIMIT == 1, "an explicit EIGEN_STACK_ALLOCATION_LIMIT must survive");

// Memory.h reads the macro at each use rather than through a saved constant, so check the users too.
void check_stack_allocation_is_disabled() {
  VERIFY_IS_EQUAL(int(sizeof(double) * 4 <= EIGEN_STACK_ALLOCATION_LIMIT), 0);
  ei_declare_aligned_stack_constructed_variable(double, buffer, 4, 0);
  VERIFY(buffer != nullptr);
  for (Index i = 0; i < 4; ++i) buffer[i] = double(i);
  for (Index i = 0; i < 4; ++i) VERIFY_IS_EQUAL(buffer[i], double(i));
}

// isApprox evaluates a lazy operand before its scaled fallback, which squares overflowing at 1e200 force; that
// temporary must not be a fixed-size object the limit rejects.
void check_approx_comparison_temporaries() {
  using Vector = Matrix<double, 2, 1>;
  VERIFY(Vector::Constant(1e200).isApprox(Vector::Constant(1e200)));
  VERIFY(!Vector::Constant(1e200).isApprox(Vector::Constant(2e200)));
}

// Triangular product and solver kernels declare internal panel buffers (TriangularMatrixMatrix,
// GeneralMatrixMatrixTriangular, TriangularSolverMatrix); they must fall back to dynamic allocation when
// EIGEN_STACK_ALLOCATION_LIMIT is smaller than the panel size.
template <typename Scalar>
void check_triangular_product_scratch() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  Mat a = Mat::Random(16, 16);
  Mat b = Mat::Random(16, 16);
  Mat c = Mat::Zero(16, 16);
  c.noalias() += a.template triangularView<Lower>() * b;
  c.noalias() += b * a.template triangularView<Upper>();
  c.template triangularView<Lower>() += a * a.adjoint();
  // The same sums through general products of plain matrices, which use none of the panel buffers.
  const Mat a_lower = a.template triangularView<Lower>();
  const Mat a_upper = a.template triangularView<Upper>();
  const Mat a_adjoint_product = a * a.adjoint();
  Mat c_reference = a_lower * b + b * a_upper;
  c_reference.template triangularView<Lower>() += a_adjoint_product;
  VERIFY_IS_APPROX(c, c_reference);
  // A rank update of order 100 spans several diagonal blocks of the kernel, so one call reuses its buffer.
  Mat u = Mat::Random(100, 8);
  const Mat u_adjoint_product = u * u.adjoint();
  Mat s_lower = Mat::Random(100, 100);
  Mat s_upper = s_lower;
  Mat s_lower_reference = s_lower;
  Mat s_upper_reference = s_upper;
  s_lower_reference.template triangularView<Lower>() += Scalar(2) * u_adjoint_product;
  s_upper_reference.template triangularView<Upper>() += Scalar(2) * u_adjoint_product;
  s_lower.template selfadjointView<Lower>().rankUpdate(u, Scalar(2));
  s_upper.template selfadjointView<Upper>().rankUpdate(u, Scalar(2));
  VERIFY_IS_APPROX(s_lower, s_lower_reference);
  VERIFY_IS_APPROX(s_upper, s_upper_reference);
  // Use a non-multiple-of-PacketSize RHS column count to also exercise TriangularSolverMatrix::solve_padded.
  Mat rhs = Mat::Random(16, 3);
  a.diagonal().array() += Scalar(4);
  Mat x = a.template triangularView<Upper>().solve(rhs);
  VERIFY_IS_APPROX(a.template triangularView<Upper>() * x, rhs);
  Matrix<Scalar, Dynamic, Dynamic, RowMajor> a_row = a;
  Mat x_row = a_row.template triangularView<Upper>().solve(rhs);
  VERIFY_IS_APPROX(a_row.template triangularView<Upper>() * x_row, rhs);
}

// Level-2 and level-3 products into the RealView of a strided complex map, which has no direct access. A kernel that
// needs data() and strides runs on a copy of the view. Under this limit every copy goes to the heap, so forbidding heap
// allocations shows which products make none.
template <typename Scalar>
void check_strided_realview_products(Index n) {
  using Complex = std::complex<Scalar>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  const Scalar zero(0), two(2);
  const Mat a = Mat::Random(n, n), b = Mat::Random(n, n);
  const Vec x = Vec::Random(n);
  Matrix<Complex, Dynamic, 1> buffer = Matrix<Complex, Dynamic, 1>::Random((n + 3) * n);
  Map<Matrix<Complex, Dynamic, Dynamic, ColMajor>, 0, Stride<Dynamic, 2>> z(buffer.data(), n / 2, n,
                                                                            Stride<Dynamic, 2>(n + 3, 2));
  auto r = z.realView();
  STATIC_CHECK(!internal::has_direct_access<decltype(r)>::value);
  Mat expected = r;
  // The lambdas below name their captures: under [&], MSVC 14.29 misses a name that only follows a .template call.
  const auto verify = [&](const auto& op) {
    op(r);
    op(expected);
    VERIFY_IS_APPROX(r, expected);
  };
  verify([&a, &b](auto& dst) { dst.noalias() = a * b; });
  verify([&a, &b](auto& dst) { dst.noalias() += a.template triangularView<Lower>() * b; });
  verify([&a, &b](auto& dst) { dst.noalias() -= b * a.template triangularView<UnitUpper>(); });
  verify([&a, &b](auto& dst) { dst.noalias() += a.template selfadjointView<Lower>() * b; });
  verify([&a, &b](auto& dst) { dst.template triangularView<Upper>() += a * b; });
  verify([&a, &b](auto& dst) { dst.template triangularView<StrictlyLower>() = a * b; });
  verify([&a, &two](auto& dst) { dst.template selfadjointView<Lower>().rankUpdate(a, two); });
  verify([&a, &x](auto& dst) { dst.col(1).noalias() += a * x; });
  verify([&a, &x](auto& dst) { dst.row(1).noalias() -= x.transpose() * a; });

  // Zero factors and empty products leave the destination alone, and small triangular products are coefficient-based.
  const Mat empty(n, 0);
  const auto verify_no_copy = [&](const auto& op) {
    internal::set_is_malloc_allowed(false);
    op(r);
    internal::set_is_malloc_allowed(true);
    op(expected);
    VERIFY_IS_APPROX(r, expected);
  };
  verify_no_copy([&a, &b, &zero](auto& dst) { dst.noalias() += a.template triangularView<Lower>() * (zero * b); });
  verify_no_copy([&a, &b, &zero](auto& dst) { dst.noalias() += a.template selfadjointView<Lower>() * (zero * b); });
  verify_no_copy([&a, &b, &zero](auto& dst) { dst.template triangularView<Upper>() += (zero * a) * b; });
  verify_no_copy([&a, &zero](auto& dst) { dst.template selfadjointView<Lower>().rankUpdate(a, zero); });
  verify_no_copy([&a, &zero](auto& dst) { dst.template selfadjointView<Lower>().rankUpdate(zero * a); });
  verify_no_copy([&empty](auto& dst) { dst.template selfadjointView<Lower>().rankUpdate(empty); });
  verify_no_copy([&empty](auto& dst) { dst.template triangularView<Lower>() += empty * empty.transpose(); });
  verify_no_copy([&empty](auto& dst) { dst.noalias() += empty * empty.transpose(); });
  if (3 * n < EIGEN_GEMM_TO_COEFFBASED_THRESHOLD) {
    verify_no_copy([&a, &b](auto& dst) { dst.noalias() += a.template triangularView<Lower>() * b; });
    verify_no_copy([&a, &b](auto& dst) { dst.noalias() -= b * a.template triangularView<UnitUpper>(); });
  }
  verify_no_copy([&a, &b, &zero](auto& dst) { dst.template triangularView<Lower>() = (zero * a) * b; });
  verify_no_copy([&empty](auto& dst) { dst.template triangularView<Upper>() = empty * empty.transpose(); });
  verify_no_copy([&empty](auto& dst) { dst.noalias() = empty * empty.transpose(); });
}

// A product into a fixed-size vector without direct access is buffered: on the heap when its size exceeds the limit.
template <int StorageOrder>
void check_fixed_size_gemv_destination() {
  using Mat = Matrix<double, Dynamic, Dynamic, StorageOrder>;
  const Mat a = Mat::Random(8, 3), at = a.transpose();
  const VectorXd x = VectorXd::Random(3), product = a * x;
  VectorXd y = VectorXd::Random(8);
  Map<Matrix<double, 8, 1>> column(y.data());
  Map<Matrix<double, 1, 8>> row(y.data());
  column.reverse().noalias() = a * x;
  VERIFY_IS_APPROX(y.reverse(), product);
  column.reverse().noalias() += a * x;
  VERIFY_IS_APPROX(y.reverse(), 2 * product);
  // The matrix has a fixed number of rows here, so that the product has a fixed size too.
  column.reverse().noalias() = product + a.template topRows<8>() * x;
  VERIFY_IS_APPROX(y.reverse(), 2 * product);
  row.reverse().noalias() = x.transpose() * at;
  VERIFY_IS_APPROX(y.reverse(), product);
  row.reverse().noalias() += x.transpose() * at;
  VERIFY_IS_APPROX(y.reverse(), 2 * product);
}

// A run-time check can exclude a product whose compile-time sizes never match: at most 4 rows here, and exactly 8. The
// product must still compile.
void check_mismatched_gemv_destination() {
  const MatrixXd a = MatrixXd::Random(8, 3);
  const VectorXd x = VectorXd::Random(3);
  VectorXd y = VectorXd::Ones(8);
  Map<Matrix<double, Dynamic, 1, ColMajor, 4, 1>> bounded(y.data(), 4);
  if (bounded.rows() == a.rows()) bounded.reverse().noalias() = a.topRows<8>() * x;
  VERIFY_IS_CWISE_EQUAL(y, VectorXd::Ones(8));
}

EIGEN_DECLARE_TEST(stack_allocation_limit) {
  CALL_SUBTEST(check_stack_allocation_is_disabled());
  CALL_SUBTEST(check_approx_comparison_temporaries());
  CALL_SUBTEST(check_triangular_product_scratch<float>());
  CALL_SUBTEST(check_triangular_product_scratch<double>());
  CALL_SUBTEST(check_triangular_product_scratch<std::complex<double>>());
  CALL_SUBTEST(check_fixed_size_gemv_destination<ColMajor>());
  CALL_SUBTEST(check_fixed_size_gemv_destination<RowMajor>());
  CALL_SUBTEST(check_mismatched_gemv_destination());
  for (Index n : {4, 40}) {
    CALL_SUBTEST(check_strided_realview_products<float>(n));
    CALL_SUBTEST(check_strided_realview_products<double>(n));
  }
}
