// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2006-2008 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define TEST_ENABLE_TEMPORARY_TRACKING
#define TEST_IGNORE_STACK_ALLOCATED_TEMPORARY
#define EIGEN_TEST_ANNOYING_SCALAR_DONT_THROW
#define EIGEN_RUNTIME_NO_MALLOC

#include <vector>
#include "main.h"
#include "AnnoyingScalar.h"

template <typename Dst, typename Lhs, typename Rhs>
void check_scalar_multiple3(Dst& dst, const Lhs& A, const Rhs& B) {
  VERIFY_EVALUATION_COUNT((dst.noalias() = A * B), 0);
  VERIFY_IS_APPROX(dst, (A.eval() * B.eval()).eval());
  VERIFY_EVALUATION_COUNT((dst.noalias() += A * B), 0);
  VERIFY_IS_APPROX(dst, 2 * (A.eval() * B.eval()).eval());
  VERIFY_EVALUATION_COUNT((dst.noalias() -= A * B), 0);
  VERIFY_IS_APPROX(dst, (A.eval() * B.eval()).eval());
}

template <typename Dst, typename Lhs, typename Rhs, typename S2>
void check_scalar_multiple2(Dst& dst, const Lhs& A, const Rhs& B, S2 s2) {
  CALL_SUBTEST(check_scalar_multiple3(dst, A, B));
  CALL_SUBTEST(check_scalar_multiple3(dst, A, -B));
  CALL_SUBTEST(check_scalar_multiple3(dst, A, s2 * B));
  CALL_SUBTEST(check_scalar_multiple3(dst, A, B * s2));
  CALL_SUBTEST(check_scalar_multiple3(dst, A, (B * s2).conjugate()));
}

template <typename Dst, typename Lhs, typename Rhs, typename S1, typename S2>
void check_scalar_multiple1(Dst& dst, const Lhs& A, const Rhs& B, S1 s1, S2 s2) {
  CALL_SUBTEST(check_scalar_multiple2(dst, A, B, s2));
  CALL_SUBTEST(check_scalar_multiple2(dst, -A, B, s2));
  CALL_SUBTEST(check_scalar_multiple2(dst, s1 * A, B, s2));
  CALL_SUBTEST(check_scalar_multiple2(dst, A * s1, B, s2));
  CALL_SUBTEST(check_scalar_multiple2(dst, (A * s1).conjugate(), B, s2));
}

template <typename MatrixType>
void product_notemporary(const MatrixType& m) {
  /* This test checks the number of temporaries created
   * during the evaluation of a complex expression */
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using RowVectorType = Matrix<Scalar, 1, Dynamic>;
  using ColVectorType = Matrix<Scalar, Dynamic, 1>;
  using ColMajorMatrixType = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using RowMajorMatrixType = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;

  Index rows = m.rows();
  Index cols = m.cols();

  ColMajorMatrixType m1 = MatrixType::Random(rows, cols), m2 = MatrixType::Random(rows, cols), m3(rows, cols);
  RowVectorType rv1 = RowVectorType::Random(rows), rvres(rows);
  ColVectorType cv1 = ColVectorType::Random(cols), cvres(cols);
  RowMajorMatrixType rm3(rows, cols);

  Scalar s1 = internal::random<Scalar>(), s2 = internal::random<Scalar>(), s3 = internal::random<Scalar>();

  Index c0 = internal::random<Index>(4, cols - 8), c1 = internal::random<Index>(8, cols - c0),
        r0 = internal::random<Index>(4, cols - 8), r1 = internal::random<Index>(8, rows - r0);

  VERIFY_EVALUATION_COUNT(m3 = (m1 * m2.adjoint()), 1);
  VERIFY_EVALUATION_COUNT(m3 = (m1 * m2.adjoint()).transpose(), 1);
  VERIFY_EVALUATION_COUNT(m3.noalias() = (m1 * m2.adjoint()).transpose(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = (m1 * m2.transpose()).adjoint(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = m1 * m2.adjoint(), 0);

  VERIFY_EVALUATION_COUNT(m3 = s1 * (m1 * m2.transpose()), 1);
  //   VERIFY_EVALUATION_COUNT( m3 = m3 + s1 * (m1 * m2.transpose()), 1);
  VERIFY_EVALUATION_COUNT(m3.noalias() = s1 * (m1 * m2.transpose()), 0);

  VERIFY_EVALUATION_COUNT(m3 = m3 + (m1 * m2.adjoint()), 1);
  VERIFY_EVALUATION_COUNT(m3 = m3 - (m1 * m2.adjoint()), 1);

  VERIFY_EVALUATION_COUNT(m3 = m3 + (m1 * m2.adjoint()).transpose(), 1);
  VERIFY_EVALUATION_COUNT(m3.noalias() = m3 + (m1 * m2.adjoint()).transpose(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = m3 + (m1 * m2.transpose()).adjoint(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = m3 + m1 * m2.transpose(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() += m3 + m1 * m2.transpose(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() -= m3 + m1 * m2.transpose(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = m3 - m1 * m2.transpose(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() += m3 - m1 * m2.transpose(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() -= m3 - m1 * m2.transpose(), 0);

  VERIFY_EVALUATION_COUNT(m3.noalias() = s1 * m1 * s2 * m2.adjoint(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = s1 * m1 * s2 * (m1 * s3 + m2 * s2).adjoint(), 1);
  VERIFY_EVALUATION_COUNT(m3.noalias() = (s1 * m1).adjoint() * s2 * m2, 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() += s1 * (-m1 * s3).adjoint() * (s2 * m2 * s3), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() -= s1 * (m1.transpose() * m2), 0);

  VERIFY_EVALUATION_COUNT(
      (m3.block(r0, r0, r1, r1).noalias() += -m1.block(r0, c0, r1, c1) * (s2 * m2.block(r0, c0, r1, c1)).adjoint()), 0);
  VERIFY_EVALUATION_COUNT(
      (m3.block(r0, r0, r1, r1).noalias() -= s1 * m1.block(r0, c0, r1, c1) * m2.block(c0, r0, c1, r1)), 0);

  // NOTE this is because the Block expression is not handled yet by our expression analyser
  VERIFY_EVALUATION_COUNT(
      (m3.block(r0, r0, r1, r1).noalias() = s1 * m1.block(r0, c0, r1, c1) * (s1 * m2).block(c0, r0, c1, r1)), 1);

  VERIFY_EVALUATION_COUNT(m3.noalias() -= (s1 * m1).template triangularView<Lower>() * m2, 0);
  VERIFY_EVALUATION_COUNT(rm3.noalias() = (s1 * m1.adjoint()).template triangularView<Upper>() * (m2 + m2), 1);
  VERIFY_EVALUATION_COUNT(rm3.noalias() = (s1 * m1.adjoint()).template triangularView<UnitUpper>() * m2.adjoint(), 0);

  VERIFY_EVALUATION_COUNT(m3.template triangularView<Upper>() = (m1 * m2.adjoint()), 0);
  VERIFY_EVALUATION_COUNT(m3.template triangularView<Upper>() -= (m1 * m2.adjoint()), 0);
  VERIFY_EVALUATION_COUNT(m3.template selfadjointView<Lower>() = m1.template triangularView<Upper>(), 0);
  VERIFY_EVALUATION_COUNT(m3.template selfadjointView<Upper>() = m1.template selfadjointView<Lower>(), 0);
  VERIFY_EVALUATION_COUNT(m3.template selfadjointView<Lower>() =
                              s1 * m1.template selfadjointView<Lower>() + m2.template selfadjointView<Lower>(),
                          0);

  // NOTE this is because the blas_traits require innerstride==1 to avoid a temporary, but that doesn't seem to be
  // actually needed for the triangular products
  VERIFY_EVALUATION_COUNT(
      rm3.col(c0).noalias() = (s1 * m1.adjoint()).template triangularView<UnitUpper>() * (s2 * m2.row(c0)).adjoint(),
      1);

  VERIFY_EVALUATION_COUNT(m1.template triangularView<Lower>().solveInPlace(m3), 0);
  VERIFY_EVALUATION_COUNT(m1.adjoint().template triangularView<Lower>().solveInPlace(m3.transpose()), 0);

  VERIFY_EVALUATION_COUNT(m3.noalias() -= (s1 * m1).adjoint().template selfadjointView<Lower>() * (-m2 * s3).adjoint(),
                          0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = s2 * m2.adjoint() * (s1 * m1.adjoint()).template selfadjointView<Upper>(), 0);
  VERIFY_EVALUATION_COUNT(rm3.noalias() = (s1 * m1.adjoint()).template selfadjointView<Lower>() * m2.adjoint(), 0);

  // NOTE this is because the blas_traits require innerstride==1 to avoid a temporary, but that doesn't seem to be
  // actually needed for the triangular products
  VERIFY_EVALUATION_COUNT(
      m3.col(c0).noalias() = (s1 * m1).adjoint().template selfadjointView<Lower>() * (-m2.row(c0) * s3).adjoint(), 1);
  VERIFY_EVALUATION_COUNT(
      m3.col(c0).noalias() -= (s1 * m1).adjoint().template selfadjointView<Upper>() * (-m2.row(c0) * s3).adjoint(), 1);

  VERIFY_EVALUATION_COUNT(m3.block(r0, c0, r1, c1).noalias() +=
                          m1.block(r0, r0, r1, r1).template selfadjointView<Upper>() * (s1 * m2.block(r0, c0, r1, c1)),
                          0);
  VERIFY_EVALUATION_COUNT(m3.block(r0, c0, r1, c1).noalias() =
                              m1.block(r0, r0, r1, r1).template selfadjointView<Upper>() * m2.block(r0, c0, r1, c1),
                          0);

  VERIFY_EVALUATION_COUNT(m3.template selfadjointView<Lower>().rankUpdate(m2.adjoint()), 0);

  // Here we will get 1 temporary for each resize operation of the lhs operator; resize(r1,c1) would lead to zero
  // temporaries
  m3.resize(1, 1);
  VERIFY_EVALUATION_COUNT(
      m3.noalias() = m1.block(r0, r0, r1, r1).template selfadjointView<Lower>() * m2.block(r0, c0, r1, c1), 1);
  m3.resize(1, 1);
  VERIFY_EVALUATION_COUNT(
      m3.noalias() = m1.block(r0, r0, r1, r1).template triangularView<UnitUpper>() * m2.block(r0, c0, r1, c1), 1);

  // Zero temporaries for lazy products ...
  m3.setRandom(rows, cols);
  VERIFY_EVALUATION_COUNT(Scalar tmp = 0;
                          tmp += Scalar(RealScalar(1)) / (m3.transpose().lazyProduct(m3)).diagonal().sum(), 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = m1.conjugate().lazyProduct(m2.conjugate()), 0);

  // ... and even no temporary for even deeply (>=2) nested products
  VERIFY_EVALUATION_COUNT(Scalar tmp = 0; tmp += Scalar(RealScalar(1)) / (m3.transpose() * m3).diagonal().sum(), 0);
  VERIFY_EVALUATION_COUNT(Scalar tmp = 0;
                          tmp += Scalar(RealScalar(1)) / (m3.transpose() * m3).diagonal().array().abs().sum(), 0);

  // Zero temporaries for ... CoeffBasedProductMode
  VERIFY_EVALUATION_COUNT(
      m3.col(0).template head<5>() * m3.col(0).transpose() + m3.col(0).template head<5>() * m3.col(0).transpose(), 0);

  // Check matrix * vectors
  VERIFY_EVALUATION_COUNT(cvres.noalias() = m1 * cv1, 0);
  VERIFY_EVALUATION_COUNT(cvres.noalias() -= m1 * cv1, 0);
  VERIFY_EVALUATION_COUNT(cvres.noalias() -= m1 * m2.col(0), 0);
  VERIFY_EVALUATION_COUNT(cvres.noalias() -= m1 * rv1.adjoint(), 0);
  VERIFY_EVALUATION_COUNT(cvres.noalias() -= m1 * m2.row(0).transpose(), 0);

  VERIFY_EVALUATION_COUNT(cvres.noalias() = (m1 + m1) * cv1, 0);
  VERIFY_EVALUATION_COUNT(cvres.noalias() = (rm3 + rm3) * cv1, 0);
  VERIFY_EVALUATION_COUNT(cvres.noalias() = (m1 + m1) * (m1 * cv1), 1);
  VERIFY_EVALUATION_COUNT(cvres.noalias() = (rm3 + rm3) * (m1 * cv1), 1);

// Check outer products
#ifdef EIGEN_ALLOCA
  bool temp_via_alloca = static_cast<std::size_t>(m3.rows()) * sizeof(Scalar) <= EIGEN_STACK_ALLOCATION_LIMIT;
#else
  bool temp_via_alloca = false;
#endif
  m3 = cv1 * rv1;
  VERIFY_EVALUATION_COUNT(m3.noalias() = cv1 * rv1, 0);
  VERIFY_EVALUATION_COUNT(m3.noalias() = (cv1 + cv1) * (rv1 + rv1), temp_via_alloca ? 0 : 1);
  VERIFY_EVALUATION_COUNT(m3.noalias() = (m1 * cv1) * (rv1), 1);
  VERIFY_EVALUATION_COUNT(m3.noalias() += (m1 * cv1) * (rv1), 1);
  rm3 = cv1 * rv1;
  VERIFY_EVALUATION_COUNT(rm3.noalias() = cv1 * rv1, 0);
  VERIFY_EVALUATION_COUNT(rm3.noalias() = (cv1 + cv1) * (rv1 + rv1), temp_via_alloca ? 0 : 1);
  VERIFY_EVALUATION_COUNT(rm3.noalias() = (cv1) * (rv1 * m1), 1);
  VERIFY_EVALUATION_COUNT(rm3.noalias() -= (cv1) * (rv1 * m1), 1);
  VERIFY_EVALUATION_COUNT(rm3.noalias() = (m1 * cv1) * (rv1 * m1), 2);
  VERIFY_EVALUATION_COUNT(rm3.noalias() += (m1 * cv1) * (rv1 * m1), 2);

  // Check nested products
  VERIFY_EVALUATION_COUNT(cvres.noalias() = m1.adjoint() * m1 * cv1, 1);
  VERIFY_EVALUATION_COUNT(rvres.noalias() = rv1 * (m1 * m2.adjoint()), 1);

  // exhaustively check all scalar multiple combinations:
  {
    // Generic path:
    check_scalar_multiple1(m3, m1, m2, s1, s2);
    // Force fall back to coeff-based:
    typename ColMajorMatrixType::BlockXpr m3_blck = m3.block(r0, r0, 1, 1);
    check_scalar_multiple1(m3_blck, m1.block(r0, c0, 1, 1), m2.block(c0, r0, 1, 1), s1, s2);
  }
}

template <int Size>
void triangular_product_with_initialized_scalar() {
  constexpr Index kSize = 6;
  using MatrixType = Matrix<AnnoyingScalar, Size, Size, RowMajor>;
  using RhsStorage = Matrix<AnnoyingScalar, Size, 2, RowMajor>;
  using ResultType = Matrix<AnnoyingScalar, Size, 1>;

  const int initial_instances = AnnoyingScalar::instances;
  {
    MatrixType lhs(kSize, kSize);
    RhsStorage rhs_storage(kSize, 2);
    ResultType result(kSize);
    lhs.setOnes();
    rhs_storage.setZero();
    for (Index i = 0; i < kSize; ++i) rhs_storage(i, 0) = AnnoyingScalar(i + 1);

    auto rhs = rhs_storage.col(0);
    STATIC_CHECK((decltype(rhs)::InnerStrideAtCompileTime != 1));
    result.noalias() = lhs.template triangularView<Upper>() * rhs;

    for (Index i = 0; i < kSize; ++i) {
      const int expected = int((i + 1 + kSize) * (kSize - i) / 2);
      VERIFY_IS_EQUAL(result(i), AnnoyingScalar(expected));
    }
  }
  VERIFY_IS_EQUAL(AnnoyingScalar::instances, initial_instances);
}

template <typename Scalar>
void gemv_complex_by_real_notemporary(std::false_type, Index, Index) {}

template <typename Scalar>
void gemv_complex_by_real_notemporary(std::true_type, Index large, Index small) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using ColMat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RealVec = Matrix<RealScalar, Dynamic, 1>;
  using DynVecMap = Map<Vec, 0, InnerStride<Dynamic>>;
  using DynRealVecMap = Map<const RealVec, 0, InnerStride<Dynamic>>;

  ColMat A = ColMat::Random(large, small);
  RealVec xr_buf = RealVec::Random(small);
  Vec dst_buf = Vec::Zero(large);
  DynRealVecMap xr(xr_buf.data(), small, InnerStride<Dynamic>(1));
  DynVecMap dst(dst_buf.data(), large, InnerStride<Dynamic>(1));
  Vec expected = A.lazyProduct(xr_buf.template cast<Scalar>());

  // blas_traits extracts a real factor of xr and a complex factor of A. While their product is real, the kernel applies
  // it and writes to dst directly.
  internal::set_is_malloc_allowed(false);
  VERIFY_EVALUATION_COUNT((dst.noalias() = A * xr), 0);
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_APPROX(dst_buf, expected);
  internal::set_is_malloc_allowed(false);
  VERIFY_EVALUATION_COUNT((dst.noalias() = A * (RealScalar(2) * xr)), 0);
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_APPROX(dst_buf, RealScalar(2) * expected);
  internal::set_is_malloc_allowed(false);
  VERIFY_EVALUATION_COUNT((dst.noalias() += Scalar(RealScalar(3)) * A * xr), 0);
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_APPROX(dst_buf, RealScalar(5) * expected);

  // A real factor of A is not extracted: this product is coefficient-based and needs no temporary either.
  internal::set_is_malloc_allowed(false);
  VERIFY_EVALUATION_COUNT((dst.noalias() += RealScalar(2) * A * xr), 0);
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_APPROX(dst_buf, RealScalar(7) * expected);

  // ComplexByReal with complex alpha needs a temporary vector.
  const Scalar calpha(RealScalar(1.5), RealScalar(-0.75));
  VERIFY_EVALUATION_COUNT((dst.noalias() = calpha * A * xr), 1);
  VERIFY_IS_APPROX(dst_buf, calpha * expected);
  VERIFY_EVALUATION_COUNT((dst.noalias() += calpha * A * xr), 1);
  VERIFY_IS_APPROX(dst_buf, (Scalar(2) * calpha) * expected);

  // An empty product into a row-major block with a compile-time inner stride of one and an outer stride of five.
  Matrix<Scalar, 1, 5, RowMajor> row = Matrix<Scalar, 1, 5, RowMajor>::Ones();
  VERIFY_EVALUATION_COUNT((row.template block<Dynamic, 1>(0, 1, 0, 1).noalias() += A.topRows(0) * xr), 0);
  VERIFY_IS_CWISE_EQUAL(row, (Matrix<Scalar, 1, 5, RowMajor>::Ones()));

  // Strided RealView lacks direct access: verify temporary accounting, sentinels, and strided RHS.
  {
    using RealColMat = Matrix<RealScalar, Dynamic, Dynamic, ColMajor>;
    using RealRowMat = Matrix<RealScalar, Dynamic, Dynamic, RowMajor>;
    const Index c_len = large / 2;
    RealColMat Ar_cm = RealColMat::Random(large, small);
    RealRowMat Ar_rm = Ar_cm;
    RealVec expected_rv = Ar_cm.lazyProduct(xr_buf);
    const Scalar sentinel(RealScalar(7), RealScalar(-5));
    Vec rv_stor = Vec::Constant(c_len * 2, sentinel);
    DynVecMap strided_c(rv_stor.data(), c_len, InnerStride<Dynamic>(2));

    VERIFY_EVALUATION_COUNT((strided_c.realView().noalias() = Ar_cm * xr), 1);
    VERIFY_IS_APPROX(strided_c.realView().matrix(), expected_rv);
    VERIFY_EVALUATION_COUNT((strided_c.realView().noalias() += Ar_cm * xr), 1);
    VERIFY_IS_APPROX(strided_c.realView().matrix(), RealScalar(2) * expected_rv);

    VERIFY_EVALUATION_COUNT((strided_c.realView().noalias() = Ar_rm * xr), 1);
    VERIFY_IS_APPROX(strided_c.realView().matrix(), expected_rv);
    VERIFY_EVALUATION_COUNT((strided_c.realView().noalias() += Ar_rm * xr), 1);
    VERIFY_IS_APPROX(strided_c.realView().matrix(), RealScalar(2) * expected_rv);

    // Combined buffered strided RHS + non-direct Dest allocates two temporaries (RHS and Dest).
    RealVec xr_strided_buf = RealVec::Random(small * 2);
    DynRealVecMap xr_strided(xr_strided_buf.data(), small, InnerStride<Dynamic>(2));
    RealVec expected_rv_strided = Ar_cm.lazyProduct(xr_strided);
    VERIFY_EVALUATION_COUNT((strided_c.realView().noalias() = Ar_rm * xr_strided), 2);
    VERIFY_IS_APPROX(strided_c.realView().matrix(), expected_rv_strided);
    for (Index i = 0; i < c_len; ++i) VERIFY_IS_EQUAL(rv_stor(2 * i + 1), sentinel);

    // Small non-direct RealView stays on the stack when alloca is available within EIGEN_STACK_ALLOCATION_LIMIT.
    const Index small_c_len = small / 2;
    RealColMat Ar_small_cm = RealColMat::Random(small, small);
    RealRowMat Ar_small_rm = Ar_small_cm;
    RealVec expected_rv_small = Ar_small_cm.lazyProduct(xr_buf);
    Vec rv_small_stor = Vec::Constant(small_c_len * 2, sentinel);
    DynVecMap strided_c_small(rv_small_stor.data(), small_c_len, InnerStride<Dynamic>(2));
    bool small_rv_on_stack = false;
#if defined(EIGEN_ALLOCA) && !defined(EIGEN_NO_ALLOCA)
    small_rv_on_stack = std::size_t(small) * sizeof(RealScalar) <= std::size_t(EIGEN_STACK_ALLOCATION_LIMIT);
#endif
    if (small_rv_on_stack) internal::set_is_malloc_allowed(false);
    strided_c_small.realView().noalias() = Ar_small_cm * xr;
    if (small_rv_on_stack) internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(strided_c_small.realView().matrix(), expected_rv_small);
    if (small_rv_on_stack) internal::set_is_malloc_allowed(false);
    strided_c_small.realView().noalias() += Ar_small_cm * xr;
    if (small_rv_on_stack) internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(strided_c_small.realView().matrix(), RealScalar(2) * expected_rv_small);
    if (small_rv_on_stack) internal::set_is_malloc_allowed(false);
    strided_c_small.realView().noalias() = Ar_small_rm * xr;
    if (small_rv_on_stack) internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(strided_c_small.realView().matrix(), expected_rv_small);
    for (Index i = 0; i < small_c_len; ++i) VERIFY_IS_EQUAL(rv_small_stor(2 * i + 1), sentinel);

    // A fixed-size strided RealView avoids heap allocation, reports zero dynamic temporaries, and leaves skipped
    // entries untouched; nomalloc verifies the static destination buffer itself with stack allocation disabled.
    RealColMat Ar_8 = RealColMat::Random(8, 8);
    RealVec xr_8 = RealVec::Random(8);
    RealVec expected_8 = Ar_8.lazyProduct(xr_8);
    Matrix<Scalar, 8, 1> rv_fixed_stor = Matrix<Scalar, 8, 1>::Constant(sentinel);
    Map<Matrix<Scalar, 4, 1>, 0, InnerStride<Dynamic>> strided_c_fixed(rv_fixed_stor.data(), InnerStride<Dynamic>(2));
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((strided_c_fixed.realView().noalias() = Ar_8 * xr_8), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(strided_c_fixed.realView().matrix(), expected_8);
    for (Index i = 0; i < 4; ++i) VERIFY_IS_EQUAL(rv_fixed_stor(2 * i + 1), sentinel);

    // Empty RowMajor GEMV with strided CwiseUnaryView RHS must return early without calling data().
    RealRowMat A_empty_cols(16, 0);
    RealRowMat A_empty_rows(0, small);
    Vec v_empty_stor(0);
    DynVecMap v_empty(v_empty_stor.data(), 0, InnerStride<Dynamic>(2));
    RealVec dst_rm_empty = RealVec::Constant(16, RealScalar(3));
    RealVec dst_rm_zero_rows(0);
    VERIFY_EVALUATION_COUNT((dst_rm_empty.noalias() += A_empty_cols * v_empty.real()), 0);
    VERIFY_IS_EQUAL(dst_rm_empty(0), RealScalar(3));
    VERIFY_EVALUATION_COUNT((dst_rm_zero_rows.noalias() = A_empty_rows * xr), 0);
  }
}

template <typename Scalar>
void gemv_dynamic_unit_stride_notemporary() {
  using ColMat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using RowMat = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RowVec = Matrix<Scalar, 1, Dynamic>;
  using DynVecMap = Map<Vec, 0, InnerStride<Dynamic>>;
  using DynConstVecMap = Map<const Vec, 0, InnerStride<Dynamic>>;
  using DynRowVecMap = Map<RowVec, 0, InnerStride<Dynamic>>;
  using DynConstRowVecMap = Map<const RowVec, 0, InnerStride<Dynamic>>;
  using DynVecRef = Ref<Vec, 0, InnerStride<Dynamic>>;
  using DynConstVecRef = Ref<const Vec, 0, InnerStride<Dynamic>>;

  // Choose an even size strictly above EIGEN_STACK_ALLOCATION_LIMIT so any
  // temporary vector (including RealView) triggers heap allocation on RVV/SVE too.
  using RealScalar = typename NumTraits<Scalar>::Real;
  const Index min_heap = Index(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(RealScalar)) + 64;
  const Index large = (std::max)(Index(128), min_heap + (min_heap & 1));
  const Index small = 8;
  const Scalar sentinel(7);

  // ColMajor A * rhs and dynamic-inner-stride dst / rhs with runtime innerStride() == 1 (including +1 unaligned).
  {
    ColMat A = ColMat::Random(large, small);
    Vec rhs_buf = Vec::Random(small + 1);
    Vec dst_buf = Vec::Zero(large + 1);
    DynConstVecMap rhs(rhs_buf.data(), small, InnerStride<Dynamic>(1));
    DynVecMap dst(dst_buf.data(), large, InnerStride<Dynamic>(1));
    Vec expected = A.lazyProduct(rhs_buf.head(small));

    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst.noalias() = A * rhs), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_buf.head(large), expected);

    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst.noalias() += Scalar(2) * A * rhs), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_buf.head(large), Scalar(3) * expected);

    DynConstVecMap rhs_u(rhs_buf.data() + 1, small, InnerStride<Dynamic>(1));
    DynVecMap dst_u(dst_buf.data() + 1, large, InnerStride<Dynamic>(1));
    Vec expected_u = A.lazyProduct(rhs_buf.tail(small));
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst_u.noalias() = A * rhs_u), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_buf.tail(large), expected_u);

    // 2D runtime-vector Matrix (cols == 1) with dynamic inner stride == 1.
    ColMat dst_2d_buf = ColMat::Zero(large, 1);
    Map<ColMat, 0, InnerStride<Dynamic>> dst_2d(dst_2d_buf.data(), large, 1, InnerStride<Dynamic>(1));
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst_2d.noalias() = A * rhs), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_2d_buf.col(0), expected);

    // Also test Ref<..., InnerStride<Dynamic>>.
    DynConstVecRef rhs_ref(rhs_buf.head(small));
    DynVecRef dst_ref(dst_buf.head(large));
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst_ref.noalias() = A * rhs_ref), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_buf.head(large), expected);

    // Negative control: stride == 2 must allocate a temporary on both = and +=, keeping odd sentinels intact.
    Vec dst_strided_buf = Vec::Constant(large * 2, sentinel);
    DynVecMap dst_strided(dst_strided_buf.data(), large, InnerStride<Dynamic>(2));
    VERIFY_EVALUATION_COUNT((dst_strided.noalias() = A * rhs), 1);
    VERIFY_IS_APPROX(dst_strided, expected);
    VERIFY_EVALUATION_COUNT((dst_strided.noalias() += Scalar(2) * A * rhs), 1);
    VERIFY_IS_APPROX(dst_strided, Scalar(3) * expected);
    for (Index i = 0; i < large; ++i) VERIFY_IS_EQUAL(dst_strided_buf(2 * i + 1), sentinel);

    // An empty product or a zero factor leaves a buffered destination untouched, negative zeros included.
    dst_strided.setConstant(-Scalar(RealScalar(0)));
    VERIFY_EVALUATION_COUNT((dst_strided.noalias() += A.leftCols(0) * rhs.head(0)), 0);
    VERIFY_EVALUATION_COUNT((dst_strided.noalias() += Scalar(0) * A * rhs), 0);
    for (Index i = 0; i < large; ++i) {
      VERIFY(numext::is_exactly_zero(dst_strided(i)));
      VERIFY((numext::signbit)(numext::real(dst_strided(i))));
    }

    // Non-direct destinations without .data(): reverse() and IndexedView (1 temporary, not 2).
    Vec dst_rev_buf = Vec::Zero(large);
    std::vector<Index> idx(static_cast<std::size_t>(large));
    for (Index i = 0; i < large; ++i) idx[std::size_t(i)] = large - 1 - i;
    Vec dst_idx_buf = Vec::Zero(large);

    VERIFY_EVALUATION_COUNT((dst_rev_buf.reverse().noalias() = A * rhs), 1);
    VERIFY_IS_APPROX(dst_rev_buf.reverse(), expected);
    VERIFY_EVALUATION_COUNT((dst_rev_buf.reverse().noalias() += A * rhs), 1);
    VERIFY_IS_APPROX(dst_rev_buf.reverse(), Scalar(2) * expected);
    VERIFY_EVALUATION_COUNT((dst_idx_buf(idx).noalias() = A * rhs), 1);
    VERIFY_IS_APPROX(dst_idx_buf.reverse(), expected);
    VERIFY_EVALUATION_COUNT((dst_idx_buf(idx).noalias() += A * rhs), 1);
    VERIFY_IS_APPROX(dst_idx_buf.reverse(), Scalar(2) * expected);

    RowMat A_rm_tall = RowMat::Random(large, small);
    Vec expected_rm_tall = A_rm_tall.lazyProduct(rhs_buf.head(small));
    dst_rev_buf.setZero();
    dst_idx_buf.setZero();
    VERIFY_EVALUATION_COUNT((dst_rev_buf.reverse().noalias() = A_rm_tall * rhs), 1);
    VERIFY_IS_APPROX(dst_rev_buf.reverse(), expected_rm_tall);
    VERIFY_EVALUATION_COUNT((dst_rev_buf.reverse().noalias() += A_rm_tall * rhs), 1);
    VERIFY_IS_APPROX(dst_rev_buf.reverse(), Scalar(2) * expected_rm_tall);
    VERIFY_EVALUATION_COUNT((dst_idx_buf(idx).noalias() = A_rm_tall * rhs), 1);
    VERIFY_IS_APPROX(dst_idx_buf.reverse(), expected_rm_tall);
    VERIFY_EVALUATION_COUNT((dst_idx_buf(idx).noalias() += A_rm_tall * rhs), 1);
    VERIFY_IS_APPROX(dst_idx_buf.reverse(), Scalar(2) * expected_rm_tall);

    // Empty products into non-direct destinations avoid allocating a scratch buffer.
    dst_rev_buf.setConstant(sentinel);
    Vec dst_empty(0);
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst_rev_buf.reverse().noalias() = A.leftCols(0) * rhs.head(0)), 0);
    VERIFY_EVALUATION_COUNT((dst_empty.reverse().noalias() = A.topRows(0) * rhs), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_CWISE_EQUAL(dst_rev_buf, Vec::Zero(large));

    // Small non-direct destinations avoid heap allocation when alloca fits within EIGEN_STACK_ALLOCATION_LIMIT.
    ColMat A_small_cm = ColMat::Random(small, small);
    RowMat A_small_rm = A_small_cm;
    Vec expected_small = A_small_cm.lazyProduct(rhs_buf.head(small));
    RowVec expected_row_small = rhs_buf.head(small).transpose().lazyProduct(A_small_cm);
    Vec dst_rev_small = Vec::Constant(small, sentinel);
    Vec dst_idx_small = Vec::Constant(small, sentinel);
    RowVec dst_row_rev_small = RowVec::Constant(small, sentinel);
    const std::vector<Index> idx_small = {0, 2, 0, 1, 2, 2, 0, 1};
    bool small_on_stack = false;
#if defined(EIGEN_ALLOCA) && !defined(EIGEN_NO_ALLOCA)
    small_on_stack = std::size_t(small) * sizeof(Scalar) <= std::size_t(EIGEN_STACK_ALLOCATION_LIMIT);
#endif
    if (small_on_stack) internal::set_is_malloc_allowed(false);
    dst_rev_small.reverse().noalias() = A_small_cm * rhs;
    if (small_on_stack) internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_rev_small.reverse(), expected_small);
    if (small_on_stack) internal::set_is_malloc_allowed(false);
    dst_rev_small.reverse().noalias() += A_small_cm * rhs;
    if (small_on_stack) internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_rev_small.reverse(), Scalar(2) * expected_small);
    if (small_on_stack) internal::set_is_malloc_allowed(false);
    dst_rev_small.reverse().noalias() = A_small_rm * rhs;
    dst_idx_small(idx_small).noalias() = A_small_cm * rhs;
    dst_row_rev_small.reverse().noalias() = rhs.transpose() * A_small_cm;
    if (small_on_stack) internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_rev_small.reverse(), expected_small);
    VERIFY_IS_APPROX(dst_row_rev_small.reverse(), expected_row_small);
    Vec expected_idx_small(3);
    expected_idx_small << expected_small(6), expected_small(7), expected_small(5);
    VERIFY_IS_APPROX(dst_idx_small.head(3), expected_idx_small);
    for (Index i = 3; i < small; ++i) VERIFY_IS_EQUAL(dst_idx_small(i), sentinel);

    // 2D RowMajor cols == 1 destination (Bug 1166): unit outer stride is direct, stride 2 or block buffers.
    ColMat A_col1 = ColMat::Random(large, 1);
    Vec x_col1_buf = Vec::Random(1);
    DynConstVecMap x_col1(x_col1_buf.data(), 1, InnerStride<Dynamic>(1));
    Vec expected_col1 = A_col1.lazyProduct(x_col1_buf);
    RowMat dst_rm_2d_buf = RowMat::Zero(large, 1);
    Map<RowMat, 0, OuterStride<Dynamic>> dst_rm_2d_unit(dst_rm_2d_buf.data(), large, 1, OuterStride<Dynamic>(1));
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst_rm_2d_unit.noalias() = A * rhs), 0);
    VERIFY_EVALUATION_COUNT((dst_rm_2d_unit.noalias() += A_col1 * x_col1), 0);
    VERIFY_EVALUATION_COUNT((dst_rm_2d_unit.noalias() += A_rm_tall * rhs), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_rm_2d_buf.col(0), expected + expected_col1 + expected_rm_tall);

    RowMat dst_rm_2d_padded = RowMat::Constant(large, 2, sentinel);
    Map<RowMat, 0, OuterStride<Dynamic>> dst_rm_2d_strided(dst_rm_2d_padded.data(), large, 1, OuterStride<Dynamic>(2));
    VERIFY_EVALUATION_COUNT((dst_rm_2d_strided.noalias() = A * rhs), 1);
    VERIFY_EVALUATION_COUNT((dst_rm_2d_strided.noalias() += A_col1 * x_col1), 1);
    // RowMajor GEMV supports arbitrary destination rowStride directly without buffering dest.
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst_rm_2d_strided.noalias() += A_rm_tall * rhs), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_rm_2d_padded.col(0), expected + expected_col1 + expected_rm_tall);
    for (Index i = 0; i < large; ++i) VERIFY_IS_EQUAL(dst_rm_2d_padded(i, 1), sentinel);

    dst_rm_2d_padded.col(0).setZero();
    VERIFY_EVALUATION_COUNT((dst_rm_2d_padded.block(0, 0, large, 1).noalias() = A * rhs), 1);
    VERIFY_IS_APPROX(dst_rm_2d_padded.col(0), expected);
  }

  // RowMajor A * rhs with large K and runtime innerStride() == 1 on rhs (including +1 unaligned and stride == 2).
  {
    RowMat A = RowMat::Random(small, large);
    Vec rhs_buf = Vec::Random(large + 1);
    Vec dst_buf = Vec::Zero(small);
    DynConstVecMap rhs(rhs_buf.data(), large, InnerStride<Dynamic>(1));
    DynVecMap dst(dst_buf.data(), small, InnerStride<Dynamic>(1));
    Vec expected = A.lazyProduct(rhs_buf.head(large));

    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst.noalias() = A * rhs), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_buf, expected);

    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst.noalias() -= A * rhs), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_MUCH_SMALLER_THAN(dst_buf, expected);

    DynConstVecMap rhs_u(rhs_buf.data() + 1, large, InnerStride<Dynamic>(1));
    Vec expected_u = A.lazyProduct(rhs_buf.tail(large));
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((dst.noalias() = A * rhs_u), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(dst_buf, expected_u);

    Vec rhs_strided_buf = Vec::Random(large * 2);
    DynConstVecMap rhs_strided(rhs_strided_buf.data(), large, InnerStride<Dynamic>(2));
    VERIFY_EVALUATION_COUNT((dst.noalias() = A * rhs_strided), 1);
    VERIFY_IS_APPROX(dst_buf, A.lazyProduct(rhs_strided));
    VERIFY_EVALUATION_COUNT((dst.noalias() = A * rhs_strided_buf(seqN(1, large, 2))), 1);
    VERIFY_IS_APPROX(dst_buf, A.lazyProduct(rhs_strided_buf(seqN(1, large, 2))));
  }

  // OnTheLeft (row_vec * Matrix) with runtime innerStride() == 1.
  {
    ColMat A_col = ColMat::Random(large, small);
    RowMat A_row = RowMat::Random(small, large);
    RowVec rv_large_buf = RowVec::Random(large);
    RowVec rv_small_buf = RowVec::Random(small);
    RowVec res_small_buf = RowVec::Zero(small);
    RowVec res_large_buf = RowVec::Zero(large);

    DynConstRowVecMap rv_large(rv_large_buf.data(), large, InnerStride<Dynamic>(1));
    DynConstRowVecMap rv_small(rv_small_buf.data(), small, InnerStride<Dynamic>(1));
    DynRowVecMap res_small(res_small_buf.data(), small, InnerStride<Dynamic>(1));
    DynRowVecMap res_large(res_large_buf.data(), large, InnerStride<Dynamic>(1));

    RowVec expected_col = rv_large_buf.lazyProduct(A_col);
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((res_small.noalias() = rv_large * A_col), 0);
    VERIFY_EVALUATION_COUNT((res_small.noalias() += rv_large * A_col), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(res_small_buf, Scalar(2) * expected_col);

    RowVec expected_row = rv_small_buf.lazyProduct(A_row);
    internal::set_is_malloc_allowed(false);
    VERIFY_EVALUATION_COUNT((res_large.noalias() = rv_small * A_row), 0);
    VERIFY_EVALUATION_COUNT((res_large.noalias() += rv_small * A_row), 0);
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(res_large_buf, Scalar(2) * expected_row);
  }

  gemv_complex_by_real_notemporary<Scalar>(internal::bool_constant<NumTraits<Scalar>::IsComplex>(), large, small);
}

// A destination can map several coefficients to one address, through a repeated index or a zero inner stride. An
// accumulation keeps every contribution to that address, as it does without noalias(); an assignment to a repeated
// index keeps the last one. All values are small integers, so the results are exact.
template <typename Scalar, int StorageOrder>
void gemv_repeated_destination_coefficients(const Scalar& alpha) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Mat = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RealVec = Matrix<RealScalar, Dynamic, 1>;

  const std::vector<Index> idx{0, 2, 0, 1, 2, 2, 0, 1, 0};
  const Index rows = static_cast<Index>(idx.size());
  const Index cols_list[] = {1, 5};
  for (Index cols : cols_list) {
    const Mat A = Mat::NullaryExpr(
        rows, cols, [](Index i, Index j) { return Scalar(static_cast<RealScalar>(1 + (3 * i + 5 * j) % 7)); });
    const RealVec xr =
        RealVec::NullaryExpr(cols, [](Index j) { return static_cast<RealScalar>(j % 2 == 0 ? j + 2 : -j); });
    const Vec& x = xr.template cast<Scalar>();
    const Vec y0 = Vec::Constant(3, Scalar(100));
    const Vec b = Vec::NullaryExpr(rows, [](Index i) { return Scalar(static_cast<RealScalar>(2 * i - 5)); });
    Vec sum = Vec::Zero(3), last = Vec::Zero(3), last_add = Vec::Zero(3), last_sub = Vec::Zero(3);
    for (Index i = 0; i < rows; ++i) {
      Scalar p(0);
      for (Index j = 0; j < cols; ++j) p += A(i, j) * x(j);
      sum(idx[std::size_t(i)]) += p;
      last(idx[std::size_t(i)]) = p;
      last_add(idx[std::size_t(i)]) = b(i) + p;
      last_sub(idx[std::size_t(i)]) = b(i) - alpha * p;
    }
    const Vec y_add = y0 + sum;
    const Vec y_sub = y0 - alpha * sum;

    Vec y = y0;
    y(idx).noalias() += A * x;
    VERIFY_IS_CWISE_EQUAL(y, y_add);
    y = y0;
    y(idx).noalias() -= alpha * A * x;
    VERIFY_IS_CWISE_EQUAL(y, y_sub);
    y = y0;
    y(idx).noalias() -= alpha * A * xr;
    VERIFY_IS_CWISE_EQUAL(y, y_sub);
    y = y0;
    y(idx).transpose().noalias() += x.transpose() * A.transpose();
    VERIFY_IS_CWISE_EQUAL(y, y_add);
    y = y0;
    y(idx).noalias() = A * x;
    VERIFY_IS_CWISE_EQUAL(y, last);
    y = y0;
    y(idx).noalias() = (A + A) * x;
    VERIFY_IS_CWISE_EQUAL(y, last + last);
    y = y0;
    y(idx).noalias() = b + A * x;
    VERIFY_IS_CWISE_EQUAL(y, last_add);
    y = y0;
    y(idx).noalias() = b - alpha * A * x;
    VERIFY_IS_CWISE_EQUAL(y, last_sub);
    y = y0;
    y(idx).transpose().noalias() = b.transpose() + x.transpose() * A.transpose();
    VERIFY_IS_CWISE_EQUAL(y, last_add);

    // An Array destination does not accept a matrix expression through its operators.
    Array<Scalar, Dynamic, 1> a = y0.array();
    auto a_idx = a(idx);
    internal::call_assignment_no_alias(a_idx, A * x, internal::add_assign_op<Scalar, Scalar>());
    VERIFY_IS_CWISE_EQUAL(a.matrix(), y_add);
    a = y0.array();
    internal::call_assignment_no_alias(a_idx, A * x);
    VERIFY_IS_CWISE_EQUAL(a.matrix(), last);

    Scalar v = y0(0);
    Map<Vec, 0, InnerStride<>> v_repeated(&v, rows, InnerStride<>(0));
    v_repeated.noalias() += A * x;
    VERIFY_IS_EQUAL(v, y0(0) + sum.sum());
    v = y0(0);
    v_repeated.noalias() -= alpha * A * xr;
    VERIFY_IS_EQUAL(v, y0(0) - alpha * sum.sum());
  }
}

// The same for matrix products, with sizes above the threshold of the coefficient-based path. With cols == 1, the
// result is a vector at run time only.
template <typename Scalar, int StorageOrder>
void gemm_repeated_destination_coefficients(Index cols) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Mat = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  const Index size = 24, rows = 5;
  const auto value = [](Index i, Index j) { return Scalar(static_cast<RealScalar>((3 * i + 5 * j) % 7)); };
  const Mat A = Mat::NullaryExpr(size, size, value), B = Mat::NullaryExpr(size, cols, value);
  const Mat C = Mat::NullaryExpr(size, cols, value), product = A.lazyProduct(B);
  const Mat y0 = Mat::Constant(rows, cols, Scalar(100));
  std::vector<Index> idx;
  Mat sum = Mat::Zero(rows, cols), last(rows, cols), last_sub(rows, cols);
  for (Index i = 0; i < size; ++i) {
    const Index row = i % rows;
    idx.push_back(row);
    sum.row(row) += product.row(i);
    last.row(row) = product.row(i);
    last_sub.row(row) = C.row(i) - product.row(i);
  }
  Mat y = y0, z = y0.transpose();
  y(idx, placeholders::all).noalias() += A * B;
  VERIFY_IS_CWISE_EQUAL(y, y0 + sum);
  y(idx, placeholders::all).noalias() -= A * B;
  VERIFY_IS_CWISE_EQUAL(y, y0);
  y(idx, placeholders::all).noalias() = A * B;
  VERIFY_IS_CWISE_EQUAL(y, last);
  y(idx, placeholders::all).noalias() = C - A * B;
  VERIFY_IS_CWISE_EQUAL(y, last_sub);
  z(placeholders::all, idx).noalias() += B.transpose() * A.transpose();
  VERIFY_IS_CWISE_EQUAL(z, (y0 + sum).transpose());
  z(placeholders::all, idx).noalias() = B.transpose() * A.transpose();
  VERIFY_IS_CWISE_EQUAL(z, last.transpose());
}

EIGEN_DECLARE_TEST(product_notemporary) {
  CALL_SUBTEST_5((triangular_product_with_initialized_scalar<6>()));
  CALL_SUBTEST_5((triangular_product_with_initialized_scalar<Dynamic>()));
  CALL_SUBTEST_6(gemv_dynamic_unit_stride_notemporary<float>());
  CALL_SUBTEST_6(gemv_dynamic_unit_stride_notemporary<double>());
  CALL_SUBTEST_7(gemv_dynamic_unit_stride_notemporary<std::complex<float>>());
  CALL_SUBTEST_8(gemv_dynamic_unit_stride_notemporary<std::complex<double>>());
  CALL_SUBTEST_9((gemv_repeated_destination_coefficients<int, ColMajor>(3)));
  CALL_SUBTEST_9((gemv_repeated_destination_coefficients<float, RowMajor>(3.0f)));
  CALL_SUBTEST_9((gemv_repeated_destination_coefficients<double, ColMajor>(3.0)));
  CALL_SUBTEST_9((gemv_repeated_destination_coefficients<double, RowMajor>(3.0)));
  CALL_SUBTEST_9(
      (gemv_repeated_destination_coefficients<std::complex<float>, ColMajor>(std::complex<float>(2.0f, 3.0f))));
  CALL_SUBTEST_9(
      (gemv_repeated_destination_coefficients<std::complex<double>, RowMajor>(std::complex<double>(2.0, 3.0))));
  CALL_SUBTEST_9((gemm_repeated_destination_coefficients<double, ColMajor>(1)));
  CALL_SUBTEST_9((gemm_repeated_destination_coefficients<double, RowMajor>(1)));
  CALL_SUBTEST_9((gemm_repeated_destination_coefficients<std::complex<float>, ColMajor>(1)));
  CALL_SUBTEST_9((gemm_repeated_destination_coefficients<double, ColMajor>(20)));
  CALL_SUBTEST_9((gemm_repeated_destination_coefficients<double, RowMajor>(20)));
  CALL_SUBTEST_9((gemm_repeated_destination_coefficients<std::complex<float>, ColMajor>(20)));

  int s;
  for (int i = 0; i < g_repeat; i++) {
    s = internal::random<int>(16, EIGEN_TEST_MAX_SIZE);
    CALL_SUBTEST_1(product_notemporary(MatrixXf(s, s)));
    CALL_SUBTEST_2(product_notemporary(MatrixXd(s, s)));
    TEST_SET_BUT_UNUSED_VARIABLE(s);

    s = internal::random<int>(16, EIGEN_TEST_MAX_SIZE / 2);
    CALL_SUBTEST_3(product_notemporary(MatrixXcf(s, s)));
    CALL_SUBTEST_4(product_notemporary(MatrixXcd(s, s)));
    TEST_SET_BUT_UNUSED_VARIABLE(s);
  }
}
