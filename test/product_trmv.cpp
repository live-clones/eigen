// This file is triangularView of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "product_one_column_helpers.h"

template <typename MatrixType>
void trmv(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  using VectorType = Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>;

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType m1 = MatrixType::Random(rows, cols), m3(rows, cols);
  VectorType v1 = VectorType::Random(rows);

  Scalar s1 = internal::random<Scalar>();

  m1 = MatrixType::Random(rows, cols);

  // check with a column-major matrix
  m3 = m1.template triangularView<Eigen::Lower>();
  VERIFY(verifyProduct(m3 * v1, m1.template triangularView<Eigen::Lower>() * v1, m3, v1));
  m3 = m1.template triangularView<Eigen::Upper>();
  VERIFY(verifyProduct(m3 * v1, m1.template triangularView<Eigen::Upper>() * v1, m3, v1));
  m3 = m1.template triangularView<Eigen::UnitLower>();
  VERIFY(verifyProduct(m3 * v1, m1.template triangularView<Eigen::UnitLower>() * v1, m3, v1));
  m3 = m1.template triangularView<Eigen::UnitUpper>();
  VERIFY(verifyProduct(m3 * v1, m1.template triangularView<Eigen::UnitUpper>() * v1, m3, v1));

  // check conjugated and scalar multiple expressions (col-major)
  m3 = m1.template triangularView<Eigen::Lower>();
  VERIFY(verifyProduct((s1 * m3).conjugate() * v1, (s1 * m1).conjugate().template triangularView<Eigen::Lower>() * v1,
                       (s1 * m3).conjugate(), v1));
  m3 = m1.template triangularView<Eigen::Upper>();
  VERIFY(verifyProduct(m3.conjugate() * v1.conjugate(),
                       m1.conjugate().template triangularView<Eigen::Upper>() * v1.conjugate(), m3.conjugate(),
                       v1.conjugate()));

  // check with a row-major matrix
  m3 = m1.template triangularView<Eigen::Upper>();
  VERIFY(verifyProduct(m3.transpose() * v1, m1.transpose().template triangularView<Eigen::Lower>() * v1, m3.transpose(),
                       v1));
  m3 = m1.template triangularView<Eigen::Lower>();
  VERIFY(verifyProduct(m3.transpose() * v1, m1.transpose().template triangularView<Eigen::Upper>() * v1, m3.transpose(),
                       v1));
  m3 = m1.template triangularView<Eigen::UnitUpper>();
  VERIFY(verifyProduct(m3.transpose() * v1, m1.transpose().template triangularView<Eigen::UnitLower>() * v1,
                       m3.transpose(), v1));
  m3 = m1.template triangularView<Eigen::UnitLower>();
  VERIFY(verifyProduct(m3.transpose() * v1, m1.transpose().template triangularView<Eigen::UnitUpper>() * v1,
                       m3.transpose(), v1));

  // check conjugated and scalar multiple expressions (row-major)
  m3 = m1.template triangularView<Eigen::Upper>();
  VERIFY(verifyProduct(m3.adjoint() * v1, m1.adjoint().template triangularView<Eigen::Lower>() * v1, m3.adjoint(), v1));
  m3 = m1.template triangularView<Eigen::Lower>();
  VERIFY(verifyProduct(m3.adjoint() * (s1 * v1.conjugate()),
                       m1.adjoint().template triangularView<Eigen::Upper>() * (s1 * v1.conjugate()), m3.adjoint(),
                       (s1 * v1.conjugate()).eval()));
  m3 = m1.template triangularView<Eigen::UnitUpper>();

  // check transposed cases:
  m3 = m1.template triangularView<Eigen::Lower>();
  VERIFY(verifyProduct(v1.transpose() * m3, v1.transpose() * m1.template triangularView<Eigen::Lower>(), v1.transpose(),
                       m3));
  VERIFY(verifyProduct(v1.adjoint() * m3, v1.adjoint() * m1.template triangularView<Eigen::Lower>(), v1.adjoint(), m3));
  VERIFY(verifyProduct(v1.adjoint() * m3.adjoint(), v1.adjoint() * m1.template triangularView<Eigen::Lower>().adjoint(),
                       v1.adjoint(), m3.adjoint()));

  // TODO check with sub-matrices
}

// A destination with a negative inner stride, which BLAS addresses from its lowest entry and Eigen from entry 0.
// Square and both non-square shapes reach the TRMV, AXPY and GEMV calls of the BLAS backend.
template <typename Scalar, int StorageOrder, int Mode>
void trmv_negative_stride_destination(Index rows, Index cols) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  const Mat m = Mat::Random(rows, cols);
  const Vec v = Vec::Random(cols);
  const Mat dense = m.template triangularView<Mode>();
  const Vec ref = dense * v;

  // The reversed destination sits between two guard blocks of the same length.
  Vec buffer = Vec::Random(3 * rows);
  const Vec initial = buffer;
  Map<Vec, Unaligned, InnerStride<-1>> dst(buffer.data() + 2 * rows - 1, rows, InnerStride<-1>(-1));
  dst.noalias() = m.template triangularView<Mode>() * v;
  VERIFY_IS_APPROX(Vec(dst), ref);
  VERIFY_IS_EQUAL(buffer.head(rows), initial.head(rows));
  VERIFY_IS_EQUAL(buffer.tail(rows), initial.tail(rows));
}

template <typename Scalar, int StorageOrder>
void trmv_negative_stride_destination_shapes() {
  const Index shapes[][2] = {{7, 7}, {9, 5}, {5, 9}};
  for (const auto& shape : shapes) {
    trmv_negative_stride_destination<Scalar, StorageOrder, Lower>(shape[0], shape[1]);
    trmv_negative_stride_destination<Scalar, StorageOrder, Upper>(shape[0], shape[1]);
    trmv_negative_stride_destination<Scalar, StorageOrder, UnitLower>(shape[0], shape[1]);
    trmv_negative_stride_destination<Scalar, StorageOrder, UnitUpper>(shape[0], shape[1]);
  }
}

template <typename Scalar>
void trmv_negative_stride_destination_all() {
  trmv_negative_stride_destination_shapes<Scalar, ColMajor>();
  trmv_negative_stride_destination_shapes<Scalar, RowMajor>();
}

// The triangle is a view of a vector whose inner stride is not 1, so its coefficients are not contiguous.
template <int Mode, typename Vector>
void trmv_strided_triangle(const Vector& v) {
  using Scalar = typename Vector::Scalar;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  const typename Vector::PlainObject plain = v;
  const Dense tri = plain.template triangularView<Mode>().toDenseMatrix();
  const VectorX<Scalar> x = VectorX<Scalar>::Random(v.cols());
  const RowVectorX<Scalar> y = RowVectorX<Scalar>::Random(v.rows());
  const Scalar s = internal::random<Scalar>();

  // The result can be a single inner product that cancels, so the error is not relative to it.
  VERIFY(verifyProduct(VectorX<Scalar>(v.template triangularView<Mode>() * x), tri.lazyProduct(x), tri, x));
  VERIFY(verifyProduct(RowVectorX<Scalar>(y * v.template triangularView<Mode>()), y.lazyProduct(tri), y, tri));

  VectorX<Scalar> res = VectorX<Scalar>::Random(v.rows());
  const VectorX<Scalar> initial = res, ref = res - s * tri.lazyProduct(x);
  res.noalias() -= s * (v.template triangularView<Mode>() * x);
  VERIFY(verifyProductUpdate(res, ref, -s, tri, x, initial));
}

template <typename Vector>
void trmv_strided_triangle_modes(const Vector& v) {
  trmv_strided_triangle<Lower>(v);
  trmv_strided_triangle<Upper>(v);
  trmv_strided_triangle<UnitLower>(v);
  trmv_strided_triangle<UnitUpper>(v);
  trmv_strided_triangle<StrictlyLower>(v);
  trmv_strided_triangle<StrictlyUpper>(v);
}

template <typename Scalar>
void trmv_strided_triangles() {
  const Index n = internal::random<Index>(2, 100);
  const Matrix<Scalar, Dynamic, Dynamic> colMajor = Matrix<Scalar, Dynamic, Dynamic>::Random(3, n);
  const Matrix<Scalar, Dynamic, Dynamic, RowMajor> rowMajor = Matrix<Scalar, Dynamic, Dynamic, RowMajor>::Random(n, 3);
  const Scalar s = internal::random<Scalar>();

  trmv_strided_triangle_modes(colMajor.row(1));
  trmv_strided_triangle_modes(colMajor.row(1).transpose());
  trmv_strided_triangle_modes(rowMajor.col(1));
  trmv_strided_triangle_modes(rowMajor.col(1).transpose());
  trmv_strided_triangle_modes((s * colMajor.row(1)).conjugate());
  trmv_strided_triangle_modes(
      Map<const RowVectorX<Scalar>, 0, InnerStride<2>>(colMajor.data(), (colMajor.size() + 1) / 2));
  trmv_strided_triangle_modes(
      Map<const VectorX<Scalar>, 0, InnerStride<>>(colMajor.data() + 3 * (n - 1), n, InnerStride<>(-3)));
}

// The strided row's plain type is above EIGEN_STACK_ALLOCATION_LIMIT, so it cannot be copied to a fixed-size object.
template <int Size>
void trmv_oversized_strided_triangle() {
  const MatrixXd storage = MatrixXd::Random(2, Size);
  const Map<const Matrix<double, 2, Size>> big(storage.data());
  const VectorXd x = VectorXd::Random(Size);
  VectorXd res = VectorXd::Zero(1);
  res.noalias() += big.row(1).template triangularView<Upper>() * x;
  VERIFY_IS_APPROX(res(0), storage.row(1).transpose().dot(x));
}

// A real triangular matrix times a complex vector at a fixed size, through the column-major kernel (directly and as the
// transpose of a row-vector product) and the row-major one. The unevaluated s * v.adjoint() reaches the kernel as a
// conjugated vector and a scale factor, as in #3214. Without the workaround, GCC 15.2 at -O3 with AVX2 gets sizes 3 and
// 4 wrong here; which sizes it miscompiles depends on every product in the translation unit.
template <int Size, int Mode>
void trmv_real_times_complex_fixed_size() {
  using CD = std::complex<double>;
  using RealMat = Matrix<double, Size, Size>;
  using ComplexMat = Matrix<CD, Size, Size>;
  using ComplexVec = Matrix<CD, Size, 1>;
  using ComplexRowVec = Matrix<CD, 1, Size>;
  const RealMat m = RealMat::Random();
  const ComplexVec v = ComplexVec::Random();
  const CD s = internal::random<CD>();
  const ComplexMat dense = m.template triangularView<Mode>().toDenseMatrix().template cast<CD>();
  const ComplexMat dense_of_transpose =
      m.transpose().template triangularView<Mode>().toDenseMatrix().template cast<CD>();

  const ComplexVec sv = s * v;
  VERIFY(verifyProduct(ComplexVec(m.template triangularView<Mode>() * sv), ComplexVec(dense * sv), dense, sv));
  VERIFY(verifyProduct(ComplexVec(m.transpose().template triangularView<Mode>() * sv),
                       ComplexVec(dense_of_transpose * sv), dense_of_transpose, sv));
  const ComplexRowVec svh = s * v.adjoint();
  VERIFY(verifyProduct(ComplexRowVec(svh * m.transpose().template triangularView<Mode>()),
                       ComplexRowVec(svh * dense_of_transpose), svh, dense_of_transpose));
  VERIFY(verifyProduct(ComplexRowVec(s * v.adjoint() * m.transpose().template triangularView<Mode>()),
                       ComplexRowVec(svh * dense_of_transpose), svh, dense_of_transpose));
}

template <int Size>
void trmv_real_times_complex_fixed_size_all_modes() {
  trmv_real_times_complex_fixed_size<Size, Lower>();
  trmv_real_times_complex_fixed_size<Size, Upper>();
  trmv_real_times_complex_fixed_size<Size, UnitLower>();
  trmv_real_times_complex_fixed_size<Size, UnitUpper>();
}

template <int Order, int LowerMode, int UpperMode, typename Scalar>
void trmv_runtime_block_destination(Scalar scale) {
  // A mapped 129-by-129 matrix exceeds the default stack limit, but one column fits.
  constexpr int n = 129;
  using Mat = Matrix<Scalar, Dynamic, Dynamic, Order>;
  using Vec = VectorX<Scalar>;
  const Mat mat = Mat::Random(n, n);
  const VectorXd vec = VectorXd::Random(n);
  Vec buffer = Vec::Ones(n * n);
  Map<Matrix<Scalar, n, n, RowMajor>> rows(buffer.data());
  const auto lower = (scale * mat).template triangularView<LowerMode>();
  const Vec expectedCol = Vec::Ones(n) + lower.toDenseMatrix() * vec;
  rows.block(0, 1, n, 1).noalias() += lower * vec;
  VERIFY_IS_APPROX(rows.col(1), expectedCol);
  VERIFY((rows.col(0).array() == Scalar(1)).all());
  VERIFY((rows.rightCols(n - 2).array() == Scalar(1)).all());

  buffer.setOnes();
  Map<Matrix<Scalar, n, n, ColMajor>> cols(buffer.data());
  const auto upper = (scale * mat).adjoint().template triangularView<UpperMode>();
  const RowVectorX<Scalar> expectedRow =
      RowVectorX<Scalar>::Ones(n) + vec.transpose() * lower.toDenseMatrix().adjoint();
  cols.block(1, 0, 1, n).noalias() += vec.transpose() * upper;
  VERIFY_IS_APPROX(cols.row(1), expectedRow);
  VERIFY((cols.row(0).array() == Scalar(1)).all());
  VERIFY((cols.bottomRows(n - 2).array() == Scalar(1)).all());
}

// triangularView<Mode>() of `m` written out coefficient by coefficient.
template <int Mode, typename Derived>
Matrix<typename Derived::Scalar, Dynamic, Dynamic> densify_triangle(const MatrixBase<Derived>& m) {
  using Scalar = typename Derived::Scalar;
  Matrix<Scalar, Dynamic, Dynamic> dense(m.rows(), m.cols());
  for (Index j = 0; j < m.cols(); ++j)
    for (Index i = 0; i < m.rows(); ++i) {
      if (i == j && (Mode & (UnitDiag | ZeroDiag)) != 0)
        dense(i, j) = Scalar((Mode & UnitDiag) != 0 ? 1 : 0);
      else
        dense(i, j) = ((Mode & Lower) != 0 ? i >= j : i <= j) ? Scalar(m.coeff(i, j)) : Scalar(0);
    }
  return dense;
}

template <DirectionType Direction, typename Lhs, typename Rhs, typename Dest>
constexpr bool uses_vector_kernel() {
  return internal::may_use_vector_product<Direction, Lhs, Rhs, Dest>::value;
}

template <typename Scalar>
constexpr bool uses_vector_kernel_for() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  return uses_vector_kernel<Vertical, Mat, Mat, Mat>();
}

template <int Mode, typename Triangle>
void trmv_one_column_plain(const Triangle& a) {
  check_one_column_products(a.template triangularView<Mode>(), densify_triangle<Mode>(a));
}

// The triangle with the conjugation, transposition and scalar factors that blas_traits extracts. Under a unit
// triangle, the random factor s takes the matrix kernel.
template <int Mode, typename Triangle>
void trmv_one_column_wrapped(const Triangle& a) {
  using Scalar = typename Triangle::Scalar;
  const Scalar s = internal::random<Scalar>();
  trmv_one_column_plain<Mode>(a);
  check_one_column_products(a.conjugate().template triangularView<Mode>(), densify_triangle<Mode>(a.conjugate()));
  check_one_column_products(a.adjoint().template triangularView<Mode>(), densify_triangle<Mode>(a.adjoint()));
  check_one_column_products((s * a).template triangularView<Mode>(), densify_triangle<Mode>(s * a));
  check_one_column_products((-a).template triangularView<Mode>(), densify_triangle<Mode>(-a));
}

// The modes are in two halves, and each part runs one half in one storage order, to bound the memory needed to compile
// it.
template <typename Scalar, int Order>
void trmv_one_column(std::integral_constant<int, 0>, Index rows, Index cols) {
  const Matrix<Scalar, Dynamic, Dynamic, Order> a = Matrix<Scalar, Dynamic, Dynamic, Order>::Random(rows, cols);
  trmv_one_column_wrapped<Lower>(a);
  trmv_one_column_plain<Upper>(a);
  trmv_one_column_plain<StrictlyUpper>(a);
}

template <typename Scalar, int Order>
void trmv_one_column(std::integral_constant<int, 1>, Index rows, Index cols) {
  const Matrix<Scalar, Dynamic, Dynamic, Order> a = Matrix<Scalar, Dynamic, Dynamic, Order>::Random(rows, cols);
  trmv_one_column_wrapped<UnitUpper>(a);
  trmv_one_column_plain<UnitLower>(a);
  trmv_one_column_plain<StrictlyLower>(a);
}

// Sizes around the TRMV panel width of 8 and the coefficient-based threshold, square and trapezoidal.
template <typename Scalar, int Order, int Half>
void trmv_one_column_sizes() {
  const std::integral_constant<int, Half> half{};
  for (Index n : {1, 2, 3, 7, 8, 9, 16, 17, 33, 129}) {
    trmv_one_column<Scalar, Order>(half, n, n);
    trmv_one_column<Scalar, Order>(half, n + 5, n);
    trmv_one_column<Scalar, Order>(half, n, n + 5);
  }
  // Empty, below and above the coefficient-based threshold.
  trmv_one_column<Scalar, Order>(half, 0, 0);
  trmv_one_column<Scalar, Order>(half, 0, 4);
  trmv_one_column<Scalar, Order>(half, 4, 0);
  trmv_one_column<Scalar, Order>(half, 0, 40);
  trmv_one_column<Scalar, Order>(half, 40, 0);
}

// A compile-time number of rows, and a destination whose column count is fixed at 1 or 0. The size is above the
// coefficient-based threshold.
void trmv_one_column_fixed_dimensions() {
  const Matrix<double, 16, 16> a = Matrix<double, 16, 16>::Random();
  const Matrix<double, 16, Dynamic> x = Matrix<double, 16, Dynamic>::Random(16, 1);
  const Matrix<double, 16, 1> y = a.triangularView<Lower>() * x;
  const MatrixXd dense = densify_triangle<Lower>(a);
  VERIFY(verifyProduct(y, dense.lazyProduct(x.col(0)).eval(), dense, x));
  const Matrix<double, 16, 0> empty = a.triangularView<Lower>() * MatrixXd(16, 0);
  VERIFY_IS_EQUAL(empty.size(), 0);
}

void trmv_one_column_real_view_destination() {
  // Below and above the coefficient-based threshold.
  for (Index size : {8, 40}) {
    const MatrixXd a = MatrixXd::Random(size, size);
    check_one_column_real_view(a.triangularView<Lower>(), densify_triangle<Lower>(a));
    check_one_column_real_view(a.triangularView<UnitUpper>(), densify_triangle<UnitUpper>(a));
  }
}

void trmv_one_column_extreme_factors() {
  const auto lower = [](const auto& m) { return m.template triangularView<Lower>(); };
  for (double alpha : {1e-200, 1e200}) {
    const MatrixXd a = MatrixXd::Random(24, 24) / alpha;
    check_one_column_extreme_factors(lower, a, densify_triangle<Lower>(a), alpha);
  }
  // The helper does not apply to a unit triangle: viewOf(alpha * a) != alpha * viewOf(a).
  const MatrixXd a = 1e200 * MatrixXd::Random(24, 24), x = 1e-200 * MatrixXd::Random(24, 1);
  MatrixXd y(24, 1);
  y.noalias() = 1e-200 * (a.triangularView<UnitUpper>() * x);
  VERIFY_IS_APPROX(y / 1e-200, densify_triangle<UnitUpper>(a).lazyProduct(x).eval());
}

void trmv_one_column_noncommutative() {
  for (Index n : {16, 40}) {
    const NoncommutativeMatrix a = random_quaternions(n, n);
    check_one_column_noncommutative(a.triangularView<Lower>(), densify_triangle<Lower>(a));
    check_one_column_noncommutative(a.triangularView<UnitUpper>(), densify_triangle<UnitUpper>(a));
  }
}

// The products cancel in the sum, but the first one overflows if it is added to the destination alone.
void trmv_one_column_cancelling_sum() {
  const Index n = 64;
  const MatrixXd x = MatrixXd::Ones(n, 1), initial = MatrixXd::Constant(n, 1, 1e308);
  MatrixXd a = MatrixXd::Zero(n, n), y = initial;
  a(3, 0) = 1e308;
  a(3, 2) = -1e308;
  y.noalias() += a.triangularView<Lower>() * x;
  VERIFY_IS_EQUAL(y, initial);
  y.noalias() -= a.selfadjointView<Lower>() * x;
  VERIFY_IS_EQUAL(y(3, 0), 1e308);
}

// 0 - 0 * lowest() is 0, but -1 * lowest() overflows.
void trmv_one_column_lowest_integer() {
  const Index n = 64;
  const MatrixXi a = MatrixXi::Zero(n, n);
  MatrixXi x = MatrixXi::Zero(n, 1), y = MatrixXi::Zero(n, 1);
  x(0, 0) = NumTraits<int>::lowest();
  y.noalias() -= a.triangularView<Lower>() * x;
  y.noalias() -= a.selfadjointView<Lower>() * x;
  VERIFY_IS_EQUAL(y, MatrixXi(MatrixXi::Zero(n, 1)));
}

// The operand expression has no maximal sizes, but the matrix that the row-major kernel would copy to the stack has
// one, which is above the stack limit.
void trmv_one_column_extracted_operand_bound() {
  using RowMajorMatrixXd = Matrix<double, Dynamic, Dynamic, RowMajor>;
  using Bounded = Matrix<double, Dynamic, Dynamic, RowMajor, 20000, Dynamic>;
  const RowMajorMatrixXd a = RowMajorMatrixXd::Random(32, 32);
  const Bounded x = Bounded::Random(32, 1);
  const MatrixXd dense = densify_triangle<Lower>(a), twice = 2.0 * x;
  MatrixXd y;
  y.noalias() = a.triangularView<Lower>() * RowMajorMatrixXd::Constant(32, 1, 2.0).cwiseProduct(x);
  VERIFY(verifyProduct(y, dense.lazyProduct(twice).eval(), dense, twice));
}

// The compile-time conditions for the vector kernel; the column count decides at run time.
void trmv_one_column_dispatch_conditions() {
  STATIC_CHECK((uses_vector_kernel<Vertical, MatrixXd, MatrixXd, MatrixXd>()));
  STATIC_CHECK((uses_vector_kernel<Horizontal, MatrixXd, MatrixXd, MatrixXd>()));
  STATIC_CHECK((uses_vector_kernel<Vertical, MatrixXd, MatrixXd, VectorXd>()));
  STATIC_CHECK((uses_vector_kernel<Horizontal, MatrixXd, MatrixXd, RowVectorXd>()));
  STATIC_CHECK((uses_vector_kernel<Vertical, MatrixXcd, MatrixXd, MatrixXcd>()));

  // A vector at compile time takes another path, and a destination with 3 columns (rows) has no single one.
  STATIC_CHECK((!uses_vector_kernel<Vertical, MatrixXd, VectorXd, VectorXd>()));
  STATIC_CHECK((!uses_vector_kernel<Horizontal, RowVectorXd, MatrixXd, RowVectorXd>()));
  STATIC_CHECK((!uses_vector_kernel<Vertical, MatrixXd, MatrixXd, MatrixX3d>()));
  STATIC_CHECK((!uses_vector_kernel<Horizontal, MatrixXd, MatrixXd, Matrix<double, 3, Dynamic>>()));

  STATIC_CHECK((!uses_vector_kernel<Vertical, NoncommutativeMatrix, NoncommutativeMatrix, NoncommutativeMatrix>()));
  STATIC_CHECK((!uses_vector_kernel<Horizontal, NoncommutativeMatrix, NoncommutativeMatrix, NoncommutativeMatrix>()));

  STATIC_CHECK((uses_vector_kernel_for<float>()));
  STATIC_CHECK((uses_vector_kernel_for<std::complex<float>>()));
  STATIC_CHECK((!uses_vector_kernel_for<int>()));
  STATIC_CHECK((!uses_vector_kernel_for<half>()));
  STATIC_CHECK((!uses_vector_kernel_for<bfloat16>()));

  using Strided = Map<MatrixXcd, 0, Stride<Dynamic, Dynamic>>;
  using StridedRealView = decltype(std::declval<Strided&>().realView());
  STATIC_CHECK((uses_vector_kernel<Vertical, MatrixXd, MatrixXd, decltype(std::declval<MatrixXcd&>().realView())>()));
  STATIC_CHECK((!uses_vector_kernel<Vertical, MatrixXd, MatrixXd, StridedRealView>()));
  STATIC_CHECK((!uses_vector_kernel<Horizontal, MatrixXd, MatrixXd, StridedRealView>()));

#if EIGEN_STACK_ALLOCATION_LIMIT
  // Bounded sizes must fit the stack, with the coefficients that align the buffer by hand.
  constexpr int Padding = EIGEN_MAX_STATIC_ALIGN_BYTES == 0 ? EIGEN_MAX_ALIGN_BYTES : 0;
  constexpr int MaxFit = int(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double)) - Padding;
  using Fits = Matrix<double, Dynamic, Dynamic, ColMajor, MaxFit, Dynamic>;
  using TooLong = Matrix<double, Dynamic, Dynamic, ColMajor, MaxFit + 1, Dynamic>;
  using TooWide = Matrix<double, Dynamic, Dynamic, RowMajor, Dynamic, MaxFit + 1>;
  STATIC_CHECK((uses_vector_kernel<Vertical, MatrixXd, Fits, Fits>()));
  STATIC_CHECK((!uses_vector_kernel<Vertical, MatrixXd, TooLong, MatrixXd>()));
  STATIC_CHECK((!uses_vector_kernel<Vertical, MatrixXd, MatrixXd, TooLong>()));
  STATIC_CHECK((!uses_vector_kernel<Horizontal, TooWide, MatrixXd, MatrixXd>()));
  STATIC_CHECK((!uses_vector_kernel<Horizontal, MatrixXd, MatrixXd, TooWide>()));
#endif
}

EIGEN_DECLARE_TEST(product_trmv) {
  int s = 0;
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(trmv(Matrix<float, 1, 1>()));
    CALL_SUBTEST_2(trmv(Matrix<float, 2, 2>()));
    CALL_SUBTEST_3(trmv(Matrix3d()));

    s = internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2);
    CALL_SUBTEST_4(trmv(MatrixXcf(s, s)));
    CALL_SUBTEST_5(trmv(MatrixXcd(s, s)));
    TEST_SET_BUT_UNUSED_VARIABLE(s);

    s = internal::random<int>(1, EIGEN_TEST_MAX_SIZE);
    CALL_SUBTEST_6(trmv(Matrix<float, Dynamic, Dynamic, RowMajor>(s, s)));
    TEST_SET_BUT_UNUSED_VARIABLE(s);

    CALL_SUBTEST_8(trmv_real_times_complex_fixed_size_all_modes<2>());
    CALL_SUBTEST_8(trmv_real_times_complex_fixed_size_all_modes<3>());
    CALL_SUBTEST_8(trmv_real_times_complex_fixed_size_all_modes<4>());
    CALL_SUBTEST_8(trmv_real_times_complex_fixed_size_all_modes<5>());
  }
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_12(trmv_strided_triangles<float>());
    CALL_SUBTEST_12(trmv_strided_triangles<double>());
    CALL_SUBTEST_12(trmv_strided_triangles<std::complex<double>>());
  }
  CALL_SUBTEST_12(trmv_oversized_strided_triangle<EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double) + 1>());
  CALL_SUBTEST_7((trmv_runtime_block_destination<ColMajor, Lower, Upper>(1.0)));
  CALL_SUBTEST_7((trmv_runtime_block_destination<RowMajor, Lower, Upper>(1.0)));
  CALL_SUBTEST_7((trmv_runtime_block_destination<ColMajor, UnitLower, UnitUpper>(2.0)));
  CALL_SUBTEST_7((trmv_runtime_block_destination<RowMajor, UnitLower, UnitUpper>(2.0)));
  CALL_SUBTEST_7((trmv_runtime_block_destination<ColMajor, UnitLower, UnitUpper>(std::complex<double>(2, 1))));
  CALL_SUBTEST_7((trmv_runtime_block_destination<RowMajor, UnitLower, UnitUpper>(std::complex<double>(2, 1))));
  CALL_SUBTEST_7(trmv_negative_stride_destination_all<float>());
  CALL_SUBTEST_7(trmv_negative_stride_destination_all<double>());
  CALL_SUBTEST_7(trmv_negative_stride_destination_all<std::complex<float>>());
  CALL_SUBTEST_7(trmv_negative_stride_destination_all<std::complex<double>>());
  CALL_SUBTEST_9(trmv_one_column_fixed_dimensions());
  CALL_SUBTEST_9(trmv_one_column_real_view_destination());
  CALL_SUBTEST_9(trmv_one_column_noncommutative());
  CALL_SUBTEST_9(trmv_one_column_extreme_factors());
  CALL_SUBTEST_9(check_one_column_overflowing_sum<float>());
  CALL_SUBTEST_9(check_one_column_overflowing_sum<double>());
  CALL_SUBTEST_9(check_one_column_overflowing_sum<std::complex<float>>());
  CALL_SUBTEST_9(check_one_column_overflowing_sum<std::complex<double>>());
  CALL_SUBTEST_9(check_one_column_finite_like_matrix_kernel<double>());
  CALL_SUBTEST_9(check_one_column_finite_like_matrix_kernel<std::complex<float>>());
  CALL_SUBTEST_9(trmv_one_column_cancelling_sum());
  CALL_SUBTEST_9(trmv_one_column_lowest_integer());
  CALL_SUBTEST_9(trmv_one_column_extracted_operand_bound());
  CALL_SUBTEST_9(trmv_one_column_dispatch_conditions());
  CALL_SUBTEST_10((trmv_one_column_sizes<float, ColMajor, 0>()));
  CALL_SUBTEST_11((trmv_one_column_sizes<float, ColMajor, 1>()));
  CALL_SUBTEST_12((trmv_one_column_sizes<float, RowMajor, 0>()));
  CALL_SUBTEST_13((trmv_one_column_sizes<float, RowMajor, 1>()));
  CALL_SUBTEST_14((trmv_one_column_sizes<double, ColMajor, 0>()));
  CALL_SUBTEST_15((trmv_one_column_sizes<double, ColMajor, 1>()));
  CALL_SUBTEST_16((trmv_one_column_sizes<double, RowMajor, 0>()));
  CALL_SUBTEST_17((trmv_one_column_sizes<double, RowMajor, 1>()));
  CALL_SUBTEST_18((trmv_one_column_sizes<std::complex<double>, ColMajor, 0>()));
  CALL_SUBTEST_19((trmv_one_column_sizes<std::complex<double>, ColMajor, 1>()));
  CALL_SUBTEST_20((trmv_one_column_sizes<std::complex<double>, RowMajor, 0>()));
  CALL_SUBTEST_21((trmv_one_column_sizes<std::complex<double>, RowMajor, 1>()));
}
