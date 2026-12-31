// This file is part of Eigen, a lightweight C++ template library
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
void product_selfadjoint(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using VectorType = Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>;
  using RowVectorType = Matrix<Scalar, 1, MatrixType::RowsAtCompileTime>;

  using RhsMatrixType = Matrix<Scalar, MatrixType::RowsAtCompileTime, Dynamic, RowMajor>;

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType m1 = MatrixType::Random(rows, cols), m2 = MatrixType::Random(rows, cols), m3;
  VectorType v1 = VectorType::Random(rows), v2 = VectorType::Random(rows), v3(rows);
  RowVectorType r1 = RowVectorType::Random(rows), r2 = RowVectorType::Random(rows);
  RhsMatrixType m4 = RhsMatrixType::Random(rows, 10);

  Scalar s1 = internal::random<Scalar>(), s2 = internal::random<Scalar>(), s3 = internal::random<Scalar>();

  m1 = (m1.adjoint() + m1).eval();

  // Dense selfadjoint assignment is documented as writing only the referenced triangle.
  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Upper>() = m1 + m1.adjoint();
  m3.template triangularView<Upper>() = m1 + m1.adjoint();
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Upper>().setZero();
  m3.template triangularView<Upper>().setZero();
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Lower>().setOnes();
  m3.template triangularView<Lower>().setOnes();
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Upper>().setConstant(s1);
  m3.template triangularView<Upper>().setConstant(s1);
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Lower>().fill(s2);
  m3.template triangularView<Lower>().fill(s2);
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Upper>().setIdentity();
  m3.template triangularView<Upper>().setIdentity();
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Lower>().setRandom();
  VERIFY_IS_APPROX(m2.template triangularView<StrictlyUpper>().toDenseMatrix(),
                   m3.template triangularView<StrictlyUpper>().toDenseMatrix());

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Upper>() += m1;
  m3.template triangularView<Upper>() += m1;
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Lower>() -= m1;
  m3.template triangularView<Lower>() -= m1;
  VERIFY_IS_APPROX(m2, m3);

  // SelfAdjointView in-place scaling/division accept real scalars only: scaling only the
  // stored triangle by a non-real factor would leave conj(other) on the unstored half.
  const RealScalar real_s1 = numext::real(s1);
  const RealScalar real_divisor = numext::real(s2) + RealScalar(2);
  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Upper>() *= real_s1;
  m3.template triangularView<Upper>() *= real_s1;
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m3 = m2;
  m2.template selfadjointView<Lower>() /= real_divisor;
  m3.template triangularView<Lower>() /= real_divisor;
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m2.template selfadjointView<Lower>() = m1.template selfadjointView<Lower>();
  m3 = m1.template selfadjointView<Lower>().toDenseMatrix();
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m2.template selfadjointView<Lower>() = m1.template selfadjointView<Upper>();
  m3 = m1.template selfadjointView<Upper>().toDenseMatrix();
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m2.template selfadjointView<Lower>() = m1.template triangularView<Upper>();
  m3 = m1.template triangularView<Upper>().toDenseMatrix();
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m2.template selfadjointView<Lower>() = m1.template triangularView<UnitUpper>();
  m3 = m1.template triangularView<UnitUpper>().toDenseMatrix();
  VERIFY_IS_APPROX(m2, m3);

  m2.setRandom();
  m2.template selfadjointView<Upper>() = m1.template triangularView<StrictlyLower>();
  m3 = m1.template triangularView<StrictlyLower>().toDenseMatrix();
  VERIFY_IS_APPROX(m2, m3);

  // rank2 update
  m2 = m1.template triangularView<Lower>();
  m2.template selfadjointView<Lower>().rankUpdate(v1, v2);
  VERIFY_IS_APPROX(m2, (m1 + v1 * v2.adjoint() + v2 * v1.adjoint()).template triangularView<Lower>().toDenseMatrix());

  // rank2 update with operands that are vectors at runtime only: the constant is not popped as a scalar factor, and
  // the buffer copies must be built from the operands' runtime rows and columns (C++14 instantiates them
  // unconditionally)
  {
    using DynamicMatrix = Matrix<Scalar, Dynamic, Dynamic>;
    const DynamicMatrix twos = DynamicMatrix::Constant(rows, 1, Scalar(2));
    m2 = m1.template triangularView<Lower>();
    m2.template selfadjointView<Lower>().rankUpdate(twos.cwiseProduct(v1), twos.cwiseProduct(v2));
    VERIFY_IS_APPROX(
        m2, (m1 + 4 * v1 * v2.adjoint() + 4 * v2 * v1.adjoint()).template triangularView<Lower>().toDenseMatrix());
    m2 = m1.template triangularView<Upper>();
    m2.template selfadjointView<Upper>().rankUpdate(twos.cwiseProduct(v1).conjugate(), twos.cwiseProduct(v2));
    VERIFY_IS_APPROX(m2, (m1 + 4 * v1.conjugate() * v2.adjoint() + 4 * v2 * v1.transpose())
                             .template triangularView<Upper>()
                             .toDenseMatrix());
  }

  // rank2 update with one column of a matrix, whose coefficients are an outer stride apart in a row-major matrix
  {
    Matrix<Scalar, Dynamic, Dynamic, ColMajor> colMajor = Matrix<Scalar, Dynamic, Dynamic>::Random(rows, 3);
    colMajor.col(0) = v1;
    colMajor.col(1) = v2;
    const Matrix<Scalar, Dynamic, Dynamic, RowMajor> rowMajor = colMajor;
    const Matrix<Scalar, Dynamic, Dynamic> updated = m1 + s1 * v1 * v2.adjoint() + numext::conj(s1) * v2 * v1.adjoint();
    m2 = m1.template triangularView<Lower>();
    m2.template selfadjointView<Lower>().rankUpdate(rowMajor.leftCols(1), rowMajor.middleCols(1, 1), s1);
    VERIFY_IS_APPROX(m2, updated.template triangularView<Lower>().toDenseMatrix());
    m2 = m1.template triangularView<Upper>();
    m2.template selfadjointView<Upper>().rankUpdate(colMajor.leftCols(1), rowMajor.middleCols(1, 1), s1);
    VERIFY_IS_APPROX(m2, updated.template triangularView<Upper>().toDenseMatrix());
    // One row of a column-major matrix, transposed.
    colMajor.transposeInPlace();
    m2 = m1.template triangularView<Lower>();
    m2.template selfadjointView<Lower>().rankUpdate(colMajor.topRows(1).transpose(),
                                                    colMajor.middleRows(1, 1).transpose(), s1);
    VERIFY_IS_APPROX(m2, updated.template triangularView<Lower>().toDenseMatrix());
  }

  m2 = m1.template triangularView<Upper>();
  m2.template selfadjointView<Upper>().rankUpdate(-v1, s2 * v2, s3);
  VERIFY_IS_APPROX(m2, (m1 + (s3 * (-v1) * (s2 * v2).adjoint() + numext::conj(s3) * (s2 * v2) * (-v1).adjoint()))
                           .template triangularView<Upper>()
                           .toDenseMatrix());

  m2 = m1.template triangularView<Upper>();
  m2.template selfadjointView<Upper>().rankUpdate(-s2 * r1.adjoint(), r2.adjoint() * s3, s1);
  VERIFY_IS_APPROX(m2, (m1 + s1 * (-s2 * r1.adjoint()) * (r2.adjoint() * s3).adjoint() +
                        numext::conj(s1) * (r2.adjoint() * s3) * (-s2 * r1.adjoint()).adjoint())
                           .template triangularView<Upper>()
                           .toDenseMatrix());

  if (rows > 1) {
    m2 = m1.template triangularView<Lower>();
    m2.block(1, 1, rows - 1, cols - 1)
        .template selfadjointView<Lower>()
        .rankUpdate(v1.tail(rows - 1), v2.head(cols - 1));
    m3 = m1;
    m3.block(1, 1, rows - 1, cols - 1) +=
        v1.tail(rows - 1) * v2.head(cols - 1).adjoint() + v2.head(cols - 1) * v1.tail(rows - 1).adjoint();
    VERIFY_IS_APPROX(m2, m3.template triangularView<Lower>().toDenseMatrix());
  }

  // rank2 update of a matrix with a non-unit inner stride
  {
    using VectorX = Matrix<Scalar, Dynamic, 1>;
    const Index innerSize = MatrixType::IsRowMajor ? cols : rows;
    VectorX buffer = VectorX::Zero(2 * rows * cols);
    Map<MatrixType, 0, Stride<Dynamic, 2> > map1(buffer.data(), rows, cols, Stride<Dynamic, 2>(2 * innerSize, 2));
    map1 = m1.template triangularView<Upper>();
    map1.template selfadjointView<Upper>().rankUpdate(v1, v2, s1);
    m3 = map1;
    VERIFY_IS_APPROX(m3, (m1 + s1 * v1 * v2.adjoint() + numext::conj(s1) * v2 * v1.adjoint())
                             .template triangularView<Upper>()
                             .toDenseMatrix());
    const Map<VectorX, 0, InnerStride<2> > gaps(buffer.data() + 1, rows * cols);
    VERIFY(gaps.isZero());
  }

  // matrix-vector
  m2 = m1.template triangularView<Lower>();
  VERIFY_IS_APPROX(m1 * m4, m2.template selfadjointView<Lower>() * m4);

  // matrix-vector with a destination that is a vector at runtime only (see bug 1166)
  {
    using ColMajorDest = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
    using RowMajorDest = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
    ColMajorDest dest1 = ColMajorDest::Random(4, rows), ref1 = dest1;
    RowMajorDest dest2 = RowMajorDest::Random(rows, 4), ref2 = dest2;
    dest2.middleCols(1, 1).noalias() = m2.template selfadjointView<Lower>() * v1;
    ref2.col(1) = m1 * v1;
    VERIFY_IS_APPROX(dest2, ref2);
    dest1.middleRows(1, 1).noalias() += r1 * m2.template selfadjointView<Lower>();
    ref1.row(1) += r1 * m1;
    VERIFY_IS_APPROX(dest1, ref1);
  }
}

// u and v are vectors at run time only.
template <typename U, typename V>
void rank_2_update_by_slices(const U& u, const V& v) {
  using Scalar = typename U::Scalar;
  const Index n = u.rows();
  const VectorX<Scalar> plainU = u, plainV = v;
  const Scalar s = internal::random<Scalar>();
  const MatrixX<Scalar> m = MatrixX<Scalar>::Random(n, n);
  const MatrixX<Scalar> full = m + s * plainU * plainV.adjoint() + numext::conj(s) * plainV * plainU.adjoint();

  MatrixX<Scalar> updated = m, expected = m;
  updated.template selfadjointView<Lower>().rankUpdate(u, v, s);
  expected.template triangularView<Lower>() = full;
  VERIFY_IS_APPROX(updated, expected);

  Matrix<Scalar, Dynamic, Dynamic, RowMajor> rowMajor = m;
  rowMajor.template selfadjointView<Upper>().rankUpdate(u, v, s);
  expected = m;
  expected.template triangularView<Upper>() = full;
  VERIFY_IS_APPROX(rowMajor, expected);
}

// Slices whose MaxSizeAtCompileTime exceeds EIGEN_STACK_ALLOCATION_LIMIT, although their length is much smaller.
template <typename Scalar, int Order>
void rank_2_update_by_slices_of_large_maps() {
  constexpr int Limit = EIGEN_STACK_ALLOCATION_LIMIT / sizeof(Scalar);
  constexpr int Size = 300;
  STATIC_CHECK((Size * Size > Limit));
  const VectorX<Scalar> storage = VectorX<Scalar>::Random(Size * Size);
  const Map<const Matrix<Scalar, Size, Size, Order>> fixed(storage.data());
  rank_2_update_by_slices(fixed.leftCols(1), fixed.middleCols(1, 1));
  rank_2_update_by_slices(fixed.topRows(1).transpose(), fixed.middleRows(1, 1).adjoint());
}

// The same where max(MaxRows, MaxCols) exceeds the limit as well. Not for double: rankUpdate() names the plain type of
// the outer product, whose MaxRows^2 * sizeof(double) > 2^31 bytes do not compile on a 32-bit target.
template <typename Scalar, int Order>
void rank_2_update_by_slices_of_bounded_maps() {
  constexpr int MaxRows = EIGEN_STACK_ALLOCATION_LIMIT / sizeof(Scalar) + 1;
  const VectorX<Scalar> storage = VectorX<Scalar>::Random(60);
  const Map<const Matrix<Scalar, Dynamic, 3, Order, MaxRows, 3>> bounded(storage.data(), 20, 3);
  rank_2_update_by_slices(bounded.leftCols(1), bounded.middleCols(1, 1));
}

// Test selfadjoint products at blocking boundary sizes.
// The existing test uses random sizes; this tests deterministic sizes
// at transitions (especially around the GEBP early-return threshold of 48).
template <int>
void product_selfadjoint_boundary() {
  using Scalar = double;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;

  const int sizes[] = {1, 2, 3, 4, 8, 16, 47, 48, 49, 64, 96, 128};
  for (int si = 0; si < 12; ++si) {
    int n = sizes[si];
    Mat m1 = Mat::Random(n, n);
    m1 = (m1 + m1.transpose()).eval();  // make symmetric

    Vec v1 = Vec::Random(n);
    Mat rhs = Mat::Random(n, 5);

    // Lower selfadjointView * vector
    Mat m2 = m1.triangularView<Lower>();
    VERIFY_IS_APPROX(m2.selfadjointView<Lower>() * v1, m1 * v1);

    // Upper selfadjointView * vector
    m2 = m1.triangularView<Upper>();
    VERIFY_IS_APPROX(m2.selfadjointView<Upper>() * v1, m1 * v1);

    // selfadjointView * matrix
    m2 = m1.triangularView<Lower>();
    VERIFY_IS_APPROX(m2.selfadjointView<Lower>() * rhs, m1 * rhs);

    // rankUpdate
    Vec v2 = Vec::Random(n);
    m2 = m1.triangularView<Lower>();
    m2.selfadjointView<Lower>().rankUpdate(v1, v2);
    VERIFY_IS_APPROX(m2, (m1 + v1 * v2.transpose() + v2 * v1.transpose()).triangularView<Lower>().toDenseMatrix());
  }
}

// Same test for complex types, including buffers aligned only to alignof(RealScalar) < sizeof(Scalar).
template <typename Scalar>
void product_selfadjoint_boundary_complex() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RealVec = Matrix<RealScalar, Dynamic, 1>;

  const int sizes[] = {1, 2, 3, 4, 8, 9, 16, 47, 48, 49, 64};
  for (int n : sizes) {
    Mat m1 = Mat::Random(n, n);
    m1 = (m1 + m1.adjoint()).eval();                               // make Hermitian
    m1.diagonal() = m1.diagonal().real().template cast<Scalar>();  // real diagonal

    Vec v1 = Vec::Random(n);
    Mat rhs = Mat::Random(n, 3);
    Vec ref = m1 * v1;

    Mat m2 = m1.template triangularView<Lower>();
    VERIFY_IS_APPROX(m2.template selfadjointView<Lower>() * v1, ref);
    VERIFY_IS_APPROX(m2.template selfadjointView<Lower>() * rhs, m1 * rhs);

    m2 = m1.template triangularView<Upper>();
    VERIFY_IS_APPROX(m2.template selfadjointView<Upper>() * v1, ref);

    RealVec unaligned_res_storage(2 * n + 1);
    RealVec unaligned_rhs_storage(2 * n + 1);
    Map<Vec, Unaligned> unaligned_res(reinterpret_cast<Scalar*>(unaligned_res_storage.data() + 1), n);
    Map<Vec, Unaligned> unaligned_rhs(reinterpret_cast<Scalar*>(unaligned_rhs_storage.data() + 1), n);
    unaligned_rhs = v1;

    unaligned_res.setZero();
    unaligned_res.noalias() += m1.template selfadjointView<Lower>() * unaligned_rhs;
    VERIFY_IS_APPROX(unaligned_res, ref);

    unaligned_res.setZero();
    unaligned_res.noalias() += m1.template selfadjointView<Upper>() * unaligned_rhs;
    VERIFY_IS_APPROX(unaligned_res, ref);
  }
}

// selfadjointView<UpLo>() of `m` written out coefficient by coefficient.
template <int UpLo, typename Derived>
Matrix<typename Derived::Scalar, Dynamic, Dynamic> densify_selfadjoint(const MatrixBase<Derived>& m) {
  using Scalar = typename Derived::Scalar;
  Matrix<Scalar, Dynamic, Dynamic> dense(m.rows(), m.cols());
  for (Index j = 0; j < m.cols(); ++j)
    for (Index i = 0; i < m.rows(); ++i) {
      if (i == j)
        dense(i, j) = Scalar(numext::real(Scalar(m.coeff(i, i))));
      else if ((UpLo == Lower) == (i > j))
        dense(i, j) = m.coeff(i, j);
      else
        dense(i, j) = numext::conj(Scalar(m.coeff(j, i)));
    }
  return dense;
}

template <int UpLo, typename MatrixType>
void selfadjoint_one_column(const MatrixType& a) {
  using Scalar = typename MatrixType::Scalar;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  const Scalar s = internal::random<Scalar>();
  check_one_column_products(a.template selfadjointView<UpLo>(), densify_selfadjoint<UpLo>(a));
  check_one_column_products(a.conjugate().template selfadjointView<UpLo>(), densify_selfadjoint<UpLo>(a.conjugate()));
  check_one_column_products(a.adjoint().template selfadjointView<UpLo>(), densify_selfadjoint<UpLo>(a.adjoint()));
  // The scalar factor applies to both triangles, not to the stored one and its conjugate.
  check_one_column_products((s * a).template selfadjointView<UpLo>(), Dense(s * densify_selfadjoint<UpLo>(a)));
  check_one_column_products((-a).template selfadjointView<UpLo>(), densify_selfadjoint<UpLo>(-a));
}

// One triangle per part, to bound the memory needed to compile each.
template <typename Scalar, int UpLo>
void selfadjoint_one_column_sizes() {
  for (Index n : {0, 1, 2, 3, 7, 8, 9, 16, 17, 33, 129}) {
    const Matrix<Scalar, Dynamic, Dynamic> a = Matrix<Scalar, Dynamic, Dynamic>::Random(n, n);
    const Matrix<Scalar, Dynamic, Dynamic, RowMajor> b = a;
    selfadjoint_one_column<UpLo>(a);
    selfadjoint_one_column<UpLo>(b);
  }
}

void selfadjoint_one_column_real_view_destination() {
  for (Index size : {0, 40}) {
    const MatrixXd a = MatrixXd::Random(size, size);
    check_one_column_real_view(a.selfadjointView<Lower>(), densify_selfadjoint<Lower>(a));
    check_one_column_real_view(a.selfadjointView<Upper>(), densify_selfadjoint<Upper>(a));
  }
}

void selfadjoint_one_column_noncommutative() {
  for (Index n : {16, 40}) {
    NoncommutativeMatrix a = random_quaternions(n, n);
    // A selfadjoint matrix has a real diagonal.
    for (Index i = 0; i < n; ++i) a(i, i) = noncommutative_scalar::Quaternion(numext::real(a(i, i)));
    check_one_column_noncommutative(a.selfadjointView<Lower>(), densify_selfadjoint<Lower>(a));
    check_one_column_noncommutative(a.selfadjointView<Upper>(), densify_selfadjoint<Upper>(a));
  }
}

void selfadjoint_one_column_extreme_factors() {
  const auto lower = [](const auto& m) { return m.template selfadjointView<Lower>(); };
  for (double alpha : {1e-200, 1e200}) {
    const MatrixXd a = MatrixXd::Random(24, 24) / alpha;
    check_one_column_extreme_factors(lower, a, densify_selfadjoint<Lower>(a), alpha);
  }
}

template <typename Scalar, bool IsComplex = NumTraits<Scalar>::IsComplex>
struct small_integer {
  static Scalar run() { return Scalar(internal::random<int>(-2, 2)); }
};
template <typename Scalar>
struct small_integer<Scalar, true> {
  static Scalar run() {
    using RealScalar = typename NumTraits<Scalar>::Real;
    return Scalar(RealScalar(internal::random<int>(-2, 2)), RealScalar(internal::random<int>(-2, 2)));
  }
};

template <typename RealScalar>
void set_imaginary_part(RealScalar&, const RealScalar&) {}
template <typename RealScalar>
void set_imaginary_part(std::complex<RealScalar>& a, const RealScalar& imag) {
  a.imag(imag);
}

// Integers, so that the results are exact. The other triangle, the coefficients around the matrix and the result, and
// the imaginary parts of the diagonal must not be used.
template <typename MatrixType, unsigned int UpLo>
void selfadjoint_vector_exact(Index n) {
  using Scalar = typename MatrixType::Scalar;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  auto integer = [](Index, Index) { return small_integer<Scalar>::run(); };
  using RealScalar = typename NumTraits<Scalar>::Real;
  // Not a finite number, which a product with a zero from a partial load would hide.
  RealScalar unused = NumTraits<RealScalar>::IsInteger ? RealScalar(100) : NumTraits<RealScalar>::quiet_NaN();
  MatrixType full = MatrixType::NullaryExpr(n, n, integer);
  full = (full + full.adjoint()).eval();
  MatrixType storage = MatrixType::Constant(n + 3, n + 3, Scalar(unused));
  Block<MatrixType> a = storage.block(1, 2, n, n);
  a.template triangularView<UpLo>() = full;
  for (Index i = 0; i < n; ++i) set_imaginary_part(a.coeffRef(i, i), unused);
  Vector x = Vector::NullaryExpr(n, 1, integer), y = Vector::NullaryExpr(n + 2, 1, integer);
  Scalar alpha = small_integer<Scalar>::run() + Scalar(3);

  // Without products of matrices, which share kernels with the tested ones.
  Vector ax = Vector::Zero(n), conj_ax = ax, a_conj_x = ax, conj_a_conj_x = ax;
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i < n; ++i) {
      ax(i) += Scalar(full(i, j) * x(j));
      conj_ax(i) += Scalar(numext::conj(full(i, j)) * x(j));
      a_conj_x(i) += Scalar(full(i, j) * numext::conj(x(j)));
      conj_a_conj_x(i) += Scalar(numext::conj(full(i, j)) * numext::conj(x(j)));
    }
  auto verify = [&](const Vector& result, const Vector& product) {
    Vector expected = y;
    for (Index i = 0; i < n; ++i) expected(i + 1) += Scalar(alpha * product(i));
    VERIFY_IS_CWISE_EQUAL(result, expected);
  };
  Vector result = y;
  result.segment(1, n).noalias() += alpha * (a.template selfadjointView<UpLo>() * x);
  verify(result, ax);
  result = y;
  result.segment(1, n).noalias() += alpha * (a.conjugate().template selfadjointView<UpLo>() * x);
  verify(result, conj_ax);
  result = y;
  result.segment(1, n).noalias() += alpha * (a.template selfadjointView<UpLo>() * x.conjugate());
  verify(result, a_conj_x);
  result = y;
  result.segment(1, n).noalias() += alpha * (a.conjugate().template selfadjointView<UpLo>() * x.conjugate());
  verify(result, conj_a_conj_x);
}

// Every remainder of rows and columns, and some larger sizes.
template <typename Scalar>
void selfadjoint_vector_sizes(Index max_size) {
  using ColMatrix = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using RowMatrix = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
  std::vector<Index> sizes;
  for (Index n = 0; n <= 36; ++n) sizes.push_back(n);
  for (Index n : {83, 101, 162, 603})
    if (n <= max_size) sizes.push_back(n);
  for (Index n : sizes) {
    selfadjoint_vector_exact<ColMatrix, Lower>(n);
    selfadjoint_vector_exact<ColMatrix, Upper>(n);
    selfadjoint_vector_exact<RowMatrix, Lower>(n);
    selfadjoint_vector_exact<RowMatrix, Upper>(n);
  }
}

EIGEN_DECLARE_TEST(product_selfadjoint) {
  int s = 0;
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(product_selfadjoint(Matrix<float, 1, 1>()));
    CALL_SUBTEST_2(product_selfadjoint(Matrix<float, 2, 2>()));
    CALL_SUBTEST_3(product_selfadjoint(Matrix3d()));

    s = internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2);
    CALL_SUBTEST_4(product_selfadjoint(MatrixXcf(s, s)));
    TEST_SET_BUT_UNUSED_VARIABLE(s);

    s = internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2);
    CALL_SUBTEST_5(product_selfadjoint(MatrixXcd(s, s)));
    TEST_SET_BUT_UNUSED_VARIABLE(s);

    s = internal::random<int>(1, EIGEN_TEST_MAX_SIZE);
    CALL_SUBTEST_6(product_selfadjoint(MatrixXd(s, s)));
    TEST_SET_BUT_UNUSED_VARIABLE(s);

    s = internal::random<int>(1, EIGEN_TEST_MAX_SIZE);
    CALL_SUBTEST_7(product_selfadjoint(Matrix<float, Dynamic, Dynamic, RowMajor>(s, s)));
    TEST_SET_BUT_UNUSED_VARIABLE(s);
  }

  CALL_SUBTEST_17((rank_2_update_by_slices_of_large_maps<double, ColMajor>()));
  CALL_SUBTEST_17((rank_2_update_by_slices_of_large_maps<double, RowMajor>()));
  CALL_SUBTEST_17((rank_2_update_by_slices_of_large_maps<std::complex<double>, ColMajor>()));
  CALL_SUBTEST_17((rank_2_update_by_slices_of_large_maps<std::complex<double>, RowMajor>()));
  CALL_SUBTEST_17((rank_2_update_by_slices_of_bounded_maps<std::complex<double>, ColMajor>()));
  CALL_SUBTEST_17((rank_2_update_by_slices_of_bounded_maps<std::complex<double>, RowMajor>()));

  // Deterministic blocking boundary tests (outside g_repeat).
  CALL_SUBTEST_8(product_selfadjoint_boundary<0>());
  CALL_SUBTEST_9(product_selfadjoint_boundary_complex<std::complex<float>>());
  CALL_SUBTEST_9(product_selfadjoint_boundary_complex<std::complex<double>>());
  CALL_SUBTEST_10(selfadjoint_one_column_real_view_destination());
  CALL_SUBTEST_10(selfadjoint_one_column_noncommutative());
  CALL_SUBTEST_10(selfadjoint_one_column_extreme_factors());
  CALL_SUBTEST_11((selfadjoint_one_column_sizes<float, Lower>()));
  CALL_SUBTEST_12((selfadjoint_one_column_sizes<float, Upper>()));
  CALL_SUBTEST_13((selfadjoint_one_column_sizes<double, Lower>()));
  CALL_SUBTEST_14((selfadjoint_one_column_sizes<double, Upper>()));
  CALL_SUBTEST_15((selfadjoint_one_column_sizes<std::complex<double>, Lower>()));
  CALL_SUBTEST_16((selfadjoint_one_column_sizes<std::complex<double>, Upper>()));
  CALL_SUBTEST_18(selfadjoint_vector_sizes<float>(1000));
  CALL_SUBTEST_18(selfadjoint_vector_sizes<double>(1000));
  CALL_SUBTEST_19(selfadjoint_vector_sizes<std::complex<float>>(1000));
  CALL_SUBTEST_19(selfadjoint_vector_sizes<std::complex<double>>(1000));
  // Complex numbers without packets.
  CALL_SUBTEST_20(selfadjoint_vector_sizes<std::complex<long double>>(36));
  CALL_SUBTEST_20(selfadjoint_vector_sizes<half>(36));
  CALL_SUBTEST_20(selfadjoint_vector_sizes<int>(162));
  CALL_SUBTEST_20(selfadjoint_vector_sizes<int16_t>(36));
}
