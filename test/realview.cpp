// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2025 The Eigen Authors
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_RUNTIME_NO_MALLOC
#include "main.h"

// wrapper that disables array-oriented access to real and imaginary components
struct TestComplex : public std::complex<float> {
  TestComplex() = default;
  TestComplex(std::complex<float> x) : std::complex<float>(x){};
  TestComplex(float x) : std::complex<float>(x){};
};
template <>
struct Eigen::NumTraits<TestComplex> : Eigen::NumTraits<std::complex<float>> {};
template <>
struct Eigen::internal::random_impl<TestComplex> : Eigen::internal::random_impl<std::complex<float>> {};

template <typename T>
void test_realview_readonly(const T&) {
  using Scalar = typename T::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;

  constexpr Index minRows = T::RowsAtCompileTime == Dynamic ? 1 : T::RowsAtCompileTime;
  constexpr Index maxRows = T::MaxRowsAtCompileTime == Dynamic ? (EIGEN_TEST_MAX_SIZE / 2) : T::MaxRowsAtCompileTime;
  constexpr Index minCols = T::ColsAtCompileTime == Dynamic ? 1 : T::ColsAtCompileTime;
  constexpr Index maxCols = T::MaxColsAtCompileTime == Dynamic ? (EIGEN_TEST_MAX_SIZE / 2) : T::MaxColsAtCompileTime;

  constexpr Index rowFactor = (NumTraits<Scalar>::IsComplex && !T::IsRowMajor) ? 2 : 1;
  constexpr Index colFactor = (NumTraits<Scalar>::IsComplex && T::IsRowMajor) ? 2 : 1;
  constexpr Index sizeFactor = NumTraits<Scalar>::IsComplex ? 2 : 1;

  Index rows = internal::random<Index>(minRows, maxRows);
  Index cols = internal::random<Index>(minCols, maxCols);

  T A(rows, cols), B(rows, cols);

  VERIFY(A.realView().rows() == rowFactor * A.rows());
  VERIFY(A.realView().cols() == colFactor * A.cols());
  VERIFY(A.realView().size() == sizeFactor * A.size());

  A.setRandom();
  VERIFY_IS_APPROX(A.matrix().cwiseAbs2().sum(), A.realView().matrix().cwiseAbs2().sum());
  for (Index col = 0; col < cols; ++col) {
    VERIFY_IS_APPROX(A.colwise().squaredNorm()(col), A.col(col).matrix().squaredNorm());
  }
  for (Index row = 0; row < rows; ++row) {
    VERIFY_IS_APPROX(A.rowwise().squaredNorm()(row), A.row(row).matrix().squaredNorm());
  }

  RealScalar alpha = internal::random(RealScalar(1), RealScalar(2));

  // B = A * alpha
  for (Index r = 0; r < rows; r++) {
    for (Index c = 0; c < cols; c++) {
      B.coeffRef(r, c) = A.coeff(r, c) * Scalar(alpha);
    }
  }
  VERIFY_IS_CWISE_APPROX(B.realView(), A.realView() * alpha);

  // B = A / alpha
  for (Index r = 0; r < rows; r++) {
    for (Index c = 0; c < cols; c++) {
      B.coeffRef(r, c) = A.coeff(r, c) / Scalar(alpha);
    }
  }
  VERIFY_IS_CWISE_APPROX(B.realView(), A.realView() / alpha);
}

template <typename T>
void test_realview(const T&) {
  using Scalar = typename T::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;

  constexpr Index minRows = T::RowsAtCompileTime == Dynamic ? 1 : T::RowsAtCompileTime;
  constexpr Index maxRows = T::MaxRowsAtCompileTime == Dynamic ? (EIGEN_TEST_MAX_SIZE / 2) : T::MaxRowsAtCompileTime;
  constexpr Index minCols = T::ColsAtCompileTime == Dynamic ? 1 : T::ColsAtCompileTime;
  constexpr Index maxCols = T::MaxColsAtCompileTime == Dynamic ? (EIGEN_TEST_MAX_SIZE / 2) : T::MaxColsAtCompileTime;

  constexpr Index rowFactor = (NumTraits<Scalar>::IsComplex && !T::IsRowMajor) ? 2 : 1;
  constexpr Index colFactor = (NumTraits<Scalar>::IsComplex && T::IsRowMajor) ? 2 : 1;
  constexpr Index sizeFactor = NumTraits<Scalar>::IsComplex ? 2 : 1;

  const Index rows = internal::random<Index>(minRows, maxRows);
  const Index cols = internal::random<Index>(minCols, maxCols);
  const Index realViewRows = rowFactor * rows;
  const Index realViewCols = colFactor * cols;

  const T A = T::Random(rows, cols);
  T B;

  VERIFY_IS_EQUAL(A.realView().rows(), rowFactor * A.rows());
  VERIFY_IS_EQUAL(A.realView().cols(), colFactor * A.cols());
  VERIFY_IS_EQUAL(A.realView().size(), sizeFactor * A.size());

  VERIFY_IS_APPROX(A.matrix().cwiseAbs2().sum(), A.realView().matrix().cwiseAbs2().sum());

  // test re-sizing realView during assignment
  B.realView() = A.realView();
  VERIFY_IS_APPROX(A, B);
  VERIFY_IS_APPROX(A.realView(), B.realView());

  const RealScalar alpha = internal::random(RealScalar(1), RealScalar(2));

  // B = A * alpha
  for (Index r = 0; r < rows; r++) {
    for (Index c = 0; c < cols; c++) {
      B.coeffRef(r, c) = A.coeff(r, c) * Scalar(alpha);
    }
  }
  VERIFY_IS_APPROX(B.realView(), A.realView() * alpha);

  B = A;
  B.realView() *= alpha;
  VERIFY_IS_APPROX(B.realView(), A.realView() * alpha);

  // B = A / alpha
  for (Index r = 0; r < rows; r++) {
    for (Index c = 0; c < cols; c++) {
      B.coeffRef(r, c) = A.coeff(r, c) / Scalar(alpha);
    }
  }
  VERIFY_IS_APPROX(B.realView(), A.realView() / alpha);

  B = A;
  B.realView() /= alpha;
  VERIFY_IS_APPROX(B.realView(), A.realView() / alpha);

  // force some usual access patterns
  const std::size_t malloc_size =
      (static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(Scalar)) + sizeof(RealScalar);
  void* data1 = internal::aligned_malloc(malloc_size);
  void* data2 = internal::aligned_malloc(malloc_size);
  Scalar* ptr1 = static_cast<Scalar*>(static_cast<void*>(static_cast<uint8_t*>(data1) + sizeof(RealScalar)));
  Scalar* ptr2 = static_cast<Scalar*>(static_cast<void*>(static_cast<uint8_t*>(data2) + sizeof(RealScalar)));
  Map<T> C(ptr1, rows, cols), D(ptr2, rows, cols);

  C.setRandom();
  D.setRandom();
  for (Index r = 0; r < realViewRows; r++) {
    for (Index c = 0; c < realViewCols; c++) {
      C.realView().coeffRef(r, c) = D.realView().coeff(r, c);
    }
  }
  VERIFY_IS_CWISE_EQUAL(C, D);

  // swap() through the views: these maps start at an odd real offset, and a reversed view has no direct access.
  C.setRandom();
  T C0 = C, D0 = D;
  C.realView().swap(D.realView());
  VERIFY_IS_CWISE_EQUAL(C, D0);
  VERIFY_IS_CWISE_EQUAL(D, C0);
  C.reverse().realView().swap(D.realView());
  VERIFY_IS_CWISE_EQUAL(C, T(C0.reverse()));
  VERIFY_IS_CWISE_EQUAL(D, T(D0.reverse()));

  C = A;

  for (Index c = 0; c < realViewCols - 1; c++) {
    B.realView().row(0).coeffRef(realViewCols - 1 - c) = C.realView().row(0).coeff(c + 1);
  }
  D.realView().row(0).tail(realViewCols - 1) = C.realView().row(0).tail(realViewCols - 1).reverse();
  VERIFY_IS_CWISE_EQUAL(B.realView().row(0).tail(realViewCols - 1), D.realView().row(0).tail(realViewCols - 1));

  for (Index r = 0; r < realViewRows - 1; r++) {
    B.realView().col(0).coeffRef(realViewRows - 1 - r) = C.realView().col(0).coeff(r + 1);
  }
  D.realView().col(0).tail(realViewRows - 1) = C.realView().col(0).tail(realViewRows - 1).reverse();
  VERIFY_IS_CWISE_EQUAL(B.realView().col(0).tail(realViewRows - 1), D.realView().col(0).tail(realViewRows - 1));

  internal::aligned_free(data1);
  internal::aligned_free(data2);
}

template <typename ComplexScalar, bool Enable = internal::packet_traits<ComplexScalar>::Vectorizable>
struct test_edge_cases_impl {
  static void run() {
    using namespace internal;
    using RealScalar = typename NumTraits<ComplexScalar>::Real;
    using ComplexPacket = typename packet_traits<ComplexScalar>::type;
    using RealPacket = typename unpacket_traits<ComplexPacket>::as_real;
    constexpr int ComplexSize = unpacket_traits<ComplexPacket>::size;
    constexpr int RealSize = 2 * ComplexSize;
    VectorX<ComplexScalar> a_data(2 * ComplexSize);
    Map<const VectorX<RealScalar>> a_data_asreal(reinterpret_cast<const RealScalar*>(a_data.data()), 2 * a_data.size());
    VectorX<RealScalar> b_data(RealSize);

    a_data.setRandom();
    evaluator<RealView<VectorX<ComplexScalar>>> eval(a_data.realView());

    for (Index offset = 0; offset < RealSize; offset++) {
      for (Index begin = 0; offset + begin < RealSize; begin++) {
        for (Index count = 0; begin + count < RealSize; count++) {
          b_data.setRandom();
          RealPacket res = eval.template packetSegment<Unaligned, RealPacket>(offset, begin, count);
          pstoreSegment(b_data.data(), res, begin, count);
          VERIFY_IS_CWISE_EQUAL(a_data_asreal.segment(offset + begin, count), b_data.segment(begin, count));
        }
      }
    }
  }
};

template <typename ComplexScalar>
struct test_edge_cases_impl<ComplexScalar, false> {
  static void run() {}
};

// Complex sequence c(i) = (i, -i) whose scalar path records the largest index it is asked for.
template <typename ComplexScalar>
struct index_recording_complex_op {
  Index* maxIndex;
  ComplexScalar operator()(Index i) const {
    *maxIndex = numext::maxi(*maxIndex, i);
    return value(i);
  }
  template <typename Packet>
  Packet packetOp(Index i) const {
    ComplexScalar values[internal::unpacket_traits<Packet>::size];
    for (int k = 0; k < internal::unpacket_traits<Packet>::size; ++k) values[k] = value(i + k);
    return internal::ploadu<Packet>(values);
  }
  static ComplexScalar value(Index i) {
    using RealScalar = typename NumTraits<ComplexScalar>::Real;
    return ComplexScalar(RealScalar(i), RealScalar(-i));
  }
};
template <typename ComplexScalar>
struct Eigen::internal::functor_traits<index_recording_complex_op<ComplexScalar>> {
  static constexpr int Cost = 1;
  static constexpr bool PacketAccess = true;
  static constexpr bool IsRepeatable = true;
};

// A segment starting at an odd (imaginary) position must not read the coefficient past its end.
template <typename ComplexScalar>
void test_odd_segment_bounds() {
  using namespace internal;
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  using ComplexPacket = typename packet_traits<ComplexScalar>::type;
  using RealPacket = typename unpacket_traits<ComplexPacket>::as_real;
  constexpr Index RealSize = 2 * unpacket_traits<ComplexPacket>::size;
  const Index n = RealSize;
  Index maxIndex = -1;
  const auto sequence = VectorX<ComplexScalar>::NullaryExpr(n, index_recording_complex_op<ComplexScalar>{&maxIndex});
  evaluator<RealView<const std::decay_t<decltype(sequence)>>> eval(sequence.realView());
  VectorX<RealScalar> expected(2 * n), actual(RealSize);
  for (Index i = 0; i < n; ++i) expected.template segment<2>(2 * i) << RealScalar(i), RealScalar(-i);
  for (Index count = 1; count <= RealSize; ++count) {
    const Index offset = 2 * n - count;
    RealPacket res = eval.template packetSegment<Unaligned, RealPacket>(offset, 0, count);
    pstoreSegment(actual.data(), res, 0, count);
    VERIFY_IS_CWISE_EQUAL(actual.head(count), expected.segment(offset, count));
    VERIFY(maxIndex < n);
  }
}

template <typename ComplexScalar, bool Enable = internal::packet_traits<ComplexScalar>::Vectorizable>
struct test_odd_segment_bounds_impl {
  static void run() { test_odd_segment_bounds<ComplexScalar>(); }
};
template <typename ComplexScalar>
struct test_odd_segment_bounds_impl<ComplexScalar, false> {
  static void run() {}
};

template <typename ComplexScalar>
void test_edge_cases(const ComplexScalar&) {
  test_edge_cases_impl<ComplexScalar>::run();
  test_odd_segment_bounds_impl<ComplexScalar>::run();
}

// The parts of non-adjacent complex coefficients have no uniform stride, so their RealView has no direct access.
template <typename ComplexScalar>
void test_strided_realview(const ComplexScalar&) {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  // Column-major, so that a row is the strided case.
  using ComplexMatrix = Matrix<ComplexScalar, Dynamic, Dynamic, ColMajor>;
  using RealRowVector = Matrix<RealScalar, 1, Dynamic>;
  const ComplexMatrix a = ComplexMatrix::Random(6, 8);
  VERIFY((int(internal::traits<std::decay_t<decltype(a.row(2).realView())>>::Flags) & DirectAccessBit) == 0);
  VERIFY((int(internal::traits<std::decay_t<decltype(a.col(2).realView())>>::Flags) & DirectAccessBit) != 0);

  RealRowVector expected(2 * a.cols());
  for (Index j = 0; j < a.cols(); ++j) {
    expected(2 * j) = numext::real(a(2, j));
    expected(2 * j + 1) = numext::imag(a(2, j));
  }
  const Ref<const RealRowVector, 0, InnerStride<>> row = a.row(2).realView();
  VERIFY_IS_CWISE_EQUAL(row, expected);

  // A writable view keeps LvalueBit, so its coeff() and wrapping evaluators return references into the complex
  // storage.
  ComplexMatrix b = a;
  auto bRow = b.row(2);
  auto bView = bRow.realView();
  const auto& constView = bView;
  for (Index j = 0; j < constView.size(); ++j) VERIFY_IS_EQUAL(constView.coeff(j), expected(j));
  VERIFY_IS_CWISE_EQUAL(RealRowVector(b.row(2).realView().array().matrix()), expected);
  VERIFY_IS_EQUAL(b.row(2).realView().segment(1, 5).sum(), expected.segment(1, 5).sum());

  // Products read a direct-access vector operand through data() and innerStride().
  using RealMatrix = Matrix<RealScalar, Dynamic, Dynamic>;
  const RealMatrix e = RealMatrix::Random(3, 2 * a.cols());
  VERIFY_IS_APPROX(e * a.row(2).realView().transpose(), e * expected.transpose());

  // data() keeps the constness of the viewed storage, including through an IndexedView of a const matrix.
  const RealScalar* aCol1 = reinterpret_cast<const RealScalar*>(a.data() + a.rows());
  VERIFY_IS_EQUAL(a(placeholders::all, seq(1, 7, 3)).realView().data(), aCol1);
  auto aCols = a(placeholders::all, seq(1, 7, 3));
  const auto aColsView = aCols.realView();
  VERIFY_IS_EQUAL(aColsView.data(), aCol1);
}

// A RealView over contiguous complex storage is a direct-access operand of the matrix-matrix product, which takes the
// operands' addresses through coeffRef() of a const reference.
template <typename ComplexScalar, int Options>
void test_realview_gemm_operand() {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  using ComplexMatrix = Matrix<ComplexScalar, Dynamic, Dynamic, Options>;
  using RealMatrix = Matrix<RealScalar, Dynamic, Dynamic, Options>;
  const Index rows = internal::random<Index>(20, 30), cols = internal::random<Index>(20, 30);
  ComplexMatrix a = ComplexMatrix::Random(rows, cols);
  const ComplexMatrix& ca = a;
  const bool rowMajor = Options == RowMajor;
  const Index viewRows = rowMajor ? rows : 2 * rows, viewCols = rowMajor ? 2 * cols : cols;
  RealMatrix expected(viewRows, viewCols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) {
      expected(rowMajor ? i : 2 * i, rowMajor ? 2 * j : j) = numext::real(a(i, j));
      expected(rowMajor ? i : 2 * i + 1, rowMajor ? 2 * j + 1 : j) = numext::imag(a(i, j));
    }
  const RealMatrix left = RealMatrix::Random(25, viewRows), right = RealMatrix::Random(viewCols, 25);
  const RealMatrix leftExpected = left * expected, rightExpected = expected * right;
  const RealMatrix gram = expected.transpose() * expected;

  VERIFY_IS_APPROX(RealMatrix(left * a.realView()), leftExpected);
  VERIFY_IS_APPROX(RealMatrix(a.realView() * right), rightExpected);
  VERIFY_IS_APPROX(RealMatrix(left * ca.realView()), leftExpected);
  VERIFY_IS_APPROX(RealMatrix(ca.realView() * right), rightExpected);
  VERIFY_IS_APPROX(RealMatrix(a.realView().transpose() * a.realView()), gram);
  VERIFY_IS_APPROX(RealMatrix(left * a.block(0, 0, rows, cols).realView()), leftExpected);
  RealMatrix sum = RealMatrix::Ones(25, 25);
  sum.noalias() += left * a.realView() * right;
  VERIFY_IS_APPROX(sum, RealMatrix(RealMatrix::Ones(25, 25) + leftExpected * right));
}

// Single-index coeffRef() of a view with linear access, written through and read back against the dense reference; the
// views without direct access go through the evaluator.
template <typename ComplexScalar, int Options>
void test_realview_linear_coeff_ref() {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  using ComplexMatrix = Matrix<ComplexScalar, Dynamic, Dynamic, Options>;
  using ComplexVector = Matrix<ComplexScalar, Dynamic, 1>;
  using RealVector = Matrix<RealScalar, Dynamic, 1>;
  const Index rows = internal::random<Index>(2, 9), cols = internal::random<Index>(2, 9);

  // Contiguous matrix: the linear order is the storage order, two scalars per complex coefficient.
  ComplexMatrix a = ComplexMatrix::Random(rows, cols);
  const ComplexMatrix& ca = a;
  const RealScalar* storage = reinterpret_cast<const RealScalar*>(a.data());
  auto aView = a.realView();
  const auto cView = ca.realView();
  for (Index i = 0; i < aView.size(); ++i) {
    VERIFY_IS_EQUAL(aView.coeffRef(i), storage[i]);
    VERIFY_IS_EQUAL(cView.coeffRef(i), storage[i]);
    VERIFY_IS_EQUAL(a.realView().coeffRef(i), storage[i]);
  }
  const ComplexMatrix original = a;
  for (Index i = 0; i < aView.size(); ++i) aView.coeffRef(i) = RealScalar(i);
  for (Index i = 0; i < a.size(); ++i) VERIFY_IS_EQUAL(a(i), ComplexScalar(RealScalar(2 * i), RealScalar(2 * i + 1)));
  a = original;

  // A contiguous column vector, and a vector that is a block of the matrix.
  ComplexVector v = ComplexVector::Random(rows);
  RealVector vExpected(2 * rows);
  for (Index i = 0; i < rows; ++i) {
    vExpected(2 * i) = numext::real(v(i));
    vExpected(2 * i + 1) = numext::imag(v(i));
  }
  auto vView = v.realView();
  for (Index i = 0; i < vView.size(); ++i) VERIFY_IS_EQUAL(vView.coeffRef(i), vExpected(i));
  const Index col = internal::random<Index>(0, cols - 1);
  auto colBlock = a.col(col);
  auto colView = colBlock.realView();
  for (Index i = 0; i < colView.size(); ++i) {
    VERIFY_IS_EQUAL(colView.coeffRef(i), (i & 1) ? numext::imag(a(i / 2, col)) : numext::real(a(i / 2, col)));
  }
  colView.coeffRef(1) = RealScalar(7);
  VERIFY_IS_EQUAL(numext::imag(a(0, col)), RealScalar(7));

  // Vectors without direct access: a row of the matrix, and a Map with inner stride 2.
  const Index row = internal::random<Index>(0, rows - 1);
  auto rowBlock = a.row(row);
  auto rowView = rowBlock.realView();
  for (Index i = 0; i < rowView.size(); ++i) {
    VERIFY_IS_EQUAL(rowView.coeffRef(i), (i & 1) ? numext::imag(a(row, i / 2)) : numext::real(a(row, i / 2)));
  }
  ComplexVector buffer = ComplexVector::Random(2 * rows);
  Map<ComplexVector, 0, InnerStride<2>> strided(buffer.data(), rows);
  auto stridedView = strided.realView();
  for (Index i = 0; i < stridedView.size(); ++i) {
    VERIFY_IS_EQUAL(stridedView.coeffRef(i),
                    (i & 1) ? numext::imag(buffer(2 * (i / 2))) : numext::real(buffer(2 * (i / 2))));
  }
  stridedView.coeffRef(2 * rows - 1) = RealScalar(5);
  VERIFY_IS_EQUAL(numext::imag(buffer(2 * (rows - 1))), RealScalar(5));
}

// A complex scalar whose members are in the reverse order of std::complex, so it is not an array of two reals: a
// RealView of it reads through real() and imag() and has no coeffRef().
namespace reordered_complex {
struct Complex {
  Complex(double r = 0, double i = 0) : imag_value(i), real_value(r) {}
  double imag_value;
  double real_value;
};
double real(const Complex& x) { return x.real_value; }
double imag(const Complex& x) { return x.imag_value; }
}  // namespace reordered_complex
template <>
struct Eigen::NumTraits<reordered_complex::Complex> : Eigen::NumTraits<double> {
  static constexpr bool IsComplex = true;
};

// True when both coeffRef(row, col) and coeffRef(index) can be called on a V&.
template <typename V, typename = void>
struct has_coeff_ref : std::false_type {};
template <typename V>
struct has_coeff_ref<V, internal::void_t<decltype(std::declval<V&>().coeffRef(Index(0), Index(0))),
                                         decltype(std::declval<V&>().coeffRef(Index(0)))>> : std::true_type {};

// RealView::coeffRef() exists for std::complex views only: non-const with LvalueBit, const with DirectAccessBit.
void test_realview_coeff_ref_availability() {
  using StdVector = Matrix<std::complex<double>, Dynamic, 1>;
  using StdView = decltype(std::declval<StdVector&>().realView());
  using ConstStdView = decltype(std::declval<const StdVector&>().realView());
  static_assert(has_coeff_ref<StdView>::value, "std::complex view");
  static_assert(has_coeff_ref<const StdView>::value, "const view object");
  static_assert(has_coeff_ref<ConstStdView>::value, "view of const xpr");
  // A view of a const expression has no LvalueBit, so only the const overloads are candidates.
  static_assert(std::is_same<decltype(std::declval<ConstStdView&>().coeffRef(Index(0))), const double&>::value,
                "view of const xpr is read-only");
  static_assert(std::is_same<decltype(std::declval<StdView&>().coeffRef(Index(0))), double&>::value, "writable");

  using Custom = reordered_complex::Complex;
  // Column-major: the coefficients checked below are indexed by row.
  using CustomMatrix = Matrix<Custom, Dynamic, Dynamic, ColMajor>;
  using CustomView = decltype(std::declval<CustomMatrix&>().realView());
  using ConstCustomView = decltype(std::declval<const CustomMatrix&>().realView());
  static_assert(!has_coeff_ref<CustomView>::value, "custom, non-const");
  static_assert(!has_coeff_ref<const CustomView>::value, "custom, const view object");
  static_assert(!has_coeff_ref<ConstCustomView>::value, "custom, view of const xpr");

  // The coefficients are still read through real() and imag().
  const Index rows = internal::random<Index>(1, 9), cols = internal::random<Index>(1, 9);
  CustomMatrix m(rows, cols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) m(i, j) = Custom(internal::random<double>(), internal::random<double>());
  const CustomMatrix& cm = m;
  auto view = m.realView();
  auto constView = cm.realView();
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) {
      VERIFY_IS_EQUAL(view.coeff(2 * i, j), m(i, j).real_value);
      VERIFY_IS_EQUAL(view.coeff(2 * i + 1, j), m(i, j).imag_value);
      VERIFY_IS_EQUAL(constView.coeff(2 * i, j), m(i, j).real_value);
      VERIFY_IS_EQUAL(constView.coeff(2 * i + 1, j), m(i, j).imag_value);
    }
  Matrix<Custom, Dynamic, 1> v(rows);
  for (Index i = 0; i < rows; ++i) v(i) = Custom(internal::random<double>(), internal::random<double>());
  auto vView = v.realView();
  for (Index i = 0; i < rows; ++i) {
    VERIFY_IS_EQUAL(vView.coeff(2 * i), v(i).real_value);
    VERIFY_IS_EQUAL(vView.coeff(2 * i + 1), v(i).imag_value);
  }
}

// A range-for keeps the RealView alive, but not a temporary that it views: the view must hold its own copy of any
// expression that is nested by value.
template <typename ComplexScalar>
void test_realview_of_temporary(const ComplexScalar&) {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  using ComplexMatrix = Matrix<ComplexScalar, Dynamic, Dynamic>;
  using RealMatrix = Matrix<RealScalar, Dynamic, Dynamic>;
  const ComplexMatrix a = ComplexMatrix::Random(6, 8);

  ComplexMatrix b = a;
  for (RealScalar& x : b.col(2).realView()) x *= RealScalar(2);
  for (RealScalar& x : b.row(2).realView()) x *= RealScalar(2);
  ComplexMatrix expected = a;
  expected.col(2) *= RealScalar(2);
  expected.row(2) *= RealScalar(2);
  VERIFY_IS_CWISE_EQUAL(b, expected);

  const Matrix<ComplexScalar, Dynamic, 1> sum = a.col(1) + a.col(2);
  Index k = 0;
  for (RealScalar x : (a.col(1) + a.col(2)).realView()) {
    VERIFY_IS_EQUAL(x, sum.realView()(k));
    ++k;
  }
  VERIFY_IS_EQUAL(k, 2 * a.rows());

  // An IndexedView owns its index list.
  const std::vector<int> picked = {4, 0, 2};
  for (RealScalar& x : b(picked, 1).realView()) x = RealScalar(0);
  for (int i : picked) expected(i, 1) = ComplexScalar(0);
  VERIFY_IS_CWISE_EQUAL(b, expected);

  // The evaluator of an IndexedView refers to the expression, which must be the one that the view holds.
  const ComplexMatrix aPicked = a(picked, picked);
  VERIFY_IS_CWISE_EQUAL(RealMatrix(a(picked, picked).realView()), RealMatrix(aPicked.realView()));
}

// The row-major triangular product kernel addresses its destination through data() and innerStride(), so it evaluates
// into a temporary for a view without direct access and writes the viewed coefficients only.
template <typename ComplexScalar>
void test_strided_realview_product_destination(const ComplexScalar&) {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  using RealMatrix = Matrix<RealScalar, Dynamic, Dynamic>;
  using RowMajorRealMatrix = Matrix<RealScalar, Dynamic, Dynamic, RowMajor>;
  using RowMajorComplexMatrix = Matrix<ComplexScalar, Dynamic, Dynamic, RowMajor>;
  using RealVector = Matrix<RealScalar, Dynamic, 1>;
  const RowMajorRealMatrix t = RowMajorRealMatrix::Random(8, 8);
  const RealMatrix tLower = t.template triangularView<Lower>(), tUnitLower = t.template triangularView<UnitLower>();
  const RealVector x = RealVector::Random(8);
  for (Index j = 0; j < 3; ++j) {
    RowMajorComplexMatrix z = RowMajorComplexMatrix::Zero(4, 3), zExpected = z;
    STATIC_CHECK(!internal::has_direct_access<decltype(z.col(j).realView())>::value);
    z.col(j).realView().noalias() = t.template triangularView<Lower>() * x;
    zExpected.col(j).realView() = RealVector(tLower * x);
    VERIFY_IS_APPROX(z, zExpected);
    // A row vector times a column-major triangular factor runs the same row-major kernel.
    z.col(j).realView().transpose().noalias() += x.transpose() * t.transpose().template triangularView<UnitUpper>();
    zExpected.col(j).realView() += RealVector(tUnitLower * x);
    VERIFY_IS_APPROX(z, zExpected);
  }
  // A zero factor is settled before the temporary is allocated. In a unit triangle it annihilates only the strictly
  // triangular part, so the unit diagonal of an updated destination still contributes.
  {
    const Index n = 32;
    const RowMajorRealMatrix big = RowMajorRealMatrix::Random(n, n);
    const RealVector xBig = RealVector::Random(n);
    RowMajorComplexMatrix zBig = RowMajorComplexMatrix::Random(n / 2, 2), zBigExpected = zBig;
    internal::set_is_malloc_allowed(false);
    zBig.col(1).realView().noalias() += big.template triangularView<Lower>() * (RealScalar(0) * xBig);
    zBig.col(1).realView().noalias() += big.template triangularView<UnitLower>() * (RealScalar(0) * xBig);
    zBig.col(1).realView().noalias() += (RealScalar(0) * big).template triangularView<Lower>() * xBig;
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_EQUAL(zBig, zBigExpected);
    internal::set_is_malloc_allowed(false);
    zBig.col(1).realView().noalias() += (RealScalar(0) * big).template triangularView<UnitLower>() * xBig;
    internal::set_is_malloc_allowed(true);
    zBigExpected.col(1).realView() += xBig;
    VERIFY_IS_APPROX(zBig, zBigExpected);
  }

  // A destination with direct access keeps the direct path.
  RealVector y = RealVector::Zero(8);
  y.noalias() = t.template triangularView<Lower>() * x;
  VERIFY_IS_APPROX(y, RealVector(tLower * x));
}

// Applies op to the RealView of the strided destination z and to a plain copy of it, then compares the two and checks
// that the memory between the viewed coefficients is untouched.
template <typename ComplexMap, typename ComplexVector, typename Op>
void verify_strided_realview_update(ComplexMap& z, ComplexVector& buffer, const Op& op) {
  using ComplexScalar = typename ComplexVector::Scalar;
  STATIC_CHECK(!internal::has_direct_access<decltype(z.realView())>::value);
  const ComplexScalar sentinel(7, -7);
  buffer.setConstant(sentinel);
  z.setRandom();
  auto view = z.realView();
  typename decltype(view)::PlainObject expected = view;
  op(view);
  op(expected);
  VERIFY_IS_APPROX(view, expected);
  z.setConstant(sentinel);
  VERIFY_IS_CWISE_EQUAL(buffer, ComplexVector::Constant(buffer.size(), sentinel));
}

// Level-3 products and triangular updates whose destination is an n x n view. The other operands are RealMatrix.
template <typename RealMatrix, typename ComplexMap, typename ComplexVector>
void test_strided_realview_matrix_destination(ComplexMap& z, ComplexVector& buffer) {
  using RealScalar = typename RealMatrix::Scalar;
  using RealVector = Matrix<RealScalar, RealMatrix::RowsAtCompileTime, 1>;
  const Index n = z.realView().rows();
  VERIFY_IS_EQUAL(z.realView().cols(), n);
  RealMatrix a = RealMatrix::Random(n, n), b = RealMatrix::Random(n, n);
  const RealVector x = RealVector::Random(n), y = RealVector::Random(n);
  const RealScalar s(2.5);
  // The lambdas below name their captures: under [&], MSVC 14.29 misses a name that only follows a .template call.
  const auto verify = [&](const auto& op) { verify_strided_realview_update(z, buffer, op); };

  // General products.
  verify([&a, &b](auto& r) { r.noalias() = a * b; });
  verify([&a, &b](auto& r) { r.noalias() += a.transpose() * b; });
  verify([&a, &b](auto& r) { r.noalias() -= a * b.transpose(); });
  verify([&a, &b, &s](auto& r) { r.noalias() += (s * a) * b; });
  verify([&a, &b, &s](auto& r) { r.noalias() += s * (a * b); });
  verify([&a, &b, &n](auto& r) { r.topRows(n - 1).noalias() += a.topRows(n - 1) * b; });
  verify([&x, &y](auto& r) { r.noalias() += x * y.transpose(); });

  // A triangular factor on either side.
  verify([&a, &b](auto& r) { r.noalias() = a.template triangularView<Lower>() * b; });
  verify([&a, &b](auto& r) { r.noalias() += b * a.template triangularView<Upper>(); });
  verify([&a, &b, &s](auto& r) { r.noalias() -= (s * a).template triangularView<UnitLower>() * b; });
  verify([&a, &b, &s](auto& r) { r.noalias() += b * (s * a).template triangularView<UnitUpper>(); });
  verify([&a, &b](auto& r) { r.noalias() = a.template triangularView<Upper>() * b.template triangularView<Lower>(); });

  // A selfadjoint factor on either side.
  verify([&a, &b](auto& r) { r.noalias() = a.template selfadjointView<Lower>() * b; });
  verify([&a, &b](auto& r) { r.noalias() += b * a.template selfadjointView<Upper>(); });
  verify([&a, &b, &s](auto& r) { r.noalias() -= a.template selfadjointView<Upper>() * (s * b); });

  // Updates of one triangle: rank k, then rank 1 and rank 2.
  verify([&a, &b](auto& r) { r.template triangularView<Lower>() = a * b.transpose(); });
  verify([&a, &b, &s](auto& r) { r.template triangularView<Upper>() += s * a * b; });
  verify([&a, &b](auto& r) { r.template triangularView<StrictlyLower>() -= a * b; });
  verify([&a, &b](auto& r) { r.template triangularView<StrictlyUpper>() = a * b; });
  verify([&a, &s](auto& r) { r.template selfadjointView<Lower>().rankUpdate(a, s); });
  verify([&a, &s](auto& r) { r.template selfadjointView<Upper>().rankUpdate(a.transpose(), -s); });
  verify([&x, &y](auto& r) { r.template triangularView<Lower>() += x * y.transpose(); });
  verify([&x, &s](auto& r) { r.template selfadjointView<Upper>().rankUpdate(x, s); });
  verify([&x, &y](auto& r) { r.template selfadjointView<Lower>().rankUpdate(x, y); });

  // Matrix-vector products into a column and a row, for both storage orders of the matrix.
  const Matrix<RealScalar, RealMatrix::RowsAtCompileTime, RealMatrix::ColsAtCompileTime, RowMajor> aRowMajor = a;
  verify([&a, &x](auto& r) { r.col(1).noalias() = a * x; });
  verify([&aRowMajor, &x](auto& r) { r.col(1).noalias() += aRowMajor * x; });
  verify([&a, &x](auto& r) { r.row(1).noalias() += x.transpose() * a; });
  verify([&aRowMajor, &x](auto& r) { r.row(1).noalias() -= x.transpose() * aRowMajor; });
}

// n is the size of the view: 4 takes the coefficient-based products and 40 the blocked ones.
template <typename ComplexScalar, int Options, int InnerStrideAtCompileTime>
void test_strided_realview_matrix_stride(Index n, Index inner) {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  using ComplexMatrix = Matrix<ComplexScalar, Dynamic, Dynamic, Options>;
  using ComplexVector = Matrix<ComplexScalar, Dynamic, 1>;
  using StrideType = Stride<Dynamic, InnerStrideAtCompileTime>;
  const Index rows = Options == RowMajor ? n : n / 2, cols = Options == RowMajor ? n / 2 : n;
  // For either storage order, z has n inner vectors of n / 2 coefficients.
  const Index outer = (n / 2) * inner + 3;
  ComplexVector buffer(outer * n);
  Map<ComplexMatrix, 0, StrideType> z(buffer.data(), rows, cols, StrideType(outer, inner));
  test_strided_realview_matrix_destination<Matrix<RealScalar, Dynamic, Dynamic>>(z, buffer);
}

// Compile-time sizes and strides.
template <typename ComplexScalar, int Options, int N>
void test_strided_realview_fixed_matrix() {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  constexpr int Rows = Options == RowMajor ? N : N / 2, Cols = Options == RowMajor ? N / 2 : N;
  constexpr int Outer = (N / 2) * 2 + 1;
  using ComplexVector = Matrix<ComplexScalar, Dynamic, 1>;
  ComplexVector buffer(Outer * N);
  Map<Matrix<ComplexScalar, Rows, Cols, Options>, 0, Stride<Outer, 2>> z(buffer.data());
  test_strided_realview_matrix_destination<Matrix<RealScalar, N, N>>(z, buffer);
}

// A fixed-size view larger than EIGEN_STACK_ALLOCATION_LIMIT, whose copy must not be a fixed-size object.
template <typename ComplexScalar, int N>
void test_strided_realview_large_fixed_matrix() {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  using RealMatrix = Matrix<RealScalar, Dynamic, Dynamic>;
  Matrix<ComplexScalar, Dynamic, 1> buffer = Matrix<ComplexScalar, Dynamic, 1>::Random((N + 1) * N);
  Map<Matrix<ComplexScalar, N / 2, N, ColMajor>, 0, Stride<N + 1, 2>> z(buffer.data());
  const RealMatrix a = RealMatrix::Random(N, N), b = RealMatrix::Random(N, N);
  const Matrix<RealScalar, Dynamic, 1> x = a.col(0), y = b.col(0);
  auto view = z.realView();
  RealMatrix expected = view, plain_buffer = view;
  Map<Matrix<RealScalar, N, N>> plain(plain_buffer.data());
  const auto verify = [&](const auto& op) {
    op(view);
    op(plain);
    op(expected);
    VERIFY_IS_APPROX(view, expected);
    VERIFY_IS_APPROX(plain, expected);
  };
  verify([&a, &b](auto& r) { r.noalias() += a * b; });
  verify([&a, &b](auto& r) { r.noalias() += a.template triangularView<Lower>() * b; });
  verify([&a, &b](auto& r) { r.noalias() += a.template selfadjointView<Lower>() * b; });
  verify([&a, &b](auto& r) { r.template triangularView<Lower>() += a * b; });
  verify([&a](auto& r) { r.template selfadjointView<Upper>().rankUpdate(a); });
  verify([&x](auto& r) { r.template selfadjointView<Lower>().rankUpdate(x); });
  verify([&x, &y](auto& r) { r.template selfadjointView<Lower>().rankUpdate(x, y); });
  // Products of fixed size: an outer product, and a product into a triangle that is not square.
  const Map<const Matrix<RealScalar, N, 1>> x_fixed(x.data()), y_fixed(y.data());
  const Map<const Matrix<RealScalar, N, N>> a_fixed(a.data());
  const Map<const Matrix<RealScalar, N, N - 20>> b_fixed(b.data());
  verify([&x_fixed, &y_fixed](auto& r) { r.template triangularView<Lower>() += x_fixed * y_fixed.transpose(); });
  verify([&a_fixed, &b_fixed](auto& r) {
    r.template leftCols<N - 20>().template triangularView<Lower>() = a_fixed * b_fixed;
  });
}

// Column and row vectors with an inner stride.
template <typename ComplexScalar, int InnerStrideAtCompileTime>
void test_strided_realview_vector_destination(Index n, Index inner) {
  using RealScalar = typename NumTraits<ComplexScalar>::Real;
  using RealMatrix = Matrix<RealScalar, Dynamic, Dynamic>;
  using RealVector = Matrix<RealScalar, Dynamic, 1>;
  using ComplexVector = Matrix<ComplexScalar, Dynamic, 1>;
  using ComplexRowVector = Matrix<ComplexScalar, 1, Dynamic>;
  using StrideType = InnerStride<InnerStrideAtCompileTime>;
  const RealMatrix a = RealMatrix::Random(n, n);
  const Matrix<RealScalar, Dynamic, Dynamic, RowMajor> aRowMajor = a;
  const RealVector x = RealVector::Random(n);
  const RealScalar s(2.5);
  ComplexVector buffer((n / 2) * inner);

  Map<ComplexVector, 0, StrideType> col(buffer.data(), n / 2, StrideType(inner));
  const auto verifyCol = [&](const auto& op) { verify_strided_realview_update(col, buffer, op); };
  verifyCol([&](auto& r) { r.noalias() = a * x; });
  verifyCol([&](auto& r) { r.noalias() += aRowMajor * x; });
  verifyCol([&](auto& r) { r.noalias() -= a.transpose() * (s * x); });
  verifyCol([&](auto& r) { r.noalias() += a.template triangularView<Lower>() * x; });
  verifyCol([&](auto& r) { r.noalias() += aRowMajor.template triangularView<UnitUpper>() * x; });
  verifyCol([&](auto& r) { r.noalias() += a.template selfadjointView<Lower>() * x; });

  Map<ComplexRowVector, 0, StrideType> row(buffer.data(), n / 2, StrideType(inner));
  const auto verifyRow = [&](const auto& op) { verify_strided_realview_update(row, buffer, op); };
  verifyRow([&](auto& r) { r.noalias() = x.transpose() * a; });
  verifyRow([&](auto& r) { r.noalias() += x.transpose() * aRowMajor; });
  verifyRow([&](auto& r) { r.noalias() -= x.transpose() * a.template triangularView<Upper>(); });
  verifyRow([&](auto& r) { r.noalias() += x.transpose() * a.template selfadjointView<Upper>(); });
}

// A RealView cannot hold half a complex coefficient, so resize() must reject an odd inner size, not round it down.
template <typename ComplexScalar>
void test_odd_resize(const ComplexScalar&) {
  VectorX<ComplexScalar> v;
  v.realView().resize(8);
  VERIFY_IS_EQUAL(v.size(), 4);
  v.realView().resize(6, 1);
  VERIFY_IS_EQUAL(v.size(), 3);
  VERIFY_RAISES_ASSERT(v.realView().resize(7));
  VERIFY_RAISES_ASSERT(v.realView().resize(7, 1));

  Matrix<ComplexScalar, Dynamic, Dynamic, RowMajor> m;
  m.realView().resize(3, 4);
  VERIFY_IS_EQUAL(m.rows(), 3);
  VERIFY_IS_EQUAL(m.cols(), 2);
  VERIFY_RAISES_ASSERT(m.realView().resize(4, 3));

  // A Map cannot be resized, and an odd size must not pass for the size it already has.
  ComplexScalar buffer[3];
  Map<VectorX<ComplexScalar>> map(buffer, 3);
  map.realView().resize(6);
  VERIFY_RAISES_ASSERT(map.realView().resize(7));
  VERIFY_RAISES_ASSERT(map.realView().resize(7, 1));
}

template <typename Scalar, int Rows, int Cols, int MaxRows = Rows, int MaxCols = Cols>
void test_realview_readonly() {
  // if Rows == 1, don't test ColMajor as it is not a valid array
  using ColMajorMatrixType = Matrix<Scalar, Rows, Cols, Rows == 1 ? RowMajor : ColMajor, MaxRows, MaxCols>;
  using ColMajorArrayType = Array<Scalar, Rows, Cols, Rows == 1 ? RowMajor : ColMajor, MaxRows, MaxCols>;
  // if Cols == 1, don't test RowMajor as it is not a valid array
  using RowMajorMatrixType = Matrix<Scalar, Rows, Cols, Cols == 1 ? ColMajor : RowMajor, MaxRows, MaxCols>;
  using RowMajorArrayType = Array<Scalar, Rows, Cols, Cols == 1 ? ColMajor : RowMajor, MaxRows, MaxCols>;
  test_realview_readonly(ColMajorMatrixType());
  test_realview_readonly(ColMajorArrayType());
  test_realview_readonly(RowMajorMatrixType());
  test_realview_readonly(RowMajorArrayType());
}

template <typename Scalar, int Rows, int Cols, int MaxRows = Rows, int MaxCols = Cols>
void test_realview_readwrite() {
  // if Rows == 1, don't test ColMajor as it is not a valid array
  using ColMajorMatrixType = Matrix<Scalar, Rows, Cols, Rows == 1 ? RowMajor : ColMajor, MaxRows, MaxCols>;
  using ColMajorArrayType = Array<Scalar, Rows, Cols, Rows == 1 ? RowMajor : ColMajor, MaxRows, MaxCols>;
  // if Cols == 1, don't test RowMajor as it is not a valid array
  using RowMajorMatrixType = Matrix<Scalar, Rows, Cols, Cols == 1 ? ColMajor : RowMajor, MaxRows, MaxCols>;
  using RowMajorArrayType = Array<Scalar, Rows, Cols, Cols == 1 ? ColMajor : RowMajor, MaxRows, MaxCols>;
  test_realview(ColMajorMatrixType());
  test_realview(ColMajorArrayType());
  test_realview(RowMajorMatrixType());
  test_realview(RowMajorArrayType());
}

template <int Rows, int Cols, int MaxRows = Rows, int MaxCols = Cols>
void test_realview() {
  test_realview_readwrite<float, Rows, Cols, MaxRows, MaxCols>();
  test_realview_readwrite<std::complex<float>, Rows, Cols, MaxRows, MaxCols>();
  test_realview_readwrite<double, Rows, Cols, MaxRows, MaxCols>();
  test_realview_readwrite<std::complex<double>, Rows, Cols, MaxRows, MaxCols>();
  test_realview_readonly<TestComplex, Rows, Cols, MaxRows, MaxCols>();
}

// packet_traits<long double>::size is 1 on every supported target, so RealView's
// vectorized paths are unreachable for it and repeating it over the shape matrix
// only re-instantiates the same scalar fallback. Cover it on the fully dynamic
// and fully fixed shapes, which are the two storage layouts it can distinguish.
template <int Rows, int Cols, int MaxRows = Rows, int MaxCols = Cols>
void test_realview_long_double() {
  test_realview_readwrite<long double, Rows, Cols, MaxRows, MaxCols>();
  test_realview_readwrite<std::complex<long double>, Rows, Cols, MaxRows, MaxCols>();
}

EIGEN_DECLARE_TEST(realview) {
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((test_realview<Dynamic, Dynamic, Dynamic, Dynamic>()));
    CALL_SUBTEST_2((test_realview<Dynamic, Dynamic, 17, Dynamic>()));
    CALL_SUBTEST_3((test_realview<Dynamic, Dynamic, Dynamic, 19>()));
    CALL_SUBTEST_4((test_realview<Dynamic, Dynamic, 17, 19>()));
    CALL_SUBTEST_5((test_realview<17, Dynamic, 17, Dynamic>()));
    CALL_SUBTEST_6((test_realview<Dynamic, 19, Dynamic, 19>()));
    CALL_SUBTEST_7((test_realview<17, 19, 17, 19>()));
    CALL_SUBTEST_8((test_realview<Dynamic, 1>()));
    CALL_SUBTEST_9((test_realview<1, Dynamic>()));
    CALL_SUBTEST_10((test_realview<1, 1>()));
    CALL_SUBTEST_11(test_edge_cases(std::complex<float>()));
    CALL_SUBTEST_11(test_strided_realview(std::complex<float>()));
    CALL_SUBTEST_11((test_realview_gemm_operand<std::complex<float>, ColMajor>()));
    CALL_SUBTEST_11((test_realview_gemm_operand<std::complex<float>, RowMajor>()));
    CALL_SUBTEST_11((test_realview_linear_coeff_ref<std::complex<float>, ColMajor>()));
    CALL_SUBTEST_11((test_realview_linear_coeff_ref<std::complex<float>, RowMajor>()));
    CALL_SUBTEST_12(test_edge_cases(std::complex<double>()));
    CALL_SUBTEST_12(test_strided_realview(std::complex<double>()));
    CALL_SUBTEST_12((test_realview_gemm_operand<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_12((test_realview_gemm_operand<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_12((test_realview_linear_coeff_ref<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_12((test_realview_linear_coeff_ref<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_11(test_realview_coeff_ref_availability());
    CALL_SUBTEST_11(test_realview_of_temporary(std::complex<float>()));
    CALL_SUBTEST_12(test_realview_of_temporary(std::complex<double>()));
    CALL_SUBTEST_11(test_strided_realview_product_destination(std::complex<float>()));
    CALL_SUBTEST_12(test_strided_realview_product_destination(std::complex<double>()));
    CALL_SUBTEST_11(test_odd_resize(std::complex<float>()));
    CALL_SUBTEST_12(test_odd_resize(std::complex<double>()));
    CALL_SUBTEST_13((test_realview_long_double<Dynamic, Dynamic, Dynamic, Dynamic>()));
    CALL_SUBTEST_13((test_realview_long_double<17, 19, 17, 19>()));
    CALL_SUBTEST_14((test_strided_realview_matrix_stride<std::complex<float>, ColMajor, Dynamic>(4, 2)));
    CALL_SUBTEST_14((test_strided_realview_matrix_stride<std::complex<float>, ColMajor, Dynamic>(40, 2)));
    CALL_SUBTEST_14((test_strided_realview_matrix_stride<std::complex<float>, RowMajor, 2>(4, 2)));
    CALL_SUBTEST_14((test_strided_realview_matrix_stride<std::complex<float>, RowMajor, 2>(40, 2)));
    CALL_SUBTEST_14((test_strided_realview_fixed_matrix<std::complex<float>, ColMajor, 4>()));
    CALL_SUBTEST_14((test_strided_realview_fixed_matrix<std::complex<float>, RowMajor, 24>()));
    CALL_SUBTEST_14((test_strided_realview_vector_destination<std::complex<float>, Dynamic>(4, 3)));
    CALL_SUBTEST_14((test_strided_realview_vector_destination<std::complex<float>, 2>(40, 2)));
    CALL_SUBTEST_15((test_strided_realview_matrix_stride<std::complex<double>, RowMajor, Dynamic>(4, 3)));
    CALL_SUBTEST_15((test_strided_realview_matrix_stride<std::complex<double>, RowMajor, Dynamic>(40, 3)));
    CALL_SUBTEST_15((test_strided_realview_matrix_stride<std::complex<double>, ColMajor, 2>(4, 2)));
    CALL_SUBTEST_15((test_strided_realview_matrix_stride<std::complex<double>, ColMajor, 2>(40, 2)));
    // A run-time inner stride of 1 leaves the view contiguous, but still without direct access.
    CALL_SUBTEST_15((test_strided_realview_matrix_stride<std::complex<double>, ColMajor, Dynamic>(24, 1)));
    CALL_SUBTEST_15((test_strided_realview_fixed_matrix<std::complex<double>, RowMajor, 4>()));
    CALL_SUBTEST_15((test_strided_realview_fixed_matrix<std::complex<double>, ColMajor, 24>()));
    CALL_SUBTEST_15((test_strided_realview_vector_destination<std::complex<double>, 2>(4, 2)));
    CALL_SUBTEST_15((test_strided_realview_vector_destination<std::complex<double>, Dynamic>(40, 3)));
    CALL_SUBTEST_15((test_strided_realview_large_fixed_matrix<std::complex<double>, 200>()));
  }
}
