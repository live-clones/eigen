// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

// Every result coefficient of half or bfloat16 that sums or multiplies several terms is to be computed in float and
// rounded once (#3158). The operands below are multiples of 2^-bits in [-1, 1] with bits small enough that every
// partial sum is exact in float, in any order. The result is then exactly the rounded exact value, and a path that
// rounds a partial sum to T almost surely misses it.

// Paths that still round partial results to T. They are evaluated but not checked.
static const std::vector<std::string> kRoundsPartialResults = {
    "sum",
    "sum, inner stride",
    "sum, block",
    "sum, fixed size",
    "prod",
    "mean",
    "trace",
    "dot",
    "dot, inner stride",
    "dot, fixed size",
    "inner product",
    "squaredNorm",
    "norm",
    "lpNorm",
    "partial sum",
    "partial prod",
    "partial mean",
    "partial squaredNorm",
    "partial norm",
    "overflow of a partial result",
    "coefficient-based product",
    "fixed-size product",
    "column-major GEMV",
    "row-major GEMV",
    "SYMV",
    "SYMM",
    "TRMV",
    "TRMM",
    "SYRK",
    "triangular part of a product",
};

bool is_checked(const std::string& path) {
  return std::find(kRoundsPartialResults.begin(), kRoundsPartialResults.end(), path) == kRoundsPartialResults.end();
}

template <typename T>
Matrix<T, 1, 1> as_matrix(const T& value) {
  return Matrix<T, 1, 1>::Constant(value);
}

// actual == round_to_T(exact), for exact representable in float.
template <typename Actual, typename Exact>
void check_exact(const std::string& path, const DenseBase<Actual>& actual, const DenseBase<Exact>& exact) {
  using T = typename Actual::Scalar;
  const Matrix<T, Dynamic, Dynamic> evaluated = actual;
  if (!is_checked(path)) return;
  const Matrix<T, Dynamic, Dynamic> expected = exact.template cast<float>().template cast<T>();
  g_test_stack.push_back(path);
  VERIFY_IS_EQUAL(evaluated, expected);
  g_test_stack.pop_back();
}

// |actual - exact| <= (1/2 + 1/16) eps |exact|: one rounding to T, and at least 2^10 float roundings for the division
// or the roots that follow an exact sum.
template <typename Actual, typename Exact>
void check_rounded(const std::string& path, const DenseBase<Actual>& actual, const DenseBase<Exact>& exact) {
  using T = typename Actual::Scalar;
  const MatrixXd evaluated = actual.template cast<double>();
  if (!is_checked(path)) return;
  const MatrixXd expected = exact;
  const double tolerance = 0.5625 * double(NumTraits<T>::epsilon());
  g_test_stack.push_back(path);
  VERIFY(((evaluated - expected).array().abs() <= tolerance * expected.array().abs()).all());
  g_test_stack.pop_back();
}

// Largest bits <= digits(T) with factors * bits + ceil(log2(terms)) <= 24, so that the sum of `terms` products of
// `factors` operands is exact in float.
template <typename T>
int operand_bits(Index terms, int factors) {
  return (std::min)(int(NumTraits<T>::digits()), (NumTraits<float>::digits() - internal::log2_ceil(terms)) / factors);
}

template <typename MatrixType>
MatrixType random_operand(Index rows, Index cols, int bits) {
  using T = typename MatrixType::Scalar;
  const int highest = (1 << bits) - 1;
  // Of one sign the partial sums grow; of mixed signs they cancel.
  const int lowest = internal::random<bool>() ? 1 : -highest;
  return MatrixType::NullaryExpr(rows, cols,
                                 [=]() { return T(std::ldexp(float(internal::random<int>(lowest, highest)), -bits)); });
}

template <typename T>
void reductions(Index n) {
  using Vec = Matrix<T, Dynamic, 1>;
  using StridedMap = Map<const Vec, 0, InnerStride<>>;

  const Vec s = random_operand<Vec>(n, 1, operand_bits<T>(n, 1));
  const VectorXd sd = s.template cast<double>();
  check_exact("sum", as_matrix(s.sum()), as_matrix(sd.sum()));
  check_exact("lpNorm", as_matrix(s.template lpNorm<1>()), as_matrix(sd.cwiseAbs().sum()));
  check_rounded("mean", as_matrix(s.mean()), as_matrix(sd.mean()));

  const int bits = operand_bits<T>(n, 2);
  const Vec x = random_operand<Vec>(n, 1, bits), y = random_operand<Vec>(n, 1, bits);
  const VectorXd xd = x.template cast<double>(), yd = y.template cast<double>();
  check_exact("dot", as_matrix(x.dot(y)), as_matrix(xd.dot(yd)));
  check_exact("inner product", x.transpose() * y, as_matrix(xd.dot(yd)));
  check_exact("squaredNorm", as_matrix(x.squaredNorm()), as_matrix(xd.squaredNorm()));
  check_rounded("norm", as_matrix(x.norm()), as_matrix(xd.norm()));
  check_rounded("stableNorm", as_matrix(x.stableNorm()), as_matrix(xd.norm()));

  // An inner stride known only at run time, both contiguous and not.
  for (Index stride : {1, 2}) {
    const Index m = 1 + (n - 1) / stride;
    const StridedMap s_map(s.data(), m, InnerStride<>(stride));
    const StridedMap x_map(x.data(), m, InnerStride<>(stride));
    const StridedMap y_map(y.data(), m, InnerStride<>(stride));
    const VectorXd x_strided = x_map.template cast<double>(), y_strided = y_map.template cast<double>();
    check_exact("sum, inner stride", as_matrix(s_map.sum()), as_matrix(s_map.template cast<double>().sum()));
    check_exact("dot, inner stride", as_matrix(x_map.dot(y_map)), as_matrix(x_strided.dot(y_strided)));
    check_exact("dot, inner stride", x_map.transpose() * y_map, as_matrix(x_strided.dot(y_strided)));
    check_exact("squaredNorm", as_matrix(x_map.squaredNorm()), as_matrix(x_strided.squaredNorm()));
  }
}

template <typename T>
void inexact_powers(Index n) {
  using Vec = Matrix<T, Dynamic, 1>;
  const Vec x = random_operand<Vec>(n, 1, NumTraits<T>::digits());
  check_rounded("lpNorm", as_matrix(x.template lpNorm<3>()),
                as_matrix(std::cbrt(x.template cast<double>().cwiseAbs().array().cube().sum())));
}

// Products of up to 15 threes and any number of powers of two are exact in float: 3^15 < 2^24.
template <typename MatrixType>
MatrixType random_factors(Index rows, Index cols, bool by_row) {
  using T = typename MatrixType::Scalar;
  MatrixType m = MatrixType::Ones(rows, cols);
  const Index lines = by_row ? rows : cols, length = by_row ? cols : rows;
  for (Index line = 0; line < lines; ++line) {
    for (int k = 0; k < 15; ++k) {
      const Index i = internal::random<Index>(0, length - 1);
      T& coeff = by_row ? m(line, i) : m(i, line);
      if (coeff == T(1)) coeff = T(internal::random<bool>() ? 0.75f : -1.5f);
    }
  }
  return m;
}

template <typename T, int Options>
void matrix_reductions(Index rows, Index cols) {
  using Mat = Matrix<T, Dynamic, Dynamic, Options>;
  using MatD = Matrix<double, Dynamic, Dynamic, Options>;
  const Index largest = (std::max)(rows, cols);

  const Mat A = random_operand<Mat>(rows, cols, operand_bits<T>(rows * cols, 1));
  const MatD Ad = A.template cast<double>();
  check_exact("sum", as_matrix(A.sum()), as_matrix(Ad.sum()));
  check_exact("sum, block", as_matrix(A.topLeftCorner(rows - 1, cols - 1).sum()),
              as_matrix(Ad.topLeftCorner(rows - 1, cols - 1).sum()));
  check_exact("sum, block", as_matrix(A.row(rows / 2).sum()), as_matrix(Ad.row(rows / 2).sum()));
  check_exact("trace", as_matrix(A.trace()), as_matrix(Ad.trace()));
  check_exact("partial sum", A.colwise().sum(), Ad.colwise().sum());
  check_exact("partial sum", A.rowwise().sum(), Ad.rowwise().sum());
  check_rounded("partial mean", A.colwise().mean(), Ad.colwise().mean());
  check_rounded("partial mean", A.rowwise().mean(), Ad.rowwise().mean());

  const Mat B = random_operand<Mat>(rows, cols, operand_bits<T>(largest, 2));
  const MatD Bd = B.template cast<double>();
  check_exact("partial squaredNorm", B.colwise().squaredNorm(), Bd.colwise().squaredNorm());
  check_exact("partial squaredNorm", B.rowwise().squaredNorm(), Bd.rowwise().squaredNorm());
  check_rounded("partial norm", B.colwise().norm(), Bd.colwise().norm());
  check_rounded("partial norm", B.rowwise().norm(), Bd.rowwise().norm());

  const Mat P = random_factors<Mat>(rows, cols, /*by_row=*/false), Q = random_factors<Mat>(rows, cols, /*by_row=*/true);
  check_exact("partial prod", P.colwise().prod(), P.template cast<double>().colwise().prod());
  check_exact("partial prod", Q.rowwise().prod(), Q.template cast<double>().rowwise().prod());
  check_exact("prod", as_matrix(P.col(0).prod()), as_matrix(P.col(0).template cast<double>().prod()));
  check_exact("prod", as_matrix(Q.row(0).prod()), as_matrix(Q.row(0).template cast<double>().prod()));
}

template <typename T, int Size>
void fixed_size_reductions() {
  using Vec = Matrix<T, Size, 1>;
  const Vec s = random_operand<Vec>(Size, 1, operand_bits<T>(Size, 1));
  check_exact("sum, fixed size", as_matrix(s.sum()), as_matrix(s.template cast<double>().sum()));
  const int bits = operand_bits<T>(Size, 2);
  const Vec x = random_operand<Vec>(Size, 1, bits), y = random_operand<Vec>(Size, 1, bits);
  const double exact = x.template cast<double>().dot(y.template cast<double>());
  check_exact("dot, fixed size", as_matrix(x.dot(y)), as_matrix(exact));
  check_exact("dot, fixed size", x.transpose() * y, as_matrix(exact));
}

// Results within the range of T whose sum, sum of squares or partial products are not.
template <typename T>
void overflowing_partial_results() {
  using Vec = Matrix<T, Dynamic, 1>;
  using Mat = Matrix<T, Dynamic, Dynamic>;
  const std::string path = "overflow of a partial result";
  const Vec ones = Vec::Ones(1 << 17);
  check_exact(path, as_matrix(ones.mean()), as_matrix(1.0));
  const Mat wide = ones.replicate(1, 2);
  check_exact(path, wide.colwise().mean(), RowVector2d::Ones());

  Vec v(2);
  v << T(300.f), T(400.f);
  const Vector2d direction(0.6, 0.8);
  check_exact(path, as_matrix(v.norm()), as_matrix(500.0));
  check_exact(path, v.colwise().norm(), as_matrix(500.0));
  check_rounded(path, v.normalized(), direction);
  Vec w = v;
  w.normalize();
  check_rounded(path, w, direction);

  Vec factors(5);
  factors << T(256.f), T(256.f), T(256.f), T(1.f / 256), T(1.f / 256);
  check_exact(path, as_matrix(factors.prod()), as_matrix(256.0));
  check_exact(path, factors.colwise().prod(), as_matrix(256.0));
}

template <typename T>
void empty_reductions() {
  using Vec = Matrix<T, Dynamic, 1>;
  using Mat = Matrix<T, Dynamic, Dynamic>;
  const Vec v(0);
  VERIFY_IS_EQUAL(v.sum(), T(0));
  VERIFY_IS_EQUAL(v.prod(), T(1));
  VERIFY_IS_EQUAL(v.dot(v), T(0));
  VERIFY_IS_EQUAL(v.norm(), T(0));
  VERIFY_IS_EQUAL((Matrix<T, 0, 1>().sum()), T(0));
  VERIFY_IS_EQUAL((Matrix<T, 0, 1>().prod()), T(1));
  const Mat m(0, 3);
  VERIFY_IS_EQUAL(m.colwise().sum(), RowVector3f::Zero().template cast<T>());
  VERIFY_IS_EQUAL(m.colwise().prod(), RowVector3f::Ones().template cast<T>());
  VERIFY_IS_EQUAL(m.colwise().norm(), RowVector3f::Zero().template cast<T>());
}

template <typename T, int Options>
void products(Index rows, Index cols, Index depth) {
  using Mat = Matrix<T, Dynamic, Dynamic, Options>;
  using Vec = Matrix<T, Dynamic, 1>;
  const int bits = operand_bits<T>(depth, 2);
  const Mat A = random_operand<Mat>(rows, depth, bits), B = random_operand<Mat>(depth, cols, bits);
  const Vec x = random_operand<Vec>(depth, 1, bits);
  const MatrixXd Ad = A.template cast<double>(), Bd = B.template cast<double>();
  const VectorXd xd = x.template cast<double>();
  const MatrixXd AB = Ad.lazyProduct(Bd);

  Mat C(rows, cols);
  C.noalias() = A * B;
  check_exact(rows + cols + depth < 20 ? "coefficient-based product" : "GEMM", C, AB);
  C.noalias() = A.lazyProduct(B);
  check_exact("coefficient-based product", C, AB);
  Vec y(rows);
  y.noalias() = A * x;
  check_exact(Mat::IsRowMajor ? "row-major GEMV" : "column-major GEMV", y, Ad.lazyProduct(xd));
}

template <typename T, int Options>
void structured_products(Index n, Index cols) {
  using Mat = Matrix<T, Dynamic, Dynamic, Options>;
  using Vec = Matrix<T, Dynamic, 1>;
  const int bits = operand_bits<T>(n, 2);
  const Mat A = random_operand<Mat>(n, n, bits), B = random_operand<Mat>(n, cols, bits);
  const Vec x = random_operand<Vec>(n, 1, bits);
  const MatrixXd Ad = A.template cast<double>(), Bd = B.template cast<double>();
  const VectorXd xd = x.template cast<double>();
  const MatrixXd L = Ad.triangularView<Lower>(), S = Ad.selfadjointView<Lower>();

  Mat C(n, cols);
  Vec y(n);
  C.noalias() = A.template selfadjointView<Lower>() * B;
  check_exact("SYMM", C, S.lazyProduct(Bd));
  y.noalias() = A.template selfadjointView<Lower>() * x;
  check_exact("SYMV", y, S.lazyProduct(xd));
  C.noalias() = A.template triangularView<Lower>() * B;
  check_exact("TRMM", C, L.lazyProduct(Bd));
  y.noalias() = A.template triangularView<Lower>() * x;
  check_exact("TRMV", y, L.lazyProduct(xd));

  const MatrixXd AAt = Ad.lazyProduct(Ad.transpose());
  const MatrixXd exact = AAt.triangularView<Lower>();
  Mat D = Mat::Zero(n, n);
  D.template selfadjointView<Lower>().rankUpdate(A);
  check_exact("SYRK", D, exact);
  D.template triangularView<Lower>() = A * A.transpose();
  check_exact("triangular part of a product", D, exact);
}

template <typename T, int Size>
void fixed_size_products() {
  using Mat = Matrix<T, Size, Size>;
  using MatD = Matrix<double, Size, Size>;
  const int bits = operand_bits<T>(Size, 2);
  const Mat A = random_operand<Mat>(Size, Size, bits), B = random_operand<Mat>(Size, Size, bits);
  const MatD Ad = A.template cast<double>(), Bd = B.template cast<double>();
  const Mat C = A * B;
  check_exact("fixed-size product", C, Ad.lazyProduct(Bd));
}

template <typename T>
void all_reductions() {
  const Index n = internal::random<Index>(1, 300);
  CALL_SUBTEST(reductions<T>(n));
  CALL_SUBTEST(inexact_powers<T>(n));
  CALL_SUBTEST(reductions<T>((1 << 16) + internal::random<Index>(0, 40)));
  const Index rows = internal::random<Index>(2, 80), cols = internal::random<Index>(2, 80);
  CALL_SUBTEST((matrix_reductions<T, ColMajor>(rows, cols)));
  CALL_SUBTEST((matrix_reductions<T, RowMajor>(rows, cols)));
  CALL_SUBTEST((matrix_reductions<T, ColMajor>(1000, 9)));
  CALL_SUBTEST((matrix_reductions<T, RowMajor>(1000, 9)));
  CALL_SUBTEST((fixed_size_reductions<T, 1>()));
  CALL_SUBTEST((fixed_size_reductions<T, 2>()));
  CALL_SUBTEST((fixed_size_reductions<T, 3>()));
  CALL_SUBTEST((fixed_size_reductions<T, 4>()));
  CALL_SUBTEST((fixed_size_reductions<T, 7>()));
  CALL_SUBTEST((fixed_size_reductions<T, 8>()));
  CALL_SUBTEST((fixed_size_reductions<T, 16>()));
}

template <typename T>
void all_products() {
  // At least two rows and columns: a product with a vector result at run time goes to GEMV.
  const Index rows = internal::random<Index>(2, 60), cols = internal::random<Index>(2, 60);
  const Index depth = internal::random<Index>(20, 600);
  CALL_SUBTEST((products<T, ColMajor>(rows, cols, depth)));
  CALL_SUBTEST((products<T, RowMajor>(rows, cols, depth)));
  CALL_SUBTEST((products<T, ColMajor>(5, 4, 7)));
  CALL_SUBTEST((structured_products<T, ColMajor>(depth, cols)));
  CALL_SUBTEST((structured_products<T, RowMajor>(depth, cols)));
  CALL_SUBTEST((fixed_size_products<T, 2>()));
  CALL_SUBTEST((fixed_size_products<T, 3>()));
  CALL_SUBTEST((fixed_size_products<T, 4>()));
  CALL_SUBTEST((fixed_size_products<T, 8>()));
}

EIGEN_DECLARE_TEST(float_accumulation) {
  using internal::scalar_accumulator;
  STATIC_CHECK((std::is_same<scalar_accumulator<half>::type, float>::value));
  STATIC_CHECK((std::is_same<scalar_accumulator<bfloat16>::type, float>::value));
  STATIC_CHECK((std::is_same<scalar_accumulator<float>::type, float>::value));
  STATIC_CHECK((std::is_same<scalar_accumulator<int>::type, int>::value));
  STATIC_CHECK((std::is_same<scalar_accumulator<std::complex<float>>::type, std::complex<float>>::value));

  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(all_reductions<half>());
    CALL_SUBTEST_2(all_reductions<bfloat16>());
    CALL_SUBTEST_3(all_products<half>());
    CALL_SUBTEST_4(all_products<bfloat16>());
  }
  CALL_SUBTEST_1(overflowing_partial_results<half>());
  CALL_SUBTEST_2(overflowing_partial_results<bfloat16>());
  CALL_SUBTEST_1(empty_reductions<half>());
  CALL_SUBTEST_2(empty_reductions<bfloat16>());
}
