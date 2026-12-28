// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Assertions change the inlining that rotated_stored_products and products_in_other_assignments need to detect the
// compiler bug.
#ifdef EIGEN_TEST_PART_3
#define EIGEN_NO_ASSERTION_CHECKING
#endif

#include "main.h"
#include "product_test_helpers.h"
#include <Eigen/Jacobi>
#include <Eigen/LU>

template <typename Scalar, int Order>
struct MixedGemvValueMapper {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic, Order>;
  const MatrixType& matrix;
  Index outer_stride;
  Scalar operator()(Index i, Index j) const { return matrix(i, j); }
  Index stride() const { return outer_stride; }
  template <typename Packet, int Alignment>
  Packet load(Index i, Index j) const {
    Scalar values[internal::unpacket_traits<Packet>::size];
    for (Index k = 0; k < internal::unpacket_traits<Packet>::size; ++k)
      values[k] = matrix(i + (Order == ColMajor ? k : 0), j + (Order == RowMajor ? k : 0));
    return internal::ploadu<Packet>(values);
  }
};

template <typename Real, int Order, bool RealLeft>
void mixed_gemv_value_mapper() {
  using Complex = std::complex<Real>;
  using LhsScalar = std::conditional_t<RealLeft, Real, Complex>;
  using RhsScalar = std::conditional_t<RealLeft, Complex, Real>;
  using LhsMapper = MixedGemvValueMapper<LhsScalar, Order>;
  using RhsMapper = MixedGemvValueMapper<RhsScalar, Order == ColMajor ? RowMajor : ColMajor>;
  const typename LhsMapper::MatrixType lhs = LhsMapper::MatrixType::Random(9, 7);
  const typename RhsMapper::MatrixType rhs = RhsMapper::MatrixType::Random(7, 1);
  Matrix<Complex, 9, 1> result = Matrix<Complex, 9, 1>::Zero();
  using Alpha = std::conditional_t<Order == ColMajor, RhsScalar, Complex>;
  internal::general_matrix_vector_product<Index, LhsScalar, LhsMapper, Order, true, RhsScalar, RhsMapper, true>::run(
      9, 7, LhsMapper{lhs, lhs.outerStride()}, RhsMapper{rhs, 1}, result.data(), 1, Alpha(1));
  for (Index i = 0; i < 9; ++i) {
    std::complex<long double> reference(0);
    long double magnitude = 0;
    for (Index j = 0; j < 7; ++j) {
      const auto term = std::conj(std::complex<long double>(Complex(lhs(i, j)))) *
                        std::conj(std::complex<long double>(Complex(rhs(j, 0))));
      reference += term;
      magnitude += std::abs(term);
    }
    VERIFY(std::abs(std::complex<long double>(result(i)) - reference) <=
           128 * static_cast<long double>(NumTraits<Real>::epsilon()) * (1 + magnitude));
  }
}

// Column-major complex<float> GEMV with a by-value rhs mapper, as Tensor contractions run it: each rhs coefficient is a
// temporary that the kernel must load after it is stored. The rows cover the AltiVec kernel's 8-, 4-, 2- and 1-packet
// blocks and its scalar tail.
template <bool Conjugate>
void complex_gemv_value_rhs() {
  using Complex = std::complex<float>;
  using LhsMapper = internal::const_blas_data_mapper<Complex, Index, ColMajor>;
  using RhsMapper = MixedGemvValueMapper<Complex, RowMajor>;
  for (Index rows : {1, 3, 4, 7, 8, 9, 16, 17, 53}) {
    for (Index cols : {1, 7, 37}) {
      const Matrix<Complex, Dynamic, Dynamic, ColMajor> lhs =
          Matrix<Complex, Dynamic, Dynamic, ColMajor>::Random(rows, cols);
      const RhsMapper::MatrixType rhs = RhsMapper::MatrixType::Random(cols, 1);
      Matrix<Complex, Dynamic, 1> result = Matrix<Complex, Dynamic, 1>::Zero(rows);
      internal::general_matrix_vector_product<Index, Complex, LhsMapper, ColMajor, Conjugate, Complex, RhsMapper,
                                              Conjugate>::run(rows, cols, LhsMapper(lhs.data(), lhs.outerStride()),
                                                              RhsMapper{rhs, 1}, result.data(), 1, Complex(1));
      for (Index i = 0; i < rows; ++i) {
        std::complex<long double> reference(0);
        long double magnitude = 0;
        for (Index j = 0; j < cols; ++j) {
          std::complex<long double> a(lhs(i, j)), b(rhs(j, 0));
          EIGEN_IF_CONSTEXPR (Conjugate) {
            a = std::conj(a);
            b = std::conj(b);
          }
          reference += a * b;
          magnitude += std::abs(a * b);
        }
        VERIFY(std::abs(std::complex<long double>(result(i)) - reference) <=
               128 * static_cast<long double>(NumTraits<float>::epsilon()) * (1 + magnitude));
      }
    }
  }
}

template <typename Real, int Order, bool RealLeft>
void mixed_gemv_layout() {
  using Complex = std::complex<Real>;
  using LhsScalar = std::conditional_t<RealLeft, Real, Complex>;
  using RhsScalar = std::conditional_t<RealLeft, Complex, Real>;
  using Lhs = Matrix<LhsScalar, Dynamic, Dynamic, Order>;
  using Rhs = Matrix<RhsScalar, Dynamic, 1>;
  for (Index rows : {Index(0), Index(1), Index(3), Index(8), Index(17), Index(33)}) {
    for (Index cols : {Index(0), Index(1), Index(3), Index(7), Index(8), Index(17), Index(129)}) {
      const Lhs lhs = Lhs::Random(rows, cols);
      const Rhs rhs = Rhs::Random(cols);
      const double factor = 16 * double(cols + 1);
      VERIFY(gemv_matches_long_double(lhs, rhs, factor));
      // Conjugating the real operand is the identity, so only the complex one varies.
      EIGEN_IF_CONSTEXPR (RealLeft) {
        VERIFY(gemv_matches_long_double(lhs, rhs.conjugate(), factor));
      } else {
        VERIFY(gemv_matches_long_double(lhs.conjugate(), rhs, factor));
      }
      Rhs storage = Rhs::Zero(2 * cols + 1);
      Map<Rhs, Unaligned, InnerStride<2>> strided_rhs(storage.data(), cols);
      strided_rhs = rhs;
      VERIFY(gemv_matches_long_double(lhs, strided_rhs, factor));
      Lhs padded = Lhs::Zero(rows + 2, cols + 2);
      padded.block(1, 1, rows, cols) = lhs;
      VERIFY(gemv_matches_long_double(padded.block(1, 1, rows, cols), rhs, factor));
    }
  }
  Matrix<LhsScalar, 8, 8, Order> fixed = Matrix<LhsScalar, 8, 8, Order>::Random();
  const Matrix<RhsScalar, 8, 1> fixed_rhs = Matrix<RhsScalar, 8, 1>::Random();
  VERIFY(gemv_matches_long_double(fixed, fixed_rhs, 16 * 9));

  fixed.setConstant(LhsScalar(NumTraits<Real>::quiet_NaN()));
  Matrix<Complex, 8, 1> result = Matrix<Complex, 8, 1>::Constant(Complex(7));
  using LhsMapper = internal::const_blas_data_mapper<LhsScalar, Index, Order>;
  using RhsMapper = internal::const_blas_data_mapper<RhsScalar, Index, Order == ColMajor ? RowMajor : ColMajor>;
  using Alpha = std::conditional_t<Order == ColMajor, RhsScalar, Complex>;
  internal::general_matrix_vector_product<Index, LhsScalar, LhsMapper, Order, false, RhsScalar, RhsMapper, false>::run(
      8, 8, LhsMapper(fixed.data(), fixed.outerStride()), RhsMapper(fixed_rhs.data(), 1), result.data(), 1, Alpha(0));
  VERIFY((result.array() == Complex(7)).all());
  EIGEN_IF_CONSTEXPR (!RealLeft) {
    result.noalias() += Complex(0) * (fixed * fixed_rhs);
    VERIFY((result.array() == Complex(7)).all());
  }
#if !defined(EIGEN_VECTORIZE_ALTIVEC) && !defined(EIGEN_VECTORIZE_VSX)
  // Dedicated AltiVec GEMV specializations require BLAS-style mappers.
  mixed_gemv_value_mapper<Real, Order, RealLeft>();
#endif
}

template <typename Real>
void mixed_gemv() {
  using Complex = std::complex<Real>;
  STATIC_CHECK((bool(internal::gemv_traits<Complex, Real>::Vectorizable) ==
                bool(internal::packet_traits<Complex>::Vectorizable)));
  STATIC_CHECK((bool(internal::gemv_traits<Real, Complex>::Vectorizable) ==
                bool(internal::packet_traits<Complex>::Vectorizable)));
  mixed_gemv_layout<Real, ColMajor, false>();
  mixed_gemv_layout<Real, ColMajor, true>();
  mixed_gemv_layout<Real, RowMajor, false>();
  mixed_gemv_layout<Real, RowMajor, true>();
}

template <typename Real, int Order, bool ReturnProxy = true>
class MixedProxyMatrix;

namespace Eigen {
namespace internal {
template <typename Real, int Order, bool ReturnProxy>
struct traits<MixedProxyMatrix<Real, Order, ReturnProxy>> : traits<Matrix<Real, 2, 2, Order>> {
  static constexpr unsigned int Flags = traits<Matrix<Real, 2, 2, Order>>::Flags & ~LvalueBit;
};
}  // namespace internal
}  // namespace Eigen

template <typename Real, int Order, bool ReturnProxy>
class MixedProxyMatrix : public MatrixBase<MixedProxyMatrix<Real, Order, ReturnProxy>> {
 public:
  struct Proxy {
    const Real* value;
    operator Real() const { return *value; }
  };
  MixedProxyMatrix() {
    for (Index i = 0; i < 2; ++i)
      for (Index j = 0; j < 2; ++j) {
        const Index index = Order == ColMajor ? i + 2 * j : 2 * i + j;
        values[index] = Real(i + 2 * j + 1);
        proxies[index].value = values + index;
      }
  }
  Index rows() const { return 2; }
  Index cols() const { return 2; }
  const Real* data() const { return values; }
  Index innerStride() const { return 1; }
  Index outerStride() const { return 2; }
  Real values[4];
  Proxy proxies[4];
};

namespace Eigen {
namespace internal {
template <typename Real, int Order, bool ReturnProxy>
struct evaluator<MixedProxyMatrix<Real, Order, ReturnProxy>>
    : evaluator_base<MixedProxyMatrix<Real, Order, ReturnProxy>> {
  using Xpr = MixedProxyMatrix<Real, Order, ReturnProxy>;
  static constexpr int CoeffReadCost = 1;
  static constexpr unsigned int Flags = DirectAccessBit | PacketAccessBit | (Order == RowMajor ? RowMajorBit : 0);
  static constexpr int Alignment = 0;
  const Xpr& matrix;
  explicit evaluator(const Xpr& xpr) : matrix(xpr) {}
  const typename Xpr::Proxy& coeff_impl(Index index, std::true_type) const { return matrix.proxies[index]; }
  const Real& coeff_impl(Index index, std::false_type) const { return matrix.values[index]; }
  std::conditional_t<ReturnProxy, const typename Xpr::Proxy&, const Real&> coeff(Index row, Index col) const {
    return coeff_impl(Order == ColMajor ? row + 2 * col : 2 * row + col, bool_constant<ReturnProxy>());
  }
  template <int LoadMode, typename Packet>
  Packet packet(Index row, Index col) const {
    return ploadu<Packet>(matrix.data() + (Order == ColMajor ? row + 2 * col : 2 * row + col));
  }
};
}  // namespace internal
}  // namespace Eigen

template <typename Real, int Order>
void mixed_proxy_packets() {
  using Complex = std::complex<Real>;
  const MixedProxyMatrix<Real, Order> matrix;
  STATIC_CHECK((!internal::product_real_packet_access<MixedProxyMatrix<Real, Order>>::value));
  Matrix<Complex, 2, 1> rhs;
  rhs << Complex(1, 2), Complex(3, 4);
  const Matrix<Complex, 2, 1> column = matrix.lazyProduct(rhs);
  const Matrix<Complex, 1, 2> row = rhs.transpose().lazyProduct(matrix);
  VERIFY_IS_EQUAL((matrix * rhs).eval(), column);
  VERIFY_IS_EQUAL((rhs.transpose() * matrix).eval(), row);
  VERIFY_IS_EQUAL(column(0), Complex(10, 14));
  VERIFY_IS_EQUAL(column(1), Complex(14, 20));
  VERIFY_IS_EQUAL(row(0), Complex(7, 10));
  VERIFY_IS_EQUAL(row(1), Complex(15, 22));

  const MixedProxyMatrix<Real, Order, false> direct_matrix;
  STATIC_CHECK((internal::product_real_packet_access<MixedProxyMatrix<Real, Order, false>>::value));
  VERIFY_IS_EQUAL(direct_matrix.lazyProduct(rhs).eval(), column);
  VERIFY_IS_EQUAL(rhs.transpose().lazyProduct(direct_matrix).eval(), row);
  VERIFY_IS_EQUAL((direct_matrix * rhs).eval(), column);
  VERIFY_IS_EQUAL((rhs.transpose() * direct_matrix).eval(), row);
}

template <typename Product>
void mixed_infinite_segments(const Product&, internal::false_type) {}

template <typename Product>
void mixed_infinite_segments(const Product& product, internal::true_type) {
  using Scalar = typename Product::Scalar;
  using Packet = typename internal::packet_traits<Scalar>::type;
  constexpr Index packet_size = internal::unpacket_traits<Packet>::size;
  internal::evaluator<Product> evaluator(product);
  for (Index begin = 0; begin <= packet_size; ++begin) {
    for (Index count = 0; count <= packet_size - begin; ++count) {
      if (begin + count > product.size()) continue;
      Scalar values[static_cast<std::size_t>(packet_size)];
      internal::pstoreu(values, evaluator.template packetSegment<Unaligned, Packet>(0, 0, begin, count));
      for (Index i = 0; i < packet_size; ++i) {
        if (i >= begin && i < begin + count) {
          VERIFY_IS_EQUAL(values[i].real(), NumTraits<typename NumTraits<Scalar>::Real>::infinity());
          VERIFY_IS_EQUAL(values[i].imag(), NumTraits<typename NumTraits<Scalar>::Real>::infinity());
        }
      }
    }
  }
}

template <typename Result, typename Product>
void check_infinite_product(const Product& product) {
  using Real = typename NumTraits<typename Result::Scalar>::Real;
  const Result result = product;
  for (Index i = 0; i < result.size(); ++i) {
    VERIFY_IS_EQUAL(result(i).real(), NumTraits<Real>::infinity());
    VERIFY_IS_EQUAL(result(i).imag(), NumTraits<Real>::infinity());
  }
}

template <typename Product>
void check_infinite_lazy_product(const Product& product) {
  using Scalar = typename Product::Scalar;
  check_infinite_product<Matrix<Scalar, Dynamic, Dynamic>>(product);
  mixed_infinite_segments(product, internal::bool_constant<internal::packet_traits<Scalar>::Vectorizable>());
}

template <typename Real>
EIGEN_DONT_INLINE void mixed_infinite_factor() {
#if !defined(__FAST_MATH__)
  using Complex = std::complex<Real>;
  const Real inf = NumTraits<Real>::infinity();
  for (Index size = 1; size <= 9; ++size) {
    for (Index depth : {Index(1), Index(3)}) {
      const Matrix<Complex, Dynamic, Dynamic, ColMajor> a =
          Matrix<Complex, Dynamic, Dynamic, ColMajor>::Constant(size, depth, Complex(1, 2));
      const Matrix<Complex, Dynamic, Dynamic, RowMajor> transposed = a.transpose();
      const Matrix<Real, Dynamic, 1> factors = Matrix<Real, Dynamic, 1>::Constant(depth, inf);
      const Matrix<Real, Dynamic, Dynamic, ColMajor> real =
          Matrix<Real, Dynamic, Dynamic, ColMajor>::Constant(size, depth, inf);
      const Matrix<Complex, Dynamic, 1> complex_factors = Matrix<Complex, Dynamic, 1>::Constant(depth, Complex(1, 2));
      check_infinite_lazy_product(a.lazyProduct(factors));
      check_infinite_lazy_product(factors.transpose().lazyProduct(transposed));
      check_infinite_lazy_product(real.lazyProduct(complex_factors));
      check_infinite_lazy_product(complex_factors.transpose().lazyProduct(real.transpose()));
      if (size == 3 && depth == 3) {
        const auto a3 = a.template topLeftCorner<3, 3>();
        const auto transposed3 = transposed.template topLeftCorner<3, 3>();
        const auto real3 = real.template topLeftCorner<3, 3>();
        const auto factors3 = factors.template head<3>();
        const auto complex_factors3 = complex_factors.template head<3>();
        check_infinite_product<Matrix<Complex, 3, 1>>(a3 * factors3);
        check_infinite_product<Matrix<Complex, 1, 3>>(factors3.transpose() * transposed3);
        check_infinite_product<Matrix<Complex, 3, 1>>(real3 * complex_factors3);
        check_infinite_product<Matrix<Complex, 1, 3>>(complex_factors3.transpose() * real3.transpose());
      }
    }
  }
#endif
}

template <typename Lhs, typename Rhs>
void check_mixed_packets(const Lhs& lhs, const Rhs& rhs) {
  using Real = typename NumTraits<typename Lhs::Scalar>::Real;
  using Complex = std::complex<Real>;
  using Product = decltype(lhs.lazyProduct(rhs));
  using Result = typename Product::PlainObject;
  Matrix<Complex, Dynamic, Dynamic> reference(lhs.rows(), rhs.cols());
  for (Index j = 0; j < rhs.cols(); ++j) {
    for (Index i = 0; i < lhs.rows(); ++i) {
      Real re = 0, im = 0;
      for (Index k = 0; k < lhs.cols(); ++k) {
        const Complex a(lhs.coeff(i, k)), b(rhs.coeff(k, j));
        re += a.real() * b.real();
        im += NumTraits<typename Lhs::Scalar>::IsComplex ? a.imag() * b.real() : a.real() * b.imag();
      }
      reference(i, j) = Complex(re, im);
    }
  }
  Result result = lhs.lazyProduct(rhs);
  VERIFY_IS_EQUAL(result, reference);
  result.setZero();
  result.noalias() += lhs * rhs;
  VERIFY_IS_EQUAL(result, reference);
  VERIFY_IS_EQUAL(lhs.lazyProduct(rhs).sum(), reference.sum());
  Result reversed = lhs.lazyProduct(rhs).reverse();
  VERIFY_IS_EQUAL(reversed, reference.reverse());
  Matrix<Complex, Dynamic, Dynamic, Result::IsRowMajor ? RowMajor : ColMajor> padded(lhs.rows() + 1, rhs.cols() + 1);
  padded.setConstant(Complex(19, 23));
  auto destination = padded.topLeftCorner(lhs.rows(), rhs.cols());
  destination.noalias() = lhs * rhs;
  VERIFY_IS_EQUAL(destination, reference);
  VERIFY((padded.bottomRows(1).array() == Complex(19, 23)).all());
  VERIFY((padded.rightCols(1).array() == Complex(19, 23)).all());
}

// squaredNorm() reads the product through RealView, whose complex packet can be a plain std::complex<double>.
// Not inlined: as part of check_mixed_packets, these checks crash GCC 15.2 at -O2 with EIGEN_DONT_VECTORIZE.
template <typename Lhs, typename Rhs>
EIGEN_DONT_INLINE void check_mixed_squared_norm(const Lhs& lhs, const Rhs& rhs) {
  using Real = typename NumTraits<typename Lhs::Scalar>::Real;
  const typename Product<Lhs, Rhs>::PlainObject result = lhs * rhs;
  VERIFY_IS_APPROX((lhs * rhs).squaredNorm(), result.squaredNorm());
  VERIFY_IS_EQUAL((lhs.lazyProduct(rhs) - result).squaredNorm(), Real(0));
}

template <typename Real, int Size>
void mixed_fixed_packets() {
  using Complex = std::complex<Real>;
  using ColMatrix = Matrix<Complex, Size, Size, ColMajor>;
  using RowMatrix = Matrix<Complex, Size, Size, RowMajor>;
  ColMatrix a;
  Matrix<Real, Size, 1> x;
  for (Index j = 0; j < Size; ++j) {
    x(j) = Real(j + 1) / Real(4);
    for (Index i = 0; i < Size; ++i) a(i, j) = Complex(Real(i + j + 1) / Real(2), Real(i - j) / Real(4));
  }
  using ColProduct = decltype(a.lazyProduct(x));
  STATIC_CHECK((bool(internal::evaluator<ColProduct>::Flags & PacketAccessBit) ==
                bool(internal::evaluator<ColMatrix>::Flags & PacketAccessBit)));
  check_mixed_packets(a, x);
  check_mixed_packets(a.conjugate(), x);
  const RowMatrix b = a;
  const Matrix<Real, 1, Size> row = x.transpose();
  using RowProduct = decltype(row.lazyProduct(b));
  STATIC_CHECK((bool(internal::evaluator<RowProduct>::Flags & PacketAccessBit) ==
                bool(internal::evaluator<RowMatrix>::Flags & PacketAccessBit)));
  check_mixed_packets(row, b);
  check_mixed_packets(row, b.conjugate());

  using RealColMatrix = Matrix<Real, Size, Size, ColMajor>;
  const RealColMatrix real = a.real();
  const Matrix<Complex, Size, 1> vector = a.col(0);
  using Expanded = decltype(real.lazyProduct(vector));
  STATIC_CHECK((bool(internal::evaluator<Expanded>::Flags & PacketAccessBit) ==
                (bool(internal::packet_traits<Complex>::Vectorizable) &&
                 bool(internal::evaluator<RealColMatrix>::Flags & PacketAccessBit))));
  check_mixed_packets(real, vector);
  check_mixed_packets(real, vector.conjugate());
  using RealRowMatrix = Matrix<Real, Size, Size, RowMajor>;
  const RealRowMatrix real_row = real;
  const Matrix<Complex, 1, Size> complex_row = vector.transpose();
  using ExpandedRow = decltype(complex_row.lazyProduct(real_row));
  STATIC_CHECK((bool(internal::evaluator<ExpandedRow>::Flags & PacketAccessBit) ==
                (bool(internal::packet_traits<Complex>::Vectorizable) &&
                 bool(internal::evaluator<RealRowMatrix>::Flags & PacketAccessBit))));
  check_mixed_packets(complex_row, real_row);
  check_mixed_packets(complex_row.conjugate(), real_row);
  check_mixed_squared_norm(a, x);
  check_mixed_squared_norm(row, b);
  check_mixed_squared_norm(x, complex_row);
  check_mixed_squared_norm(vector, row);
  check_mixed_packets(a.unaryExpr([](Complex value) { return value; }), x);
}

template <typename Real>
void mixed_dynamic_packets() {
  using Complex = std::complex<Real>;
  for (Index depth : {Index(0), Index(1), Index(3), Index(8)}) {
    Matrix<Complex, Dynamic, Dynamic, ColMajor> a(7, depth);
    Matrix<Real, Dynamic, Dynamic> b(depth, 3);
    for (Index j = 0; j < depth; ++j)
      for (Index i = 0; i < a.rows(); ++i) a(i, j) = Complex(Real(i + 1) / 2, Real(j + 1) / 4);
    for (Index j = 0; j < b.cols(); ++j)
      for (Index i = 0; i < depth; ++i) b(i, j) = Real(i - j + 1) / 4;
    check_mixed_packets(a, b);
    const Matrix<Real, Dynamic, Dynamic, ColMajor> real = a.real();
    const Matrix<Complex, Dynamic, Dynamic> complex = b.template cast<Complex>();
    check_mixed_packets(real, complex);
    check_mixed_packets(complex.transpose(), real.transpose());
    Matrix<Complex, Dynamic, Dynamic, RowMajor> transposed = a.transpose();
    Matrix<Real, 1, Dynamic> row(depth);
    for (Index i = 0; i < depth; ++i) row(i) = Real(i + 1) / 4;
    check_mixed_packets(row, transposed);
  }
}

// Compares bit-for-bit up to the NaN payload: NaN matches NaN, and zeros must agree in sign.
template <typename Real>
void verify_identical(const Real& actual, const Real& expected) {
  if ((numext::isnan)(expected)) {
    VERIFY((numext::isnan)(actual));
  } else {
    VERIFY_IS_EQUAL(actual, expected);
    if (expected == Real(0)) VERIFY_IS_EQUAL((std::signbit)(actual), (std::signbit)(expected));
  }
}

template <typename Real>
void verify_identical(const std::complex<Real>& actual, const std::complex<Real>& expected) {
  verify_identical(actual.real(), expected.real());
  verify_identical(actual.imag(), expected.imag());
}

template <typename Real>
void mixed_special_packets() {
  using Complex = std::complex<Real>;
  const Real inf = NumTraits<Real>::infinity(), nan = NumTraits<Real>::quiet_NaN(), zero(0);
  Matrix<Complex, 5, 1> a;
  a << Complex(inf, 2), Complex(2, inf), Complex(nan, 3), Complex(-zero, zero), Complex(4, -zero);
  const Matrix<Real, 1, 1> factor = Matrix<Real, 1, 1>::Constant(2);
  const Matrix<Complex, Dynamic, Dynamic, ColMajor> dynamic = a;
  const Matrix<Real, Dynamic, Dynamic> dynamic_factor = factor;
  const Matrix<Complex, 5, 1> result = a.lazyProduct(factor);
  const Matrix<Complex, 5, 1> dynamic_result = dynamic.lazyProduct(dynamic_factor);
  for (Index i = 0; i < a.size(); ++i) {
    verify_identical(result(i), a(i) * Real(2));
    verify_identical(dynamic_result(i), a(i) * Real(2));
  }

  // MSVC's real*complex operator introduces cross terms; both Eigen paths must scale components directly.
  const Complex negative_zero(-zero, -zero);
  for (const Complex& value : {internal::fast_mult_op<Real, Complex>()(Real(2), negative_zero),
                               internal::conj_helper<Real, Complex, false, false>().pmul(Real(2), negative_zero),
                               internal::conj_helper<Real, Complex, true, false>().pmul(Real(2), negative_zero)})
    verify_identical(value, negative_zero);
  for (const Complex& value : {internal::conj_helper<Real, Complex, false, true>().pmul(Real(2), negative_zero),
                               internal::conj_helper<Real, Complex, true, true>().pmul(Real(2), negative_zero)})
    verify_identical(value, Complex(-zero, zero));
  for (const Complex& value : {internal::fast_mult_op<Real, Complex>()(Real(2), a(0)),
                               internal::conj_helper<Real, Complex, false, false>().pmul(Real(2), a(0))})
    verify_identical(value, Complex(inf, 4));

  const Matrix<Real, 5, 1> real = Matrix<Real, 5, 1>::Constant(2);
  const Matrix<Complex, 1, 1> complex_factor = Matrix<Complex, 1, 1>::Constant(negative_zero);
  const Matrix<Complex, 5, 1> expanded = real.lazyProduct(complex_factor);
  const Matrix<Real, Dynamic, Dynamic, ColMajor> dynamic_real = real;
  const Matrix<Complex, Dynamic, Dynamic> dynamic_complex_factor = complex_factor;
  const Matrix<Complex, Dynamic, Dynamic> dynamic_expanded = dynamic_real.lazyProduct(dynamic_complex_factor);
  for (Index i = 0; i < real.size(); ++i) {
    verify_identical(expanded(i), negative_zero);
    verify_identical(dynamic_expanded(i), negative_zero);
  }

  Matrix<Real, 5, 1> real_special;
  real_special << inf, nan, zero, -zero, Real(2);
  const Complex c(2, -3);
  const Matrix<Complex, 5, 1> special = real_special.lazyProduct(Matrix<Complex, 1, 1>::Constant(c));
  for (Index i = 0; i < real_special.size(); ++i)
    verify_identical(special(i), Complex(real_special(i) * c.real(), real_special(i) * c.imag()));
}

template <typename Real>
void mixed_strided_packets() {
  using Complex = std::complex<Real>;
  using ColMatrix = Matrix<Complex, Dynamic, Dynamic, ColMajor>;
  struct Storage {
    Real padding;
    Complex values[9];
  } storage;
  storage.padding = Real(41);
  Map<Matrix<Complex, 3, 3, ColMajor>, Unaligned> unaligned(storage.values);
  for (Index j = 0; j < 3; ++j)
    for (Index i = 0; i < 3; ++i) unaligned(i, j) = Complex(Real(i + j) / 2, Real(i - j) / 4);
  const Matrix<Real, 3, 1> ones = Matrix<Real, 3, 1>::Ones();
  check_mixed_packets(unaligned, ones);
  check_mixed_packets(ones.transpose(), unaligned.transpose());
  Real real_storage[9];
  Map<Matrix<Real, 3, 3, ColMajor>, Unaligned> real_map(real_storage);
  real_map = unaligned.real();
  const Matrix<Complex, 3, 1> complex_ones = Matrix<Complex, 3, 1>::Constant(Complex(1, 2));
  check_mixed_packets(real_map, complex_ones);
  check_mixed_packets(complex_ones.transpose(), real_map.transpose());
  VERIFY_IS_EQUAL(storage.padding, Real(41));
  for (Index inner : {Index(1), Index(2)}) {
    Matrix<Complex, 64, 1> strided_storage;
    strided_storage.setConstant(Complex(31, 37));
    Map<ColMatrix, Unaligned, Stride<Dynamic, Dynamic>> a(strided_storage.data() + 1, 7, 3,
                                                          Stride<Dynamic, Dynamic>(20, inner));
    for (Index j = 0; j < a.cols(); ++j)
      for (Index i = 0; i < a.rows(); ++i) a(i, j) = Complex(Real(i + j) / 2, Real(i - j) / 4);
    Matrix<Real, 3, 1> x;
    x << Real(1) / 4, Real(1) / 2, Real(3) / 4;
    check_mixed_packets(a, x);
    check_mixed_packets(x.transpose(), a.transpose());
    Matrix<Real, 64, 1> real_backing;
    real_backing.setConstant(Real(43));
    Map<Matrix<Real, Dynamic, Dynamic, ColMajor>, Unaligned, Stride<Dynamic, Dynamic>> strided_real_map(
        real_backing.data() + 1, 7, 3, Stride<Dynamic, Dynamic>(20, inner));
    strided_real_map = a.real();
    using Fallback = decltype(strided_real_map.lazyProduct(complex_ones));
    STATIC_CHECK((!(internal::evaluator<Fallback>::Flags & PacketAccessBit)));
    check_mixed_packets(strided_real_map, complex_ones);
    check_mixed_packets(complex_ones.transpose(), strided_real_map.transpose());
    Map<Matrix<Real, Dynamic, Dynamic, ColMajor>, Unaligned, OuterStride<Dynamic>> unit_map(
        real_backing.data() + 1, 7, 3, OuterStride<Dynamic>(20));
    check_mixed_packets(unit_map, complex_ones);
    check_mixed_packets(complex_ones.transpose(), unit_map.transpose());
  }
}

template <typename Lhs, typename Rhs, typename RealRhs>
EIGEN_DONT_INLINE Matrix<typename Lhs::Scalar, Lhs::RowsAtCompileTime, RealRhs::ColsAtCompileTime> scaled_outer_product(
    const Lhs& u, const Rhs& v, const RealRhs& r) {
  return u * v * r;
}

// GCC 15.1 and 15.2 with FMA miscompiled u * v * r with a complex outer product u * v and a real matrix r; see
// EIGEN_GCC15_NO_SLP. The operands are small integers, so every result is exact.
template <typename Real, int Rows, int Depth, int Cols>
void mixed_outer_product() {
  using Complex = std::complex<Real>;
  const auto small_integer = [] { return Real(internal::random<int>(-4, 4)); };
  using RealLhs = Matrix<Real, Rows, 1>;
  using RealRhs = Matrix<Real, 1, Depth>;
  const RealLhs u_re = RealLhs::NullaryExpr(small_integer), u_im = RealLhs::NullaryExpr(small_integer);
  const RealRhs v_re = RealRhs::NullaryExpr(small_integer), v_im = RealRhs::NullaryExpr(small_integer);
  const Matrix<Real, Depth, Cols> r = Matrix<Real, Depth, Cols>::NullaryExpr(small_integer);
  Matrix<Complex, Rows, 1> u;
  u.real() = u_re;
  u.imag() = u_im;
  Matrix<Complex, 1, Depth> v;
  v.real() = v_re;
  v.imag() = v_im;
  const Matrix<Complex, Rows, Cols> result = scaled_outer_product(u, v, r);
  VERIFY_IS_CWISE_EQUAL(result.real().eval(), ((u_re * v_re - u_im * v_im) * r).eval());
  VERIFY_IS_CWISE_EQUAL(result.imag().eval(), ((u_re * v_im + u_im * v_re) * r).eval());
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 2> real_times_complex_inverse(
    const Matrix<Real, 2, 2>& r, const Matrix<std::complex<Real>, 2, 2>& a) {
  return r * a.inverse();
}

// The same defect affected r * a.inverse(). The matrix a = [1, z; w, 1+i+wz] has determinant 1+i, whose inverse (1-i)/2
// is exact, so every result is.
template <typename Real>
void mixed_inverse_product() {
  using RealMatrix = Matrix<Real, 2, 2>;
  using Complex = std::complex<Real>;
  const auto small_integer = [] { return Real(internal::random<int>(-4, 4)); };
  const RealMatrix r = RealMatrix::NullaryExpr(small_integer), wz = RealMatrix::NullaryExpr(small_integer);
  const Real w_re = wz(0, 0), w_im = wz(1, 0), z_re = wz(0, 1), z_im = wz(1, 1);
  const Real d_re = 1 + w_re * z_re - w_im * z_im, d_im = 1 + w_re * z_im + w_im * z_re;
  Matrix<Complex, 2, 2> a;
  a << Complex(1), Complex(z_re, z_im), Complex(w_re, w_im), Complex(d_re, d_im);
  const Matrix<Complex, 2, 2> res = real_times_complex_inverse(r, a);
  RealMatrix adj_re, adj_im;
  adj_re << d_re, -z_re, -w_re, Real(1);
  adj_im << d_im, -z_im, -w_im, Real(0);
  VERIFY_IS_CWISE_EQUAL(res.real().eval(), (r * (adj_re + adj_im) / Real(2)).eval());
  VERIFY_IS_CWISE_EQUAL(res.imag().eval(), (r * (adj_im - adj_re) / Real(2)).eval());
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 2> real_times_stored_products(const Matrix<Real, 2, 2>& r,
                                                                              const std::complex<Real>& a,
                                                                              const std::complex<Real>& b,
                                                                              const std::complex<Real>& c,
                                                                              const std::complex<Real>& d) {
  const Matrix<std::complex<Real>, 2, 1> v(a * b, c * d);
  return r * v.asDiagonal();
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> real_times_functor_products(
    const Matrix<Real, 2, 2>& r, const Matrix<std::complex<Real>, 2, 1>& u, const std::complex<Real>& b) {
  const Matrix<std::complex<Real>, 2, 1> v = u.unaryExpr([&b](const std::complex<Real>& x) { return x * b; });
  return r * v;
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> stored_product_times_real(const Matrix<Real, 2, 1>& r,
                                                                             const std::complex<Real>& a,
                                                                             const std::complex<Real>& b) {
  Matrix<std::complex<Real>, 2, 1> v;
  v.setConstant(a * b);
  return v.cwiseProduct(r);
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> stored_product_times_real_in_place(const Real& r,
                                                                                      const std::complex<Real>& a,
                                                                                      const std::complex<Real>& b) {
  Matrix<std::complex<Real>, 2, 1> v;
  v.setConstant(a * b);
  v *= r;
  return v;
}

// The same defect when user code computes the products, and Eigen stores and scales them.
template <typename Real>
void mixed_stored_products() {
  using Complex = std::complex<Real>;
  using RealMatrix = Matrix<Real, 2, 2>;
  const auto small_integer = [] { return Real(internal::random<int>(-4, 4)); };
  const RealMatrix r = RealMatrix::NullaryExpr(small_integer);
  // Row k holds the real or imaginary parts of the two factors of product k.
  const RealMatrix re = RealMatrix::NullaryExpr(small_integer), im = RealMatrix::NullaryExpr(small_integer);
  const Complex a(re(0, 0), im(0, 0)), b(re(0, 1), im(0, 1)), c(re(1, 0), im(1, 0)), d(re(1, 1), im(1, 1));
  const Matrix<Real, 2, 1> p_re = re.rowwise().prod() - im.rowwise().prod();
  const Matrix<Real, 2, 1> p_im = re.col(0).cwiseProduct(im.col(1)) + im.col(0).cwiseProduct(re.col(1));
  const Matrix<Complex, 2, 2> diag = real_times_stored_products(r, a, b, c, d);
  VERIFY_IS_CWISE_EQUAL(diag.real().eval(), (r * p_re.asDiagonal()).eval());
  VERIFY_IS_CWISE_EQUAL(diag.imag().eval(), (r * p_im.asDiagonal()).eval());

  const Matrix<Complex, 2, 1> functor = real_times_functor_products(r, Matrix<Complex, 2, 1>(a, c), b);
  const Matrix<Real, 2, 1> q_re(p_re(0), re(1, 0) * re(0, 1) - im(1, 0) * im(0, 1));
  const Matrix<Real, 2, 1> q_im(p_im(0), re(1, 0) * im(0, 1) + im(1, 0) * re(0, 1));
  VERIFY_IS_CWISE_EQUAL(functor.real().eval(), (r * q_re).eval());
  VERIFY_IS_CWISE_EQUAL(functor.imag().eval(), (r * q_im).eval());

  const Matrix<Real, 2, 1> s = r.col(0);
  const Matrix<Complex, 2, 1> scaled = stored_product_times_real(s, a, b);
  VERIFY_IS_CWISE_EQUAL(scaled.real().eval(), (s * p_re(0)).eval());
  VERIFY_IS_CWISE_EQUAL(scaled.imag().eval(), (s * p_im(0)).eval());

  const Matrix<Complex, 2, 1> scaled_in_place = stored_product_times_real_in_place(s(0), a, b);
  VERIFY_IS_CWISE_EQUAL(scaled_in_place.real().eval(), (Matrix<Real, 2, 1>::Constant(p_re(0) * s(0))));
  VERIFY_IS_CWISE_EQUAL(scaled_in_place.imag().eval(), (Matrix<Real, 2, 1>::Constant(p_im(0) * s(0))));
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> construct_2(const std::complex<Real>& a, const std::complex<Real>& b,
                                                               const Matrix<Real, 2, 1>& r) {
  const Matrix<std::complex<Real>, 2, 1> v(a * b, a * b);
  return v.cwiseProduct(r);
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 6, 1> construct_6(const std::complex<Real>& a, const std::complex<Real>& b,
                                                               const Matrix<Real, 6, 1>& r) {
  using Vector6 = Matrix<std::complex<Real>, 6, 1>;
  Matrix<std::complex<Real>, 12, 1> stacked;
  stacked << Vector6(a * b, a * b, a * b, a * b, a * b, a * b), Vector6(a * b, a * b, a * b, a * b, a * b, a * b);
  const Vector6 v = stacked.template tail<6>();
  return v.cwiseProduct(r);
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> comma_initialize_2(const std::complex<Real>& a,
                                                                      const std::complex<Real>& b,
                                                                      const Matrix<Real, 2, 1>& r) {
  Matrix<std::complex<Real>, 2, 1> v;
  v << a * b, a * b;
  return v.cwiseProduct(r);
}

// GCC 15 miscompiles the next two as plain functions, but not as templates.
EIGEN_DONT_INLINE Vector3cf construct_matrix_3(const std::complex<float>& a, const std::complex<float>& b,
                                               const Vector3f& r) {
  const Vector3cf v = RowVector3cf(a * b, a * b, a * b).transpose();
  return v.cwiseProduct(r);
}

EIGEN_DONT_INLINE Vector3cf construct_array_3(const std::complex<float>& a, const std::complex<float>& b,
                                              const Vector3f& r) {
  const VectorXcf stored = Array3cf(a * b, a * b, a * b).matrix();
  const Vector3cf v = stored;
  return v.cwiseProduct(r);
}

// The same defect when user code passes one product for several coefficients; see EIGEN_GCC15_ISOLATE_COEFF.
template <typename Real, int Size>
void check_repeated_coefficients(Matrix<std::complex<Real>, Size, 1> (*scaled_products)(const std::complex<Real>&,
                                                                                        const std::complex<Real>&,
                                                                                        const Matrix<Real, Size, 1>&)) {
  const auto small_integer = [] { return Real(internal::random<int>(-4, 4)); };
  const Real a_re = small_integer(), a_im = small_integer(), b_re = small_integer(), b_im = small_integer();
  const Real re = a_re * b_re - a_im * b_im, im = a_re * b_im + a_im * b_re;
  const Matrix<Real, Size, 1> r = Matrix<Real, Size, 1>::NullaryExpr(small_integer);
  const Matrix<std::complex<Real>, Size, 1> actual =
      scaled_products(std::complex<Real>(a_re, a_im), std::complex<Real>(b_re, b_im), r);
  for (Index i = 0; i < Size; ++i) VERIFY_IS_EQUAL(actual(i), std::complex<Real>(re * r(i), im * r(i)));
}

template <typename Real>
void repeated_coefficients() {
  check_repeated_coefficients(construct_2<Real>);
  check_repeated_coefficients(construct_6<Real>);
  check_repeated_coefficients(comma_initialize_2<Real>);
}

void repeated_coefficients_3() {
  check_repeated_coefficients(construct_matrix_3);
  check_repeated_coefficients(construct_array_3);
}

template <typename Real>
EIGEN_DONT_INLINE void rotate_products(const Matrix<std::complex<Real>, 3, 1>& u, const std::complex<Real>& b,
                                       const JacobiRotation<Real>& rot, Matrix<std::complex<Real>, 3, 1>& res) {
  Matrix<std::complex<Real>, 3, 1> v;
  for (Index i = 0; i < 3; ++i) v(i) = u(i) * b;
  res = v;
  res.applyOnTheLeft(1, 2, rot);
}

// Rotating short strided vectors, here column-major rows and row-major columns, relies on EIGEN_GCC15_ISOLATE_COEFF.
template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 2> rotate_rows(const Matrix<std::complex<Real>, 2, 1>& u,
                                                               const Matrix<std::complex<Real>, 2, 1>& b,
                                                               const JacobiRotation<Real>& rot) {
  Matrix<std::complex<Real>, 4, 2> v = Matrix<std::complex<Real>, 4, 2>::Zero();
  for (Index j = 0; j < 2; ++j)
    for (Index i = 0; i < 2; ++i) v(i + 1, j) = u(i) * b(j);
  v.applyOnTheLeft(1, 2, rot);
  return v.template middleRows<2>(1);
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 2> rotate_row_major_columns(const Matrix<std::complex<Real>, 2, 1>& u,
                                                                            const Matrix<std::complex<Real>, 2, 1>& b,
                                                                            const JacobiRotation<Real>& rot) {
  Matrix<std::complex<Real>, 2, 2, RowMajor> v;
  for (Index j = 0; j < 2; ++j)
    for (Index i = 0; i < 2; ++i) v(j, i) = u(i) * b(j);
  v.applyOnTheRight(0, 1, rot.transpose());
  return v.transpose();
}

// GCC 15.1 and 15.2 with FMA miscompiled a real rotation of complex products computed in the same function; see
// EIGEN_GCC15_NO_SLP. Small integers, also in place of the cosine and the sine, keep every result exact.
template <typename Real>
void rotated_stored_products() {
  using Complex = std::complex<Real>;
  using RealVector = Matrix<Real, 3, 1>;
  const auto small_integer = [] { return Real(internal::random<int>(-4, 4)); };
  const RealVector u_re = RealVector::NullaryExpr(small_integer), u_im = RealVector::NullaryExpr(small_integer);
  const Real b_re = small_integer(), b_im = small_integer(), c = small_integer(), s = small_integer();
  Matrix<Complex, 3, 1> u, res;
  u.real() = u_re;
  u.imag() = u_im;
  rotate_products(u, Complex(b_re, b_im), JacobiRotation<Real>(c, s), res);

  Matrix<Real, 3, 3> rot;
  rot << 1, 0, 0, 0, c, s, 0, -s, c;
  VERIFY_IS_CWISE_EQUAL(res.real().eval(), (rot * (u_re * b_re - u_im * b_im)).eval());
  VERIFY_IS_CWISE_EQUAL(res.imag().eval(), (rot * (u_re * b_im + u_im * b_re)).eval());

  const Matrix<Complex, 2, 1> p = u.template head<2>();
  Matrix<Complex, 2, 1> q;
  q << Complex(b_re, b_im), Complex(small_integer(), small_integer());
  const Matrix<Real, 2, 2> rot_2 = rot.template bottomRightCorner<2, 2>();
  const Matrix<Real, 2, 2> re = p.real() * q.real().transpose() - p.imag() * q.imag().transpose();
  const Matrix<Real, 2, 2> im = p.real() * q.imag().transpose() + p.imag() * q.real().transpose();
  // GCC 10 cannot deduce the element type of a braced list of function templates.
  using Rotate = Matrix<Complex, 2, 2> (*)(const Matrix<Complex, 2, 1>&, const Matrix<Complex, 2, 1>&,
                                           const JacobiRotation<Real>&);
  const Rotate rotations[] = {rotate_rows<Real>, rotate_row_major_columns<Real>};
  for (const Rotate rotate : rotations) {
    const Matrix<Complex, 2, 2> strided = rotate(p, q, JacobiRotation<Real>(c, s));
    VERIFY_IS_CWISE_EQUAL(strided.real().eval(), (rot_2 * re).eval());
    VERIFY_IS_CWISE_EQUAL(strided.imag().eval(), (rot_2 * im).eval());
  }
}

template <typename Real>
using ComplexMatrix = Matrix<std::complex<Real>, Dynamic, Dynamic>;

template <typename Real>
EIGEN_DONT_INLINE ComplexMatrix<Real> dynamic_outer_product(const std::complex<Real>& a, const VectorX<Real>& v,
                                                            const RowVectorX<std::complex<Real>>& w) {
  return v * (a * w);
}

template <typename Real>
EIGEN_DONT_INLINE void add_dynamic_outer_product(const std::complex<Real>& a, const VectorX<Real>& v,
                                                 const RowVectorX<std::complex<Real>>& w, ComplexMatrix<Real>& res) {
  res += v * (a * w);
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 3, 3> triangular_products(const std::complex<Real>& a,
                                                                       const std::complex<Real>& b,
                                                                       const Matrix<Real, 3, 3>& r) {
  return ((a * b) * r).template triangularView<Lower>();
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 2> rank_1_update(const std::complex<Real>& a,
                                                                 const std::complex<Real>& b) {
  Matrix<std::complex<Real>, 2, 2> m = Matrix<std::complex<Real>, 2, 2>::Zero();
  m.template selfadjointView<Lower>().rankUpdate(Matrix<std::complex<Real>, 2, 1>::Constant(a * b));
  return m;
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<Real, 4, 1> real_view_of_products(const std::complex<Real>& a, const std::complex<Real>& b,
                                                           const Matrix<Real, 2, 1>& r) {
  return ((a * b) * r).realView();
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<Real, 4, 1> diagonal_times_real_view(const std::complex<Real>& a, const std::complex<Real>& b,
                                                              const Matrix<Real, 2, 1>& r,
                                                              const Matrix<Real, 4, 1>& d) {
  return d.asDiagonal() * ((a * b) * r).realView();
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<Real, 4, 1> sum_real_view(const std::complex<Real>& a, const std::complex<Real>& b,
                                                   const Matrix<Real, 2, 2, ColMajor>& r) {
  return ((a * b) * r).realView().rowwise().sum();
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<Real, 6, 1> concatenate_real_view(const std::complex<Real>& a, const std::complex<Real>& b,
                                                           const Matrix<Real, 2, 1>& r, const Matrix<Real, 2, 1>& x) {
  return vcat(((a * b) * r).realView(), x);
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<Real, 4, 2> triangular_real_view(const std::complex<Real>& a, const std::complex<Real>& b,
                                                          const Matrix<Real, 2, 2, ColMajor>& r) {
  return ((a * b) * r).realView().template triangularView<Lower>();
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> assign_parts(const std::complex<Real>& a,
                                                                const std::complex<Real>& b,
                                                                const Matrix<Real, 2, 1>& r) {
  const std::complex<Real> p = a * b;
  Matrix<std::complex<Real>, 2, 1> v;
  v.real() = p.real() * r;
  v.imag() = p.imag() * r;
  return v;
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> assign_blocks_of_parts(const std::complex<Real>& a,
                                                                          const std::complex<Real>& b,
                                                                          const Matrix<Real, 2, 1>& r) {
  const std::complex<Real> p = a * b;
  Matrix<std::complex<Real>, 2, 1> v;
  v.real().template head<2>() = p.real() * r;
  v.imag().template head<2>() = p.imag() * r;
  return v;
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> scale_real_view(const std::complex<Real>& a,
                                                                   const std::complex<Real>& b, Real s) {
  Matrix<std::complex<Real>, 2, 1> v = Matrix<std::complex<Real>, 2, 1>::Constant(a * b);
  v.realView().array() *= s;
  return v;
}

template <typename Real>
EIGEN_DONT_INLINE Array<std::complex<Real>, 11, 1> add_product(const std::complex<Real>& a, const std::complex<Real>& b,
                                                               const Array<std::complex<Real>, 11, 1>& w) {
  return w + a * b;
}

// The same defect in assignments that do not go through a complex dense assignment kernel, or only for the coefficients
// that packets leave over.
template <typename Real>
void products_in_other_assignments() {
  using Complex = std::complex<Real>;
  const auto small_integer = [] { return Real(internal::random<int>(-4, 4)); };
  const Real a_re = small_integer(), a_im = small_integer(), b_re = small_integer(), b_im = small_integer();
  const Complex a(a_re, a_im), b(b_re, b_im);
  // The parts of a * b, in integers because GCC 15 can miscompile stores of this product here, too.
  const Real re = Real(int(a_re) * int(b_re) - int(a_im) * int(b_im));
  const Real im = Real(int(a_re) * int(b_im) + int(a_im) * int(b_re));

  const VectorX<Real> v = VectorX<Real>::NullaryExpr(8, small_integer);
  const RowVectorX<Real> w_re = RowVectorX<Real>::NullaryExpr(2, small_integer);
  const RowVectorX<Real> w_im = RowVectorX<Real>::NullaryExpr(2, small_integer);
  RowVectorX<Complex> w(2);
  w.real() = w_re;
  w.imag() = w_im;
  const MatrixX<Real> outer_re = v * (a_re * w_re - a_im * w_im), outer_im = v * (a_re * w_im + a_im * w_re);
  ComplexMatrix<Real> outer = dynamic_outer_product(a, v, w);
  VERIFY_IS_CWISE_EQUAL(outer.real().eval(), outer_re);
  VERIFY_IS_CWISE_EQUAL(outer.imag().eval(), outer_im);
  outer.setZero();
  add_dynamic_outer_product(a, v, w, outer);
  VERIFY_IS_CWISE_EQUAL(outer.real().eval(), outer_re);
  VERIFY_IS_CWISE_EQUAL(outer.imag().eval(), outer_im);

  const Matrix<Real, 3, 3> r = Matrix<Real, 3, 3>::NullaryExpr(small_integer);
  const Matrix<Real, 3, 3> r_lower = r.template triangularView<Lower>();
  const Matrix<Complex, 3, 3> triangular = triangular_products(a, b, r);
  VERIFY_IS_CWISE_EQUAL(triangular.real().eval(), (re * r_lower).eval());
  VERIFY_IS_CWISE_EQUAL(triangular.imag().eval(), (im * r_lower).eval());

  const Real p_abs2 = re * re + im * im;
  Matrix<Complex, 2, 2> rank_1;
  rank_1 << p_abs2, Real(0), p_abs2, p_abs2;
  VERIFY_IS_CWISE_EQUAL(rank_1_update(a, b), rank_1);

  const Matrix<Real, 2, 2, ColMajor> r2 = r.template topLeftCorner<2, 2>();
  const Matrix<Real, 2, 1> r0 = r2.col(0), y = r.template topRightCorner<2, 1>();
  const Real s0 = r0(0), s1 = r0(1);
  const Matrix<Real, 4, 1> parts(re * s0, im * s0, re * s1, im * s1);
  VERIFY_IS_CWISE_EQUAL(real_view_of_products(a, b, r0), parts);
  const Matrix<Real, 4, 1> d = Matrix<Real, 4, 1>::NullaryExpr(small_integer);
  VERIFY_IS_CWISE_EQUAL(diagonal_times_real_view(a, b, r0, d), d.cwiseProduct(parts).eval());
  const Real t0 = s0 + r2(0, 1), t1 = s1 + r2(1, 1);
  VERIFY_IS_CWISE_EQUAL(sum_real_view(a, b, r2), (Matrix<Real, 4, 1>(re * t0, im * t0, re * t1, im * t1)));
  Matrix<Real, 6, 1> concatenated;
  concatenated << parts, y;
  VERIFY_IS_CWISE_EQUAL(concatenate_real_view(a, b, r0, y), concatenated);
  Matrix<Real, 4, 2> lower;
  lower << parts, Matrix<Real, 4, 1>(Real(0), im * r2(0, 1), re * r2(1, 1), im * r2(1, 1));
  VERIFY_IS_CWISE_EQUAL(triangular_real_view(a, b, r2), lower);
  VERIFY_IS_CWISE_EQUAL(assign_parts(a, b, r0).realView().eval(), parts);
  VERIFY_IS_CWISE_EQUAL(assign_blocks_of_parts(a, b, r0).realView().eval(), parts);
  // GCC 15 miscompiled this one with EIGEN_DONT_VECTORIZE.
  VERIFY_IS_CWISE_EQUAL(scale_real_view(a, b, s0), (Matrix<Complex, 2, 1>::Constant(Complex(re * s0, im * s0)).eval()));

  const Array<Real, 11, 1> x_re = Array<Real, 11, 1>::NullaryExpr(small_integer);
  const Array<Real, 11, 1> x_im = Array<Real, 11, 1>::NullaryExpr(small_integer);
  Array<Complex, 11, 1> x;
  x.real() = x_re;
  x.imag() = x_im;
  const Array<Complex, 11, 1> sum = add_product(a, b, x);
  VERIFY_IS_CWISE_EQUAL(sum.real().eval(), (x_re + re).eval());
  VERIFY_IS_CWISE_EQUAL(sum.imag().eval(), (x_im + im).eval());
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 2, 1> rotate_products(const Matrix<std::complex<Real>, 2, 1>& u,
                                                                   const std::complex<Real>& b,
                                                                   const JacobiRotation<std::complex<Real>>& rot) {
  Matrix<std::complex<Real>, 2, 1> v;
  for (Index i = 0; i < 2; ++i) v(i) = u(i) * b;
  v.applyOnTheLeft(0, 1, rot);
  return v;
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 4, 4, RowMajor> rank_2_update(const Matrix<std::complex<Real>, 4, 1>& u,
                                                                           const Matrix<std::complex<Real>, 4, 1>& v) {
  Matrix<std::complex<Real>, 4, 4, RowMajor> m = Matrix<std::complex<Real>, 4, 4, RowMajor>::Zero();
  m.template selfadjointView<Lower>().rankUpdate(u, v);
  return m;
}

template <typename Real>
EIGEN_DONT_INLINE Matrix<std::complex<Real>, 4, 1> scale_segment(const std::complex<Real>& a,
                                                                 const std::complex<Real>& b, Real s) {
  Matrix<std::complex<Real>, 4, 1> v = Matrix<std::complex<Real>, 4, 1>::Constant(a * b);
  v.segment(1, 2) *= s;
  return v;
}

// GCC 15 miscompiled these only with -ffast-math.
template <typename Real>
void products_with_fast_math() {
  using Complex = std::complex<Real>;
  const auto small_integer = [] { return Real(internal::random<int>(-4, 4)); };
  const auto small_complex = [&] { return Complex(small_integer(), small_integer()); };
  // Complex products in integers, which GCC 15 compiles correctly.
  const auto mul = [](const Complex& x, const Complex& y) {
    const int x_re = int(x.real()), x_im = int(x.imag()), y_re = int(y.real()), y_im = int(y.imag());
    return Complex(Real(x_re * y_re - x_im * y_im), Real(x_re * y_im + x_im * y_re));
  };
  const Complex b = small_complex(), c = small_complex(), s = small_complex();
  const Matrix<Complex, 2, 1> u = Matrix<Complex, 2, 1>::NullaryExpr(small_complex);
  const Complex x = mul(u(0), b), y = mul(u(1), b);
  const Matrix<Complex, 2, 1> rotated = rotate_products(u, b, JacobiRotation<Complex>(c, s));
  VERIFY_IS_EQUAL(rotated(0), mul(c, x) + mul(numext::conj(s), y));
  VERIFY_IS_EQUAL(rotated(1), mul(numext::conj(c), y) - mul(s, x));

  const Matrix<Complex, 4, 1> p = Matrix<Complex, 4, 1>::NullaryExpr(small_complex);
  const Matrix<Complex, 4, 1> q = Matrix<Complex, 4, 1>::NullaryExpr(small_complex);
  const Matrix<Complex, 4, 4, RowMajor> rank_2 = rank_2_update(p, q);
  for (Index j = 0; j < 4; ++j)
    for (Index i = j; i < 4; ++i)
      VERIFY_IS_EQUAL(rank_2(i, j), mul(p(i), numext::conj(q(j))) + mul(q(i), numext::conj(p(j))));

  const Real t = small_integer();
  const Matrix<Complex, 4, 1> scaled = scale_segment(u(0), b, t);
  for (Index i = 0; i < 4; ++i) VERIFY_IS_EQUAL(scaled(i), i == 1 || i == 2 ? mul(x, Complex(t)) : x);
}

template <typename Real>
void mixed_repeated_complex_products() {
  mixed_outer_product<Real, 1, 2, 2>();
  mixed_outer_product<Real, 1, 3, 2>();
  mixed_outer_product<Real, 1, 3, 3>();
  mixed_outer_product<Real, 2, 1, 2>();
  mixed_outer_product<Real, 2, 2, 2>();
  mixed_inverse_product<Real>();
  mixed_stored_products<Real>();
}

template <typename Real>
void mixed_packet_tests() {
  mixed_proxy_packets<Real, ColMajor>();
  mixed_proxy_packets<Real, RowMajor>();
  mixed_fixed_packets<Real, 2>();
  mixed_fixed_packets<Real, 3>();
  mixed_fixed_packets<Real, 7>();
  mixed_fixed_packets<Real, 8>();
  mixed_dynamic_packets<Real>();
  mixed_special_packets<Real>();
  mixed_strided_packets<Real>();
  mixed_infinite_factor<Real>();
}

EIGEN_DECLARE_TEST(product_mixed_gemv) {
  for (int i = 0; i < g_repeat; ++i) {
    CALL_SUBTEST_1(mixed_gemv<float>());
    CALL_SUBTEST_1(complex_gemv_value_rhs<false>());
    CALL_SUBTEST_1(complex_gemv_value_rhs<true>());
    CALL_SUBTEST_1(mixed_packet_tests<float>());
    CALL_SUBTEST_1(mixed_repeated_complex_products<float>());
    CALL_SUBTEST_1(products_in_other_assignments<float>());
    CALL_SUBTEST_1(products_with_fast_math<float>());
    CALL_SUBTEST_2(mixed_gemv<double>());
    CALL_SUBTEST_2(mixed_packet_tests<double>());
    CALL_SUBTEST_2(mixed_repeated_complex_products<double>());
    CALL_SUBTEST_2(products_in_other_assignments<double>());
    CALL_SUBTEST_2(products_with_fast_math<double>());
    CALL_SUBTEST_3(repeated_coefficients<float>());
    CALL_SUBTEST_3(repeated_coefficients<double>());
    CALL_SUBTEST_3(repeated_coefficients_3());
    CALL_SUBTEST_3(products_in_other_assignments<float>());
    CALL_SUBTEST_3(products_in_other_assignments<double>());
    CALL_SUBTEST_3(products_with_fast_math<float>());
    CALL_SUBTEST_3(products_with_fast_math<double>());
    CALL_SUBTEST_3(rotated_stored_products<float>());
    CALL_SUBTEST_3(rotated_stored_products<double>());
  }
}
