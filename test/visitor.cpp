// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "fp_control.h"

#include <cfenv>

template <typename MatrixType>
void matrixVisitor_impl(MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;

  Index rows = m.rows();
  Index cols = m.cols();

  Scalar minc = Scalar(1000), maxc = Scalar(-1000);
  Index minrow = 0, mincol = 0, maxrow = 0, maxcol = 0;
  for (Index j = 0; j < cols; j++)
    for (Index i = 0; i < rows; i++) {
      if (m(i, j) < minc) {
        minc = m(i, j);
        minrow = i;
        mincol = j;
      }
      if (m(i, j) > maxc) {
        maxc = m(i, j);
        maxrow = i;
        maxcol = j;
      }
    }
  Index eigen_minrow, eigen_mincol, eigen_maxrow, eigen_maxcol;
  Scalar eigen_minc, eigen_maxc;
  eigen_minc = m.minCoeff(&eigen_minrow, &eigen_mincol);
  eigen_maxc = m.maxCoeff(&eigen_maxrow, &eigen_maxcol);
  VERIFY(minrow == eigen_minrow);
  VERIFY(maxrow == eigen_maxrow);
  VERIFY(mincol == eigen_mincol);
  VERIFY(maxcol == eigen_maxcol);
  VERIFY_IS_APPROX(minc, eigen_minc);
  VERIFY_IS_APPROX(maxc, eigen_maxc);
  VERIFY_IS_APPROX(minc, m.minCoeff());
  VERIFY_IS_APPROX(maxc, m.maxCoeff());

  eigen_maxc = (m.adjoint() * m).maxCoeff(&eigen_maxrow, &eigen_maxcol);
  Index maxrow2 = 0, maxcol2 = 0;
  eigen_maxc = (m.adjoint() * m).eval().maxCoeff(&maxrow2, &maxcol2);
  VERIFY(maxrow2 == eigen_maxrow);
  VERIFY(maxcol2 == eigen_maxcol);

  if (!NumTraits<Scalar>::IsInteger && m.size() > 2) {
    // Test NaN propagation by replacing an element with NaN.
    bool stop = false;
    for (Index j = 0; j < cols && !stop; ++j) {
      for (Index i = 0; i < rows && !stop; ++i) {
        if (!(j == mincol && i == minrow) && !(j == maxcol && i == maxrow)) {
          m(i, j) = NumTraits<Scalar>::quiet_NaN();
          stop = true;
          break;
        }
      }
    }

    eigen_minc = m.template minCoeff<PropagateNumbers>(&eigen_minrow, &eigen_mincol);
    eigen_maxc = m.template maxCoeff<PropagateNumbers>(&eigen_maxrow, &eigen_maxcol);
    VERIFY(minrow == eigen_minrow);
    VERIFY(maxrow == eigen_maxrow);
    VERIFY(mincol == eigen_mincol);
    VERIFY(maxcol == eigen_maxcol);
    VERIFY_IS_APPROX(minc, eigen_minc);
    VERIFY_IS_APPROX(maxc, eigen_maxc);
    VERIFY_IS_APPROX(minc, m.template minCoeff<PropagateNumbers>());
    VERIFY_IS_APPROX(maxc, m.template maxCoeff<PropagateNumbers>());

    eigen_minc = m.template minCoeff<PropagateNaN>(&eigen_minrow, &eigen_mincol);
    eigen_maxc = m.template maxCoeff<PropagateNaN>(&eigen_maxrow, &eigen_maxcol);
    VERIFY(minrow != eigen_minrow || mincol != eigen_mincol);
    VERIFY(maxrow != eigen_maxrow || maxcol != eigen_maxcol);
    VERIFY((numext::isnan)(eigen_minc));
    VERIFY((numext::isnan)(eigen_maxc));

    // Test matrix of all NaNs.
    m.fill(NumTraits<Scalar>::quiet_NaN());
    eigen_minc = m.template minCoeff<PropagateNumbers>(&eigen_minrow, &eigen_mincol);
    eigen_maxc = m.template maxCoeff<PropagateNumbers>(&eigen_maxrow, &eigen_maxcol);
    VERIFY(eigen_minrow == 0);
    VERIFY(eigen_maxrow == 0);
    VERIFY(eigen_mincol == 0);
    VERIFY(eigen_maxcol == 0);
    VERIFY((numext::isnan)(eigen_minc));
    VERIFY((numext::isnan)(eigen_maxc));

    eigen_minc = m.template minCoeff<PropagateNaN>(&eigen_minrow, &eigen_mincol);
    eigen_maxc = m.template maxCoeff<PropagateNaN>(&eigen_maxrow, &eigen_maxcol);
    VERIFY(eigen_minrow == 0);
    VERIFY(eigen_maxrow == 0);
    VERIFY(eigen_mincol == 0);
    VERIFY(eigen_maxcol == 0);
    VERIFY((numext::isnan)(eigen_minc));
    VERIFY((numext::isnan)(eigen_maxc));

    eigen_minc = m.template minCoeff<PropagateFast>(&eigen_minrow, &eigen_mincol);
    eigen_maxc = m.template maxCoeff<PropagateFast>(&eigen_maxrow, &eigen_maxcol);
    VERIFY(eigen_minrow == 0);
    VERIFY(eigen_maxrow == 0);
    VERIFY(eigen_mincol == 0);
    VERIFY(eigen_maxcol == 0);
    VERIFY((numext::isnan)(eigen_minc));
    VERIFY((numext::isnan)(eigen_maxc));
  }
}
template <typename MatrixType>
void matrixVisitor(const MatrixType& p) {
  MatrixType m(p.rows(), p.cols());
  // construct a random matrix where all coefficients are different
  m.setRandom();
  for (Index i = 0; i < m.size(); i++)
    for (Index i2 = 0; i2 < i; i2++)
      while (numext::equal_strict(m(i), m(i2)))  // yes, strict equality
        m(i) = internal::random<typename DenseBase<MatrixType>::Scalar>();
  MatrixType n = m;
  matrixVisitor_impl(m);
  // force outer-inner access pattern
  using BlockType = Block<MatrixType, Dynamic, Dynamic>;
  BlockType m_block = n.block(0, 0, n.rows(), n.cols());
  matrixVisitor_impl(m_block);
}

template <typename VectorType>
void vectorVisitor(const VectorType& w) {
  using Scalar = typename VectorType::Scalar;

  Index size = w.size();

  // construct a random vector where all coefficients are different
  VectorType v;
  v = VectorType::Random(size);
  for (Index i = 0; i < size; i++)
    for (Index i2 = 0; i2 < i; i2++)
      while (v(i) == v(i2))  // yes, ==
        v(i) = internal::random<Scalar>();

  Scalar minc = v(0), maxc = v(0);
  Index minidx = 0, maxidx = 0;
  for (Index i = 0; i < size; i++) {
    if (v(i) < minc) {
      minc = v(i);
      minidx = i;
    }
    if (v(i) > maxc) {
      maxc = v(i);
      maxidx = i;
    }
  }
  Index eigen_minidx, eigen_maxidx;
  Scalar eigen_minc, eigen_maxc;
  eigen_minc = v.minCoeff(&eigen_minidx);
  eigen_maxc = v.maxCoeff(&eigen_maxidx);
  VERIFY(minidx == eigen_minidx);
  VERIFY(maxidx == eigen_maxidx);
  VERIFY_IS_APPROX(minc, eigen_minc);
  VERIFY_IS_APPROX(maxc, eigen_maxc);
  VERIFY_IS_APPROX(minc, v.minCoeff());
  VERIFY_IS_APPROX(maxc, v.maxCoeff());

  Index idx0 = internal::random<Index>(0, size - 1);
  Index idx1 = eigen_minidx;
  Index idx2 = eigen_maxidx;
  VectorType v1(v), v2(v);
  v1(idx0) = v1(idx1);
  v2(idx0) = v2(idx2);
  v1.minCoeff(&eigen_minidx);
  v2.maxCoeff(&eigen_maxidx);
  VERIFY(eigen_minidx == (std::min)(idx0, idx1));
  VERIFY(eigen_maxidx == (std::min)(idx0, idx2));

  if (!NumTraits<Scalar>::IsInteger && size > 2) {
    // Test NaN propagation by replacing an element with NaN.
    for (Index i = 0; i < size; ++i) {
      if (i != minidx && i != maxidx) {
        v(i) = NumTraits<Scalar>::quiet_NaN();
        break;
      }
    }
    eigen_minc = v.template minCoeff<PropagateNumbers>(&eigen_minidx);
    eigen_maxc = v.template maxCoeff<PropagateNumbers>(&eigen_maxidx);
    VERIFY(minidx == eigen_minidx);
    VERIFY(maxidx == eigen_maxidx);
    VERIFY_IS_APPROX(minc, eigen_minc);
    VERIFY_IS_APPROX(maxc, eigen_maxc);
    VERIFY_IS_APPROX(minc, v.template minCoeff<PropagateNumbers>());
    VERIFY_IS_APPROX(maxc, v.template maxCoeff<PropagateNumbers>());

    eigen_minc = v.template minCoeff<PropagateNaN>(&eigen_minidx);
    eigen_maxc = v.template maxCoeff<PropagateNaN>(&eigen_maxidx);
    VERIFY(minidx != eigen_minidx);
    VERIFY(maxidx != eigen_maxidx);
    VERIFY((numext::isnan)(eigen_minc));
    VERIFY((numext::isnan)(eigen_maxc));
  }
}

template <typename Derived, bool Vectorizable, bool Linear = false>
struct TrackedVisitor {
  using Scalar = typename DenseBase<Derived>::Scalar;
  static constexpr int PacketSize = Eigen::internal::packet_traits<Scalar>::size;
  static constexpr bool RowMajor = Derived::IsRowMajor;

  explicit TrackedVisitor(const Derived& input) : matrix(input) {}

  void init(Scalar v, Index i, Index j) {
    ++initCalls;
    this->operator()(v, i, j);
  }
  template <typename Packet>
  void initpacket(Packet p, Index i, Index j) {
    ++initCalls;
    this->packet(p, i, j);
  }
  void operator()(Scalar v, Index i, Index j) {
    VERIFY_IS_EQUAL(v, matrix.coeff(i, j));
    visited.emplace_back(i, j);
    scalarOps++;
  }

  template <typename Packet>
  void packet(Packet p, Index i, Index j) {
    Scalar values[static_cast<std::size_t>(PacketSize)];
    internal::pstoreu(values, p);
    for (int k = 0; k < PacketSize; k++) {
      VERIFY_IS_EQUAL(values[k], matrix.coeff(RowMajor ? i : i + k, RowMajor ? j + k : j));
      EIGEN_IF_CONSTEXPR (RowMajor)
        visited.emplace_back(i, j + k);
      else
        visited.emplace_back(i + k, j);
    }
    vectorOps++;
  }

  void init(Scalar v, Index index) {
    ++initCalls;
    this->operator()(v, index);
  }
  void operator()(Scalar v, Index index) {
    VERIFY_IS_EQUAL(v, matrix.coeff(index));
    recordIndex(index);
    ++scalarOps;
  }
  template <typename Packet>
  void initpacket(Packet p, Index index) {
    ++initCalls;
    this->packet(p, index);
  }
  template <typename Packet>
  void packet(Packet p, Index index) {
    Scalar values[static_cast<std::size_t>(PacketSize)];
    internal::pstoreu(values, p);
    for (int k = 0; k < PacketSize; ++k) {
      VERIFY_IS_EQUAL(values[k], matrix.coeff(index + k));
      recordIndex(index + k);
    }
    ++vectorOps;
  }
  void recordIndex(Index index) {
    const Index innerSize = RowMajor ? matrix.cols() : matrix.rows();
    const Index inner = index % innerSize;
    const Index outer = index / innerSize;
    visited.emplace_back(RowMajor ? outer : inner, RowMajor ? inner : outer);
  }
  const Derived& matrix;
  std::vector<std::pair<Index, Index>> visited;
  Index initCalls = 0;
  Index scalarOps = 0;
  Index vectorOps = 0;
};

namespace Eigen {
namespace internal {

template <typename T, bool Vectorizable>
struct functor_traits<TrackedVisitor<T, Vectorizable>> {
  static constexpr bool PacketAccess = Vectorizable;
  static constexpr int Cost = 1;
};

template <typename T>
struct functor_traits<TrackedVisitor<T, false>> {
  static constexpr bool PacketAccess = false;
  static constexpr bool LinearAccess = false;
  static constexpr int Cost = 1;
};

template <typename T, bool Vectorizable>
struct functor_traits<TrackedVisitor<T, Vectorizable, true>> {
  static constexpr bool PacketAccess = Vectorizable;
  static constexpr bool LinearAccess = true;
  static constexpr int Cost = 1;
};

}  // namespace internal
}  // namespace Eigen

template <typename Derived, bool Vectorized, bool Linear = false>
void checkTraversal(const DenseBase<Derived>& mat) {
  using Scalar = typename DenseBase<Derived>::Scalar;
  static constexpr int PacketSize = Eigen::internal::packet_traits<Scalar>::size;
  static constexpr bool RowMajor = Derived::IsRowMajor;
  const Derived& X = mat.derived();
  using Visitor = TrackedVisitor<Derived, Vectorized, Linear>;
  using VisitImpl = Eigen::internal::visit_impl<Derived, Visitor, false>;
  STATIC_CHECK((internal::visitor_has_linear_access<Visitor>::value == Linear));
  STATIC_CHECK((VisitImpl::LinearAccess == (Linear && bool(internal::evaluator<Derived>::Flags & LinearAccessBit))));
  Visitor visitor(X);
  visitor.visited.reserve(static_cast<std::size_t>(X.size()));
  X.visit(visitor);
  VERIFY_IS_EQUAL(visitor.visited.size(), static_cast<std::size_t>(X.size()));
  VERIFY_IS_EQUAL(visitor.initCalls, X.size() == 0 ? 0 : 1);
  std::size_t count = 0;
  for (Index j = 0; j < X.outerSize(); ++j) {
    for (Index i = 0; i < X.innerSize(); ++i) {
      Index r = RowMajor ? j : i;
      Index c = RowMajor ? i : j;
      VERIFY_IS_EQUAL(visitor.visited[count].first, r);
      VERIFY_IS_EQUAL(visitor.visited[count].second, c);
      ++count;
    }
  }
  Index vectorOps = VisitImpl::Vectorize ? (VisitImpl::LinearAccess ? X.size() / PacketSize
                                                                    : (X.innerSize() / PacketSize) * X.outerSize())
                                         : 0;
  Index scalarOps = X.size() - (vectorOps * PacketSize);
  VERIFY_IS_EQUAL(vectorOps, visitor.vectorOps);
  VERIFY_IS_EQUAL(scalarOps, visitor.scalarOps);
}

template <typename Derived, bool Vectorized, bool Linear = false>
void checkOptimalTraversal_impl(const DenseBase<Derived>& mat) {
  Derived matrix = Derived::Random(mat.rows(), mat.cols());
  checkTraversal<Derived, Vectorized, Linear>(matrix);
}

template <int Options>
void checkLinearTraversal() {
  using MatrixType = Matrix<float, Dynamic, Dynamic, Options>;
  constexpr int PacketSize = internal::packet_traits<float>::size;
  using FixedMatrix =
      Matrix<float, Options == RowMajor ? 2 : PacketSize + 1, Options == RowMajor ? PacketSize + 1 : 2, Options>;
  using FixedVisitor = TrackedVisitor<FixedMatrix, true, true>;
  STATIC_CHECK((internal::visit_impl<FixedMatrix, FixedVisitor, false>::Unroll));
  checkOptimalTraversal_impl<FixedMatrix, false, true>(FixedMatrix());
  checkOptimalTraversal_impl<FixedMatrix, true, true>(FixedMatrix());
  checkOptimalTraversal_impl<Matrix<float, 0, 0, Options>, true, true>(Matrix<float, 0, 0, Options>());

  const Index sizes[] = {0, 1, PacketSize - 1, PacketSize, PacketSize + 1, 2 * PacketSize + 1};
  for (Index inner : sizes) {
    const Index rows = Options == RowMajor ? 3 : inner;
    const Index cols = Options == RowMajor ? inner : 3;
    MatrixType matrix = MatrixType::Random(rows, cols);
    checkTraversal<MatrixType, false, true>(matrix);
    checkTraversal<MatrixType, true, true>(matrix);

    MatrixType storage = MatrixType::Random(rows + 2, cols + 2);
    auto block = storage.block(1, 1, rows, cols);
    STATIC_CHECK(!(internal::evaluator<decltype(block)>::Flags & LinearAccessBit));
    checkTraversal<decltype(block), true, true>(block);
    checkTraversal<decltype(block), false, false>(block);

    using UnalignedMap = Map<MatrixType, Unaligned>;
    UnalignedMap unaligned(storage.data() + 1, rows, cols);
    checkTraversal<UnalignedMap, true, true>(unaligned);
  }

  VectorXf storage = VectorXf::Random(6 * PacketSize + 4);
  using StridedMap = Map<VectorXf, Unaligned, InnerStride<2>>;
  StridedMap strided(storage.data(), 3 * PacketSize + 2);
  checkTraversal<StridedMap, true, true>(strided);
}

template <typename Derived>
void checkBooleanVisitors(const DenseBase<Derived>& matrix) {
  using Scalar = typename Derived::Scalar;
  Index count = 0;
  for (Index col = 0; col < matrix.cols(); ++col)
    for (Index row = 0; row < matrix.rows(); ++row) count += matrix(row, col) != Scalar(0);
  VERIFY_IS_EQUAL(matrix.count(), count);
  VERIFY_IS_EQUAL(matrix.all(), count == matrix.size());
  VERIFY_IS_EQUAL(matrix.any(), count != 0);
}

template <typename VectorType>
void checkFuzzyPredicates(VectorType&, std::false_type) {}

template <typename VectorType>
void checkFuzzyPredicates(VectorType& v, std::true_type) {
  using Scalar = typename VectorType::Scalar;
  for (Index k = -1; k < v.size(); ++k) {
    v.setConstant(Scalar(2));
    if (k >= 0) v(k) = Scalar(3);
    VERIFY_IS_EQUAL(v.isApproxToConstant(Scalar(2)), k < 0);
    v.setZero();
    if (k >= 0) v(k) = Scalar(1);
    VERIFY_IS_EQUAL(v.isZero(), k < 0);
    v.setOnes();
    if (k >= 0) v(k) = Scalar(NumTraits<typename NumTraits<Scalar>::Real>::infinity());
    VERIFY_IS_EQUAL(v.allFinite(), k < 0);
  }
}

// The deciding coefficient at each position of a vector, which for sizes below a packet reaches the masked segment
// load where the target has one.
template <typename VectorType>
void checkPredicatesAtEachPosition(VectorType& v) {
  using Scalar = typename VectorType::Scalar;
  for (bool value : {false, true}) {
    for (Index k = -1; k < v.size(); ++k) {
      v.setConstant(Scalar(value));
      if (k >= 0) v(k) = Scalar(!value);
      checkBooleanVisitors(v);
    }
  }
  checkFuzzyPredicates(v, internal::bool_constant<!NumTraits<Scalar>::IsInteger>());
}

template <typename Scalar, int Size>
void checkFixedPartialPacket() {
  Array<Scalar, Size, 1> v;
  checkPredicatesAtEachPosition(v);
}

template <typename Scalar, int... Sizes>
void checkFixedPartialPackets(std::integer_sequence<int, Sizes...>) {
  int unused[] = {0, (checkFixedPartialPacket<Scalar, Sizes + 1>(), 0)...};
  EIGEN_UNUSED_VARIABLE(unused);
}

// Every runtime size up to two packets, aligned and not, and fixed sizes up to seven.
template <typename Scalar>
void checkPartialPackets() {
  constexpr Index PacketSize = internal::packet_traits<Scalar>::size;
  std::vector<Scalar> data(2 * PacketSize + 3);
  for (Index size = 0; size <= 2 * PacketSize + 1; ++size) {
    Array<Scalar, Dynamic, 1> v(size);
    checkPredicatesAtEachPosition(v);
    Map<Array<Scalar, Dynamic, 1>, Unaligned> unaligned(data.data() + 1, size);
    checkPredicatesAtEachPosition(unaligned);
  }
  checkFixedPartialPackets<Scalar>(std::make_integer_sequence<int, 7>());
}

template <typename Scalar, int Options>
void checkBooleanVisitorTraversal() {
  constexpr int PacketSize = internal::packet_traits<Scalar>::size;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic, Options>;
  using Reduction = internal::predicate_reduction<MatrixType, internal::nonzero_predicate<Scalar>>;
  STATIC_CHECK((Reduction::LinearAccess));
  STATIC_CHECK((!internal::predicate_reduction<Block<MatrixType>, internal::nonzero_predicate<Scalar>>::LinearAccess));
  STATIC_CHECK((internal::visitor_has_linear_access<internal::count_visitor<Scalar>>::value));
  // 4 and 9 packets plus a tail reach the blocked loop, the merged remainder packets, and the scalar tail; 131 reaches
  // two 64-coefficient blocks and a tail without packets.
  const Index sizes[] = {
      0, 1, PacketSize - 1, PacketSize, PacketSize + 1, 2 * PacketSize + 1, 4 * PacketSize, 9 * PacketSize + 3, 131};
  for (Index inner : sizes) {
    MatrixType matrix(Options == RowMajor ? 3 : inner, Options == RowMajor ? inner : 3);
    for (bool value : {false, true}) {
      matrix.setConstant(Scalar(value));
      checkBooleanVisitors(matrix);
      for (Index index = 0; index < matrix.size(); ++index) {
        matrix(index) = Scalar(!value);
        checkBooleanVisitors(matrix);
        checkBooleanVisitors(matrix.block(0, 0, matrix.rows(), matrix.cols()));
        checkBooleanVisitors(matrix.array() != Scalar(0));
        matrix(index) = Scalar(value);
      }
    }
  }
  Matrix<Scalar, PacketSize + 1, 2, Options> fixed;
  fixed.setOnes();
  checkBooleanVisitors(fixed);
  fixed(fixed.size() - 1) = Scalar(0);
  checkBooleanVisitors(fixed);
}

template <typename ArrayType>
EIGEN_DONT_INLINE bool anyOfArray(const ArrayType& a) {
  return a.any();
}

// any() ORs whole integer packets before testing them, but not floating-point ones: the OR of two finite coefficients
// can be a signaling NaN, which a floating-point comparison would flag as an invalid operation.
template <typename Scalar>
void checkAnyRaisesNoInvalid() {
  using Bits = typename numext::get_integer_by_size<sizeof(Scalar)>::unsigned_type;
  constexpr Index PacketSize = internal::packet_traits<Scalar>::size;
  // The successor of 1 and 2: their OR has an all-ones exponent and only the lowest mantissa bit set, a signaling NaN.
  const Bits one = numext::bit_cast<Bits>(Scalar(1)) | Bits(1), two = numext::bit_cast<Bits>(Scalar(2));
  for (Index size : {2 * PacketSize, 3 * PacketSize, 8 * PacketSize, 9 * PacketSize + 3}) {
    Array<Scalar, Dynamic, 1> a(size);
    for (Index i = 0; i < size; ++i) a(i) = numext::bit_cast<Scalar>((i / PacketSize) % 2 ? one : two);
    bool any = false;
#ifdef FE_INVALID
    const int invalid = fp_exceptions_raised_by(FE_INVALID, [&] { any = anyOfArray(a); });
    if (invalid >= 0) VERIFY_IS_EQUAL(invalid, 0);
#else
    any = anyOfArray(a);
#endif
    VERIFY(any);
  }
}

template <typename ArrayType>
EIGEN_DONT_INLINE bool quotientAllFinite(const ArrayType& a, const ArrayType& b) {
  return (a / b).allFinite();
}
template <typename ArrayType>
EIGEN_DONT_INLINE bool quotientIsZero(const ArrayType& a, const ArrayType& b) {
  return (a / b).matrix().isZero();
}

template <typename ArrayType>
void checkQuotientRaisesNoInvalid(const ArrayType& a, const ArrayType& b) {
  bool finite = false, zero = true;
#ifdef FE_INVALID
  const int invalid = fp_exceptions_raised_by(FE_INVALID, [&] {
    finite = quotientAllFinite(a, b);
    zero = quotientIsZero(a, b);
  });
  if (invalid >= 0) VERIFY_IS_EQUAL(invalid, 0);
#else
  finite = quotientAllFinite(a, b);
  zero = quotientIsZero(a, b);
#endif
  VERIFY(finite);
  VERIFY(!zero || a.size() == 0);
}

// A segment shorter than a packet is tested with one masked load only where the expression loads its coefficients:
// a quotient would also divide the zeros past the segment, 0 / 0, and flag an invalid operation that the scalar tests
// of the same coefficients do not.
template <typename Scalar>
void checkPartialPacketsRaiseNoInvalid() {
  constexpr Index PacketSize = internal::packet_traits<Scalar>::size;
  for (Index size = 0; size <= 2 * PacketSize + 1; ++size)
    checkQuotientRaisesNoInvalid<Array<Scalar, Dynamic, 1>>(Array<Scalar, Dynamic, 1>::Constant(size, Scalar(1)),
                                                            Array<Scalar, Dynamic, 1>::Constant(size, Scalar(2)));
}

template <bool Vectorize = false>
struct CountVisitorReads {
  Index* reads;
  float operator()(float value) const {
    ++*reads;
    return value;
  }
  template <typename Packet>
  Packet packetOp(const Packet& value) const {
    *reads += internal::unpacket_traits<Packet>::size;
    return value;
  }
};

namespace Eigen {
namespace internal {
template <bool Vectorize>
struct functor_traits<CountVisitorReads<Vectorize>> {
  static constexpr int Cost = 1;
  static constexpr bool PacketAccess = Vectorize;
};
}  // namespace internal
}  // namespace Eigen

template <int Options, bool Vectorize = false>
void checkVisitorShortCircuit() {
  using MatrixType = Matrix<float, Dynamic, Dynamic, Options>;
  const Index inner = Vectorize ? 1 : 7;
  const Index outer = 35;
  MatrixType matrix(Options == RowMajor ? outer : inner, Options == RowMajor ? inner : outer);
  // A short-circuit stops at the end of the block holding the deciding coefficient: up to eight packets, or 64
  // coefficients without packets.
  const Index blockSize = Vectorize ? 8 * internal::packet_traits<float>::size : 64;
  auto maxReads = [&](Index index) { return (std::min)(matrix.size(), index + blockSize); };
  for (Index index : {Index(0), Index(1), matrix.size() / 2, matrix.size() - 1}) {
    Index reads = 0;
    auto counted = matrix.unaryExpr(CountVisitorReads<Vectorize>{&reads});
    for (int value = 0; value <= 1; ++value) {
      matrix.setConstant(float(value));
      matrix(index) = float(!value);
      reads = 0;
      VERIFY_IS_EQUAL(value ? counted.all() : counted.any(), !value);
      VERIFY(reads > index && reads <= maxReads(index));
      reads = 0;
      auto block = counted.block(0, 0, matrix.rows(), matrix.cols());
      VERIFY_IS_EQUAL(value ? block.all() : block.any(), !value);
      VERIFY(reads > index && reads <= maxReads(index));
    }
  }
}

void checkOptimalTraversal() {
  using Scalar = float;
  constexpr int PacketSize = Eigen::internal::packet_traits<Scalar>::size;
  // use sizes that mix vector and scalar ops
  constexpr int Rows = PacketSize + 1;
  constexpr int Cols = 2;
  int rows = internal::random(PacketSize + 1, EIGEN_TEST_MAX_SIZE);
  int cols = internal::random(PacketSize + 1, EIGEN_TEST_MAX_SIZE);

  using UnrollColMajor = Matrix<Scalar, Rows, Cols, ColMajor>;
  using UnrollRowMajor = Matrix<Scalar, Cols, Rows, RowMajor>;
  using DynamicColMajor = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using DynamicRowMajor = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;

  // Scalar-only visitors
  checkOptimalTraversal_impl<UnrollColMajor, false>(UnrollColMajor(Rows, Cols));
  checkOptimalTraversal_impl<UnrollRowMajor, false>(UnrollRowMajor(Cols, Rows));
  checkOptimalTraversal_impl<DynamicColMajor, false>(DynamicColMajor(rows, cols));
  checkOptimalTraversal_impl<DynamicRowMajor, false>(DynamicRowMajor(rows, cols));

  // Vectorized visitors
  checkOptimalTraversal_impl<UnrollColMajor, true>(UnrollColMajor(Rows, Cols));
  checkOptimalTraversal_impl<UnrollRowMajor, true>(UnrollRowMajor(Cols, Rows));
  checkOptimalTraversal_impl<DynamicColMajor, true>(DynamicColMajor(rows, cols));
  checkOptimalTraversal_impl<DynamicRowMajor, true>(DynamicRowMajor(rows, cols));

  const Eigen::Array<bool, Eigen::Dynamic, 1> a = Eigen::Array<bool, 2, 1>{false, true};
  Eigen::Index i = -1;

  VERIFY(!a.minCoeff(&i));
  VERIFY(i == 0);

  VERIFY(!(!a).minCoeff(&i));
  VERIFY(i == 1);

  Eigen::Index j = -1;

  VERIFY(a.maxCoeff(&j));
  VERIFY(j == 1);

  VERIFY((!a).maxCoeff(&j));
  VERIFY(j == 0);
}

// Test minCoeff/maxCoeff at vectorization boundary sizes.
// Visitor uses LinearVectorizedTraversal with packet-based min/max,
// so we test at sizes around packet multiples.
template <typename Scalar>
void visitor_vec_boundary() {
  const Index PS = internal::packet_traits<Scalar>::size;
  const Index sizes[] = {1, 2, 3, PS - 1, PS, PS + 1, 2 * PS - 1, 2 * PS, 2 * PS + 1, 4 * PS, 4 * PS + 1};
  for (int si = 0; si < 11; ++si) {
    const Index n = sizes[si];
    if (n <= 0) continue;
    using Vec = Matrix<Scalar, Dynamic, 1>;
    Vec v = Vec::Random(n);
    // Ensure all elements are distinct.
    for (Index i = 0; i < n; ++i)
      for (Index j = 0; j < i; ++j)
        while (numext::equal_strict(v(i), v(j))) v(i) = internal::random<Scalar>();
    // Reference
    Scalar ref_min = v(0), ref_max = v(0);
    Index ref_minidx = 0, ref_maxidx = 0;
    for (Index k = 0; k < n; ++k) {
      if (v(k) < ref_min) {
        ref_min = v(k);
        ref_minidx = k;
      }
      if (v(k) > ref_max) {
        ref_max = v(k);
        ref_maxidx = k;
      }
    }
    Index eigen_minidx, eigen_maxidx;
    VERIFY_IS_APPROX(v.minCoeff(&eigen_minidx), ref_min);
    VERIFY_IS_APPROX(v.maxCoeff(&eigen_maxidx), ref_max);
    VERIFY(eigen_minidx == ref_minidx);
    VERIFY(eigen_maxidx == ref_maxidx);

    // Also test matrix form at this size (exercises different inner/outer sizes).
    if (n >= 2) {
      using Mat = Matrix<Scalar, Dynamic, Dynamic>;
      // Test as n×1 and 1×n (different inner sizes for visitor traversal).
      Mat mc = v;
      Mat mr = v.transpose();
      Index ri, ci;
      VERIFY_IS_APPROX(mc.minCoeff(&ri, &ci), ref_min);
      VERIFY(ri == ref_minidx && ci == 0);
      VERIFY_IS_APPROX(mr.minCoeff(&ri, &ci), ref_min);
      VERIFY(ri == 0 && ci == ref_minidx);
    }
  }
}

// A vectorizable scalar whose packet type has no comparison ops, as in cppduals (#3195).
struct NoPacketCmpScalar {
  double v;
  NoPacketCmpScalar(double x = 0) : v(x) {}
  bool operator<(const NoPacketCmpScalar& b) const { return v < b.v; }
  bool operator>(const NoPacketCmpScalar& b) const { return v > b.v; }
  bool operator==(const NoPacketCmpScalar& b) const { return v == b.v; }
  bool operator!=(const NoPacketCmpScalar& b) const { return v != b.v; }
};
struct NoPacketCmpPacket {
  NoPacketCmpScalar v[2];
};

namespace Eigen {
template <>
struct NumTraits<NoPacketCmpScalar> : GenericNumTraits<NoPacketCmpScalar> {};
namespace internal {
template <>
struct packet_traits<NoPacketCmpScalar> : default_packet_traits {
  using type = NoPacketCmpPacket;
  using half = NoPacketCmpPacket;
  enum { Vectorizable = 1, AlignedOnScalar = 0, size = 2, HasCmp = 0, HasMin = 0, HasMax = 0 };
};
template <>
struct unpacket_traits<NoPacketCmpPacket> : default_unpacket_traits {
  using type = NoPacketCmpScalar;
  using half = NoPacketCmpPacket;
  enum { size = 2, alignment = Unaligned, vectorizable = true };
};
template <>
NoPacketCmpPacket pload<NoPacketCmpPacket>(const NoPacketCmpScalar* from) {
  return NoPacketCmpPacket{{from[0], from[1]}};
}
template <>
NoPacketCmpPacket ploadu<NoPacketCmpPacket>(const NoPacketCmpScalar* from) {
  return NoPacketCmpPacket{{from[0], from[1]}};
}
template <>
NoPacketCmpPacket pset1<NoPacketCmpPacket>(const NoPacketCmpScalar& a) {
  return NoPacketCmpPacket{{a, a}};
}
template <>
void pstore<NoPacketCmpScalar, NoPacketCmpPacket>(NoPacketCmpScalar* to, const NoPacketCmpPacket& from) {
  to[0] = from.v[0];
  to[1] = from.v[1];
}
template <>
void pstoreu<NoPacketCmpScalar, NoPacketCmpPacket>(NoPacketCmpScalar* to, const NoPacketCmpPacket& from) {
  to[0] = from.v[0];
  to[1] = from.v[1];
}
}  // namespace internal
}  // namespace Eigen

template <int Options>
void checkFindCoeffWithoutPacketCmp() {
  using S = NoPacketCmpScalar;
  Matrix<S, Dynamic, Dynamic, Options> m(5, 7);
  using Column = decltype(m.col(0));
  STATIC_CHECK((int(internal::evaluator<Column>::Alignment) == int(Unaligned)));
  // A fixed outer stride reaches the remainder expression even when the packet alignment is zero.
  using FixedColumn = decltype(std::declval<Matrix<S, 6, 6>&>().col(0));
  STATIC_CHECK((int(internal::evaluator<FixedColumn>::Alignment) == int(Unaligned)));
  for (Index k = 0; k < m.size(); ++k) m(k) = S(double((k * 11) % m.size()));
  const S lo(-1), hi(100);
  m(3, 2) = lo;
  m(1, 4) = hi;
  Index row, col;
  VERIFY(m.minCoeff(&row, &col) == lo && row == 3 && col == 2);
  VERIFY(m.maxCoeff(&row, &col) == hi && row == 1 && col == 4);
  VERIFY(m.template minCoeff<PropagateNaN>(&row, &col) == lo && row == 3 && col == 2);
  VERIFY(m.template maxCoeff<PropagateNaN>(&row, &col) == hi && row == 1 && col == 4);
  VERIFY(m.template minCoeff<PropagateNumbers>(&row, &col) == lo && row == 3 && col == 2);
  VERIFY(m.template maxCoeff<PropagateNumbers>(&row, &col) == hi && row == 1 && col == 4);
  Matrix<S, Dynamic, 1> v = m.col(4);
  Index index;
  VERIFY(v.maxCoeff(&index) == hi && index == 1);
  VERIFY(v.template minCoeff<PropagateNaN>(&index) == v.minCoeff());
}

// The position and value must be those of a loop over the coefficients.
template <bool Max, int NaNPropagation, typename Derived>
void checkVectorSearch(const DenseBase<Derived>& xpr) {
  using Scalar = typename Derived::Scalar;
  const Derived& v = xpr.derived();
  auto better = [](const Scalar& incumbent, const Scalar& candidate) {
    bool incumbent_nan = (numext::isnan)(incumbent), candidate_nan = (numext::isnan)(candidate);
    if (incumbent_nan || candidate_nan)
      return NaNPropagation == PropagateNaN ? candidate_nan && !incumbent_nan : incumbent_nan && !candidate_nan;
    return Max ? candidate > incumbent : candidate < incumbent;
  };
  Index expected = 0;
  for (Index k = 1; k < v.size(); ++k)
    if (better(v.coeff(expected), v.coeff(k))) expected = k;
  Index index = -1;
  Scalar found = Max ? v.template maxCoeff<NaNPropagation>(&index) : v.template minCoeff<NaNPropagation>(&index);
  VERIFY_IS_EQUAL(index, expected);
  VERIFY(numext::equal_strict(found, v.coeff(expected)) || (numext::isnan)(v.coeff(expected)));
  VERIFY((numext::isnan)(found) == (numext::isnan)(v.coeff(expected)));
}

template <typename Derived>
void checkVectorSearches(const DenseBase<Derived>& v) {
  checkVectorSearch<true, PropagateFast>(v);
  checkVectorSearch<false, PropagateFast>(v);
  checkVectorSearch<true, PropagateNaN>(v);
  checkVectorSearch<false, PropagateNaN>(v);
  checkVectorSearch<true, PropagateNumbers>(v);
  checkVectorSearch<false, PropagateNumbers>(v);
}

template <typename Scalar, std::enable_if_t<NumTraits<Scalar>::IsInteger, bool> = true>
void vectorSearchNaN(Index) {}

template <typename Scalar, std::enable_if_t<!NumTraits<Scalar>::IsInteger, bool> = true>
void vectorSearchNaN(Index size) {
#if !defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  const Scalar nan = NumTraits<Scalar>::quiet_NaN();
  for (Index k = 0; k < size; ++k) {
    VectorType one_nan = VectorType::Random(size);
    one_nan(k) = nan;
    VectorType one_number = VectorType::Constant(size, nan);
    one_number(k) = internal::random<Scalar>();
    for (const VectorType& v : {one_nan, one_number}) {
      checkVectorSearch<true, PropagateNaN>(v);
      checkVectorSearch<false, PropagateNaN>(v);
      checkVectorSearch<true, PropagateNumbers>(v);
      checkVectorSearch<false, PropagateNumbers>(v);
    }
  }
#else
  EIGEN_UNUSED_VARIABLE(size);
#endif
}

template <typename Scalar>
void vectorSearch() {
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  const Index max_size = 5 * internal::packet_traits<Scalar>::size + 3;
  for (Index size = 1; size <= max_size; ++size) {
    for (Index k = 0; k < size; ++k) {
      // The first of two equal extrema wins, in every position.
      VectorType v = VectorType::Constant(size + 1, Scalar(1));
      Index tie = internal::random<Index>(k, size - 1);
      v(k) = v(tie) = Scalar(2);
      checkVectorSearches(v.head(size));
      v(k) = v(tie) = Scalar(0);
      checkVectorSearches(v.head(size));
      // Not aligned, and the coefficient before the vector is the best.
      v = VectorType::Random(size + 1);
      v(0) = NumTraits<Scalar>::highest();
      checkVectorSearches(v.tail(size));
    }
    vectorSearchNaN<Scalar>(size);
  }
}

// The position and value of the largest score must be those of a loop over the coefficients,
// also where the search first compares the squares of complex moduli.
template <typename Scoring, typename Derived>
void checkPivotSearch(const DenseBase<Derived>& xpr) {
  using RealScalar = typename NumTraits<typename Derived::Scalar>::Real;
  const Derived& m = xpr.derived();
  Scoring scoring;
  RealScalar largest = scoring(m.coeff(0, 0));
  Index row = 0, col = 0;
  for (Index outer = 0; outer < m.outerSize(); ++outer) {
    for (Index inner = 0; inner < m.innerSize(); ++inner) {
      Index i = Derived::IsRowMajor ? outer : inner;
      Index j = Derived::IsRowMajor ? inner : outer;
      RealScalar score = scoring(m.coeff(i, j));
      if (score > largest) {
        largest = score;
        row = i;
        col = j;
      }
    }
  }
  Index found_row = -1, found_col = -1;
  VERIFY_IS_EQUAL(m.unaryExpr(scoring).maxCoeff(&found_row, &found_col), largest);
  VERIFY_IS_EQUAL(found_row, row);
  VERIFY_IS_EQUAL(found_col, col);
}

template <typename Scalar, int Options>
void pivotSearch() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic, Options>;
  using Limits = std::numeric_limits<RealScalar>;
  const RealScalar smallest = (Limits::min)(), highest = (Limits::max)();
  const RealScalar scales[] = {RealScalar(1),
                               smallest,
                               smallest * RealScalar(8),
                               smallest / RealScalar(8),
                               highest,
                               highest / RealScalar(8),
                               numext::sqrt(smallest),
                               numext::sqrt(highest)};
  const Index max_size = 5 * internal::packet_traits<RealScalar>::size + 3;
  const bool flushes_subnormals = packet_path_flushes_subnormals<RealScalar>();
  for (RealScalar scale : scales) {
    // The packets of real scalars then compare subnormals as zeros.
    if (!NumTraits<Scalar>::IsComplex && flushes_subnormals && scale <= smallest * RealScalar(8)) continue;
    for (int kind = 0; kind < 6; ++kind) {
      Index rows = internal::random<Index>(1, max_size), cols = internal::random<Index>(1, max_size);
      MatrixType m = MatrixType::Random(rows + 1, cols + 1);
      for (Index k = 0; k < m.size(); ++k) {
        Scalar& x = m.data()[k];
        if (kind == 1) x = Scalar(numext::round(RealScalar(2) * numext::real(x)));  // ties
        if (kind == 2 && !numext::is_exactly_zero(x)) x /= numext::abs(x);          // equal moduli
        if (kind == 3) x *= RealScalar(k + 1) / RealScalar(m.size());               // growing
        if (kind == 5) {
          // Almost equal moduli
          if (!numext::is_exactly_zero(x)) x /= numext::abs(x);
          x *= RealScalar(1) + RealScalar(internal::random<int>(-3, 3)) * NumTraits<RealScalar>::epsilon();
        }
        if (kind == 4 && internal::random<int>(0, 3) != 0) x = Scalar(0);  // sparse
      }
      m *= scale;
      checkPivotSearch<internal::scalar_score_coeff_op<Scalar>>(m);
      checkPivotSearch<internal::scalar_partial_pivot_score_op<Scalar>>(m);
      checkPivotSearch<internal::scalar_score_coeff_op<Scalar>>(m.block(1, 1, rows, cols));
      checkPivotSearch<internal::scalar_partial_pivot_score_op<Scalar>>(m.block(1, 1, rows, cols));
      checkPivotSearch<internal::scalar_partial_pivot_score_op<Scalar>>(m.col(0));
    }
  }
}

// Without unaligned packets, the alignment decides which expressions have packets.
template <typename Xpr>
constexpr bool has_packet_access() {
  return EIGEN_UNALIGNED_VECTORIZE || bool(internal::evaluator<Xpr>::Flags & PacketAccessBit);
}

// The results are those of the scalar loop, so check which searches use packets.
template <typename RealScalar>
void checkSquaredModulusSearchSelection() {
  using Scalar = std::complex<RealScalar>;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using Fixed = Matrix<Scalar, 32, 32>;
  using TwoRows = Matrix<Scalar, 2, 32, ColMajor>;
  using Score = internal::scalar_score_coeff_op<Scalar>;
  using PartialPivotScore = internal::scalar_partial_pivot_score_op<Scalar>;
  constexpr bool has_packets =
      internal::packet_traits<Scalar>::Vectorizable && internal::packet_traits<RealScalar>::HasCmp;
  constexpr int packet_size = internal::packet_traits<Scalar>::size;
  STATIC_CHECK((internal::use_squared_modulus_search<Score, MatrixType>::value ==
                (has_packets && has_packet_access<MatrixType>())));
  STATIC_CHECK((internal::use_squared_modulus_search<Score, Block<MatrixType>>::value ==
                (has_packets && has_packet_access<Block<MatrixType>>())));
  STATIC_CHECK(
      (internal::use_squared_modulus_search<Score, Fixed>::value == (has_packets && has_packet_access<Fixed>())));
  STATIC_CHECK((!internal::use_squared_modulus_search<Score, Matrix<Scalar, 3, 5>>::value));
  STATIC_CHECK((internal::use_squared_modulus_search<Score, TwoRows>::value ==
                (has_packets && packet_size <= 2 && has_packet_access<TwoRows>())));
  STATIC_CHECK((!internal::use_squared_modulus_search<Score, Matrix<Scalar, Dynamic, 1>>::value));
  STATIC_CHECK((!internal::use_squared_modulus_search<PartialPivotScore, Block<MatrixType>>::value));
}

// The search with packets must also accept an ordinary matrix at run time.
template <typename MatrixType>
void checkSquaredModulusSearchRuns(std::true_type) {
  using RealScalar = typename MatrixType::RealScalar;
  using Xpr = CwiseUnaryOp<internal::scalar_score_coeff_op<typename MatrixType::Scalar>, const MatrixType>;
  using MaxFunctor = internal::max_coeff_functor<RealScalar, PropagateFast>;
  const MatrixType m = MatrixType::Random(32, 32);
  MaxFunctor functor;
  RealScalar result = numext::abs(m(0, 0));
  Index outer = 0, inner = 0;
  VERIFY((internal::find_coeff_impl<Xpr, MaxFunctor>::runPackets(Xpr(m), functor, result, outer, inner)));
  VERIFY_IS_EQUAL(result, m.cwiseAbs().maxCoeff());
}
template <typename MatrixType>
void checkSquaredModulusSearchRuns(std::false_type) {}

// Almost equal moduli in every pair of positions, also if their squares are near the limits of the range.
template <typename RealScalar>
void squaredModulusSearchTies() {
  using Scalar = std::complex<RealScalar>;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using Limits = std::numeric_limits<RealScalar>;
  const RealScalar eps = NumTraits<RealScalar>::epsilon();
  const RealScalar low = numext::sqrt((Limits::min)() / eps), high = numext::sqrt((Limits::max)() / RealScalar(2));
  const Index rows = 2 * internal::packet_traits<Scalar>::size + 1, cols = 6;
  // With the second scale, the squares are subnormal and too inexact to compare.
  for (RealScalar scale : {RealScalar(1), RealScalar(4.0625) * numext::sqrt(Limits::denorm_min()),
                           RealScalar(8) * numext::sqrt((Limits::min)()), low, RealScalar(2) * low, RealScalar(4) * low,
                           high / RealScalar(2), high}) {
    for (Index first = 0; first < rows * cols; ++first) {
      for (Index second = first + 1; second < rows * cols; ++second) {
        MatrixType m = MatrixType::Constant(rows + 1, cols + 1, Scalar(scale / RealScalar(2)));
        for (Index k : {first, second}) {
          Scalar x = internal::random<Scalar>() + Scalar(2);
          RealScalar modulus = scale * (RealScalar(1) + RealScalar(internal::random<int>(-2, 2)) * eps);
          m(1 + k % rows, 1 + k / rows) = x / numext::abs(x) * modulus;
        }
        checkPivotSearch<internal::scalar_score_coeff_op<Scalar>>(m.block(1, 1, rows, cols));
      }
    }
  }
}

// Coefficients that packets treat differently from scalars.
template <typename RealScalar>
void complexPivotSearchSpecialValues() {
  using Scalar = std::complex<RealScalar>;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const RealScalar smallest = (std::numeric_limits<RealScalar>::min)();
  // Components that packets can flush to zero
  for (RealScalar scale : {RealScalar(1), RealScalar(1000)}) {
    MatrixType m = MatrixType::Zero(8, 8);
    m(0, 0) = Scalar(scale * smallest, 0);
    m(5, 3) = Scalar(scale * smallest, smallest * RealScalar(0.875));
    checkPivotSearch<internal::scalar_score_coeff_op<Scalar>>(m);
    checkPivotSearch<internal::scalar_partial_pivot_score_op<Scalar>>(m);
    // |x| > smallest, but both components are subnormal.
    m(0, 0) = Scalar(smallest, 0);
    m(5, 3) = Scalar(smallest * RealScalar(0.875), smallest * RealScalar(0.875));
    checkPivotSearch<internal::scalar_score_coeff_op<Scalar>>(m);
  }
  // The best coefficient is the largest only with its subnormal imaginary part.
  MatrixType n = MatrixType::Zero(8, 8);
  n(0, 0) = Scalar(RealScalar(64) * smallest, 0);
  n(5, 3) = Scalar(RealScalar(64) * smallest * (RealScalar(1) - numext::ldexp(RealScalar(1), -14)),
                   smallest * RealScalar(0.875));
  checkPivotSearch<internal::scalar_score_coeff_op<Scalar>>(n);
#if !defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__
  MatrixType m = MatrixType::Constant(8, 8, Scalar(RealScalar(0.5)));
  m(0, 0) = Scalar(1);
  m(5, 3) = Scalar(0, NumTraits<RealScalar>::infinity());
  checkPivotSearch<internal::scalar_score_coeff_op<Scalar>>(m);
  checkPivotSearch<internal::scalar_partial_pivot_score_op<Scalar>>(m);
#endif
}

template <bool Max, int NaNPropagation, typename Derived>
void checkBlockSearch(const DenseBase<Derived>& xpr) {
  using Scalar = typename Derived::Scalar;
  const Derived& m = xpr.derived();
  auto better = [](const Scalar& incumbent, const Scalar& candidate) {
    bool incumbent_nan = (numext::isnan)(incumbent), candidate_nan = (numext::isnan)(candidate);
    if (incumbent_nan || candidate_nan)
      return NaNPropagation == PropagateNaN ? candidate_nan && !incumbent_nan : incumbent_nan && !candidate_nan;
    return Max ? candidate > incumbent : candidate < incumbent;
  };
  Scalar best = m.coeff(0, 0);
  Index row = 0, col = 0;
  for (Index outer = 0; outer < m.outerSize(); ++outer) {
    for (Index inner = 0; inner < m.innerSize(); ++inner) {
      Index i = Derived::IsRowMajor ? outer : inner;
      Index j = Derived::IsRowMajor ? inner : outer;
      if (better(best, m.coeff(i, j))) {
        best = m.coeff(i, j);
        row = i;
        col = j;
      }
    }
  }
  Index found_row = -1, found_col = -1;
  Scalar found = Max ? m.template maxCoeff<NaNPropagation>(&found_row, &found_col)
                     : m.template minCoeff<NaNPropagation>(&found_row, &found_col);
  VERIFY_IS_EQUAL(found_row, row);
  VERIFY_IS_EQUAL(found_col, col);
  VERIFY(numext::equal_strict(found, best) || ((numext::isnan)(found) && (numext::isnan)(best)));
}

template <int NaNPropagation, typename Derived>
void checkBlockSearches(const DenseBase<Derived>& m) {
  checkBlockSearch<true, NaNPropagation>(m);
  checkBlockSearch<false, NaNPropagation>(m);
}

template <typename MatrixType>
void blockSearchNaN(MatrixType& m, std::true_type) {
#if !defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__
  auto block = m.block(1, 1, m.rows() - 1, m.cols() - 1);
  for (int count : {1, 3}) {
    for (int k = 0; k < count; ++k)
      block(internal::random<Index>(0, block.rows() - 1), internal::random<Index>(0, block.cols() - 1)) =
          NumTraits<typename MatrixType::Scalar>::quiet_NaN();
    checkBlockSearches<PropagateNaN>(block);
    checkBlockSearches<PropagateNumbers>(block);
  }
  block(0, 0) = NumTraits<typename MatrixType::Scalar>::quiet_NaN();
  checkBlockSearches<PropagateNaN>(block);
  checkBlockSearches<PropagateNumbers>(block);
  block.setConstant(NumTraits<typename MatrixType::Scalar>::quiet_NaN());
  checkBlockSearches<PropagateNaN>(block);
  checkBlockSearches<PropagateNumbers>(block);
#else
  EIGEN_UNUSED_VARIABLE(m);
#endif
}
template <typename MatrixType>
void blockSearchNaN(MatrixType&, std::false_type) {}

// The result is undefined, but a NaN must not hide the best coefficient, wherever they are: a pivot search that returns
// 0 makes a matrix with a NaN look singular.
template <typename Scalar>
void blockSearchNaNAndBest() {
#if !defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const Index rows = 9 * internal::packet_traits<Scalar>::size + 1, cols = 2;
  MatrixType m = MatrixType::Zero(rows + 1, cols + 1);
  auto block = m.block(1, 1, rows, cols);
  for (Index nan = 0; nan < rows * cols; ++nan) {
    for (Index best = 0; best < rows * cols; ++best) {
      if (nan == best) continue;
      Scalar &nan_coeff = block(nan % rows, nan / rows), &best_coeff = block(best % rows, best / rows);
      Index row = -1, col = -1;
      nan_coeff = NumTraits<Scalar>::quiet_NaN();
      best_coeff = Scalar(10);
      Scalar found = block.maxCoeff(&row, &col);
      VERIFY((numext::isnan)(found) || found == Scalar(10));
      best_coeff = Scalar(-10);
      found = block.minCoeff(&row, &col);
      VERIFY((numext::isnan)(found) || found == Scalar(-10));
      nan_coeff = best_coeff = Scalar(0);
    }
  }
#endif
}

template <typename Impl, bool Vectorize = Impl::Vectorize>
struct unrolls_inner_loop : std::false_type {};
template <typename Impl>
struct unrolls_inner_loop<Impl, true> : internal::bool_constant<Impl::Loop::Unroll> {};

// Blocks are searched with packets, and the loop is unrolled only for cheap expressions.
template <typename Scalar>
void checkBlockSearchSelection() {
  using MaxFunctor = internal::max_coeff_functor<Scalar, PropagateFast>;
  using Traits = internal::packet_traits<Scalar>;
  using BlockType = Block<Matrix<Scalar, Dynamic, Dynamic>>;
  using Abs = CwiseUnaryOp<internal::scalar_abs_op<Scalar>, const BlockType>;
  using Exp = CwiseUnaryOp<internal::scalar_exp_op<Scalar>, const BlockType>;
  constexpr bool has_packets = Traits::Vectorizable && Traits::HasCmp && has_packet_access<BlockType>();
  constexpr bool has_abs = has_packets && Traits::HasAbs, has_exp = has_packets && Traits::HasExp;
  STATIC_CHECK((internal::find_coeff_impl<BlockType, MaxFunctor>::Vectorize == has_packets));
  STATIC_CHECK((internal::find_coeff_impl<Exp, MaxFunctor>::Vectorize == has_exp));
  STATIC_CHECK((unrolls_inner_loop<internal::find_coeff_impl<BlockType, MaxFunctor>>::value == has_packets));
  STATIC_CHECK((unrolls_inner_loop<internal::find_coeff_impl<Abs, MaxFunctor>>::value == has_abs));
  STATIC_CHECK((!unrolls_inner_loop<internal::find_coeff_impl<Exp, MaxFunctor>>::value));
}

// Blocks have no linear access. Their inner sizes are above and below four packets, with and without a remainder.
template <typename Scalar, int Options>
void blockSearch() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic, Options>;
  const Index packet_size = internal::packet_traits<Scalar>::size;
  for (Index packets : {1, 3, 4, 5, 8, 9, 15}) {
    for (Index remainder : {Index(0), packet_size / 2, packet_size - 1}) {
      Index inner = packets * packet_size + remainder, outer = internal::random<Index>(1, 9);
      Index rows = MatrixType::IsRowMajor ? outer : inner, cols = MatrixType::IsRowMajor ? inner : outer;
      MatrixType m = MatrixType::Random(rows + 1, cols + 1);
      auto block = m.block(1, 1, rows, cols);
      checkBlockSearches<PropagateFast>(block);
      checkBlockSearches<PropagateNaN>(block);
      checkBlockSearches<PropagateNumbers>(block);
      // Equal coefficients, of which the first one counts
      MatrixType ties = m.unaryExpr([](const Scalar& x) { return x > Scalar(0) ? Scalar(1) : Scalar(0); });
      checkBlockSearches<PropagateFast>(ties.block(1, 1, rows, cols));
      // The best coefficient after the packets
      MatrixType last = MatrixType::Constant(rows + 1, cols + 1, Scalar(1));
      last(rows, cols) = Scalar(2);
      last(MatrixType::IsRowMajor ? 1 : rows, MatrixType::IsRowMajor ? cols : 1) = Scalar(0);
      checkBlockSearches<PropagateFast>(last.block(1, 1, rows, cols));
      blockSearchNaN(m, internal::bool_constant<!NumTraits<Scalar>::IsInteger>());
    }
  }
}

// Packets that flush subnormals to zero find a largest coefficient that no scalar is equal to.
template <typename Scalar>
void blockSearchSubnormal() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const Scalar subnormal = (std::numeric_limits<Scalar>::min)() / Scalar(8);
  for (Index row = 0; row < 2 * internal::packet_traits<Scalar>::size; ++row) {
    MatrixType m = MatrixType::Constant(2 * internal::packet_traits<Scalar>::size + 1, 4, Scalar(-1));
    m(row + 1, 2) = subnormal;
    checkBlockSearch<true, PropagateFast>(m.block(1, 1, m.rows() - 1, 3));
    m = -m;
    checkBlockSearch<false, PropagateFast>(m.block(1, 1, m.rows() - 1, 3));
  }
}

// If packets find a subnormal equal to zero, the first one of them counts.
template <typename Scalar>
void blockSearchSubnormalAndZeros() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const Scalar subnormal = (std::numeric_limits<Scalar>::min)() / Scalar(8);
  MatrixType m = MatrixType::Zero(2 * internal::packet_traits<Scalar>::size + 1, 4);
  m(1, 1) = subnormal;
  checkBlockSearch<true, PropagateFast>(m.block(1, 1, m.rows() - 1, 3));
  m = -m;
  checkBlockSearch<false, PropagateFast>(m.block(1, 1, m.rows() - 1, 3));
}

// Packets and scalars can round exp differently. The value must still be the coefficient at the returned position, and
// the largest one up to that rounding.
template <typename Scalar>
void blockSearchInexact() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const Index packet_size = internal::packet_traits<Scalar>::size;
  for (int k = 0; k < 50; ++k) {
    Index rows = internal::random<Index>(packet_size, 20 * packet_size), cols = internal::random<Index>(1, 9);
    MatrixType m = MatrixType::Random(rows + 1, cols + 1);
    auto expr = m.block(1, 1, rows, cols).array().exp();
    Index row = -1, col = -1;
    Scalar found = expr.maxCoeff(&row, &col);
    VERIFY(row >= 0 && row < rows && col >= 0 && col < cols);
    VERIFY_IS_APPROX(found, numext::exp(m(row + 1, col + 1)));
    VERIFY_IS_APPROX(found, numext::exp(m.block(1, 1, rows, cols).maxCoeff()));
    found = expr.minCoeff(&row, &col);
    VERIFY(row >= 0 && row < rows && col >= 0 && col < cols);
    VERIFY_IS_APPROX(found, numext::exp(m(row + 1, col + 1)));
    VERIFY_IS_APPROX(found, numext::exp(m.block(1, 1, rows, cols).minCoeff()));
  }
}

// Packets return x, and scalars a larger value, as if they rounded up.
template <typename Scalar>
struct scalar_rounds_up_op {
  EIGEN_DEVICE_FUNC Scalar operator()(const Scalar& x) const { return x + Scalar(0.5); }
  template <typename Packet>
  EIGEN_DEVICE_FUNC Packet packetOp(const Packet& x) const {
    return x;
  }
};

namespace Eigen {
namespace internal {
template <typename Scalar>
struct functor_traits<scalar_rounds_up_op<Scalar>> {
  static constexpr int Cost = 1;
  static constexpr bool PacketAccess = packet_traits<Scalar>::Vectorizable;
};
}  // namespace internal
}  // namespace Eigen

// A coefficient that is larger than coefficient 0 in packets and in scalars is found, even if its packet value is less
// than the scalar value of coefficient 0.
template <typename Scalar>
void blockSearchRounding() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const Index packet_size = internal::packet_traits<Scalar>::size;
  for (Index rows : {packet_size, 3 * packet_size, 4 * packet_size, 9 * packet_size + packet_size / 2}) {
    for (Index col : {0, 2}) {
      for (Index row = col == 0 ? 1 : 0; row < rows; ++row) {
        MatrixType m = MatrixType::Constant(rows + 1, 4, Scalar(-1));
        m(1, 1) = Scalar(1);
        m(row + 1, col + 1) = Scalar(1.25);
        Index found_row = -1, found_col = -1;
        m.block(1, 1, rows, 3).unaryExpr(scalar_rounds_up_op<Scalar>()).maxCoeff(&found_row, &found_col);
        VERIFY_IS_EQUAL(found_row, row);
        VERIFY_IS_EQUAL(found_col, col);
      }
    }
  }
}

EIGEN_DECLARE_TEST(visitor) {
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(matrixVisitor(Matrix<float, 1, 1>()));
    CALL_SUBTEST_2(matrixVisitor(Matrix2f()));
    CALL_SUBTEST_3(matrixVisitor(Matrix4d()));
    CALL_SUBTEST_4(matrixVisitor(MatrixXd(8, 12)));
    CALL_SUBTEST_5(matrixVisitor(Matrix<double, Dynamic, Dynamic, RowMajor>(20, 20)));
    CALL_SUBTEST_6(matrixVisitor(MatrixXi(8, 12)));
  }
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_7(vectorVisitor(Vector4f()));
    CALL_SUBTEST_7(vectorVisitor(Matrix<int, 12, 1>()));
    CALL_SUBTEST_8(vectorVisitor(VectorXd(10)));
    CALL_SUBTEST_9(vectorVisitor(RowVectorXd(10)));
    CALL_SUBTEST_10(vectorVisitor(VectorXf(33)));
  }
  CALL_SUBTEST_11(checkOptimalTraversal());

  // Vectorization boundary sizes — deterministic, run once.
  CALL_SUBTEST_12(visitor_vec_boundary<float>());
  CALL_SUBTEST_12(visitor_vec_boundary<double>());
  CALL_SUBTEST_12(visitor_vec_boundary<int>());

  CALL_SUBTEST_13(checkLinearTraversal<ColMajor>());
  CALL_SUBTEST_13(checkLinearTraversal<RowMajor>());
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<bool, ColMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<bool, RowMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<float, ColMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<float, RowMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<double, RowMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<int, ColMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<int, RowMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<int64_t, RowMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<Eigen::half, ColMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<std::complex<float>, RowMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<int16_t, ColMajor>()));
  CALL_SUBTEST_14((checkBooleanVisitorTraversal<long double, RowMajor>()));
  CALL_SUBTEST_14(checkVisitorShortCircuit<ColMajor>());
  CALL_SUBTEST_14(checkVisitorShortCircuit<RowMajor>());
  CALL_SUBTEST_14((checkVisitorShortCircuit<ColMajor, true>()));
  CALL_SUBTEST_14((checkVisitorShortCircuit<RowMajor, true>()));
  CALL_SUBTEST_15(checkFindCoeffWithoutPacketCmp<ColMajor>());
  CALL_SUBTEST_15(checkFindCoeffWithoutPacketCmp<RowMajor>());
  CALL_SUBTEST_16(checkAnyRaisesNoInvalid<float>());
  CALL_SUBTEST_16(checkAnyRaisesNoInvalid<double>());
  CALL_SUBTEST_16(checkPartialPacketsRaiseNoInvalid<float>());
  CALL_SUBTEST_16(checkPartialPacketsRaiseNoInvalid<double>());
  CALL_SUBTEST_17(checkPartialPackets<float>());
  CALL_SUBTEST_17(checkPartialPackets<double>());
  CALL_SUBTEST_17(checkPartialPackets<int>());
  CALL_SUBTEST_17(checkPartialPackets<int64_t>());
  CALL_SUBTEST_17(checkPartialPackets<Eigen::half>());
  CALL_SUBTEST_17(checkPartialPackets<std::complex<float>>());
  CALL_SUBTEST_17(checkPartialPackets<std::complex<double>>());

  CALL_SUBTEST_18(vectorSearch<float>());
  CALL_SUBTEST_18(vectorSearch<double>());
  CALL_SUBTEST_18(vectorSearch<int>());
  CALL_SUBTEST_18(vectorSearch<int64_t>());
  CALL_SUBTEST_18(vectorSearch<Eigen::half>());
  CALL_SUBTEST_18(vectorSearch<Eigen::bfloat16>());
  CALL_SUBTEST_18(vectorSearch<long double>());  // no packets

  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_19((pivotSearch<float, ColMajor>()));
    CALL_SUBTEST_19((pivotSearch<double, RowMajor>()));
    CALL_SUBTEST_19((pivotSearch<std::complex<float>, ColMajor>()));
    CALL_SUBTEST_19((pivotSearch<std::complex<float>, RowMajor>()));
    CALL_SUBTEST_19((pivotSearch<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_19((pivotSearch<std::complex<double>, RowMajor>()));
  }
  CALL_SUBTEST_19(checkSquaredModulusSearchSelection<float>());
  CALL_SUBTEST_19(checkSquaredModulusSearchSelection<double>());
  CALL_SUBTEST_19(complexPivotSearchSpecialValues<float>());
  CALL_SUBTEST_19(complexPivotSearchSpecialValues<double>());
  CALL_SUBTEST_19(checkSquaredModulusSearchRuns<MatrixXcf>(
      internal::use_squared_modulus_search<internal::scalar_score_coeff_op<std::complex<float>>, MatrixXcf>()));
  CALL_SUBTEST_19(checkSquaredModulusSearchRuns<MatrixXcd>(
      internal::use_squared_modulus_search<internal::scalar_score_coeff_op<std::complex<double>>, MatrixXcd>()));
  CALL_SUBTEST_19(squaredModulusSearchTies<float>());
  CALL_SUBTEST_19(squaredModulusSearchTies<double>());
  CALL_SUBTEST_20(checkBlockSearchSelection<float>());
  CALL_SUBTEST_20(checkBlockSearchSelection<double>());
  CALL_SUBTEST_20(checkBlockSearchSelection<bool>());
  CALL_SUBTEST_20(blockSearchNaNAndBest<float>());
  CALL_SUBTEST_20(blockSearchNaNAndBest<double>());
  CALL_SUBTEST_20(blockSearchSubnormal<float>());
  CALL_SUBTEST_20(blockSearchSubnormal<double>());
  CALL_SUBTEST_20(blockSearchSubnormal<bfloat16>());
  CALL_SUBTEST_20(blockSearchSubnormalAndZeros<float>());
  CALL_SUBTEST_20(blockSearchSubnormalAndZeros<double>());
  CALL_SUBTEST_20(blockSearchRounding<float>());
  CALL_SUBTEST_20(blockSearchRounding<double>());
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_20((blockSearch<float, ColMajor>()));
    CALL_SUBTEST_20((blockSearch<double, RowMajor>()));
    CALL_SUBTEST_20((blockSearch<Eigen::half, ColMajor>()));
    CALL_SUBTEST_20((blockSearch<bfloat16, ColMajor>()));
    CALL_SUBTEST_20(blockSearchInexact<float>());
    CALL_SUBTEST_20(blockSearchInexact<double>());
    CALL_SUBTEST_21((blockSearch<bool, ColMajor>()));
    CALL_SUBTEST_21((blockSearch<int8_t, ColMajor>()));
    CALL_SUBTEST_21((blockSearch<uint8_t, ColMajor>()));
    CALL_SUBTEST_21((blockSearch<int16_t, ColMajor>()));
    CALL_SUBTEST_21((blockSearch<uint16_t, ColMajor>()));
    CALL_SUBTEST_21((blockSearch<int32_t, RowMajor>()));
    CALL_SUBTEST_21((blockSearch<uint32_t, ColMajor>()));
    CALL_SUBTEST_21((blockSearch<int64_t, ColMajor>()));
    CALL_SUBTEST_21((blockSearch<uint64_t, ColMajor>()));
  }
}
