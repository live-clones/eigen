// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include <Eigen/Geometry>
#include <vector>

template <typename MatrixType>
void replicate(const MatrixType& m) {
  /* this test covers the following files:
     Replicate.cpp
  */
  using Scalar = typename MatrixType::Scalar;
  using VectorType = Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>;
  using MatrixX = Matrix<Scalar, Dynamic, Dynamic>;
  using VectorX = Matrix<Scalar, Dynamic, 1>;

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType m1 = MatrixType::Random(rows, cols), m2 = MatrixType::Random(rows, cols);

  VectorType v1 = VectorType::Random(rows);

  MatrixX x1, x2;
  VectorX vx1;

  int f1 = internal::random<int>(1, 10), f2 = internal::random<int>(1, 10);

  x1.resize(rows * f1, cols * f2);
  for (int j = 0; j < f2; j++)
    for (int i = 0; i < f1; i++) x1.block(i * rows, j * cols, rows, cols) = m1;
  VERIFY_IS_APPROX(x1, m1.replicate(f1, f2));

  x2.resize(2 * rows, 3 * cols);
  x2 << m2, m2, m2, m2, m2, m2;
  VERIFY_IS_APPROX(x2, (m2.template replicate<2, 3>()));

  x2.resize(rows, 3 * cols);
  x2 << m2, m2, m2;
  VERIFY_IS_APPROX(x2, (m2.template replicate<1, 3>()));

  vx1.resize(3 * rows, cols);
  vx1 << m2, m2, m2;
  VERIFY_IS_APPROX(vx1 + vx1, vx1 + (m2.template replicate<3, 1>()));

  vx1 = m2 + (m2.colwise().replicate(1));

  if (m2.cols() == 1) VERIFY_IS_APPROX(m2.coeff(0), (m2.template replicate<3, 1>().coeff(m2.rows())));

  x2.resize(rows, f1);
  for (int j = 0; j < f1; ++j) x2.col(j) = v1;
  VERIFY_IS_APPROX(x2, v1.rowwise().replicate(f1));

  vx1.resize(rows * f2);
  for (int j = 0; j < f2; ++j) vx1.segment(j * rows, rows) = v1;
  VERIFY_IS_APPROX(vx1, v1.colwise().replicate(f2));
}

template <typename ExpressionType>
void vectorwise_replicate_indexers(ExpressionType& m) {
  using Scalar = typename ExpressionType::Scalar;
  Matrix<Scalar, Dynamic, Dynamic> vertical(3 * m.rows(), m.cols());
  Matrix<Scalar, Dynamic, Dynamic> horizontal(m.rows(), 3 * m.cols());
  for (Index j = 0; j < vertical.cols(); ++j)
    for (Index i = 0; i < vertical.rows(); ++i) vertical(i, j) = m(i % m.rows(), j);
  for (Index j = 0; j < horizontal.cols(); ++j)
    for (Index i = 0; i < horizontal.rows(); ++i) horizontal(i, j) = m(i, j % m.cols());

  VERIFY_IS_EQUAL(m.colwise().replicate(fix<3>).matrix(), vertical);
  VERIFY_IS_EQUAL(m.colwise().replicate(fix<3>(3)).matrix(), vertical);
  VERIFY_IS_EQUAL(m.colwise().replicate(fix<Dynamic>(2)).matrix(), vertical.topRows(2 * m.rows()));
  VERIFY_IS_EQUAL(m.colwise().replicate(3).matrix(), vertical);
  VERIFY_IS_EQUAL(m.colwise().replicate(Index(3)).matrix(), vertical);
  VERIFY_IS_EQUAL(m.colwise().replicate(fix<1>).matrix(), m.matrix());
  VERIFY_IS_EQUAL(m.colwise().replicate(fix<0>).rows(), 0);
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<3>).matrix(), horizontal);
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<3>(3)).matrix(), horizontal);
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<Dynamic>(2)).matrix(), horizontal.leftCols(2 * m.cols()));
  VERIFY_IS_EQUAL(m.rowwise().replicate(3).matrix(), horizontal);
  VERIFY_IS_EQUAL(m.rowwise().replicate(Index(3)).matrix(), horizontal);
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<1>).matrix(), m.matrix());
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<0>).cols(), 0);

  STATIC_CHECK((std::is_same<decltype(m.colwise().replicate(fix<3>)), const Replicate<ExpressionType, 3, 1>>::value));
  STATIC_CHECK(
      (std::is_same<decltype(m.colwise().replicate(fix<3>(3))), const Replicate<ExpressionType, 3, 1>>::value));
  STATIC_CHECK((std::is_same<decltype(m.colwise().replicate(fix<Dynamic>(2))),
                             const Replicate<ExpressionType, Dynamic, 1>>::value));
  STATIC_CHECK((std::is_same<decltype(m.colwise().replicate(3)), const Replicate<ExpressionType, Dynamic, 1>>::value));
  STATIC_CHECK(
      (std::is_same<decltype(m.colwise().replicate(Index(3))), const Replicate<ExpressionType, Dynamic, 1>>::value));
  STATIC_CHECK((std::is_same<decltype(m.rowwise().replicate(fix<3>)), const Replicate<ExpressionType, 1, 3>>::value));
  STATIC_CHECK(
      (std::is_same<decltype(m.rowwise().replicate(fix<3>(3))), const Replicate<ExpressionType, 1, 3>>::value));
  STATIC_CHECK((std::is_same<decltype(m.rowwise().replicate(fix<Dynamic>(2))),
                             const Replicate<ExpressionType, 1, Dynamic>>::value));
  STATIC_CHECK((std::is_same<decltype(m.rowwise().replicate(3)), const Replicate<ExpressionType, 1, Dynamic>>::value));
  STATIC_CHECK(
      (std::is_same<decltype(m.rowwise().replicate(Index(3))), const Replicate<ExpressionType, 1, Dynamic>>::value));
}

void vectorwise_replicate_flexible_indexers() {
  Matrix<int, 2, 3, ColMajor> m;
  m << 1, 2, 3, 4, 5, 6;
  vectorwise_replicate_indexers(m);
  const auto& const_m = m;
  vectorwise_replicate_indexers(const_m);
  Matrix<double, Dynamic, Dynamic, RowMajor> d = m.cast<double>();
  vectorwise_replicate_indexers(d);
  Array<float, 2, 3, RowMajor> a = m.cast<float>().array();
  vectorwise_replicate_indexers(a);
  auto block = m.block<2, 2>(0, 1);
  vectorwise_replicate_indexers(block);
  const auto sum = m + m;
  vectorwise_replicate_indexers(sum);
}

void replicate_flexible_indexers() {
  using Mat = Matrix<int, 2, 2>;
  Mat m;
  m << 1, 2, 3, 4;
  const Matrix<int, 4, 6> ref = m.replicate<2, 3>();

  VERIFY_IS_EQUAL(m.replicate(fix<2>, fix<3>), ref);
  VERIFY_IS_EQUAL(m.replicate(fix<2>, 3), ref);
  VERIFY_IS_EQUAL(m.replicate(fix<Dynamic>(2), fix<3>), ref);
  VERIFY_IS_EQUAL(m.replicate(fix<2>(2), fix<3>(3)), ref);
  VERIFY_IS_EQUAL(m.replicate(2, 3), ref);
  VERIFY_IS_EQUAL(m.replicate(Index(2), Index(3)), ref);
  STATIC_CHECK((std::is_same<std::decay_t<decltype(m.replicate(fix<2>, 3))>, Replicate<Mat, 2, Dynamic>>::value));
  STATIC_CHECK(
      (std::is_same<std::decay_t<decltype(m.replicate(fix<Dynamic>(2), fix<3>))>, Replicate<Mat, Dynamic, 3>>::value));
  STATIC_CHECK((std::is_same<std::decay_t<decltype(m.replicate(2, 3))>, Replicate<Mat, Dynamic, Dynamic>>::value));
  STATIC_CHECK(
      (std::is_same<std::decay_t<decltype(m.replicate(Index(2), Index(3)))>, Replicate<Mat, Dynamic, Dynamic>>::value));
}

template <typename ArgType, int RowFactor, int ColFactor>
constexpr int replicate_packet_access() {
  return int(internal::evaluator<Replicate<ArgType, RowFactor, ColFactor>>::Flags) & PacketAccessBit;
}

// Replicate preserves the argument's packet and alignment flags when the inner direction is not replicated. When it is,
// packets are unaligned, and there are none unless the inner size is a run-time value.
template <typename Scalar>
void check_replicate_evaluator_flags() {
  // Storage orders are pinned so the checks keep their meaning under EIGEN_DEFAULT_TO_ROW_MAJOR.
  using Mat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using RowMat = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RowVec = Matrix<Scalar, 1, Dynamic>;
  using StridedMat = Map<Mat, Unaligned, InnerStride<2>>;
  enum { BasePacket = int(internal::evaluator<Mat>::Flags) & PacketAccessBit };
  constexpr int PacketSize = internal::packet_traits<Scalar>::size;

  // Inner direction not replicated: packets serve from a single copy of the argument. The first
  // two are the shapes colwise (col-major) and rowwise (row-major) operations expand to.
  STATIC_CHECK((replicate_packet_access<Vec, 1, Dynamic>() == BasePacket));
  STATIC_CHECK((replicate_packet_access<RowVec, Dynamic, 1>() == BasePacket));
  STATIC_CHECK((replicate_packet_access<Mat, 1, 3>() == BasePacket));
  STATIC_CHECK((replicate_packet_access<RowMat, 3, 1>() == BasePacket));
  STATIC_CHECK(int(internal::evaluator<Replicate<Vec, 1, Dynamic> >::Alignment) ==
               int(internal::evaluator<Vec>::Alignment));

  // Inner direction of a run-time size replicated: packets are slices of the argument or wrap around.
  STATIC_CHECK((replicate_packet_access<Mat, 3, 1>() == BasePacket));
  STATIC_CHECK((replicate_packet_access<RowMat, 1, 3>() == BasePacket));
  STATIC_CHECK((replicate_packet_access<Vec, Dynamic, 1>() == BasePacket));
  STATIC_CHECK((replicate_packet_access<Mat, Dynamic, Dynamic>() == BasePacket));
  STATIC_CHECK(int(internal::evaluator<Replicate<Mat, 3, 1>>::Alignment) == int(Unaligned));
  STATIC_CHECK(int(internal::evaluator<Replicate<Vec, Dynamic, 1>>::Alignment) == int(Unaligned));
  STATIC_CHECK(int(internal::evaluator<Replicate<Mat, Dynamic, Dynamic>>::Alignment) == int(Unaligned));

  // No packets from an argument without packets, whether its layout or its scalar type is the reason.
  STATIC_CHECK((replicate_packet_access<StridedMat, 3, 1>() == 0));
  STATIC_CHECK((replicate_packet_access<Matrix<long double, Dynamic, 1>, Dynamic, 1>() == 0));
  STATIC_CHECK((replicate_packet_access<Matrix<long double, 1, 1>, 17, 1>() == 0));

  // An inner direction of a compile-time size stays scalar, also if the size is a multiple of the packet size.
  STATIC_CHECK((replicate_packet_access<Matrix<Scalar, 1, 1>, 17, 1>() == 0));
  STATIC_CHECK((replicate_packet_access<Matrix<Scalar, 3, 1>, 4, 1>() == 0));
  STATIC_CHECK((replicate_packet_access<Matrix<Scalar, PacketSize, 1>, 4, 1>() == 0));
  STATIC_CHECK((replicate_packet_access<Matrix<Scalar, 2 * PacketSize, 1>, Dynamic, 1>() == 0));
  STATIC_CHECK((replicate_packet_access<Matrix<Scalar, 2 * PacketSize, Dynamic, ColMajor>, 4, 1>() == 0));
  STATIC_CHECK((replicate_packet_access<Matrix<Scalar, Dynamic, 2 * PacketSize, RowMajor>, 1, 4>() == 0));
}

// Exercise the (possibly vectorized) broadcast kernels with sizes that have partial-packet tails.
template <typename Scalar>
void replicate_broadcasts(Index rows, Index cols) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RowVec = Matrix<Scalar, 1, Dynamic>;

  Mat m = Mat::Random(rows, cols);
  Vec v = Vec::Random(rows);
  RowVec rv = RowVec::Random(cols);

  Mat c = m;
  c.colwise() += v;
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(c(i, j), Scalar(m(i, j) + v(i)));

  Mat r = m;
  r.rowwise() += rv;
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(r(i, j), Scalar(m(i, j) + rv(j)));

  Mat h = m.template replicate<1, 3>();
  for (Index j = 0; j < 3 * cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(h(i, j), m(i, j % cols));

  Mat ver = m.template replicate<3, 1>();
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < 3 * rows; ++i) VERIFY_IS_EQUAL(ver(i, j), m(i % rows, j));

  // A replicate nested inside a larger coefficient-wise expression.
  Mat sum = m + v.rowwise().replicate(cols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(sum(i, j), Scalar(m(i, j) + v(i)));
}

// Compares every packet and every packet segment inside [0, size) with ref. A segment may have a negative base index if
// its first coefficient is inside: a reversed expression asks for those.
template <typename Packet, typename Scalar, typename LoadPacket, typename LoadSegment>
void check_packets(const Scalar* ref, Index size, const LoadPacket& load, const LoadSegment& load_segment) {
  constexpr Index PacketSize = internal::unpacket_traits<Packet>::size;
  Scalar lanes[static_cast<std::size_t>(PacketSize)];
  for (Index base = 1 - PacketSize; base < size; ++base) {
    if (base >= 0 && base + PacketSize <= size) {
      internal::pstoreu(lanes, load(base));
      for (Index k = 0; k < PacketSize; ++k) VERIFY_IS_EQUAL(lanes[k], ref[base + k]);
    }
    for (Index begin = (std::max<Index>)(0, -base); begin < (std::min)(PacketSize, size - base); ++begin) {
      for (Index end = begin + 1; end <= (std::min)(PacketSize, size - base); ++end) {
        internal::pstoreu(lanes, load_segment(base, begin, end - begin));
        for (Index k = begin; k < end; ++k) VERIFY_IS_EQUAL(lanes[k], ref[base + k]);
      }
    }
  }
}

// Calls the evaluator directly, because the assignment loops use packet segments only where has_packet_segment is true.
template <typename Scalar>
void replicate_inner_axis_packets() {
  using Packet = typename internal::packet_traits<Scalar>::type;
  constexpr Index PacketSize = internal::packet_traits<Scalar>::size;
  constexpr Index Outer = 2;
  for (Index inner : {Index(1), Index(2), Index(3), PacketSize, PacketSize + 1, 2 * PacketSize + 1}) {
    const Index factor = 2 + 2 * PacketSize / inner;
    const Index size = factor * inner;

    const Array<Scalar, Dynamic, Outer, ColMajor> cm = Array<Scalar, Dynamic, Outer, ColMajor>::Random(inner, Outer);
    const Array<Scalar, Outer, Dynamic, RowMajor> rm = cm.transpose();
    Array<Scalar, Dynamic, Outer, ColMajor> ref(size, Outer);
    for (Index j = 0; j < Outer; ++j)
      for (Index i = 0; i < size; ++i) ref(i, j) = cm(i % inner, j);

    const auto cm_xpr = cm.replicate(factor, 1);
    const auto rm_xpr = rm.replicate(1, factor);
    const internal::evaluator<std::decay_t<decltype(cm_xpr)>> cm_eval(cm_xpr);
    const internal::evaluator<std::decay_t<decltype(rm_xpr)>> rm_eval(rm_xpr);
    for (Index j = 0; j < Outer; ++j) {
      check_packets<Packet>(
          ref.col(j).data(), size, [&](Index i) { return cm_eval.template packet<Unaligned, Packet>(i, j); },
          [&](Index i, Index begin, Index count) {
            return cm_eval.template packetSegment<Unaligned, Packet>(i, j, begin, count);
          });
      check_packets<Packet>(
          ref.col(j).data(), size, [&](Index i) { return rm_eval.template packet<Unaligned, Packet>(j, i); },
          [&](Index i, Index begin, Index count) {
            return rm_eval.template packetSegment<Unaligned, Packet>(j, i, begin, count);
          });
    }

    const Array<Scalar, Dynamic, 1> vec = cm.col(0);
    const auto vec_xpr = vec.colwise().replicate(factor);
    const internal::evaluator<std::decay_t<decltype(vec_xpr)>> vec_eval(vec_xpr);
    check_packets<Packet>(
        ref.data(), size, [&](Index i) { return vec_eval.template packet<Unaligned, Packet>(i); },
        [&](Index i, Index begin, Index count) {
          return vec_eval.template packetSegment<Unaligned, Packet>(i, begin, count);
        });
  }
}

template <typename Scalar>
void replicate_signed_zero_nan() {
  Array<Scalar, Dynamic, 1> vals(3);
  vals << Scalar(-0.0), Scalar(0.0), std::numeric_limits<Scalar>::quiet_NaN();
  Array<Scalar, Dynamic, 1> rep = vals.replicate(11, 1);
  for (Index i = 0; i < rep.size(); i += 3) {
    VERIFY_IS_EQUAL(rep(i), Scalar(0));
    VERIFY((numext::signbit)(rep(i)) != Scalar(0));
    VERIFY_IS_EQUAL(rep(i + 1), Scalar(0));
    VERIFY((numext::signbit)(rep(i + 1)) == Scalar(0));
    VERIFY((numext::isnan)(rep(i + 2)));
  }
}

template <typename Replicated, typename Arg>
void verify_replicated(const Replicated& rep, const Arg& arg) {
  for (Index j = 0; j < rep.cols(); ++j)
    for (Index i = 0; i < rep.rows(); ++i) VERIFY_IS_EQUAL(rep(i, j), arg(i % arg.rows(), j % arg.cols()));
}

template <typename Dst, typename Arg, int RowFactor, int ColFactor>
constexpr bool assigns_copy_by_copy() {
  using Scalar = typename Arg::Scalar;
  return internal::assign_copy_by_copy<Dst, Replicate<Arg, RowFactor, ColFactor>,
                                       internal::assign_op<Scalar, Scalar>>::value;
}

template <typename Scalar>
void check_replicate_assignment_selection() {
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RowVec = Matrix<Scalar, 1, Dynamic>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec3 = Matrix<Scalar, 3, 1>;

  STATIC_CHECK((assigns_copy_by_copy<Vec, Vec3, Dynamic, Dynamic>()));
  STATIC_CHECK((assigns_copy_by_copy<Vec, Vec3, Dynamic, 1>()));
  STATIC_CHECK((assigns_copy_by_copy<RowVec, Matrix<Scalar, 1, 3>, 1, Dynamic>()));
  STATIC_CHECK((assigns_copy_by_copy<Block<Vec, Dynamic, 1>, Vec3, Dynamic, 1>()));
  STATIC_CHECK((assigns_copy_by_copy<Matrix<Scalar, 3 * EIGEN_UNROLLING_LIMIT, 1>, Vec3, EIGEN_UNROLLING_LIMIT, 1>()));

  // An unrolled assignment, copies of one or two coefficients, a run-time size, a matrix on either side, and
  // destinations without direct access.
  using StdIndexed = decltype(std::declval<Vec&>()(std::declval<const std::vector<int>&>()));
  using EigenIndexed = decltype(std::declval<Vec&>()(std::declval<const VectorXi&>()));
  STATIC_CHECK((!assigns_copy_by_copy<Matrix<Scalar, 6, 1>, Vec3, 2, 1>()));
  STATIC_CHECK((!assigns_copy_by_copy<Vec, Matrix<Scalar, 1, 1>, Dynamic, 1>()));
  STATIC_CHECK((!assigns_copy_by_copy<Vec, Matrix<Scalar, 2, 1>, Dynamic, 1>()));
  STATIC_CHECK((!assigns_copy_by_copy<Vec, Vec, Dynamic, 1>()));
  STATIC_CHECK((!assigns_copy_by_copy<Mat, Vec3, Dynamic, Dynamic>()));
  STATIC_CHECK((!assigns_copy_by_copy<Mat, Matrix<Scalar, 3, Dynamic>, Dynamic, 1>()));
  STATIC_CHECK((!assigns_copy_by_copy<StdIndexed, Vec3, Dynamic, 1>()));
  STATIC_CHECK((!assigns_copy_by_copy<EigenIndexed, Vec3, Dynamic, 1>()));
  STATIC_CHECK((!assigns_copy_by_copy<Reverse<Vec, BothDirections>, Vec3, Dynamic, 1>()));
}

// Verifies copy-by-copy assignment evaluates non-direct-access tiles once and preserves non-direct-access destinations.
template <typename Scalar>
void replicate_fixed_vector_expressions() {
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RowVec = Matrix<Scalar, 1, Dynamic>;
  using Vec3 = Matrix<Scalar, 3, 1>;
  using RowVec3 = Matrix<Scalar, 1, 3>;
  using HomVec = std::decay_t<decltype(Vec3::Random().homogeneous())>;
  STATIC_CHECK((assigns_copy_by_copy<Vec, HomVec, Dynamic, 1>()));

  const Vec col = Vec3::Random().homogeneous().replicate(4, 1);
  verify_replicated(col, col.template head<4>());
  const RowVec row = RowVec3::Random().homogeneous().replicate(1, 4);
  verify_replicated(row, row.template head<4>());
  Vec added = Vec::Zero(16);
  added += Vec3::Random().homogeneous().replicate(4, 1);
  verify_replicated(added, added.template head<4>());
  const Vec nested = Vec3::Random().template replicate<2, 1>().replicate(4, 1);
  verify_replicated(nested, nested.template head<6>());
  const Vec rev_hom = Vec3::Random().homogeneous().reverse().replicate(4, 1);
  verify_replicated(rev_hom, rev_hom.template head<4>());

  Index reads = 0;
  const Matrix<Scalar, 3, 3> m = Matrix<Scalar, 3, 3>::Random();
  const Vec3 v = Vec3::Random();
  const Vec prod = (m.unaryExpr([&](Scalar s) {
                     ++reads;
                     return s;
                   }) *
                    v)
                       .homogeneous()
                       .replicate(16, 1);
  VERIFY_IS_EQUAL(reads, Index(9));
  verify_replicated(prod, prod.template head<4>());

  // Homogeneous evaluates into a temporary before writing, matching the ordinary assignment loop when aliasing dst.
  Vec aliased = Vec::LinSpaced(8, Scalar(0), Scalar(7));
  aliased = aliased.template segment<3>(1).homogeneous().replicate(2, 1);
  Matrix<Scalar, 4, 1> expected;
  expected << Scalar(1), Scalar(2), Scalar(3), Scalar(1);
  verify_replicated(aliased, expected);

  const Vec3 tile(Scalar(1), Scalar(2), Scalar(3));
  const std::vector<int> idx{11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
  Vec indexed = Vec::Zero(12);
  indexed(idx) = tile.replicate(4, 1);
  for (int i = 0; i < 12; ++i) VERIFY_IS_EQUAL(indexed(11 - i), tile(i % 3));
  Vec strided = Vec::Zero(24);
  strided(seq(0, 22, fix<2>)) = tile.replicate(4, 1);
  for (int i = 0; i < 12; ++i) VERIFY_IS_EQUAL(strided(2 * i), tile(i % 3));
  Vec rev_seq = Vec::Zero(12);
  rev_seq(seq(11, 0, -1)) = tile.replicate(4, 1);
  for (int i = 0; i < 12; ++i) VERIFY_IS_EQUAL(rev_seq(11 - i), tile(i % 3));
  Vec reversed = Vec::Zero(12);
  reversed.reverse() = tile.replicate(4, 1);
  for (int i = 0; i < 12; ++i) VERIFY_IS_EQUAL(reversed(11 - i), tile(i % 3));
}

// A tile without direct access can be too large for a copy on the stack, while a tile with direct access needs none.
template <typename Scalar>
void replicate_large_fixed_vector() {
#if EIGEN_STACK_ALLOCATION_LIMIT
  constexpr int Size = int(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(Scalar)) + 1;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using Tile = Map<const Matrix<Scalar, Size, 1>>;
  STATIC_CHECK((assigns_copy_by_copy<Vec, Tile, Dynamic, 1>()));
  const Vec v = Vec::Random(Size);
  const Tile tile(v.data());
  const Vec copies = tile.replicate(2, 1);
  verify_replicated(copies, v);
  const Vec reversed = tile.reverse().replicate(2, 1);
  verify_replicated(reversed, v.reverse());
#endif
}

// Assigns copies of a vector of fixed size to vectors of run-time and of fixed size.
template <typename Scalar, int Size>
void replicate_fixed_vector() {
  using Tile = Array<Scalar, Size, 1>;
  using Vec = Array<Scalar, Dynamic, 1>;
  using RowVec = Array<Scalar, 1, Dynamic>;
  const Tile tile = Tile::Random();
  const Array<Scalar, 1, Size> row_tile = tile.transpose();

  for (Index factor : {0, 1, 2, 3, 5, 16}) {
    const Index size = Size * factor;
    Vec ref(size);
    for (Index i = 0; i < size; ++i) ref(i) = tile(i % Size);

    Vec dst;
    dst = tile.replicate(factor, 1);
    VERIFY_IS_CWISE_EQUAL(dst, ref);
    RowVec row_dst;
    row_dst = row_tile.replicate(1, factor);
    VERIFY_IS_CWISE_EQUAL(row_dst, ref.transpose());

    // Compound assignment, and an argument that is an expression.
    const Vec init = Vec::Random(size);
    dst = init;
    dst += tile.colwise().replicate(factor);
    VERIFY_IS_CWISE_EQUAL(dst, (init + ref).eval());
    dst = init;
    dst -= (tile + tile).replicate(factor, 1);
    VERIFY_IS_CWISE_EQUAL(dst, (init - (ref + ref)).eval());

    // A misaligned destination and one with an inner stride. Neither may be written outside.
    Vec padded = Vec::Zero(size + 2);
    padded.segment(1, size) = tile.replicate(factor, 1);
    VERIFY_IS_CWISE_EQUAL(padded.segment(1, size), ref);
    VERIFY(padded(0) == Scalar(0) && padded(size + 1) == Scalar(0));
    Array<Scalar, 2, Dynamic, ColMajor> strided = Array<Scalar, 2, Dynamic, ColMajor>::Zero(2, size);
    strided.row(1) = row_tile.replicate(1, factor);
    VERIFY_IS_CWISE_EQUAL(strided.row(1), ref.transpose());
    VERIFY((strided.row(0) == Scalar(0)).all());
  }

  verify_replicated(tile.template replicate<64, 1>().eval(), tile);
}

template <typename Scalar>
void replicate_inner_axis() {
  using ColArray = Array<Scalar, Dynamic, Dynamic, ColMajor>;
  using RowArray = Array<Scalar, Dynamic, Dynamic, RowMajor>;
  constexpr Index PacketSize = internal::packet_traits<Scalar>::size;
  for (Index inner : {Index(1), Index(2), Index(3), Index(7), Index(17)}) {
    const Index outer = 5;
    const Index factor = (std::max<Index>)(3, (2 * PacketSize + inner - 1) / inner);
    const Index size = inner * factor;

    const ColArray cm = ColArray::Random(inner, outer);
    verify_replicated(cm.template replicate<3, 1>().eval(), cm);
    // An unaligned destination of at least two packets.
    ColArray cm_padded = ColArray::Zero(size + 2, outer);
    cm_padded.block(1, 0, size, outer) = cm.replicate(factor, 1);
    verify_replicated(cm_padded.block(1, 0, size, outer), cm);
    VERIFY((cm_padded.row(0) == Scalar(0)).all() && (cm_padded.row(size + 1) == Scalar(0)).all());

    const RowArray rm = RowArray::Random(outer, inner);
    verify_replicated(rm.template replicate<1, 3>().eval(), rm);
    RowArray rm_padded = RowArray::Zero(outer, size + 2);
    rm_padded.block(0, 1, outer, size) = rm.replicate(1, factor);
    verify_replicated(rm_padded.block(0, 1, outer, size), rm);
    VERIFY((rm_padded.col(0) == Scalar(0)).all() && (rm_padded.col(size + 1) == Scalar(0)).all());

    const Array<Scalar, Dynamic, 1> col = Array<Scalar, Dynamic, 1>::Random(inner);
    verify_replicated(col.colwise().replicate(factor).eval(), col);
    const Array<Scalar, 1, Dynamic> row = Array<Scalar, 1, Dynamic>::Random(inner);
    verify_replicated(row.rowwise().replicate(factor).eval(), row);
  }

  // A unit inner size, known at run time or at compile time.
  {
    Array<Scalar, Dynamic, 8, ColMajor> iv = Array<Scalar, Dynamic, 8, ColMajor>::Random(1, 8);
    Array<Scalar, 19, 8, ColMajor> fv = Array<Scalar, 19, 8, ColMajor>::Random();
    Array<Scalar, 19, 8, ColMajor> out = fv * iv.template replicate<19, 1>();
    for (Index j = 0; j < 8; ++j)
      for (Index i = 0; i < 19; ++i) VERIFY_IS_APPROX(out(i, j), Scalar(fv(i, j) * iv(0, j)));

    const Array<Scalar, 1, 1> s11 = Array<Scalar, 1, 1>::Random();
    verify_replicated(s11.template replicate<17, 4>().eval(), s11);
    verify_replicated(s11.template replicate<17, 1>().eval(), s11);
    verify_replicated(s11.template replicate<1, 17>().eval(), s11);
  }

  // Arguments without packet access.
  {
    Matrix<Scalar, 1, 1> m11 = Matrix<Scalar, 1, 1>::Random();
    VERIFY_IS_APPROX((m11.diagonal().template replicate<17, 1>().sum()), Scalar(17) * m11(0, 0));
    VERIFY_IS_APPROX((m11.diagonal().template replicate<1, 17>().sum()), Scalar(17) * m11(0, 0));
    const auto id = Matrix<Scalar, 1, 1>::Identity();
    verify_replicated(id.template replicate<17, 1>().eval(), id);
  }

  // A reversed expression can ask for a packet segment with a negative base index.
  {
    Matrix<Scalar, 1, Dynamic, RowMajor> src = Matrix<Scalar, 1, Dynamic, RowMajor>::Random(1, 5);
    Matrix<Scalar, 1, Dynamic, RowMajor> rev = src.colwise().sum().template replicate<1, 3>().reverse();
    for (Index j = 0; j < 15; ++j) VERIFY_IS_EQUAL(rev(0, j), src(0, (14 - j) % 5));

    // The peeled head of a misaligned destination asks for the last lanes of a packet with a non-negative base index.
    Array<Scalar, Dynamic, 1> tile = Array<Scalar, Dynamic, 1>::Random(5);
    Array<Scalar, Dynamic, 1> dst = Array<Scalar, Dynamic, 1>::Zero(39);
    dst.segment(1, 37) = tile.colwise().replicate(8).head(37).reverse();
    for (Index i = 0; i < 37; ++i) VERIFY_IS_EQUAL(dst(i + 1), tile((36 - i) % 5));
  }

  // An empty argument, a zero factor, and an empty segment.
  {
    using Packet = typename internal::packet_traits<Scalar>::type;
    const ColArray empty_2d(0, 5);
    const auto xpr_2d = empty_2d.replicate(3, 1);
    VERIFY_IS_EQUAL(xpr_2d.eval().size(), Index(0));
    VERIFY_IS_EQUAL(ColArray::Zero(3, 5).replicate(0, 1).eval().size(), Index(0));
    const internal::evaluator<std::decay_t<decltype(xpr_2d)>> eval_2d(xpr_2d);
    VERIFY_IS_EQUAL(internal::pfirst(eval_2d.template packetSegment<Unaligned, Packet>(0, 0, 0, 0)), Scalar(0));

    const Array<Scalar, Dynamic, 1> empty_1d(0);
    const auto xpr_1d = empty_1d.colwise().replicate(3);
    const internal::evaluator<std::decay_t<decltype(xpr_1d)>> eval_1d(xpr_1d);
    VERIFY_IS_EQUAL(internal::pfirst(eval_1d.template packetSegment<Unaligned, Packet>(0, 0, 0)), Scalar(0));
  }
}

EIGEN_DECLARE_TEST(array_replicate) {
  CALL_SUBTEST_1(replicate_flexible_indexers());
  CALL_SUBTEST_1(vectorwise_replicate_flexible_indexers());
  CALL_SUBTEST_7(replicate_inner_axis_packets<float>());
  CALL_SUBTEST_7(replicate_inner_axis_packets<Eigen::half>());
  CALL_SUBTEST_7(replicate_signed_zero_nan<float>());
  CALL_SUBTEST_7(replicate_signed_zero_nan<Eigen::half>());
  CALL_SUBTEST_7(replicate_signed_zero_nan<Eigen::bfloat16>());
  CALL_SUBTEST_8(replicate_inner_axis_packets<double>());
  CALL_SUBTEST_8(replicate_inner_axis_packets<std::uint32_t>());
  CALL_SUBTEST_8(replicate_inner_axis_packets<std::complex<float>>());
  CALL_SUBTEST_8(replicate_signed_zero_nan<double>());
  CALL_SUBTEST_9(check_replicate_assignment_selection<float>());
  CALL_SUBTEST_9(check_replicate_assignment_selection<double>());
  CALL_SUBTEST_9(check_replicate_assignment_selection<std::complex<float>>());
  CALL_SUBTEST_9(replicate_fixed_vector_expressions<float>());
  CALL_SUBTEST_9(replicate_fixed_vector_expressions<double>());
  CALL_SUBTEST_9(replicate_large_fixed_vector<float>());
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(replicate(Matrix<float, 1, 1>()));
    CALL_SUBTEST_2(replicate(Vector2f()));
    CALL_SUBTEST_3(replicate(Vector3d()));
    CALL_SUBTEST_4(replicate(Vector4f()));
    CALL_SUBTEST_5(replicate(VectorXf(16)));
    CALL_SUBTEST_6(replicate(VectorXcd(10)));
    CALL_SUBTEST_7(check_replicate_evaluator_flags<float>());
    CALL_SUBTEST_7(replicate_broadcasts<float>(internal::random<Index>(1, 64), internal::random<Index>(1, 64)));
    CALL_SUBTEST_7(replicate_broadcasts<float>(17, 19));
    CALL_SUBTEST_7(replicate_inner_axis<float>());
    CALL_SUBTEST_7(replicate_inner_axis<Eigen::half>());
    CALL_SUBTEST_7(replicate_inner_axis<Eigen::bfloat16>());
    CALL_SUBTEST_8(check_replicate_evaluator_flags<double>());
    CALL_SUBTEST_8(replicate_broadcasts<double>(internal::random<Index>(1, 64), internal::random<Index>(1, 64)));
    CALL_SUBTEST_8(replicate_broadcasts<std::complex<float> >(9, 5));
    CALL_SUBTEST_8(replicate_inner_axis<double>());
    // Unsigned, because the sums and products of full-range random values overflow.
    CALL_SUBTEST_8(replicate_inner_axis<std::uint32_t>());
    CALL_SUBTEST_8(replicate_inner_axis<std::complex<float>>());
    CALL_SUBTEST_9((replicate_fixed_vector<float, 2>()));
    CALL_SUBTEST_9((replicate_fixed_vector<float, 3>()));
    CALL_SUBTEST_9((replicate_fixed_vector<float, 8>()));
    CALL_SUBTEST_9((replicate_fixed_vector<float, 17>()));
    CALL_SUBTEST_9((replicate_fixed_vector<double, 4>()));
    CALL_SUBTEST_9((replicate_fixed_vector<Eigen::half, 16>()));
    CALL_SUBTEST_9((replicate_fixed_vector<std::complex<float>, 3>()));
  }
}
