// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Records the largest heap-allocated dense object, in coefficients.
static long largest_temporary = 0;
inline void on_dense_storage(long size, int capacity) {
  if (capacity == -1 && size > largest_temporary) largest_temporary = size;
}
#define EIGEN_DENSE_STORAGE_CTOR_PLUGIN \
  { on_dense_storage(static_cast<long>(size), Size); }

#include "main.h"
#include "product_test_helpers.h"
#include "NonCommutativeScalar.h"

#include <Eigen/SparseCore>

// The coefficients that view<Mode> represents.
template <unsigned int Mode, typename MatrixType>
MatrixType dense_triangle(const MatrixType& a) {
  using Scalar = typename MatrixType::Scalar;
  MatrixType t = MatrixType::Zero(a.rows(), a.cols());
  for (Index j = 0; j < a.cols(); ++j)
    for (Index i = 0; i < a.rows(); ++i) {
      const bool strictlyInside = (Mode & Upper) ? i < j : i > j;
      if (i == j && (Mode & UnitDiag))
        t(i, j) = Scalar(1);
      else if (strictlyInside || (i == j && !(Mode & ZeroDiag)))
        t(i, j) = a(i, j);
    }
  return t;
}

// a and b agree outside the UpLo part.
template <unsigned int UpLo, typename A, typename B>
bool same_outside_triangle(const A& a, const B& b) {
  for (Index j = 0; j < a.cols(); ++j)
    for (Index i = 0; i < a.rows(); ++i)
      if (((UpLo & Upper) ? i > j : i < j) && !(a(i, j) == b(i, j))) return false;
  return true;
}

template <typename Scalar, unsigned int LhsMode, unsigned int RhsMode, int LhsOrder, int RhsOrder, int DstOrder>
void triangular_product(Index rows, Index depth, Index cols) {
  constexpr unsigned int UpLo = LhsMode & (Upper | Lower);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using LhsMat = Matrix<Scalar, Dynamic, Dynamic, LhsOrder>;
  using RhsMat = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  using DstMat = Matrix<Scalar, Dynamic, Dynamic, DstOrder>;

  LhsMat a = LhsMat::Random(rows, depth);
  RhsMat b = RhsMat::Random(depth, cols);
  const Mat ta = dense_triangle<LhsMode>(Mat(a)), tb = dense_triangle<RhsMode>(Mat(b));
  const Mat expected = ta.lazyProduct(tb);
  poison_outside_triangle<LhsMode>(a);
  poison_outside_triangle<RhsMode>(b);
  const auto lhs = a.template triangularView<LhsMode>();
  const auto rhs = b.template triangularView<RhsMode>();

#ifdef EIGEN_USE_BLAS
  const bool kernelCopiesOperands = true;  // The ?trmm wrapper copies its dense operand.
#else
  // The copy of a small triangle is on the heap if it exceeds EIGEN_STACK_ALLOCATION_LIMIT.
  const bool kernelCopiesOperands =
      internal::triangular_triangular_product<Scalar, UpLo, 0, false, 0, false>::SmallTriangleCapacity == Dynamic;
#endif
  // No operand is copied whole. A block with a single row or column can still need a vector.
  const Index vectorSize = (std::max)(rows, (std::max)(depth, cols));
  DstMat dst(rows, cols);
  largest_temporary = 0;
  dst.noalias() = lhs * rhs;
  VERIFY(kernelCopiesOperands || largest_temporary <= vectorSize);
  VERIFY(verifyProduct(dst, expected, ta, tb));
  VERIFY(same_outside_triangle<UpLo>(dst, Mat::Zero(rows, cols)));
  if ((LhsMode & RhsMode & UnitDiag) && depth >= (std::min)(rows, cols))
    for (Index i = 0; i < (std::min)(rows, cols); ++i) VERIFY_IS_EQUAL(dst(i, i), Scalar(1));

  const DstMat saved = DstMat::Random(rows, cols);
  const Scalar s = internal::random<Scalar>();
  dst = saved;
  dst.noalias() += lhs * rhs;
  VERIFY(verifyProductUpdate(dst, (saved + expected).eval(), Scalar(1), ta, tb, saved));
  dst = saved;
  largest_temporary = 0;
  dst.noalias() -= s * (lhs * rhs);
  // A unit triangle cannot take the factor in place.
  VERIFY(kernelCopiesOperands || (LhsMode & UnitDiag) || largest_temporary <= vectorSize);
  VERIFY(verifyProductUpdate(dst, (saved - s * expected).eval(), Scalar(-s), ta, tb, saved));

  // Only the product's triangle is written when it is assigned to a triangular view.
  dst = saved;
  largest_temporary = 0;
  dst.template triangularView<UpLo>() = lhs * rhs;
  VERIFY(kernelCopiesOperands || largest_temporary <= vectorSize);
  VERIFY(same_outside_triangle<UpLo>(dst, saved));
  VERIFY(verifyProduct(dense_triangle<UpLo>(Mat(dst)), expected, ta, tb));
  dst = saved;
  dst.template triangularView<UpLo>() -= lhs * rhs;
  VERIFY(same_outside_triangle<UpLo>(dst, saved));
  const Mat savedTriangle = dense_triangle<UpLo>(Mat(saved));
  VERIFY(verifyProductUpdate(dense_triangle<UpLo>(Mat(dst)), (savedTriangle - expected).eval(), Scalar(-1), ta, tb,
                             savedTriangle));

  // A destination with an inner stride, whose gaps are left alone.
  using ColMat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  ColMat storage = ColMat::Random(2 * rows, 2 * cols);
  const ColMat original = storage;
  Map<ColMat, 0, Stride<Dynamic, 2>> strided(storage.data(), rows, cols, Stride<Dynamic, 2>(2 * storage.rows(), 2));
  strided.noalias() = lhs * rhs;
  VERIFY(verifyProduct(strided, expected, ta, tb));
  VERIFY(strided_block_gaps_untouched(storage, original, 0, rows, cols, 2, 2 * storage.rows()));
}

template <typename Scalar, unsigned int LhsMode, unsigned int RhsMode, int LhsOrder, int RhsOrder, int DstOrder>
void triangular_product_sizes() {
  const Index leaf = internal::triangular_triangular_product<Scalar, Upper, 0, false, 0, false>::LeafSize;
  for (Index n : {Index(1), Index(2), leaf, leaf + 1, 2 * leaf + 3, 5 * leaf - 1})
    triangular_product<Scalar, LhsMode, RhsMode, LhsOrder, RhsOrder, DstOrder>(n, n, n);
  const Index sizes[] = {1, leaf - 1, leaf + 2, 3 * leaf + 1};
  for (Index rows : sizes)
    for (Index depth : sizes)
      for (Index cols : sizes)
        triangular_product<Scalar, LhsMode, RhsMode, LhsOrder, RhsOrder, DstOrder>(rows, depth, cols);
  triangular_product<Scalar, LhsMode, RhsMode, LhsOrder, RhsOrder, DstOrder>(0, 0, 0);
  triangular_product<Scalar, LhsMode, RhsMode, LhsOrder, RhsOrder, DstOrder>(3, 0, 4);
}

template <typename Scalar, unsigned int UpLo>
void triangular_product_modes() {
  constexpr unsigned int Unit = UpLo | UnitDiag, Strict = UpLo | ZeroDiag;
  triangular_product_sizes<Scalar, UpLo, UpLo, ColMajor, ColMajor, ColMajor>();
  triangular_product_sizes<Scalar, UpLo, UpLo, RowMajor, ColMajor, RowMajor>();
  triangular_product_sizes<Scalar, UpLo, UpLo, ColMajor, RowMajor, ColMajor>();
  triangular_product_sizes<Scalar, Unit, Unit, ColMajor, ColMajor, RowMajor>();
  triangular_product_sizes<Scalar, Unit, UpLo, RowMajor, RowMajor, ColMajor>();
  triangular_product_sizes<Scalar, UpLo, Unit, ColMajor, ColMajor, ColMajor>();
  triangular_product_sizes<Scalar, Strict, Unit, RowMajor, ColMajor, ColMajor>();
  triangular_product_sizes<Scalar, UpLo, Strict, ColMajor, ColMajor, RowMajor>();
  triangular_product_sizes<Scalar, Strict, Strict, ColMajor, RowMajor, ColMajor>();
}

// Conjugated, transposed, scaled and lazy operands.
template <typename Scalar, unsigned int UpLo>
void triangular_product_operands(Index n) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using RealScalar = typename NumTraits<Scalar>::Real;
  constexpr unsigned int Opposite = UpLo == Upper ? Lower : Upper;
  const Mat a = Mat::Random(n, n), b = Mat::Random(n, n);
  const Scalar s = internal::random<Scalar>(), t = internal::random<Scalar>();
  const Mat ta = dense_triangle<UpLo>(a), tb = dense_triangle<UpLo>(b), ub = dense_triangle<UpLo | UnitDiag>(b);
  const Mat ah = a.adjoint(), bt = b.transpose();
  Mat dst;

  dst = a.template triangularView<UpLo>() * bt.template triangularView<Opposite>().transpose();
  VERIFY(verifyProduct(dst, ta.lazyProduct(tb).eval(), ta, tb));
  dst = ah.template triangularView<Opposite>().adjoint() * bt.adjoint().template triangularView<UpLo>();
  VERIFY(verifyProduct(dst, ta.lazyProduct(tb.conjugate()).eval(), ta, tb));
  dst = (s * a.conjugate()).template triangularView<UpLo>() * (b * t).template triangularView<UpLo>();
  const Mat sta = s * t * ta.conjugate();
  VERIFY(verifyProduct(dst, sta.lazyProduct(tb).eval(), sta, tb, 3));
  dst = (a + b).template triangularView<UpLo>() * (a - b).template triangularView<UpLo>();
  const Mat sum = ta + tb, difference = ta - tb;
  VERIFY(verifyProduct(dst, sum.lazyProduct(difference).eval(), sum, difference, 3));

  // A factor nested in a unit triangle scales only its strict part.
  const Mat sub = dense_triangle<UpLo | UnitDiag>(Mat(s * b));
  dst = (s * b).template triangularView<(UpLo | UnitDiag)>() * a.template triangularView<UpLo>();
  VERIFY(verifyProduct(dst, sub.lazyProduct(ta).eval(), sub, ta, 3));
  dst = a.template triangularView<UpLo>() * (s * b).template triangularView<(UpLo | UnitDiag)>();
  VERIFY(verifyProduct(dst, ta.lazyProduct(sub).eval(), ta, sub, 3));

  // The two scalar factors are not multiplied together: tiny * tiny underflows to zero.
  const Scalar tiny(RealScalar(std::ldexp(RealScalar(1), 3 * std::numeric_limits<RealScalar>::min_exponent / 4)));
  const Mat largeA = a / tiny, largeB = b / tiny;
  dst = (tiny * largeA).template triangularView<UpLo>() * (tiny * largeB).template triangularView<UpLo>();
  VERIFY(verifyProduct(dst, ta.lazyProduct(tb).eval(), ta, tb));

  // Only the part that a view owns is read from an expression without direct access.
  const auto owned = Mat::NullaryExpr(n, n, [&b](Index i, Index j) {
    VERIFY(UpLo == Upper ? i <= j : i >= j);
    return b(i, j);
  });
  dst = a.template triangularView<UpLo>() * owned.template triangularView<UpLo>();
  VERIFY(verifyProduct(dst, ta.lazyProduct(tb).eval(), ta, tb));
  dst = owned.template triangularView<UpLo>() * a.template triangularView<UpLo>();
  VERIFY(verifyProduct(dst, tb.lazyProduct(ta).eval(), tb, ta));

  // A factor may view a product, whatever its operands are.
  const auto checkFactor = [&](const auto& factor) {
    const Mat tf = dense_triangle<UpLo>(Mat(factor));
    dst = factor.template triangularView<UpLo>() * b.template triangularView<UpLo>();
    VERIFY(verifyProduct(dst, tf.lazyProduct(tb).eval(), tf, tb));
    dst = b.template triangularView<UpLo>() * factor.template triangularView<UpLo>();
    VERIFY(verifyProduct(dst, tb.lazyProduct(tf).eval(), tb, tf));
  };
  const Mat hermitian = a + a.adjoint();
  PermutationMatrix<Dynamic> perm;
  randomPermutationVector(perm.indices(), n);
  const SparseMatrix<Scalar> sparse = a.sparseView();
  const Matrix<RealScalar, Dynamic, 1> x = Matrix<RealScalar, Dynamic, 1>::Random(n);
  const Matrix<Scalar, 1, Dynamic> y = Matrix<Scalar, 1, Dynamic>::Random(n);
  checkFactor(a * b);
  checkFactor(x * y);
  checkFactor(hermitian.template selfadjointView<Lower>() * b);
  checkFactor(b * hermitian.template selfadjointView<Upper>());
  checkFactor(perm * a);
  checkFactor(a * perm.transpose());
  checkFactor(sparse * b);
  checkFactor(b * sparse);
  // The view of a triangular product may have another diagonal than the product.
  const auto checkImplicitDiagonal = [&](const auto& factor) {
    constexpr unsigned int Strict = UpLo | ZeroDiag, Unit = UpLo | UnitDiag;
    const Mat dense = factor, strict = dense_triangle<Strict>(dense), unit = dense_triangle<Unit>(dense);
    dst = factor.template triangularView<Strict>() * b.template triangularView<UpLo>();
    VERIFY(verifyProduct(dst, strict.lazyProduct(tb).eval(), strict, tb));
    dst = b.template triangularView<UpLo>() * factor.template triangularView<Unit>();
    VERIFY(verifyProduct(dst, tb.lazyProduct(unit).eval(), tb, unit));
  };
  const auto triangularProduct = a.template triangularView<UpLo>() * b.template triangularView<UpLo>();
  checkFactor(triangularProduct);
  checkImplicitDiagonal(triangularProduct);
  checkImplicitDiagonal(a * b);
  checkImplicitDiagonal(perm * a);

  // A zero factor annihilates stored coefficients that are not finite, but no implicit 1.
  const Mat nan = Mat::Constant(n, n, Scalar(NumTraits<typename NumTraits<Scalar>::Real>::quiet_NaN()));
  const Scalar zero(0);
  dst = (zero * nan).template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, Mat(Mat::Zero(n, n)));
  dst = a;
  dst.template triangularView<UpLo>() +=
      (zero * nan).template triangularView<UpLo>() * b.template triangularView<UpLo>();
  dst.template triangularView<UpLo>() -=
      b.template triangularView<UpLo>() * (zero * nan).template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, a);
  dst.template triangularView<UpLo>() =
      (zero * nan).template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, Mat(a - ta));
  dst = b.template triangularView<UpLo>() * (zero * nan).template triangularView<(UpLo | UnitDiag)>();
  VERIFY(verifyProduct(dst, tb, tb, Mat(Mat::Identity(n, n))));

  // The destination is an operand.
  dst = a;
  dst = dst.template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY(verifyProduct(dst, ta.lazyProduct(tb).eval(), ta, tb));
  dst = a;
  dst.template triangularView<UpLo>() = dst.template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY(same_outside_triangle<UpLo>(dst, a));
  VERIFY(verifyProduct(dense_triangle<UpLo>(dst), ta.lazyProduct(tb).eval(), ta, tb));
  dst = b;
  dst.template triangularView<UpLo>() += a.template triangularView<UpLo>() * dst.template triangularView<UpLo>();
  VERIFY(same_outside_triangle<UpLo>(dst, b));
  VERIFY(verifyProductUpdate(dense_triangle<UpLo>(dst), (tb + ta.lazyProduct(tb)).eval(), Scalar(1), ta, tb, tb));

  // A factor refers to the destination through an expression that has no direct access, or overlaps it without starting
  // at the same coefficient.
  dst = a;
  dst.template triangularView<UpLo>() = (dst + b).template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY(same_outside_triangle<UpLo>(dst, a));
  VERIFY(verifyProduct(dense_triangle<UpLo>(dst), sum.lazyProduct(tb).eval(), sum, tb, 2));
  dst = b;
  dst.template triangularView<UpLo>() -= a.template triangularView<UpLo>() * (a - dst).template triangularView<UpLo>();
  VERIFY(verifyProductUpdate(dense_triangle<UpLo>(dst), (tb - ta.lazyProduct(difference)).eval(), Scalar(-1), ta,
                             difference, tb));
  dst = a;
  dst.template triangularView<UpLo>() =
      dst.template triangularView<UpLo>() * b.template triangularView<UpLo>() * a.template triangularView<UpLo>();
  const Mat product = ta.lazyProduct(tb), chain = product.lazyProduct(ta);
  VERIFY((dense_triangle<UpLo>(dst) - chain).norm() <=
         10 * numext::sqrt(RealScalar(n)) * NumTraits<RealScalar>::epsilon() * ta.norm() * tb.norm() * ta.norm());
  Mat storage = Mat::Random(n + 1, n + 1);
  storage.bottomRightCorner(n, n) = a;
  storage.topLeftCorner(n, n).template triangularView<UpLo>() =
      storage.bottomRightCorner(n, n).template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY(verifyProduct(dense_triangle<UpLo>(Mat(storage.topLeftCorner(n, n))), ta.lazyProduct(tb).eval(), ta, tb));
  storage.bottomRightCorner(n, n) = b;
  storage.topLeftCorner(n, n).template triangularView<UpLo>() =
      a.template triangularView<UpLo>() * storage.bottomRightCorner(n, n).template triangularView<UpLo>();
  VERIFY(verifyProduct(dense_triangle<UpLo>(Mat(storage.topLeftCorner(n, n))), ta.lazyProduct(tb).eval(), ta, tb));

  // Views of the other parts of a destination take the product's coefficients there.
  dst = a;
  dst.template triangularView<(UpLo | ZeroDiag)>() =
      a.template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY(
      verifyProduct(dense_triangle<(UpLo | ZeroDiag)>(dst), dense_triangle<(UpLo | ZeroDiag)>(Mat(ta * tb)), ta, tb));
  VERIFY_IS_EQUAL(dst.diagonal().eval(), a.diagonal().eval());
  VERIFY(same_outside_triangle<UpLo>(dst, a));
}

template <typename Scalar, unsigned int UpLo>
void triangular_product_chains(Index n) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using View = TriangularView<Mat, UpLo>;
  using UnitView = TriangularView<Mat, (UpLo | UnitDiag)>;
  using OtherView = TriangularView<Mat, UpLo == Upper ? Lower : Upper>;
  using SparseView = TriangularView<SparseMatrix<Scalar>, UpLo>;
  STATIC_CHECK((internal::triangular_product_side<View, UnitView>::value == UpLo));
  STATIC_CHECK((internal::triangular_product_side<View, OtherView>::value == 0));
  STATIC_CHECK((internal::triangular_product_side<View, Mat>::value == 0));
  STATIC_CHECK((internal::triangular_product_side<View, SelfAdjointView<Mat, UpLo>>::value == 0));
  STATIC_CHECK((internal::triangular_product_side<View, SparseView>::value == 0));

  // Unit off-diagonal parts of norm < 1/2 keep every factor and product well conditioned.
  Mat a = Mat::Random(n, n) / RealScalar(4 * n), b = Mat::Random(n, n) / RealScalar(4 * n),
      c = Mat::Random(n, n) / RealScalar(4 * n);
  a.diagonal().setOnes();
  c.diagonal().setConstant(Scalar(2));
  const auto ta = a.template triangularView<UpLo>();
  const auto tb = b.template triangularView<(UpLo | UnitDiag)>();
  const auto tc = c.template triangularView<UpLo>();
  const Mat da = dense_triangle<UpLo>(a), db = dense_triangle<(UpLo | UnitDiag)>(b), dc = dense_triangle<UpLo>(c);

  const auto isTriangular = [](const auto& product) {
    using Xpr = internal::remove_all_t<decltype(product)>;
    return internal::triangular_product_side<typename Xpr::Lhs, typename Xpr::Rhs>::value == UpLo;
  };
  VERIFY(isTriangular(ta * tb));
  VERIFY(isTriangular((ta * tb) * tc));
  VERIFY(isTriangular(ta * (tb * tc)));
  VERIFY(isTriangular((ta * tb) * (tc * ta)));
  VERIFY(isTriangular(ta * tb * tc * ta));

  // Each of the at most three products contributes an error of about eps * sqrt(n) * |A| |B|, with norms of O(sqrt(n)).
  const RealScalar tolerance = RealScalar(10) * RealScalar(n) * NumTraits<RealScalar>::epsilon();
  const Mat abc = da.lazyProduct(db).eval().lazyProduct(dc), abca = abc.lazyProduct(da);
  const auto close = [&](const Mat& x, const Mat& y) { return (x - y).norm() <= tolerance * y.norm(); };
  VERIFY(close((ta * tb) * tc, abc));
  VERIFY(close(ta * (tb * tc), abc));
  VERIFY(close((ta * tb) * (tc * ta), abca));
  VERIFY(close(ta * tb * tc * ta, abca));
  VERIFY(same_outside_triangle<UpLo>(Mat(ta * tb * tc), Mat::Zero(n, n)));
  // Products with other operands stay dense.
  const Mat dense = Mat::Random(n, n);
  VERIFY(close((ta * tb) * dense, da.lazyProduct(db).eval().lazyProduct(dense)));
  VERIFY(close(dense * (ta * tb), dense.lazyProduct(da).eval().lazyProduct(db)));
  VERIFY(close((ta * tb) * dense.template selfadjointView<Lower>(),
               da.lazyProduct(db).eval().lazyProduct(Mat(dense.template selfadjointView<Lower>()))));

  const Mat rhs = Mat::Random(n, 3), lhs = Mat::Random(3, n);
  const Mat ab = da.lazyProduct(db);
  Mat x = (ta * tb).solve(rhs);
  VERIFY(close(ab.lazyProduct(x), rhs));
  x = (ta * tb * tc).solve(rhs);
  VERIFY(close(abc.lazyProduct(x), rhs));
  auto product = ta * tb;  // Not const, and so is the nested expression of its view.
  x = (product.template triangularView<UpLo>() * tc).solve(rhs);
  VERIFY(close(abc.lazyProduct(x), rhs));
  x = rhs;
  x = (ta * tb).solve(x);
  VERIFY(close(ab.lazyProduct(x), rhs));
  x = rhs;
  (ta * tc).solveInPlace(x);
  VERIFY(close(da.lazyProduct(dc.lazyProduct(x).eval()), rhs));
  x = (ta * tb).template solve<OnTheRight>(lhs);
  VERIFY(close(x.lazyProduct(ab), lhs));
  x = lhs;
  (tb * tc).template solveInPlace<OnTheRight>(x);
  VERIFY(close(x.lazyProduct(db.lazyProduct(dc).eval()), lhs));
  const Vec v = rhs.col(0), y = (ta * tb).solve(v);
  VERIFY(close(ab.lazyProduct(y), v));
  x = (ta * tb * tc).template solve<OnTheRight>(lhs);
  VERIFY(close(x.lazyProduct(abc), lhs));

  // Solving with a chain forms no product: this one overflows.
  const RealScalar big = numext::sqrt(NumTraits<RealScalar>::highest());
  const Mat d1 = RealScalar(4) * big * Mat::Identity(n, n), d2 = Mat::Identity(n, n) / big;
  x = (d1.template triangularView<UpLo>() * d1.template triangularView<UpLo>() * d2.template triangularView<UpLo>())
          .solve(Mat(big * Mat::Identity(n, n)));
  VERIFY_IS_APPROX(x, Mat(Mat::Identity(n, n) / RealScalar(16)));
  auto square = d1.template triangularView<UpLo>() * d1.template triangularView<UpLo>();
  x = (square.template triangularView<UpLo>() * d2.template triangularView<UpLo>())
          .solve(Mat(big * Mat::Identity(n, n)));
  VERIFY_IS_APPROX(x, Mat(Mat::Identity(n, n) / RealScalar(16)));
}

// Views with different scalar types do not have the kernel: their products are those of views of different sides.
template <typename RealScalar, unsigned int UpLo>
void triangular_product_mixed_scalars(Index n) {
  using Scalar = std::complex<RealScalar>;
  using RealMat = Matrix<RealScalar, Dynamic, Dynamic>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using RealVec = Matrix<RealScalar, Dynamic, 1>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  STATIC_CHECK(
      (internal::triangular_product_side<TriangularView<RealMat, UpLo>, TriangularView<Mat, UpLo>>::value == 0));
  STATIC_CHECK(
      (internal::triangular_product_side<TriangularView<Mat, UpLo>, TriangularView<RealMat, UpLo>>::value == 0));

  const RealMat a = RealMat::Random(n, n);
  const Mat c = Mat::Random(n, n);
  const RealVec v = RealVec::Random(n);
  const Vec w = Vec::Random(n);
  const auto ta = a.template triangularView<UpLo>();
  const auto tc = c.template triangularView<UpLo>();
  const Mat da = dense_triangle<UpLo>(a).template cast<Scalar>(), dc = dense_triangle<UpLo>(c);
  const Vec dv = dense_triangle<UpLo>(v).template cast<Scalar>(), dw = dense_triangle<UpLo>(w);

  Vec y = tc * v.template triangularView<UpLo>();
  VERIFY(verifyProduct(y, dc.lazyProduct(dv).eval(), dc, dv));
  y = ta * w.template triangularView<UpLo>();
  VERIFY(verifyProduct(y, da.lazyProduct(dw).eval(), da, dw));
  const Mat a_squared = da.lazyProduct(da), c_squared = dc.lazyProduct(dc);
  const RealScalar tolerance = RealScalar(10) * RealScalar(n) * NumTraits<RealScalar>::epsilon();
  const Mat expected = a_squared.lazyProduct(c_squared);
  // Each of the three products contributes an error of about eps * sqrt(n) * |A| |A| |C| |C|.
  const RealScalar bound = tolerance * da.squaredNorm() * dc.squaredNorm();
  VERIFY(((ta * ta) * (tc * tc) - expected).norm() <= bound);
}

// Operands of small integers, for which every sum is exact.
template <typename Scalar, unsigned int LhsMode, unsigned int RhsMode, int LhsOrder, int RhsOrder>
void triangular_product_exact(Index rows, Index depth, Index cols) {
  constexpr unsigned int UpLo = LhsMode & (Upper | Lower);
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const auto integer = []() { return Scalar(internal::random<int>(-8, 8)); };
  Matrix<Scalar, Dynamic, Dynamic, LhsOrder> a = Mat::NullaryExpr(rows, depth, integer);
  Matrix<Scalar, Dynamic, Dynamic, RhsOrder> b = Mat::NullaryExpr(depth, cols, integer);
  const Mat expected = dense_triangle<LhsMode>(Mat(a)).lazyProduct(dense_triangle<RhsMode>(Mat(b)));
  poison_outside_triangle<LhsMode>(a);
  poison_outside_triangle<RhsMode>(b);
  const auto lhs = a.template triangularView<LhsMode>();
  const auto rhs = b.template triangularView<RhsMode>();
  Mat dst(rows, cols);
  dst.noalias() = lhs * rhs;
  VERIFY_IS_EQUAL(dst, expected);
  dst.template triangularView<UpLo>() -= Scalar(2) * (lhs * rhs);
  VERIFY_IS_EQUAL(dst, Mat(-expected));
}

template <typename Scalar, unsigned int UpLo>
void triangular_product_exact_shapes() {
  constexpr unsigned int Unit = UpLo | UnitDiag, Strict = UpLo | ZeroDiag;
  // The last three leave factors that are trapezoidal, and too large to be copied, on either side of a split.
  const Index shapes[][3] = {{7, 8, 9}, {20, 20, 20}, {70, 70, 70}, {40, 90, 130}, {130, 90, 40}, {90, 130, 40}};
  for (const auto& s : shapes) {
    triangular_product_exact<Scalar, UpLo, UpLo, ColMajor, ColMajor>(s[0], s[1], s[2]);
    triangular_product_exact<Scalar, Unit, Strict, RowMajor, ColMajor>(s[0], s[1], s[2]);
    triangular_product_exact<Scalar, UpLo, Unit, ColMajor, RowMajor>(s[0], s[1], s[2]);
  }
}

// A scalar factor keeps its place when the scalars do not commute.
template <unsigned int UpLo>
void triangular_product_noncommutative(Index n) {
  using Scalar = noncommutative_scalar::Quaternion;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const auto integer = []() {
    const auto r = []() { return double(internal::random<int>(-4, 4)); };
    return Scalar(r(), r(), r(), r());
  };
  const Mat a = Mat::NullaryExpr(n, n, integer), b = Mat::NullaryExpr(n, n, integer);
  const Scalar s(1, 2, 0, -1), t(0, 1, 3, 1);
  const Mat ta = dense_triangle<UpLo>(a), tb = dense_triangle<UpLo>(b), sa = s * ta, tbt = t * tb;
  const auto equal = [](const Mat& x, const Mat& y) { return x.cwiseEqual(y).all(); };
  Mat dst = a.template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY(equal(dst, ta.lazyProduct(tb)));
  dst = a.template triangularView<UpLo>() * (t * b).template triangularView<UpLo>();
  VERIFY(equal(dst, ta.lazyProduct(tbt)));
  dst = (s * a).template triangularView<UpLo>() * (t * b).template triangularView<UpLo>();
  VERIFY(equal(dst, sa.lazyProduct(tbt)));
  const Mat atb = dense_triangle<UpLo>(Mat(a.lazyProduct(Mat(t * b))));
  dst = (a * (t * b)).template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY(equal(dst, atb.lazyProduct(tb)));

  // Fixed-size vectors, large enough for the blocked kernel.
  constexpr int Size = 12;
  const Matrix<Scalar, 1, Size> row = Matrix<Scalar, 1, Size>::NullaryExpr(integer);
  const Matrix<Scalar, Size, 1> col = Matrix<Scalar, Size, 1>::NullaryExpr(integer);
  const Mat storage = Mat::NullaryExpr(Size, Size, integer);
  const Map<const Matrix<Scalar, Size, Size>> square(storage.data());
  const Mat trow = dense_triangle<UpLo>(Mat(row)), tcol = dense_triangle<UpLo>(Mat(col)),
            tsquare = dense_triangle<UpLo>(Mat(square));
  Matrix<Scalar, 1, Size> rowDst;
  rowDst.noalias() = row.template triangularView<UpLo>() * square.template triangularView<UpLo>();
  VERIFY(equal(rowDst, trow.lazyProduct(tsquare)));
  Matrix<Scalar, Size, 1> colDst;
  colDst.noalias() = square.template triangularView<UpLo>() * col.template triangularView<UpLo>();
  VERIFY(equal(colDst, tsquare.lazyProduct(tcol)));
  Matrix<Scalar, 1, 1> innerDst;
  innerDst.noalias() = row.template triangularView<UpLo>() * col.template triangularView<UpLo>();
  VERIFY(equal(innerDst, trow.lazyProduct(tcol)));
}

// Exact results that a scalar factor applied too late, or a sum in the precision of Scalar, would lose.
template <typename Scalar, unsigned int UpLo>
void triangular_product_low_precision() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Limits = std::numeric_limits<Scalar>;
  const Index n = 40;
  const Mat ones = Mat::Ones(n, n);
  const Mat count = Mat::NullaryExpr(n, n, [](Index i, Index j) { return Scalar(float(numext::abs(i - j) + 1)); });
  const Mat square = dense_triangle<UpLo>(count);
  // big^2 overflows, and big^2 * tiny = 8.
  const Scalar big(std::ldexp(1.f, Limits::max_exponent / 2)), tiny(std::ldexp(1.f, Limits::min_exponent));
  const Scalar inverse = Scalar(1.f) / big;

  const Mat large = big * ones, small = ones / big;
  Mat dst = large.template triangularView<UpLo>() * (inverse * large).template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, Mat(big * square));
  dst = ones.template triangularView<UpLo>() * (big * (big * (tiny * ones))).template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, Mat(Scalar(8.f) * square));
  dst = (big * small).template triangularView<UpLo>() * (big * small).template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, square);
  dst = (big * small).template triangularView<UpLo>() * ones.template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, square);

  // Neither the product of the factors of the left operand nor an unscaled sum is formed in a small product or in one
  // that is assigned to a triangular view.
  for (Index k : {Index(3), Index(6), Index(7), n}) {
    const Mat squareBlock = square.topLeftCorner(k, k), expected = (tiny * big) * squareBlock;
    const auto largeBlock = large.topLeftCorner(k, k), smallBlock = small.topLeftCorner(k, k);
    const auto view = ones.topLeftCorner(k, k).template triangularView<UpLo>();
    const auto largeView = largeBlock.template triangularView<UpLo>();
    const auto nested = (tiny * (big * (big * smallBlock))).template triangularView<UpLo>() * view;
    const auto single = (inverse * largeBlock).template triangularView<UpLo>() * largeView;
    dst.setZero(k, k);
    dst.template triangularView<UpLo>() = nested;
    VERIFY_IS_EQUAL(dst, expected);
    dst.template triangularView<UpLo>() = single;
    VERIFY_IS_EQUAL(dst, Mat(big * squareBlock));
    if (3 * k < 20) {
      dst = nested;
      VERIFY_IS_EQUAL(dst, expected);
      dst = tiny * ((big * (big * smallBlock)).template triangularView<UpLo>() * view);
      VERIFY_IS_EQUAL(dst, expected);
      dst = single;
      VERIFY_IS_EQUAL(dst, Mat(big * squareBlock));
    } else {
      // A factor outside a larger product scales the sums: big * A overflows.
      const auto unscaled = largeView * smallBlock.template triangularView<UpLo>();
      dst = big * unscaled;
      VERIFY_IS_EQUAL(dst, Mat(big * squareBlock));
      dst.setZero();
      dst += big * unscaled;
      VERIFY_IS_EQUAL(dst, Mat(big * squareBlock));
      dst.setZero();
      dst.template triangularView<UpLo>() = big * unscaled;
      VERIFY_IS_EQUAL(dst, Mat(big * squareBlock));
    }
  }

  // The same for fixed-size and rectangular small products.
  const Index m = 6;
  dst = (inverse * large.topLeftCorner(m, m)).template triangularView<UpLo>() *
        large.topLeftCorner(m, m).template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, Mat(big * square.topLeftCorner(m, m)));
  using Small = Matrix<Scalar, 3, 3>;
  const Small smallLarge = Small::Constant(big), smallOnes = Small::Ones();
  const Small smallDst =
      (inverse * smallLarge).template triangularView<UpLo>() * smallLarge.template triangularView<UpLo>();
  VERIFY_IS_EQUAL(smallDst, Small(big * square.template topLeftCorner<3, 3>()));
  const Small smallUnit =
      (inverse * smallLarge).template triangularView<(UpLo | UnitDiag)>() * smallOnes.template triangularView<UpLo>();
  VERIFY_IS_EQUAL(smallUnit, Small(square.template topLeftCorner<3, 3>()));
  // The same for a k x k triangle times a k x l trapezoid (Upper) or an l x k trapezoid times a k x k triangle (Lower).
  for (Index k = 1; k <= 3; ++k) {
    for (Index l = 7; l + 2 * k < 20; ++l) {
      const Index rows = UpLo == Upper ? k : l, cols = UpLo == Upper ? l : k;
      const auto lhs = large.topLeftCorner(rows, k), rhs = large.topLeftCorner(k, cols);
      const Mat terms = dense_triangle<UpLo>(Mat(ones.topLeftCorner(rows, k))) *
                        dense_triangle<UpLo>(Mat(ones.topLeftCorner(k, cols)));
      dst = (inverse * lhs).template triangularView<UpLo>() * rhs.template triangularView<UpLo>();
      VERIFY_IS_EQUAL(dst, Mat(big * terms));
      dst = lhs.template triangularView<UpLo>() * (inverse * rhs).template triangularView<UpLo>();
      VERIFY_IS_EQUAL(dst, Mat(big * terms));
    }
  }

  // A factor that views a dense product is evaluated like the product, whose sums GEMM accumulates in float.
  const Mat a = Mat::Random(n, 300).cwiseAbs(), product = a * a.transpose(), identity = Mat::Identity(n, n);
  dst = (a * a.transpose()).template triangularView<UpLo>() * identity.template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, dense_triangle<UpLo>(product));
  dst = identity.template triangularView<UpLo>() * (a * a.transpose()).template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, dense_triangle<UpLo>(product));
  const Mat r = Mat::Random(300, 300).cwiseAbs(), id = Mat::Identity(300, 300);
  const auto rr = r.template triangularView<UpLo>() * r.template triangularView<UpLo>();
  // The storage order of a temporary changes the rounding.
  const Mat strict = dense_triangle<UpLo | ZeroDiag>(rr.eval());
  dst = rr.template triangularView<(UpLo | ZeroDiag)>() * id.template triangularView<UpLo>();
  VERIFY_IS_EQUAL(dst, strict);
}

template <typename MatrixType, unsigned int UpLo>
void triangular_product_fixed() {
  using Scalar = typename MatrixType::Scalar;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixType a = MatrixType::Random(), b = MatrixType::Random(), dst;
  const Mat ta = dense_triangle<UpLo>(Mat(a)), tb = dense_triangle<UpLo>(Mat(b));
  dst.noalias() = a.template triangularView<UpLo>() * b.template triangularView<UpLo>();
  VERIFY(verifyProduct(dst, ta.lazyProduct(tb).eval(), ta, tb));
  a.diagonal().array() += Scalar(2);
  b.diagonal().array() += Scalar(2);
  const Matrix<Scalar, MatrixType::RowsAtCompileTime, 1> v = Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>::Random();
  VERIFY_IS_APPROX((a.template triangularView<UpLo>() * b.template triangularView<UpLo>()).solve(v).eval(),
                   b.template triangularView<UpLo>().solve(a.template triangularView<UpLo>().solve(v).eval()).eval());
  const auto chain =
      a.template triangularView<UpLo>() * b.template triangularView<UpLo>() * a.template triangularView<UpLo>();
  const Matrix<Scalar, MatrixType::RowsAtCompileTime, 1> x = chain.solve(v);
  const Mat fa = dense_triangle<UpLo>(Mat(a)), fb = dense_triangle<UpLo>(Mat(b));
  VERIFY_IS_APPROX(fa.lazyProduct(fb.lazyProduct(fa.lazyProduct(x).eval()).eval()).eval(), v);
  auto product = a.template triangularView<UpLo>() * b.template triangularView<UpLo>();
  const Matrix<Scalar, MatrixType::RowsAtCompileTime, 1> y =
      (product.template triangularView<UpLo>() * a.template triangularView<UpLo>()).solve(v);
  VERIFY_IS_APPROX(fa.lazyProduct(fb.lazyProduct(fa.lazyProduct(y).eval()).eval()).eval(), v);
}

template <unsigned int UpLo, typename Dst, typename ProductType, typename MatrixType>
void check_destination_without_direct_access(Dst dst, const ProductType& product, const MatrixType& ta,
                                             const MatrixType& tb) {
  using Scalar = typename MatrixType::Scalar;
  STATIC_CHECK(!internal::has_direct_access<Dst>::value);
  const MatrixType expected = ta.lazyProduct(tb), saved = MatrixType::Random(ta.rows(), tb.cols());
  dst = saved;
  dst.noalias() = product;
  VERIFY(verifyProduct(MatrixType(dst), expected, ta, tb));
  dst = saved;
  dst.noalias() -= product;
  VERIFY(verifyProductUpdate(MatrixType(dst), (saved - expected).eval(), Scalar(-1), ta, tb, saved));
  const Scalar s = internal::random<Scalar>();
  dst = saved;
  dst.noalias() += s * product;
  VERIFY(verifyProductUpdate(MatrixType(dst), (saved + s * expected).eval(), s, ta, tb, saved));
  dst = saved;
  dst.template triangularView<UpLo>() = product;
  VERIFY(same_outside_triangle<UpLo>(dst, saved));
  VERIFY(verifyProduct(dense_triangle<UpLo>(MatrixType(dst)), expected, ta, tb));
  dst = saved;
  dst.template triangularView<UpLo>() += product;
  VERIFY(same_outside_triangle<UpLo>(dst, saved));
  const MatrixType savedTriangle = dense_triangle<UpLo>(saved);
  VERIFY(verifyProductUpdate(dense_triangle<UpLo>(MatrixType(dst)), (savedTriangle + expected).eval(), Scalar(1), ta,
                             tb, savedTriangle));
}

template <typename Scalar, unsigned int UpLo, int LhsOrder>
void triangular_product_reversed_destination(Index n) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  const Matrix<Scalar, Dynamic, Dynamic, LhsOrder> a = Mat::Random(n, n);
  const Mat b = Mat::Random(n, n + 3);
  const Vec v = Vec::Random(n);
  const Mat ta = dense_triangle<UpLo>(Mat(a)), tb = dense_triangle<UpLo>(b), tv = dense_triangle<UpLo>(Mat(v));
  const auto matrixVector = a.template triangularView<UpLo>() * v.template triangularView<UpLo>();

  Vec x(n);
  check_destination_without_direct_access<UpLo>(x.reverse(), matrixVector, ta, tv);
  Matrix<Index, Dynamic, 1> indices(n);
  for (Index i = 0; i < n; ++i) indices(i) = (i + n / 2) % n;
  check_destination_without_direct_access<UpLo>(x(indices), matrixVector, ta, tv);
  // Trapezoidal factors and a unit diagonal.
  Mat m(n, n + 3);
  const Mat unit = dense_triangle<UpLo | UnitDiag>(Mat(a));
  check_destination_without_direct_access<UpLo>(
      m.reverse(), a.template triangularView<UpLo | UnitDiag>() * b.template triangularView<UpLo>(), unit, tb);
}

// The RealView of a strided complex vector has an inner stride, but no direct access.
template <typename RealScalar, unsigned int UpLo, int LhsOrder>
void triangular_product_real_view_destination(Index n) {
  using Mat = Matrix<RealScalar, Dynamic, Dynamic>;
  using Vec = Matrix<RealScalar, Dynamic, 1>;
  const Matrix<RealScalar, Dynamic, Dynamic, LhsOrder> a = Mat::Random(2 * n, 2 * n);
  const Vec v = Vec::Random(2 * n);
  const Mat ta = dense_triangle<UpLo>(Mat(a)), tv = dense_triangle<UpLo>(Mat(v));

  using ComplexMat = Matrix<std::complex<RealScalar>, Dynamic, Dynamic, ColMajor>;
  ComplexMat z = ComplexMat::Random(3, n);
  const ComplexMat original = z;
  check_destination_without_direct_access<UpLo>(
      z.row(1).transpose().realView(), a.template triangularView<UpLo>() * v.template triangularView<UpLo>(), ta, tv);
  VERIFY_IS_EQUAL(z.row(0), original.row(0));
  VERIFY_IS_EQUAL(z.row(2), original.row(2));
}

// Products of fixed-size vectors, also into destinations without direct access.
template <typename Scalar>
void triangular_product_fixed_vectors() {
  const Matrix<Scalar, 1, 4> row = Matrix<Scalar, 1, 4>::Random();
  const Matrix<Scalar, 4, 1> col = Matrix<Scalar, 4, 1>::Random();
  Matrix<Scalar, 1, 1> dst;
  dst.reverse().noalias() = row.template triangularView<Lower>() * col.template triangularView<Lower>();
  VERIFY_IS_APPROX(dst(0), row(0) * col(0));
  dst.noalias() = row.template triangularView<Upper>() * col.template triangularView<Upper>();
  VERIFY_IS_APPROX(dst(0), row(0) * col(0));

  // The views do not use the other coefficients.
  Matrix<Scalar, 1, 4> infiniteTail = row;
  infiniteTail.template tail<3>().setConstant(NumTraits<Scalar>::infinity());
  dst.noalias() = infiniteTail.template triangularView<Lower>() * col.template triangularView<Lower>();
  VERIFY_IS_APPROX(dst(0), row(0) * col(0));

  // A fixed-size row as the destination, large enough for the blocked kernel.
  using Row = Matrix<Scalar, 1, 12>;
  const Row a = Row::Random();
  const Matrix<Scalar, Dynamic, Dynamic> b = Matrix<Scalar, Dynamic, Dynamic>::Random(12, 12);
  Row c;
  c.reverse().noalias() = a.template triangularView<Upper>() * b.template triangularView<Upper>();
  VERIFY_IS_APPROX(Row(c.reverse()), Row(a.lazyProduct(dense_triangle<Upper>(b))));
}

// An Inf reaches only the coefficients that depend on it, also in a small product with one long dimension.
template <typename Scalar, unsigned int LhsMode>
void triangular_product_small_infinity() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Mat square = Mat::Ones(2, 2);
  Mat wide = Mat::Ones(2, 9), expected = Mat::Ones(2, 9), dst(2, 9), dstTransposed(9, 2);
  wide(0, 5) = NumTraits<Scalar>::infinity();
  const Mat tall = wide.transpose();
  expected.row(0).tail(8).setConstant(Scalar(2));
  expected(0, 5) = NumTraits<Scalar>::infinity();
  expected(1, 0) = Scalar(0);

  const auto upper = square.template triangularView<LhsMode>() * wide.template triangularView<Upper>();
  const auto lower = tall.template triangularView<Lower>() * square.transpose().template triangularView<Lower>();
  dst.noalias() = upper;
  VERIFY_IS_EQUAL(dst, expected);
  dst.setZero();
  dst.template triangularView<Upper>() = upper;
  VERIFY_IS_EQUAL(dst, expected);
  dstTransposed.noalias() = lower;
  VERIFY_IS_EQUAL(dstTransposed, Mat(expected.transpose()));
  dstTransposed.setZero();
  dstTransposed.template triangularView<Lower>() = lower;
  VERIFY_IS_EQUAL(dstTransposed, Mat(expected.transpose()));
}

template <typename Scalar>
void triangular_product_asserts() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Mat wide = Mat::Ones(3, 5), tall = Mat::Ones(5, 3);
  Mat b = Mat::Ones(3, 2);
  VERIFY_RAISES_ASSERT((wide.template triangularView<Upper>() * tall.template triangularView<Upper>()).solveInPlace(b));
}

EIGEN_DECLARE_TEST(product_triangular_triangular) {
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((triangular_product_modes<float, Upper>()));
    CALL_SUBTEST_2((triangular_product_modes<float, Lower>()));
    CALL_SUBTEST_3((triangular_product_modes<double, Upper>()));
    CALL_SUBTEST_4((triangular_product_modes<double, Lower>()));
    CALL_SUBTEST_5((triangular_product_modes<std::complex<float>, Upper>()));
    CALL_SUBTEST_6((triangular_product_modes<std::complex<double>, Lower>()));
    for (Index n : {1, 5, 8, 37}) {
      TEST_SET_BUT_UNUSED_VARIABLE(n);
      CALL_SUBTEST_7((triangular_product_operands<float, Upper>(n)));
      CALL_SUBTEST_7((triangular_product_chains<float, Upper>(n)));
      CALL_SUBTEST_8((triangular_product_operands<std::complex<double>, Upper>(n)));
      CALL_SUBTEST_8((triangular_product_chains<std::complex<double>, Upper>(n)));
      CALL_SUBTEST_9((triangular_product_operands<double, Lower>(n)));
      CALL_SUBTEST_9((triangular_product_chains<double, Lower>(n)));
      CALL_SUBTEST_10((triangular_product_operands<std::complex<float>, Lower>(n)));
      CALL_SUBTEST_10((triangular_product_chains<std::complex<float>, Lower>(n)));
      CALL_SUBTEST_7((triangular_product_reversed_destination<float, Upper, RowMajor>(n)));
      CALL_SUBTEST_7((triangular_product_real_view_destination<float, Upper, ColMajor>(n)));
      CALL_SUBTEST_9((triangular_product_reversed_destination<double, Lower, ColMajor>(n)));
      CALL_SUBTEST_9((triangular_product_real_view_destination<double, Lower, RowMajor>(n)));
      CALL_SUBTEST_10((triangular_product_reversed_destination<std::complex<float>, Lower, RowMajor>(n)));
      CALL_SUBTEST_8((triangular_product_mixed_scalars<double, Upper>(n)));
      CALL_SUBTEST_10((triangular_product_mixed_scalars<float, Lower>(n)));
    }
    CALL_SUBTEST_7((triangular_product_exact_shapes<float, Upper>()));
    CALL_SUBTEST_8((triangular_product_exact_shapes<std::complex<double>, Upper>()));
    CALL_SUBTEST_9((triangular_product_exact_shapes<double, Lower>()));
    CALL_SUBTEST_10((triangular_product_exact_shapes<float, Lower>()));
    CALL_SUBTEST_7((triangular_product_noncommutative<Upper>(21)));
    CALL_SUBTEST_9((triangular_product_noncommutative<Lower>(21)));
    CALL_SUBTEST_7((triangular_product_fixed<Matrix3f, Upper>()));
    CALL_SUBTEST_9((triangular_product_fixed<Matrix<double, 1, 1>, Lower>()));
    CALL_SUBTEST_9((triangular_product_fixed<Matrix4d, Lower>()));
    CALL_SUBTEST_9((triangular_product_fixed<Matrix<double, 11, 11, RowMajor>, Lower>()));
  }
  CALL_SUBTEST_9(triangular_product_asserts<double>());
  CALL_SUBTEST_9(triangular_product_fixed_vectors<double>());
  CALL_SUBTEST_9((triangular_product_small_infinity<double, Upper>()));
  CALL_SUBTEST_9((triangular_product_small_infinity<float, UnitUpper>()));
  CALL_SUBTEST_11((triangular_product_low_precision<half, Upper>()));
  CALL_SUBTEST_11((triangular_product_low_precision<half, Lower>()));
  CALL_SUBTEST_11((triangular_product_low_precision<bfloat16, Upper>()));
  CALL_SUBTEST_11((triangular_product_low_precision<bfloat16, Lower>()));
  // Large enough for several depth blocks of the TRMM kernels.
  CALL_SUBTEST_1((triangular_product<float, Upper, Upper, ColMajor, ColMajor, ColMajor>(261, 259, 270)));
  CALL_SUBTEST_4((triangular_product<double, UnitLower, Lower, RowMajor, ColMajor, RowMajor>(270, 259, 261)));
}
