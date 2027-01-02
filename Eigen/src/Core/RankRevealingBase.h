// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_RANK_REVEALING_BASE_H
#define EIGEN_RANK_REVEALING_BASE_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

/** \internal Stores the column norms of \a block in \a norms, using the fast norm() unless the largest of them is
 * outside the range where it is accurate for the rank decisions that follow: the sum of squares overflows when the
 * norm exceeds ~sqrt(max), and rank decisions compare residual column norms N with eps * maxnorm. The squares of
 * the entries of a column of norm N below 2*sqrt(rows*min) can be lost (flushed to zero) to the point of losing a
 * constant fraction of N^2, so the fast norm must not be used once eps * maxnorm falls below that. Then the norms are
 * recomputed with stableNorm().
 * \returns whether stableNorm() was used, so that later recomputations of partial column norms use it as well.
 */
template <typename BlockType, typename NormsType>
bool column_norms_with_fallback(const BlockType& block, NormsType& norms) {
  using RealScalar = typename NumTraits<typename BlockType::Scalar>::Real;
  norms = block.colwise().norm();
  if (block.size() == 0) return false;
  const RealScalar maxnorm = norms.maxCoeff();
  const RealScalar smallest_accurate =
      RealScalar(2) * numext::sqrt((std::numeric_limits<RealScalar>::min)() * RealScalar(block.rows())) /
      NumTraits<RealScalar>::epsilon();
  // Comparisons against finite bounds, which survive -ffinite-math-only, unlike isfinite().
  if (EIGEN_PREDICT_FALSE(!(maxnorm >= smallest_accurate && maxnorm <= NumTraits<RealScalar>::highest()))) {
    norms = block.colwise().stableNorm();
    return true;
  }
  return false;
}

/** \internal A zero pivot is negligible even where the absolute threshold underflows to zero; a NaN threshold makes no
 * pivot negligible. */
template <typename RealScalar>
inline bool is_negligible_pivot(const RealScalar& magnitude, const RealScalar& absolute_threshold) {
  return magnitude < absolute_threshold ||
         (numext::is_exactly_zero(magnitude) && numext::is_exactly_zero(absolute_threshold));
}

/** \internal eps * max_j ||a_j|| / sqrt(rows): a residual column of r entries is negligible below this times sqrt(r).
 * A NaN norm propagates, so that no pivot is negligible and the NaN reaches the solution. */
template <typename NormsType>
typename NormsType::Scalar pivoted_qr_entry_threshold(const NormsType& norms, Index rows) {
  using RealScalar = typename NormsType::Scalar;
  if (norms.size() == 0) return RealScalar(0);
  return RealScalar(norms.template maxCoeff<PropagateNaN>()) * NumTraits<RealScalar>::epsilon() /
         numext::sqrt(RealScalar(rows));
}

/** \internal Scaling by a power of two where the smallest absolute threshold is subnormal, so that subnormal
 * arithmetic would decide the rank. The Householder vectors do not depend on the scale, so undo() scales back only R
 * and the max pivot. A counted pivot can round to 0 scaled back, so nonzeroPivots() stops at the first stored zero;
 * stored subnormal pivots count even under input flushing.
 */
template <typename RealScalar>
class pivoted_qr_scaling {
 public:
  /** \returns whether \a qr was scaled */
  template <typename QRMatrix>
  bool apply(QRMatrix& qr, const RealScalar& absolute_threshold) {
    if (!(absolute_threshold < (std::numeric_limits<RealScalar>::min)())) return false;
    const RealScalar reference = safe_scaling<RealScalar>::max_abs_component(qr);
    m_factors = safe_scaling<RealScalar>::scale_in_place(qr, reference);
    return active();
  }

  /** For a computation that makes no pivoting decisions: scales the upper trapezoid of \a x where eps times its largest
   * entry is subnormal, so that its results do not flush. \returns whether \a x was scaled */
  template <typename Block>
  bool apply_upper(Block&& x) {
    // Skip scanning ordinary matrices, where |x_00| <= reference.
    if (x.size() == 0 || NumTraits<RealScalar>::epsilon() * component_magnitude(x.coeff(0, 0)) >=
                             (std::numeric_limits<RealScalar>::min)())
      return false;

    RealScalar reference(0);
    for (Index j = 0; j < x.cols(); ++j) {
      const RealScalar column =
          safe_scaling<RealScalar>::max_abs_component(x.block(0, j, (std::min)(j + 1, x.rows()), 1));
      if ((numext::isnan)(column)) return false;
      reference = numext::maxi(reference, column);
    }
    if (!(reference > RealScalar(0) &&
          NumTraits<RealScalar>::epsilon() * reference < (std::numeric_limits<RealScalar>::min)()))
      return false;
    auto upper = x.template triangularView<Upper>();
    m_factors = safe_scaling<RealScalar>::scale_to(upper, x, reference);
    return active();
  }

  template <typename Block>
  void undo_upper(Block&& x) const {
    if (!active()) return;
    using Scalar = typename std::decay<Block>::type::Scalar;
    undo_upper_impl(x, use_subnormal_preserving_scaling<RealScalar, Scalar>());
  }

  template <typename QRMatrix>
  void undo(QRMatrix& qr, RealScalar& maxpivot, Index& nonzero_pivots) const {
    if (!active()) return;
    undo_upper(qr.topRows(qr.diagonalSize()));
    Matrix<RealScalar, 1, 1> pivot(maxpivot);
    undo_upper(pivot);
    maxpivot = pivot(0);
    for (Index i = 0; i < nonzero_pivots; ++i) {
      const auto& diagonal = qr.coeff(i, i);
      if (numext::is_exactly_zero_no_flush(numext::real(diagonal)) &&
          (!NumTraits<typename QRMatrix::Scalar>::IsComplex ||
           numext::is_exactly_zero_no_flush(numext::imag(diagonal)))) {
        nonzero_pivots = i;
        break;
      }
    }
  }

 private:
  template <typename Block>
  void undo_upper_impl(Block& x, /*use_subnormal_preserving_scaling=*/true_type) const {
    // The entry threshold, eps max_j ||a_j|| / sqrt(rows), can be below eps times the largest entry, so that a counted
    // pivot can be subnormal even where that entry is above the recovery threshold of safe_scaling.
    x.template triangularView<Upper>() = x.unaryExpr(scale_by_power_of_two_op<RealScalar>(m_factors.scale));
  }

  template <typename Block>
  void undo_upper_impl(Block& x, /*use_subnormal_preserving_scaling=*/false_type) const {
    safe_scaling<RealScalar>::unscale_to(x.template triangularView<Upper>(), x, m_factors);
  }

  bool active() const { return m_factors.scale != RealScalar(1) || m_factors.invScale != RealScalar(1); }

  safe_scaling_factors<RealScalar> m_factors;
};

template <typename Scalar>
typename NumTraits<Scalar>::Real pivoted_qr_pivot_magnitude(const Scalar& pivot, bool computed_pivot) {
  // A computed QR pivot is a real Householder beta. A complex modulus can flush a subnormal beta on output.
  if (NumTraits<Scalar>::IsComplex && computed_pivot) return numext::abs(numext::real(pivot));
  return numext::abs(pivot);
}

template <typename QRMatrix>
Index pivoted_qr_solve_pivots(const QRMatrix&, Index nonzero_pivots, false_type) {
  return nonzero_pivots;
}

template <typename QRMatrix>
Index pivoted_qr_solve_pivots(const QRMatrix& qr, Index nonzero_pivots, true_type) {
  using RealScalar = typename NumTraits<typename QRMatrix::Scalar>::Real;
  using Binary = binary_floating_point_traits<RealScalar>;
  // Subnormal pivots are usable divisors unless inputs flush, which makes a subnormal compare equal to zero. A compare
  // avoids the subnormal arithmetic that is slow on x86. volatile: the current mode can differ from the
  // factorization's.
  const typename Binary::Bits half_min_bits = Binary::kExponentUnit >> 1;
  volatile RealScalar half_min = numext::bit_cast<RealScalar>(half_min_bits);
  if (EIGEN_PREDICT_TRUE(!numext::is_exactly_zero(RealScalar(half_min)))) return nonzero_pivots;

  // Stop at the first pivot stored zero or subnormal. The bit test passes a NaN pivot, so that it reaches the solution.
  Index i = 0;
  while (i < nonzero_pivots && !is_zero_or_subnormal_magnitude(component_magnitude(qr.coeff(i, i)))) ++i;
  return i;
}

/** \internal The number of leading pivots that are usable divisors in the current floating-point mode. Undoing the
 * scaling of a tiny matrix can store counted pivots as subnormals, which input flushing reads as zero, whenever it is
 * enabled. */
template <typename QRMatrix>
Index pivoted_qr_solve_pivots(const QRMatrix& qr, Index nonzero_pivots) {
  using Scalar = typename QRMatrix::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  return pivoted_qr_solve_pivots(qr, nonzero_pivots, use_subnormal_preserving_scaling<RealScalar, Scalar>());
}

/** \internal Whether rank() counts a pivot or treats it as negligible. Anything that selects those pivots must use it
 * too. Where max pivot * relative threshold is subnormal, output flushing would make it zero, so the comparison runs at
 * the max pivot's scale.
 */
template <typename RealScalar>
class rank_pivot_test {
 public:
  rank_pivot_test(const RealScalar& max_pivot, const RealScalar& relative_threshold)
      : m_inv_scale(1), m_scaled_threshold(max_pivot * relative_threshold), m_scaled(false) {
    EIGEN_IF_CONSTEXPR (use_subnormal_preserving_scaling<RealScalar, RealScalar>::value) {
      const RealScalar normal_min = (std::numeric_limits<RealScalar>::min)();
      if (EIGEN_PREDICT_FALSE(m_scaled_threshold < normal_min && relative_threshold >= normal_min &&
                              max_pivot > RealScalar(0))) {
        m_inv_scale = safe_scaling<RealScalar>::compute_floor_factors(max_pivot).invScale;
        m_scaled_threshold = (max_pivot * m_inv_scale) * relative_threshold;
        m_scaled = true;
      }
    }
  }

  bool operator()(const RealScalar& pivot) const {
    return EIGEN_PREDICT_FALSE(m_scaled) ? pivot * m_inv_scale > m_scaled_threshold : pivot > m_scaled_threshold;
  }

 private:
  RealScalar m_inv_scale;
  // max pivot * relative threshold * m_inv_scale
  RealScalar m_scaled_threshold;
  bool m_scaled;
};

/** \internal The pivots of \a dec below \a num_pivots that \a is_non_negligible counts: end = 1 + the last of them, or
 * 0 if it counts none, and leading = whether they are 0, ..., end - 1. */
struct counted_pivot_range {
  Index end;
  bool leading;
};

template <typename Decomposition, typename RealScalar>
counted_pivot_range counted_pivots(const Decomposition& dec, Index num_pivots,
                                   const rank_pivot_test<RealScalar>& is_non_negligible) {
  // A branch-free count, as in rank(), vectorizes; the backward scan stops at once when the last pivot is counted.
  Index count = 0;
  for (Index i = 0; i < num_pivots; ++i) count += is_non_negligible(dec.pivotCoeff(i));
  Index end = num_pivots;
  // If end == count, pivots 0, ..., end - 1 hold all count counted pivots, so pivot end - 1 is counted.
  while (end > count && !is_non_negligible(dec.pivotCoeff(end - 1))) --end;
  return {end, count == end};
}

/** \internal Overwrites c(0:n) with y, where n = pivots.size(), S = {i < n : is_non_negligible(pivots(i))}, and
 *   R(S, S) y(S) = c(S),  y(i) = 0 for i not in S,  R = triu(factor(0:n, 0:n)).
 * S is a union of runs of consecutive indices, each solved on its diagonal block of R. */
template <typename Factor, typename Pivots, typename RealScalar, typename Rhs>
void counted_upper_solve(const Factor& factor, const Pivots& pivots,
                         const rank_pivot_test<RealScalar>& is_non_negligible, Rhs& c) {
  Index run_end = pivots.size();
  while (run_end > 0) {
    if (!is_non_negligible(pivots.coeff(run_end - 1))) {
      c.row(--run_end).setZero();
      continue;
    }
    Index run_begin = run_end - 1;
    while (run_begin > 0 && is_non_negligible(pivots.coeff(run_begin - 1))) --run_begin;
    const Index run_size = run_end - run_begin;
    factor.block(run_begin, run_begin, run_size, run_size)
        .template triangularView<Upper>()
        .solveInPlace(c.middleRows(run_begin, run_size));
    if (run_begin > 0)
      c.topRows(run_begin).noalias() -=
          factor.block(0, run_begin, run_begin, run_size) * c.middleRows(run_begin, run_size);
    run_end = run_begin;
  }
}

/** \internal As counted_upper_solve(), with R(S, S)^T, or R(S, S)^* if \a Conjugate. */
template <bool Conjugate, typename Factor, typename Pivots, typename RealScalar, typename Rhs>
void counted_upper_solve_transposed(const Factor& factor, const Pivots& pivots,
                                    const rank_pivot_test<RealScalar>& is_non_negligible, Rhs& c) {
  const Index end = pivots.size();
  Index run_begin = 0;
  while (run_begin < end) {
    if (!is_non_negligible(pivots.coeff(run_begin))) {
      c.row(run_begin++).setZero();
      continue;
    }
    Index run_end = run_begin + 1;
    while (run_end < end && is_non_negligible(pivots.coeff(run_end))) ++run_end;
    const Index run_size = run_end - run_begin;
    factor.block(run_begin, run_begin, run_size, run_size)
        .template triangularView<Upper>()
        .transpose()
        .template conjugateIf<Conjugate>()
        .solveInPlace(c.middleRows(run_begin, run_size));
    if (run_end < end)
      c.middleRows(run_end, end - run_end).noalias() -=
          factor.block(run_begin, run_end, run_size, end - run_end).transpose().template conjugateIf<Conjugate>() *
          c.middleRows(run_begin, run_size);
    run_begin = run_end;
  }
}

}  // end namespace internal

/** \brief CRTP mixin providing threshold management, rank computation, and rank-derived queries
 *         for rank-revealing decompositions (FullPivLU, ColPivHouseholderQR, FullPivHouseholderQR).
 *
 * \tparam Derived the concrete decomposition class (CRTP parameter)
 *
 * The derived class must provide:
 *   - rows(), cols() (inherited from SolverBase)
 *   - m_isInitialized (bool member, also used by SolverBase)
 *   - pivotCoeff(Index i) returning the absolute value of the i-th pivot
 */
template <typename Derived>
class RankRevealingBase {
 public:
  using Scalar = typename internal::traits<Derived>::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;

  RankRevealingBase()
      : m_usePrescribedThreshold(false),
        m_prescribedThreshold(RealScalar(0)),
        m_maxpivot(RealScalar(0)),
        m_nonzero_pivots(0) {}

  /** Allows to prescribe a threshold to be used by certain methods, such as rank(),
   * which need to determine when pivots are to be considered nonzero. This is not used for the
   * decomposition itself, except by CompleteOrthogonalDecomposition, whose rank is determined by compute().
   *
   * When it needs to get the threshold value, Eigen calls threshold(). By default, this is
   * \f$ 4 \, \min(rows, cols) \, \epsilon \f$, where \f$ \epsilon \f$ is \c NumTraits<Scalar>::epsilon() and
   * \a rows and \a cols are the dimensions of the decomposed matrix.
   * Once you have called the present method setThreshold(const RealScalar&),
   * your value is used instead.
   *
   * \param threshold The new value to use as the threshold.
   *
   * A pivot will be considered nonzero if its absolute value is strictly greater than
   *  \f$ threshold \times \vert maxpivot \vert \f$
   * where maxpivot is the biggest pivot.
   *
   * If you want to come back to the default behavior, call setThreshold(Default_t)
   */
  Derived& setThreshold(const RealScalar& threshold) {
    m_usePrescribedThreshold = true;
    m_prescribedThreshold = threshold;
    return self();
  }

  /** Allows to come back to the default behavior, letting Eigen use its default formula for
   * determining the threshold.
   *
   * You should pass the special object Eigen::Default as parameter here.
   * \code dec.setThreshold(Eigen::Default); \endcode
   *
   * See the documentation of setThreshold(const RealScalar&).
   */
  Derived& setThreshold(Default_t) {
    m_usePrescribedThreshold = false;
    return self();
  }

  /** Returns the threshold that will be used by certain methods such as rank(): the value given to
   * setThreshold(const RealScalar&), or by default \f$ 4 \, \min(rows, cols) \, \epsilon \f$ with
   * \f$ \epsilon \f$ = \c NumTraits<Scalar>::epsilon(). It is relative to the biggest pivot.
   */
  RealScalar threshold() const {
    eigen_assert(self().m_isInitialized || m_usePrescribedThreshold);
    // Higham's backward error bound: ||ΔA||₂ ≤ c·min(m,n)·u·||A||₂.
    // The factor of 4 covers the constant c.
    return m_usePrescribedThreshold
               ? m_prescribedThreshold
               : NumTraits<Scalar>::epsilon() * RealScalar(4 * (std::min)(self().rows(), self().cols()));
  }

  /** \returns the rank of the matrix of which *this is the decomposition.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline Index rank() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    const internal::rank_pivot_test<RealScalar> is_non_negligible(numext::abs(m_maxpivot), threshold());
    Index result = 0;
    for (Index i = 0; i < m_nonzero_pivots; ++i) result += is_non_negligible(self().pivotCoeff(i));
    return result;
  }

  /** \returns the dimension of the kernel of the matrix of which *this is the decomposition.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline Index dimensionOfKernel() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return self().cols() - rank();
  }

  /** \returns true if the matrix of which *this is the decomposition represents an injective
   *          linear map, i.e. has trivial kernel; false otherwise.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline bool isInjective() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return rank() == self().cols();
  }

  /** \returns true if the matrix of which *this is the decomposition represents a surjective
   *          linear map; false otherwise.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline bool isSurjective() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return rank() == self().rows();
  }

  /** \returns true if the matrix of which *this is the decomposition is invertible.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline bool isInvertible() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return isInjective() && isSurjective();
  }

  /** \returns the number of nonzero pivots in the decomposition.
   * Here nonzero is meant in the exact sense, not in a fuzzy sense.
   * So that notion isn't really intrinsically interesting, but it is
   * still useful when implementing algorithms.
   *
   * \sa rank()
   */
  inline Index nonzeroPivots() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return m_nonzero_pivots;
  }

  /** \returns the absolute value of the biggest pivot, i.e. the biggest
   *          diagonal coefficient of U (or R).
   */
  RealScalar maxPivot() const { return m_maxpivot; }

 protected:
  bool m_usePrescribedThreshold;
  RealScalar m_prescribedThreshold;
  RealScalar m_maxpivot;
  Index m_nonzero_pivots;

 private:
  Derived& self() { return static_cast<Derived&>(*this); }
  const Derived& self() const { return static_cast<const Derived&>(*this); }
};

}  // end namespace Eigen

#endif  // EIGEN_RANK_REVEALING_BASE_H
