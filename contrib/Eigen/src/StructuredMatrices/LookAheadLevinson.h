// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_STRUCTURED_LOOK_AHEAD_LEVINSON_H
#define EIGEN_STRUCTURED_LOOK_AHEAD_LEVINSON_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

template <typename Scalar_>
class LookAheadLevinson;

namespace internal {

template <typename Scalar_>
struct traits<LookAheadLevinson<Scalar_>> : traits<Matrix<Scalar_, Dynamic, Dynamic>> {
  using XprKind = MatrixXpr;
  using StorageKind = SolverStorage;
  using StorageIndex = int;
  using BaseTraits = traits<Matrix<Scalar_, Dynamic, Dynamic>>;
  static constexpr int Flags = BaseTraits::Flags & RowMajorBit;
  static constexpr int CoeffReadCost = Dynamic;
};

// Persymmetry E_n T_n E_n = T_n^T requires sum_i a_i b_i, not the conjugating dot().
template <typename D1, typename D2>
typename D1::Scalar structured_tdot(const MatrixBase<D1>& a, const MatrixBase<D2>& b) {
  return a.cwiseProduct(b).sum();
}

template <typename Scalar>
Matrix<Scalar, Dynamic, 1> structured_upshift(const Matrix<Scalar, Dynamic, 1>& v) {
  const Index k = v.size();
  Matrix<Scalar, Dynamic, 1> w = Matrix<Scalar, Dynamic, 1>::Zero(k);
  if (k > 1) w.head(k - 1) = v.tail(k - 1);
  return w;
}

// Scalar of the factorization and the refinement. The recursion can lose 1e7 eps on a well-conditioned T (issue
// #3446): refinement recovers that in double, but no digit of a float is left to start from.
template <typename Scalar>
struct levinson_work_scalar {
  using type = Scalar;
};
template <>
struct levinson_work_scalar<float> {
  using type = double;
};
template <>
struct levinson_work_scalar<std::complex<float>> {
  using type = std::complex<double>;
};

}  // namespace internal

/** \ingroup StructuredMatrices_Module
 * \class LookAheadLevinson
 * \brief Look-ahead Levinson direct solver for general Toeplitz systems.
 *
 * Solves \c T*x = b for a square \ref Toeplitz matrix \c T in O(n^2) operations.
 * This is an implementation of the look-ahead Levinson algorithm of T. F. Chan and
 * P. C. Hansen, which extends the classical Levinson recursion to remain (weakly)
 * numerically stable for general — including indefinite and ill-conditioned —
 * Toeplitz matrices. When the recursion would otherwise break down at a
 * near-singular leading principal submatrix, the algorithm "looks ahead" and takes
 * a block step (up to \ref maxBlockSize) over it. As a by-product it produces an
 * estimate of the matrix condition number (\ref conditionEstimate).
 *
 * The recursion alone can lose about half of the digits of a \c double on a
 * well-conditioned \c T. Each solve therefore refines its result iteratively,
 * until the normwise backward error
 * \f$ \|b - Tx\|_2 / (\|T\|_F \|x\|_2 + \|b\|_2) \f$ is at most the machine
 * epsilon, a step fails to halve it, or five steps are done; a step that does not
 * reduce the error is undone. Each test of that error costs a product with \c T,
 * and each refinement step another pass over the factorization. A solve typically
 * takes one step, and none where the recursion is accurate by itself, as it is for
 * a diagonally dominant \c T.
 *
 * For \c float and \c std::complex<float>, the factorization and the solves run in
 * double precision, since the same loss leaves no correct digit in single
 * precision. Only the solution is rounded, and a solve rarely takes a step. The
 * factorization stores about n^2 double-precision scalars.
 *
 * The class derives from \c SolverBase and follows the usual decomposition style;
 * transposed and adjoint systems reuse the factorization of \c T through the
 * persymmetry \f$ T^T = E T E \f$ (with \c E the exchange matrix), so all three
 * solves below cost the same:
 * \code
 *   LookAheadLevinson<double> levinson(T);      // or levinson.compute(T);
 *   VectorXd x = levinson.solve(b);              // solve T   * x = b
 *   VectorXd y = levinson.transpose().solve(b);  // solve T^T * y = b
 *   VectorXd z = levinson.adjoint().solve(b);    // solve T^H * z = b
 * \endcode
 *
 * \tparam Scalar_ the scalar type, real or complex.
 *
 * References:
 *  - T. F. Chan and P. C. Hansen, "A look-ahead Levinson algorithm for general
 *    Toeplitz systems," IEEE Trans. Signal Process., 40(5):1079-1090, 1992.
 *  - T. F. Chan and P. C. Hansen, "A look-ahead Levinson algorithm for indefinite
 *    Toeplitz systems," SIAM J. Matrix Anal. Appl., 13(2):490-506, 1992.
 *
 * \par Examples
 * \ref StructuredExampleLoveEquation "Love's integral equation and a preconditioned Toeplitz system".
 *
 * \sa class Toeplitz
 */
template <typename Scalar_>
class LookAheadLevinson : public SolverBase<LookAheadLevinson<Scalar_>> {
 public:
  using Base = SolverBase<LookAheadLevinson>;
  friend class SolverBase<LookAheadLevinson>;
  EIGEN_GENERIC_PUBLIC_INTERFACE(LookAheadLevinson)
  using DenseVector = Matrix<Scalar, Dynamic, 1>;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;

  /** Default constructor; call \ref compute before \ref solve. */
  LookAheadLevinson() : m_maxBlockSize(4), m_n(0), m_isInitialized(false), m_info(InvalidInput) {}

  /** Constructs and factorizes from the Toeplitz matrix \a T, which may have fixed
   * or dynamic dimensions. */
  template <int Rows_, int Cols_>
  explicit LookAheadLevinson(const Toeplitz<Scalar, Rows_, Cols_>& T)
      : m_maxBlockSize(4), m_n(0), m_isInitialized(false), m_info(InvalidInput) {
    compute(T);
  }

  /** Sets the maximum look-ahead block size \f$ p_{\max} \f$ (default 4). The solver
   * is numerically stable as long as \c T has no more than \c p-1 consecutive
   * ill-conditioned leading principal submatrices. Must be called before \ref compute. */
  LookAheadLevinson& setMaxBlockSize(Index p) {
    eigen_assert(p >= 1);
    m_maxBlockSize = p;
    return *this;
  }

  /** \returns the maximum look-ahead block size \f$ p_{\max} \f$. \sa setMaxBlockSize */
  Index maxBlockSize() const { return m_maxBlockSize; }

  Index rows() const noexcept { return m_n; }
  Index cols() const noexcept { return m_n; }

  /** Factorizes the square Toeplitz matrix \a T. \sa solve */
  template <int Rows_, int Cols_>
  LookAheadLevinson& compute(const Toeplitz<Scalar, Rows_, Cols_>& T);

#ifdef EIGEN_PARSED_BY_DOXYGEN
  /** \returns the solution \c x of \c T*x = \a b, as a lazily evaluated expression.
   * Supports multiple right-hand sides. The transposed and adjoint systems are
   * solved at the same cost, and with the same factorization, through
   * \c transpose().solve(b) and \c adjoint().solve(b).
   * \pre \ref compute has been called. */
  template <typename Rhs>
  inline const Solve<LookAheadLevinson, Rhs> solve(const MatrixBase<Rhs>& b) const;
#endif

#ifndef EIGEN_PARSED_BY_DOXYGEN
  /** \internal Evaluates the solution of \c T*x = rhs into \a dst; called through
   * the \c Solve expression returned by \c SolverBase::solve. The copy must be
   * coefficient-wise (noalias), never a move: when the Solve expression is
   * evaluated inside a larger expression, \c evaluator<Solve> caches pointers
   * into \a dst before calling this, and a move-assignment of the returned
   * matrix (same plain type for a matrix right-hand side) would steal its buffer
   * and leave those pointers dangling. */
  template <typename RhsType, typename DstType>
  void _solve_impl(const RhsType& rhs, DstType& dst) const {
    dst.noalias() = solveForward(rhs.template cast<WorkScalar>()).template cast<Scalar>();
  }

  /** \internal Persymmetry E T E = T^T (with E the exchange matrix) turns the
   * transposed system T^T x = b into T (E x) = E b, so a transposed solve is a
   * forward solve with row-reversed right-hand side and solution -- conjugated on
   * the way in and out for the adjoint -- reusing the factorization of T as is. */
  template <bool Conjugate, typename RhsType, typename DstType>
  void _solve_impl_transposed(const RhsType& rhs, DstType& dst) const {
    dst = solveForward(rhs.template conjugateIf<Conjugate>().colwise().reverse().template cast<WorkScalar>())
              .colwise()
              .reverse()
              .template conjugateIf<Conjugate>()
              .template cast<Scalar>();
  }
#endif

  /** \returns \c Success, or \c NumericalIssue when conditionEstimate() reaches
   * \f$ 1/\varepsilon \f$; a run of ill-conditioned leading submatrices longer
   * than the look-ahead is reported only through that estimate. If the recursion
   * cannot proceed at all (a non-finite generator entry, for every block size, or
   * an overflow that leaves no acceptable candidate block), conditionEstimate() is
   * infinite and every solve returns NaN. A finite generator whose overflow still
   * leaves an accepted block is also reported as \c NumericalIssue with a large or
   * infinite estimate, but its solutions are unspecified and may be only partly NaN
   * (the rest zeros). */
  ComputationInfo info() const {
    eigen_assert(m_isInitialized && "LookAheadLevinson is not initialized.");
    return m_info;
  }

  /** \returns an estimate of the 2-norm condition number of \c T, available after
   * \ref compute (the "algorithm condition number" of Chan and Hansen). */
  RealScalar conditionEstimate() const {
    eigen_assert(m_isInitialized && "LookAheadLevinson is not initialized.");
    return RealScalar(workConditionEstimate());
  }

 private:
  using WorkScalar = typename internal::levinson_work_scalar<Scalar>::type;
  using WorkReal = typename NumTraits<WorkScalar>::Real;
  using WorkVector = Matrix<WorkScalar, Dynamic, 1>;
  using WorkMatrix = Matrix<WorkScalar, Dynamic, Dynamic>;
  using WorkSymbol = Matrix<std::complex<WorkReal>, Dynamic, 1>;

  WorkReal workConditionEstimate() const {
    return m_sMin > WorkReal(0) ? m_normEst / m_sMin : NumTraits<WorkReal>::infinity();
  }

  /** \internal \returns the solution of the forward system \c T*x = b: the
   * recursion, then iterative refinement. */
  WorkMatrix solveForward(WorkMatrix b) const {
    if (!m_complete) return WorkMatrix::Constant(m_n, b.cols(), WorkScalar(NumTraits<WorkReal>::quiet_NaN()));
    // Scale each column to a largest entry near 1, like the stored T, so that the scale of b alone cannot make a norm
    // below overflow or underflow.
    ArrayXi exponents(b.cols());
    for (Index j = 0; j < b.cols(); ++j) {
      auto bj = b.col(j);
      exponents[j] = internal::structured_exponent_bound(bj);
      internal::structured_ldexp_entries(bj, -exponents[j], exponents[j]);
    }
    // The recursion is only weakly stable: it leaves backward errors above 1e6 eps on well-conditioned T
    // (issue #3446). Refine each column with the stopping rule of LAPACK's xGERFS, on the normwise backward error
    //   w = ||b - T x|| / (||T||_F ||x|| + ||b||):
    // stop once w <= eps, once a step fails to halve w, or after maxSteps steps. Unlike xGERFS, undo a step that does
    // not reduce w: the factorization is not backward stable, so a step can increase w or overflow.
    const WorkReal eps = WorkReal(NumTraits<RealScalar>::epsilon());
    const int maxSteps = 5;
    WorkMatrix x = applySteps(b), previous, residual;
    ArrayX<WorkReal> wPrev = ArrayX<WorkReal>::Constant(x.cols(), NumTraits<WorkReal>::highest());
    for (int step = 0;; ++step) {
      residual = b;
      subtractProduct(residual, x);
      bool refine = false;
      for (Index j = 0; j < x.cols(); ++j) {
        const WorkReal scale = m_frobeniusNorm * x.col(j).norm() + b.col(j).norm();
        // NaN when the last step overflowed, which fails every comparison below.
        const WorkReal w = numext::is_exactly_zero(scale) ? WorkReal(0) : residual.col(j).norm() / scale;
        if (step > 0 && !(w < wPrev[j])) x.col(j) = previous.col(j);
        if (step < maxSteps && w > eps && WorkReal(2) * w <= wPrev[j]) {
          wPrev[j] = w;
          refine = true;
        } else {
          // This column is settled: a zero residual gives it a zero correction, now and in later steps.
          wPrev[j] = WorkReal(0);
          residual.col(j).setZero();
        }
      }
      if (!refine) break;
      previous = x;
      x += applySteps(residual);
    }
    for (Index j = 0; j < x.cols(); ++j) {
      auto xj = x.col(j);
      internal::structured_ldexp_entries(xj, exponents[j] - m_exponent);
    }
    return x;
  }

  /** \internal \returns the solution of \c T*x = b by advancing x through the
   * recorded steps of the factorization. */
  WorkMatrix applySteps(const WorkMatrix& b) const {
    const Index nrhs = b.cols();
    WorkMatrix x = m_luInit.solve(b.topRows(m_k0));
    WorkMatrix rhs, a, xn;
    for (const Step& s : m_steps) {
      rhs.noalias() = b.middleRows(s.k, s.p) - s.WspEk * x;  // (27): b_p - S_p^T E_k x_k
      a = s.luGamma.solve(rhs);
      xn.resize(s.k + s.p, nrhs);
      xn.topRows(s.k).noalias() = x + s.EkYp * a;  // [E_k Y_p; I_p] a_p
      xn.bottomRows(s.p) = a;
      x = xn;
    }
    return x;
  }

  /** \internal Computes \c dst -= T * x, with the direct or the FFT product as
   * \ref Toeplitz chooses between them. */
  void subtractProduct(WorkMatrix& dst, const WorkMatrix& x) const {
    if (m_symbol.size() > 0) {
      internal::structured_fft_apply(dst, m_symbol, m_n, x, WorkScalar(-1));
      return;
    }
    for (Index j = 0; j < m_n; ++j) {
      dst.topRows(j).noalias() -= m_row.segment(1, j).reverse() * x.row(j);
      dst.bottomRows(m_n - j).noalias() -= m_col.head(m_n - j) * x.row(j);
    }
  }

  // Per accepted block step, the b-independent data needed to advance x in solve().
  struct Step {
    Index k;           // order before the step
    Index p;           // block size
    WorkMatrix EkYp;   // E_k Y_p          (k x p)
    WorkMatrix WspEk;  // S_p^T E_k        (p x k)
    FullPivLU<WorkMatrix> luGamma;
  };

  // Leading p x p principal submatrix built directly from the generators.
  static WorkMatrix leadingBlock(const WorkVector& c, const WorkVector& r, Index p) {
    WorkMatrix B(p, p);
    for (Index j = 0; j < p; ++j) {
      B.col(j).head(j) = r.segment(1, j).reverse();
      B.col(j).tail(p - j) = c.head(p - j);
    }
    return B;
  }

  // Builds a (len x cols) block whose column j is the length-len generator segment
  // v.segment(first + j, len); used to assemble the S_p and R_p shift blocks.
  static WorkMatrix shiftBlock(const WorkVector& v, Index first, Index len, Index cols) {
    WorkMatrix B(len, cols);
    for (Index j = 0; j < cols; ++j) B.col(j) = v.segment(first + j, len);
    return B;
  }

  static WorkReal smallestSingularValue(const WorkMatrix& M) {
    if (M.rows() == 1) return numext::abs(M(0, 0));
    JacobiSVD<WorkMatrix> svd(M);
    return svd.singularValues()(svd.singularValues().size() - 1);
  }

  Index m_maxBlockSize;
  Index m_n;
  Index m_k0;
  int m_exponent;                  // T is stored and factorized as 2^-m_exponent T
  WorkVector m_col, m_row;         // first column and first row of T
  WorkSymbol m_symbol;             // symbol of T, empty where its products are direct
  FullPivLU<WorkMatrix> m_luInit;  // LU of the leading T_{k0}
  std::vector<Step> m_steps;
  bool m_complete = false;  // the steps reach order n; else every solve is NaN
  bool m_isInitialized;
  ComputationInfo m_info;
  WorkReal m_sMin;
  WorkReal m_normEst;
  WorkReal m_frobeniusNorm;
};

template <typename Scalar_>
template <int Rows_, int Cols_>
LookAheadLevinson<Scalar_>& LookAheadLevinson<Scalar_>::compute(const Toeplitz<Scalar, Rows_, Cols_>& T) {
  using internal::structured_tdot;
  using internal::structured_upshift;

  EIGEN_INTERNAL_CHECK_SHAPE(T.rows() == T.cols() && "LookAheadLevinson requires a square Toeplitz matrix",
                             YOU_MIXED_MATRICES_OF_DIFFERENT_SIZES,
                             internal::square_dimensions<Toeplitz<Scalar, Rows_, Cols_>>);
  const Index n = T.rows();
  m_col = T.column().template cast<WorkScalar>();
  m_row = T.row().template cast<WorkScalar>();
  m_row[0] = m_col[0];  // the diagonal comes from the column
  // Scale the largest entry close to 1: the recursion and the norms of T then do not overflow or underflow only
  // because of the scale of T.
  m_exponent = numext::maxi(internal::structured_exponent_bound(m_col), internal::structured_exponent_bound(m_row));
  internal::structured_ldexp_entries_exact(m_col, -m_exponent);
  internal::structured_ldexp_entries_exact(m_row, -m_exponent);
  if (n > internal::structured_direct_threshold())
    m_symbol = Toeplitz<WorkScalar>(m_col, m_row).symbol();
  else
    m_symbol.resize(0);
  const WorkVector& c = m_col;  // (rho_0, sigma_1, ..., sigma_{n-1})
  const WorkVector& r = m_row;  // (rho_0, rho_1,   ..., rho_{n-1})
  const WorkScalar rho0 = c[0];

  m_n = n;
  m_steps.clear();
  m_complete = true;
  m_info = Success;
  m_normEst = c.cwiseAbs().sum() + r.cwiseAbs().sum();  // cheap upper bound on ||T||_2
  // Diagonal k of T holds n - k copies of its generator entry.
  const ArrayX<WorkReal> copies = ArrayX<WorkReal>::LinSpaced(n, WorkReal(n), WorkReal(1));
  m_frobeniusNorm =
      numext::sqrt((copies * c.array().abs2()).sum() + (copies.tail(n - 1) * r.tail(n - 1).array().abs2()).sum());

  if (!(c.allFinite() && r.allFinite())) {
    // A non-finite entry of T is a breakdown whatever the block size: a block with a NaN entry has the computed
    // singular value 0 (maxi drops the NaN), is accepted, and its LU solves to zeros or to partly finite vectors.
    m_complete = false;
    m_sMin = WorkReal(0);
    m_info = NumericalIssue;
    m_isInitialized = true;
    return *this;
  }

  Index k;
  WorkVector y, z;
  WorkScalar gamma(0);
  {
    Index kbest = 1;
    WorkReal best = WorkReal(-1);
    const Index kmax = numext::mini<Index>(m_maxBlockSize, n);
    for (Index i = 1; i <= kmax; ++i) {
      WorkReal sv = smallestSingularValue(leadingBlock(c, r, i));
      if (sv > best) {
        best = sv;
        kbest = i;
      }
    }
    k = m_k0 = kbest;
    m_luInit.compute(leadingBlock(c, r, k));
    m_sMin = best;
  }

  bool lastWasBlock = false;
  WorkVector yPrev, zPrev;
  WorkScalar gammaPrev(0);
  Index kp = 0, pp = 0;
  WorkMatrix Ypp, Zpp;
  FullPivLU<WorkMatrix> luGammaPP;

  if (k < n) {
    y = m_luInit.transpose().solve((-r.segment(1, k)).eval());  // T_k^T y = -r_k
    z = m_luInit.solve((-c.segment(1, k)).eval());              // T_k z   = -s_k
    gamma = rho0 + structured_tdot(c.segment(1, k), y);
    if (k == 1) {
      lastWasBlock = false;
      yPrev = WorkVector::Zero(0);
      zPrev = WorkVector::Zero(0);
      gammaPrev = rho0;  // gamma^{(0)}
    } else {
      lastWasBlock = true;  // treat init as a block step of size k from order 0
      kp = 0;
      pp = k;
      Ypp = WorkMatrix::Zero(0, k);
      Zpp = WorkMatrix::Zero(0, k);
      luGammaPP = m_luInit;
    }
  }

  while (k < n) {
    const Index pcap = numext::mini<Index>(m_maxBlockSize, n - k);
    const WorkVector Ek_y = y.reverse(), Ek_z = z.reverse();

    WorkVector g_k, h_k;
    bool gh_ready = false;
    auto ensure_gh = [&]() {
      if (gh_ready) return;
      if (!lastWasBlock) {
        // Theorem 1, eq (33)
        g_k.resize(k);
        h_k.resize(k);
        g_k.head(k - 1) = zPrev.reverse();
        g_k[k - 1] = WorkScalar(1);
        g_k /= gammaPrev;
        h_k.head(k - 1) = yPrev.reverse();
        h_k[k - 1] = WorkScalar(1);
        h_k /= gammaPrev;
      } else {
        // The last block step, of size pp from order kp, left T_k [E Y; I] = [0; Gamma] and
        // T_k^T [E Z; I] = [0; Gamma^T], so h_k = [E Y; I] Gamma^{-1} e_pp and g_k = [E Z; I] Gamma^{-T} e_pp.
        // Eq (50) of Theorem 2 obtains the same vectors by dividing by a scalar that can be zero for a
        // well-conditioned T with nonsingular T_k (issue #3446).
        const WorkVector e_pp = WorkVector::Unit(pp, pp - 1);
        g_k.resize(k);
        h_k.resize(k);
        g_k.tail(pp) = luGammaPP.transpose().solve(e_pp);
        h_k.tail(pp) = luGammaPP.solve(e_pp);
        g_k.head(kp) = (Zpp * g_k.tail(pp)).reverse();
        h_k.head(kp) = (Ypp * h_k.tail(pp)).reverse();
      }
      gh_ready = true;
    };

    // Build Y_p, Z_p incrementally and pick the block size p (eqs 31-32, 46, 39).
    WorkMatrix Yp(k, pcap), Zp(k, pcap);
    Yp.col(0) = y;
    Zp.col(0) = z;
    Index chosen = -1;
    Index bestP = 1;
    WorkReal bestPsi = WorkReal(-1);
    WorkMatrix bestGamma;

    for (Index p = 1; p <= pcap; ++p) {
      if (p >= 2) {
        ensure_gh();
        const Index i = p - 1;
        const WorkScalar ci = -r[k + i] - structured_tdot(r.segment(i, k), Ek_y);
        const WorkScalar di = -c[k + i] - structured_tdot(c.segment(i, k), Ek_z);
        Yp.col(i) = structured_upshift<WorkScalar>(Yp.col(i - 1)) - Yp.col(i - 1)[0] * y + ci * g_k;
        Zp.col(i) = structured_upshift<WorkScalar>(Zp.col(i - 1)) - Zp.col(i - 1)[0] * z + di * h_k;
      }
      const WorkMatrix Sp = shiftBlock(c, 1, k, p);
      WorkMatrix Gamma = leadingBlock(c, r, p) + Sp.transpose() * Yp.leftCols(p);  // (20)
      const WorkReal muY = Yp.leftCols(p).cwiseAbs().maxCoeff();
      const WorkReal muZ = Zp.leftCols(p).cwiseAbs().maxCoeff();
      const WorkReal denom = numext::maxi(numext::maxi(WorkReal(1), muY), numext::maxi(muZ, muY * muZ));
      const WorkReal psi = smallestSingularValue(Gamma) / denom;  // (46)
      if (psi > bestPsi) {
        bestPsi = psi;
        bestP = p;
        bestGamma = Gamma;
      }
      if (psi > WorkReal(0.1) * m_sMin) {  // (39)
        chosen = p;
        bestGamma = Gamma;
        break;
      }
    }

    if (bestGamma.size() == 0) {
      // Every candidate block has a NaN psi (an overflowing recursion on finite generators): no step can be taken.
      m_complete = false;
      m_steps.clear();
      m_sMin = WorkReal(0);
      break;
    }

    WorkMatrix Gamma = bestGamma;
    Index p;
    if (chosen > 0) {
      p = chosen;
    } else {
      p = bestP;
      m_sMin = bestPsi;  // pmax too small to skip cleanly; record the degraded conditioning
    }

    const Index K = k + p;
    const bool finalStep = (K == n);

    const WorkMatrix Sp = shiftBlock(c, 1, k, p);
    const WorkMatrix Rp = shiftBlock(r, 1, k, p);
    FullPivLU<WorkMatrix> luG(Gamma);

    // Record the b-independent data for solve(): rhs = b_p - (S_p^T E_k) x_k ; x update via E_k Y_p.
    Step step;
    step.k = k;
    step.p = p;
    step.EkYp = Yp.leftCols(p).colwise().reverse();   // E_k Y_p
    step.WspEk = Sp.transpose().rowwise().reverse();  // S_p^T E_k
    step.luGamma = luG;
    m_steps.push_back(step);

    if (!finalStep) {
      const WorkVector rhs_e = -r.segment(k + 1, p) - Rp.transpose() * Ek_y;  // (28)
      const WorkVector rhs_f = -c.segment(k + 1, p) - Sp.transpose() * Ek_z;  // (29)
      const WorkVector e_p = luG.transpose().solve(rhs_e);
      const WorkVector f_p = luG.solve(rhs_f);

      WorkVector y_new(K), z_new(K);
      y_new.head(k) = y + (Zp.leftCols(p) * e_p).reverse();  // (25)
      y_new.tail(p) = e_p;
      z_new.head(k) = z + (Yp.leftCols(p) * f_p).reverse();  // (26)
      z_new.tail(p) = f_p;

      const WorkVector y_save = y, z_save = z;
      const WorkScalar gamma_save = gamma;
      if (p == 1)
        gamma = (WorkScalar(1) - e_p[0] * f_p[0]) * gamma;  // (15)
      else
        gamma = rho0 + structured_tdot(c.segment(1, K), y_new);  // (5)
      y = y_new;
      z = z_new;

      if (p == 1) {
        lastWasBlock = false;
        yPrev = y_save;
        zPrev = z_save;
        gammaPrev = gamma_save;
      } else {
        lastWasBlock = true;
        kp = k;
        pp = p;
        Ypp = Yp.leftCols(p);
        Zpp = Zp.leftCols(p);
        luGammaPP = luG;
      }
    }
    k = K;
  }

  if (!(workConditionEstimate() * WorkReal(NumTraits<RealScalar>::epsilon()) < WorkReal(1))) m_info = NumericalIssue;
  m_isInitialized = true;
  return *this;
}

}  // namespace Eigen

#endif  // EIGEN_STRUCTURED_LOOK_AHEAD_LEVINSON_H
