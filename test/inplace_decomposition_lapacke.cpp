// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_USE_LAPACKE
#include "main.h"
#include "fp_control.h"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <cstdlib>

// A system <lapacke.h> included after Eigen must still declare the full LAPACKE API. Eigen's bundled subset header
// must neither claim the system header's include guards nor conflict with its declarations. The guard check needs no
// system header, so it runs everywhere; the conflict check below needs one. Only a declaration is needed, so the test
// does not link against LAPACKE.
#if !defined(EIGEN_USE_MKL) && !defined(EIGEN_LAPACKE_SYSTEM) && (defined(_LAPACKE_H_) || defined(_MKL_LAPACKE_H_))
#error "the bundled lapacke.h must not define the include guard of the system header"
#endif

#if !defined(EIGEN_USE_MKL) && !defined(EIGEN_LAPACKE_SYSTEM) && defined(__has_include)
#if __has_include(<lapacke.h>)
#include <lapacke.h>
static_assert(std::is_function<std::remove_pointer<decltype(&LAPACKE_dgesv)>::type>::value,
              "LAPACKE_dgesv is not declared after Eigen");
#endif
#endif

namespace {
int real_schur_calls = 0;
int complex_schur_calls = 0;
int selfadjoint_calls = 0;
int potrf_calls = 0;
int getrf_calls = 0;
int geqp3_calls = 0;
int qr_calls = 0;
// What the Schur probes return: a positive code reports that the QR algorithm failed, a negative one that LAPACKE
// rejected the call and ran nothing.
lapack_int gees_result = 1;
const double* factor_data = nullptr;
lapack_int factor_lda = 0;
}  // namespace

// Dispatch probes return a failure code before Eigen can consume any unwritten output.
extern "C" lapack_int LAPACKE_dgees(int, char, char, LAPACK_D_SELECT2, lapack_int, double*, lapack_int, lapack_int*,
                                    double*, double*, double*, lapack_int) {
  ++real_schur_calls;
  return gees_result;
}
extern "C" lapack_int LAPACKE_zgees(int, char, char, LAPACK_Z_SELECT1, lapack_int, lapack_complex_double*, lapack_int,
                                    lapack_int*, lapack_complex_double*, lapack_complex_double*, lapack_int) {
  ++complex_schur_calls;
  return gees_result;
}
extern "C" lapack_int LAPACKE_dsyev(int, char, char, lapack_int, double*, lapack_int, double*) {
  ++selfadjoint_calls;
  return 1;
}

// The eigenvalues -|a(1, 0)| and |a(1, 0)| of a 2x2 matrix with a zero diagonal. Like LAPACK, report info = 0 and a NaN
// if the modulus overflows; only one eigenvalue is NaN here, so that the caller has to discard the other one.
extern "C" lapack_int LAPACKE_zheev(int, char, char, lapack_int, lapack_complex_double* a, lapack_int, double* w) {
  const double modulus = std::abs(reinterpret_cast<const std::complex<double>*>(a)[1]);
  w[0] = (numext::isfinite)(modulus) ? -modulus : std::numeric_limits<double>::quiet_NaN();
  w[1] = modulus;
  return 0;
}

// Record the matrix handed to the factorization and report success, leaving it unchanged.
extern "C" lapack_int LAPACKE_dpotrf(int, char, lapack_int, double* a, lapack_int lda) {
  ++potrf_calls;
  factor_data = a;
  factor_lda = lda;
  return 0;
}
extern "C" lapack_int LAPACKE_dgetrf(int, lapack_int m, lapack_int n, double* a, lapack_int lda, lapack_int* ipiv) {
  ++getrf_calls;
  factor_data = a;
  factor_lda = lda;
  for (lapack_int i = 0; i < (std::min)(m, n); ++i) ipiv[i] = i + 1;
  return 0;
}

// LAPACKE rejects a NaN input with info = -4 before touching the matrix. The mock does the same for any input, so the
// binding has to fall back to Eigen's own algorithm and still produce a valid decomposition.
extern "C" lapack_int LAPACKE_dgeqp3(int, lapack_int, lapack_int, double*, lapack_int, lapack_int*, double*) {
  ++geqp3_calls;
  return -4;
}

// The bindings take the address of every scalar type's routine, so unoptimized builds need all of them.
// Only the double-precision potrf and getrf probes above should be called.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define EIGEN_UNUSED_FACTORIZATION_PROBES(PREFIX, TYPE)                                                        \
  extern "C" lapack_int LAPACKE_##PREFIX##potrf(int, char, lapack_int, TYPE*, lapack_int) { std::abort(); }    \
  extern "C" lapack_int LAPACKE_##PREFIX##getrf(int, lapack_int, lapack_int, TYPE*, lapack_int, lapack_int*) { \
    std::abort();                                                                                              \
  }
// QR probes report success, as LAPACK does for a matrix without columns.
#define EIGEN_QR_PROBES(PREFIX, TYPE)                                                                    \
  extern "C" lapack_int LAPACKE_##PREFIX##geqrf(int, lapack_int, lapack_int, TYPE*, lapack_int, TYPE*) { \
    ++qr_calls;                                                                                          \
    return 0;                                                                                            \
  }
#define EIGEN_PIVOTED_QR_PROBES(PREFIX, TYPE)                                                                         \
  extern "C" lapack_int LAPACKE_##PREFIX##geqp3(int, lapack_int, lapack_int, TYPE*, lapack_int, lapack_int*, TYPE*) { \
    ++qr_calls;                                                                                                       \
    return 0;                                                                                                         \
  }
// NOLINTEND(bugprone-macro-parentheses)
EIGEN_UNUSED_FACTORIZATION_PROBES(s, float)
EIGEN_UNUSED_FACTORIZATION_PROBES(c, lapack_complex_float)
EIGEN_UNUSED_FACTORIZATION_PROBES(z, lapack_complex_double)
#undef EIGEN_UNUSED_FACTORIZATION_PROBES
EIGEN_QR_PROBES(s, float)
EIGEN_QR_PROBES(d, double)
EIGEN_QR_PROBES(c, lapack_complex_float)
EIGEN_QR_PROBES(z, lapack_complex_double)
EIGEN_PIVOTED_QR_PROBES(s, float)
EIGEN_PIVOTED_QR_PROBES(c, lapack_complex_float)
EIGEN_PIVOTED_QR_PROBES(z, lapack_complex_double)
#undef EIGEN_QR_PROBES
#undef EIGEN_PIVOTED_QR_PROBES

// The types that dispatch to LAPACKE are checked in check_qr_lapacke_empty(). These must keep Eigen's own algorithm:
// geqp3 takes no inner stride, and writes the permutation as lapack_int.
STATIC_CHECK((!internal::use_colpiv_qr_lapacke<Matrix3d, lapack_int>::value));
STATIC_CHECK((!internal::use_colpiv_qr_lapacke<Ref<MatrixXd, 0, Stride<Dynamic, Dynamic>>, lapack_int>::value));
STATIC_CHECK((!internal::use_colpiv_qr_lapacke<MatrixXd, short>::value));

template <int>
void colpiv_qr_lapacke_rejected_input() {
  const MatrixXd A = MatrixXd::Random(6, 4);
  const VectorXd b = A * VectorXd::Random(4);
  const int geqp3Before = geqp3_calls;
  ColPivHouseholderQR<MatrixXd> qr(A);
  VERIFY_IS_EQUAL(geqp3_calls, geqp3Before + 1);
  VERIFY_IS_EQUAL(qr.rank(), Index(4));
  const MatrixXd R = qr.matrixR().triangularView<Upper>();
  VERIFY_IS_APPROX(qr.householderQ() * R, A * qr.colsPermutation());
  VERIFY_IS_APPROX(A * qr.solve(b), b);

  MatrixXd storage = A;
  Ref<MatrixXd> ref(storage);
  ColPivHouseholderQR<Ref<MatrixXd>> inplaceQr(ref);
  VERIFY_IS_EQUAL(geqp3_calls, geqp3Before + 2);
  VERIFY_IS_EQUAL(inplaceQr.matrixQR().data(), storage.data());
  VERIFY_IS_APPROX(A * inplaceQr.solve(b), b);
}

// LAPACK addresses a matrix by its leading dimension only, so an in-place factorization of a Ref with an inner stride
// other than 1 must hand it a contiguous copy, and a Ref with a unit inner stride its own storage.
template <int Options>
void inplace_lapacke_inner_stride() {
  using MatrixType = Matrix<double, Dynamic, Dynamic, Options>;
  using StridedRef = Ref<MatrixType, 0, Stride<Dynamic, Dynamic>>;
  const Index size = 4;
  for (Index inner : {Index(1), Index(2), Index(3)}) {
    const Stride<Dynamic, Dynamic> stride(inner * size + 2, inner);
    VectorXd storage = VectorXd::Random(stride.outer() * size);
    const VectorXd saved = storage;
    Map<MatrixType, 0, Stride<Dynamic, Dynamic>> a(storage.data(), size, size, stride);
    StridedRef ref(a);
    const lapack_int expected_lda = inner == 1 ? lapack_int(stride.outer()) : lapack_int(size);

    const int potrfBefore = potrf_calls;
    LLT<StridedRef> llt(ref);
    VERIFY_IS_EQUAL(potrf_calls, potrfBefore + 1);
    VERIFY_IS_EQUAL(llt.info(), Success);
    VERIFY_IS_EQUAL(factor_lda, expected_lda);
    VERIFY((factor_data == storage.data()) == (inner == 1));
    VERIFY_IS_EQUAL(storage, saved);

    const int getrfBefore = getrf_calls;
    PartialPivLU<StridedRef> lu(ref);
    VERIFY_IS_EQUAL(getrf_calls, getrfBefore + 1);
    VERIFY_IS_EQUAL(factor_lda, expected_lda);
    VERIFY((factor_data == storage.data()) == (inner == 1));
    VERIFY_IS_EQUAL(storage, saved);
  }
}

template <int Options>
void inplace_plain_lapacke_dispatch() {
  using RealMatrix = Matrix<double, Dynamic, Dynamic, Options>;
  using ComplexMatrix = Matrix<std::complex<double>, Dynamic, Dynamic, Options>;
  RealMatrix real = RealMatrix::Identity(3, 3);
  ComplexMatrix complex = ComplexMatrix::Identity(3, 3);
  const RealMatrix constReal = RealMatrix::Identity(3, 3);
  const ComplexMatrix constComplex = ComplexMatrix::Identity(3, 3);
  const int realBefore = real_schur_calls, complexBefore = complex_schur_calls, selfadjointBefore = selfadjoint_calls;
  RealSchur<RealMatrix> mutableRealSchur(real), constRealSchur(constReal);
  ComplexSchur<ComplexMatrix> mutableComplexSchur(complex), constComplexSchur(constComplex);
  SelfAdjointEigenSolver<RealMatrix> mutableSelfAdjoint(real), constSelfAdjoint(constReal);
  VERIFY_IS_EQUAL(real_schur_calls, realBefore + 2);
  VERIFY_IS_EQUAL(complex_schur_calls, complexBefore + 2);
  VERIFY_IS_EQUAL(selfadjoint_calls, selfadjointBefore + 2);
  VERIFY_IS_EQUAL(mutableRealSchur.info(), NoConvergence);
  VERIFY_IS_EQUAL(constRealSchur.info(), NoConvergence);
  VERIFY_IS_EQUAL(mutableComplexSchur.info(), NoConvergence);
  VERIFY_IS_EQUAL(constComplexSchur.info(), NoConvergence);
  VERIFY_IS_EQUAL(mutableSelfAdjoint.info(), NoConvergence);
  VERIFY_IS_EQUAL(constSelfAdjoint.info(), NoConvergence);
  VERIFY_IS_EQUAL(real, constReal);
  VERIFY_IS_EQUAL(complex, constComplex);
}

// An empty matrix is valid input for the generic solvers. LAPACK rejects a zero leading dimension, so the LAPACKE
// specializations must answer it themselves instead of calling a routine that returns a failure code.
template <int Options>
void empty_lapacke_input() {
  using RealMatrix = Matrix<double, Dynamic, Dynamic, Options>;
  using ComplexMatrix = Matrix<std::complex<double>, Dynamic, Dynamic, Options>;
  const int realBefore = real_schur_calls, complexBefore = complex_schur_calls, selfadjointBefore = selfadjoint_calls;
  for (bool vectors : {false, true}) {
    SelfAdjointEigenSolver<RealMatrix> selfadjoint(RealMatrix(0, 0), vectors ? ComputeEigenvectors : EigenvaluesOnly);
    VERIFY_IS_EQUAL(selfadjoint.info(), Success);
    VERIFY_IS_EQUAL(selfadjoint.eigenvalues().size(), 0);
    if (vectors) VERIFY_IS_EQUAL(selfadjoint.eigenvectors().rows(), 0);
    RealSchur<RealMatrix> realSchur(RealMatrix(0, 0), vectors);
    VERIFY_IS_EQUAL(realSchur.info(), Success);
    VERIFY_IS_EQUAL(realSchur.matrixT().rows(), 0);
    ComplexSchur<ComplexMatrix> complexSchur(ComplexMatrix(0, 0), vectors);
    VERIFY_IS_EQUAL(complexSchur.info(), Success);
    VERIFY_IS_EQUAL(complexSchur.matrixT().rows(), 0);
  }
  VERIFY_IS_EQUAL(real_schur_calls, realBefore);
  VERIFY_IS_EQUAL(complex_schur_calls, complexBefore);
  VERIFY_IS_EQUAL(selfadjoint_calls, selfadjointBefore);
}

// A negative code leaves T and U unwritten, so the decomposition must come from Eigen's own algorithm.
template <int Options>
void schur_lapacke_rejected_input() {
  using RealMatrix = Matrix<double, Dynamic, Dynamic, Options>;
  using ComplexMatrix = Matrix<std::complex<double>, Dynamic, Dynamic, Options>;
  RealMatrix real(3, 3);
  real << 1, 2, 3, 4, 5, 6, 7, 8, 10;
  ComplexMatrix complex = real.template cast<std::complex<double>>();
  const int realBefore = real_schur_calls, complexBefore = complex_schur_calls;

  // LAPACKE could not allocate its workspace.
  gees_result = LAPACK_WORK_MEMORY_ERROR;
  const RealSchur<RealMatrix> realSchur(real);
  const ComplexSchur<ComplexMatrix> complexSchur(complex);
  gees_result = 1;
  VERIFY_IS_EQUAL(realSchur.info(), Success);
  VERIFY_IS_APPROX(realSchur.matrixU() * realSchur.matrixT() * realSchur.matrixU().transpose(), real);
  VERIFY_IS_EQUAL(complexSchur.info(), Success);
  VERIFY_IS_APPROX(complexSchur.matrixU() * complexSchur.matrixT() * complexSchur.matrixU().adjoint(), complex);

  // LAPACKE found a NaN in its sixth argument, the matrix. Without LAPACKE, RealSchur does not compute U for such a
  // matrix and ComplexSchur propagates the NaN to T and U.
  real(2, 0) = std::numeric_limits<double>::quiet_NaN();
  complex(2, 0) = real(2, 0);
  gees_result = -6;
  const RealSchur<RealMatrix> realSchurOfNaN(real);
  const ComplexSchur<ComplexMatrix> complexSchurOfNaN(complex);
  gees_result = 1;
  VERIFY_IS_EQUAL(realSchurOfNaN.info(), NoConvergence);
  VERIFY_RAISES_ASSERT(realSchurOfNaN.matrixU());
  VERIFY_IS_EQUAL(complexSchurOfNaN.info(), NoConvergence);
  VERIFY(complexSchurOfNaN.matrixT().diagonal().array().isNaN().all());
  VERIFY(complexSchurOfNaN.matrixU().array().isNaN().all());

  VERIFY_IS_EQUAL(real_schur_calls, realBefore + 2);
  VERIFY_IS_EQUAL(complex_schur_calls, complexBefore + 2);
}

// xGEES loses a tiny matrix where the hardware flushes subnormals, so Eigen's own algorithm decomposes it.
template <int Options>
void schur_lapacke_tiny_input() {
  using RealMatrix = Matrix<double, Dynamic, Dynamic, Options>;
  using ComplexMatrix = Matrix<std::complex<double>, Dynamic, Dynamic, Options>;
  RealMatrix real(3, 3);
  real << 1, 2, 3, 4, 5, 6, 7, 8, 10;
  const ComplexMatrix complex = real * std::complex<double>(1, -2);
  const double unit = std::ldexp(std::numeric_limits<double>::denorm_min(), 20);
  const RealMatrix tinyReal = real * unit;
  const ComplexMatrix tinyComplex = complex * unit;
  // T is rounded to multiples of 2^-20 unit.
  const double bound = std::ldexp(1.0, -18);
  forEachFlushToZeroMode([&](FlushToZeroMode) {
    const int realBefore = real_schur_calls, complexBefore = complex_schur_calls;
    const RealSchur<RealMatrix> realSchur(tinyReal);
    const ComplexSchur<ComplexMatrix> complexSchur(tinyComplex);
    const ScopedFlushToZero gradual(FlushToZeroMode::None);  // for the checks
    VERIFY_IS_EQUAL(real_schur_calls, realBefore);
    VERIFY_IS_EQUAL(complex_schur_calls, complexBefore);

    VERIFY_IS_EQUAL(realSchur.info(), Success);
    const RealMatrix& u = realSchur.matrixU();
    const RealMatrix t = realSchur.matrixT() / unit;
    VERIFY_IS_EQUAL(t(2, 0), 0.0);
    VERIFY((u * t * u.transpose() - real).cwiseAbs().maxCoeff() <= bound);

    VERIFY_IS_EQUAL(complexSchur.info(), Success);
    const ComplexMatrix& complexU = complexSchur.matrixU();
    // 1 / unit overflows.
    const ComplexMatrix complexT = complexSchur.matrixT().unaryExpr(
        [unit](const std::complex<double>& z) { return std::complex<double>(z.real() / unit, z.imag() / unit); });
    VERIFY(complexT.isUpperTriangular(0.0));
    VERIFY((complexU * complexT * complexU.adjoint() - complex).cwiseAbs().maxCoeff() <= bound);
  });

  // At min / eps, LAPACK's own scaling is enough.
  const double threshold = (std::numeric_limits<double>::min)() / NumTraits<double>::epsilon();
  const int realBefore = real_schur_calls, complexBefore = complex_schur_calls;
  const RealSchur<RealMatrix> realSchur(RealMatrix::Constant(3, 3, threshold));
  const ComplexSchur<ComplexMatrix> complexSchur(ComplexMatrix::Constant(3, 3, threshold));
  VERIFY_IS_EQUAL(real_schur_calls, realBefore + 1);
  VERIFY_IS_EQUAL(complex_schur_calls, complexBefore + 1);
}

// LAPACK rejects the zero leading dimension of an empty input, and given a valid one it returns success with no pivot
// written. The QR bindings must not call it, and must return the native path's rank-0 decomposition.
template <typename MatrixType>
void check_qr_lapacke_empty(Index rows, Index cols) {
  STATIC_CHECK((internal::use_colpiv_qr_lapacke<MatrixType, lapack_int>::value));
  STATIC_CHECK((internal::use_colpiv_qr_lapacke<Ref<MatrixType>, lapack_int>::value));
  using VectorType = Matrix<typename MatrixType::Scalar, Dynamic, 1>;
  const MatrixType m(rows, cols);
  const int callsBefore = qr_calls, geqp3Before = geqp3_calls;
  HouseholderQR<MatrixType> qr(m);
  VERIFY_IS_EQUAL(qr.hCoeffs().size(), Index(0));
  ColPivHouseholderQR<MatrixType> cpqr(m);
  VERIFY_IS_EQUAL(cpqr.info(), Success);
  VERIFY_IS_EQUAL(cpqr.rank(), Index(0));
  VERIFY_IS_EQUAL(cpqr.hCoeffs().size(), Index(0));
  VERIFY_IS_EQUAL(MatrixType(cpqr.colsPermutation()), MatrixType::Identity(cols, cols));
  VERIFY_IS_EQUAL(cpqr.solve(VectorType::Ones(rows)).eval(), VectorType::Zero(cols));
  CompleteOrthogonalDecomposition<MatrixType> cod(m);
  VERIFY_IS_EQUAL(cod.info(), Success);
  VERIFY_IS_EQUAL(cod.rank(), Index(0));
  VERIFY_IS_EQUAL(qr_calls, callsBefore);
  VERIFY_IS_EQUAL(geqp3_calls, geqp3Before);
}

template <typename Scalar>
void qr_lapacke_empty() {
  using ColMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using RowMatrix = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
  check_qr_lapacke_empty<ColMatrix>(0, 0);
  check_qr_lapacke_empty<ColMatrix>(0, 3);
  check_qr_lapacke_empty<ColMatrix>(3, 0);
  check_qr_lapacke_empty<RowMatrix>(0, 0);
  check_qr_lapacke_empty<RowMatrix>(0, 3);
  check_qr_lapacke_empty<RowMatrix>(3, 0);
}

// xLANHE takes the modulus of a coefficient, which can overflow for finite components.
template <int>
void selfadjoint_lapacke_overflow() {
  const double highest = NumTraits<double>::highest();
  MatrixXcd A = MatrixXcd::Zero(2, 2);
  for (const double scale : {0.9, 0.6, 0.1}) {
    A(1, 0) = std::complex<double>(scale * highest, scale * highest);
    const SelfAdjointEigenSolver<MatrixXcd> eig(A);
    const double expected = scale * std::sqrt(2.0);  // The largest eigenvalue / highest.
    const bool overflows = expected > 1;
    VERIFY_IS_EQUAL(eig.info(), overflows ? NumericalIssue : Success);
    VERIFY_IS_EQUAL((numext::isinf)(eig.eigenvalues()(1)), overflows);
    if (!overflows) VERIFY_IS_APPROX(eig.eigenvalues()(1) / highest, expected);
  }
  // The strictly upper triangle is not input.
  A(0, 1) = std::numeric_limits<double>::quiet_NaN();
  VERIFY_IS_EQUAL(SelfAdjointEigenSolver<MatrixXcd>(A).info(), Success);
  // A NaN eigenvalue is no result, whatever info says.
  A(1, 0) = std::numeric_limits<double>::infinity();
  const SelfAdjointEigenSolver<MatrixXcd> failed(A);
  VERIFY_IS_EQUAL(failed.info(), NoConvergence);
  VERIFY((numext::isnan)(failed.eigenvalues()(1)));
  // A 1 x 1 matrix does not reach LAPACK.
  for (const double x : {2.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    const SelfAdjointEigenSolver<MatrixXcd> eig(MatrixXcd::Constant(1, 1, x));
    VERIFY_IS_EQUAL(eig.info(), x == 2 ? Success : NoConvergence);
    VERIFY_IS_EQUAL((numext::isnan)(eig.eigenvalues()(0)), x != 2);
  }
}

EIGEN_DECLARE_TEST(inplace_decomposition_lapacke) {
  CALL_SUBTEST_1(selfadjoint_lapacke_overflow<0>());
  CALL_SUBTEST_2(inplace_plain_lapacke_dispatch<ColMajor>());
  CALL_SUBTEST_3(inplace_plain_lapacke_dispatch<RowMajor>());
  CALL_SUBTEST_2(empty_lapacke_input<ColMajor>());
  CALL_SUBTEST_3(empty_lapacke_input<RowMajor>());
  CALL_SUBTEST_1(colpiv_qr_lapacke_rejected_input<0>());
  CALL_SUBTEST_2(schur_lapacke_rejected_input<ColMajor>());
  CALL_SUBTEST_2(schur_lapacke_tiny_input<ColMajor>());
  CALL_SUBTEST_3(schur_lapacke_rejected_input<RowMajor>());
  CALL_SUBTEST_3(schur_lapacke_tiny_input<RowMajor>());
  CALL_SUBTEST_6(qr_lapacke_empty<float>());
  CALL_SUBTEST_8(qr_lapacke_empty<double>());
  CALL_SUBTEST_9(qr_lapacke_empty<std::complex<float>>());
  CALL_SUBTEST_10(qr_lapacke_empty<std::complex<double>>());
  CALL_SUBTEST_7(inplace_lapacke_inner_stride<ColMajor>());
  CALL_SUBTEST_7(inplace_lapacke_inner_stride<RowMajor>());
}
