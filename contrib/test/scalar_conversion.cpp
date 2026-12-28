// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifdef __clang__
#pragma clang diagnostic push
#if __has_warning("-Wimplicit-int-float-conversion")
#pragma clang diagnostic error "-Wimplicit-int-float-conversion"
#endif
#define EIGEN_WARNINGS_DISABLED
#endif
#include "main.h"
#include <Eigen/LU>
#include <Eigen/SparseLU>
#include <contrib/Eigen/AutoDiff>
#include <contrib/Eigen/FFT>
#include <contrib/Eigen/Polynomials>
#include <contrib/Eigen/Splines>
#include <contrib/Eigen/Tensor>
#ifdef __clang__
#undef EIGEN_WARNINGS_DISABLED
#endif

template <typename Scalar>
void fft_conversion() {
  FFT<Scalar> fft;
  for (int size : {7, 8, 15, 16}) {
    Matrix<Scalar, Dynamic, 1> input = Matrix<Scalar, Dynamic, 1>::Random(size);
    Matrix<std::complex<Scalar>, Dynamic, 1> spectrum;
    Matrix<Scalar, Dynamic, 1> recovered;
    fft.fwd(spectrum, input);
    fft.inv(recovered, spectrum);
    VERIFY_IS_APPROX(input, recovered);
    Matrix<std::complex<Scalar>, Dynamic, 1> complex_input = input.template cast<std::complex<Scalar>>();
    Matrix<std::complex<Scalar>, Dynamic, 1> complex_recovered;
    fft.fwd(spectrum, complex_input);
    fft.inv(complex_recovered, spectrum);
    VERIFY_IS_APPROX(complex_input, complex_recovered);
  }
}

template <typename Expression>
void tensor_conversion_cost(const Expression& expression) {
  DefaultDevice device;
  TensorEvaluator<const Expression, DefaultDevice> evaluator(expression, device);
  VERIFY(evaluator.costPerCoeff(true).compute_cycles() >= 0.0);
}

EIGEN_DECLARE_TEST(scalar_conversion) {
  fft_conversion<float>();
  fft_conversion<double>();
  using Active = AutoDiffScalar<VectorXf>;
  int value = 7;
  VERIFY_IS_EQUAL(Active(value).value(), 7.0f);
  const Matrix<Active, Dynamic, 1> active_empty(0);
  VERIFY_IS_EQUAL(active_empty.sum().value(), 0.0f);
  VERIFY_IS_EQUAL(active_empty.prod().value(), 1.0f);
  MatrixXcf matrix = MatrixXcf::Identity(3, 3);
  VERIFY_IS_APPROX(matrix.partialPivLu().rcond(), 1.0f);
  Vector3f polynomial;
  polynomial << 1.0f, 2.0f, 3.0f;
  const std::complex<float> x(2.0f, 1.0f);
  VERIFY_IS_APPROX(poly_eval(polynomial, x), std::complex<float>(1.0f) + 2.0f * x + 3.0f * x * x);
  ArrayXf parameters = ArrayXf::LinSpaced(4, 0.0f, 1.0f);
  ArrayXf indices(2);
  indices << 0.0f, 3.0f;
  ArrayXf knots;
  KnotAveragingWithDerivatives(parameters, 3, indices, knots);
  VERIFY_IS_EQUAL(knots(0), 0.0f);
  VERIFY_IS_EQUAL(knots(knots.size() - 1), 1.0f);
  ArrayXi integer_indices(2);
  integer_indices << 0, 3;
  ArrayXf integer_knots;
  KnotAveragingWithDerivatives(parameters, 3, integer_indices, integer_knots);
  VERIFY((integer_knots == knots).all());
  Tensor<float, 2> a(4, 4), b(4, 4), kernel(2, 2);
  array<int, 2> axes{{0, 1}};
  array<int, 1> reduce{{0}};
  array<std::pair<Index, Index>, 2> padding{{{1, 1}, {1, 1}}};
  tensor_conversion_cost(a.concatenate(b, 0));
  tensor_conversion_cost(a.convolve(kernel, axes));
  tensor_conversion_cost(a.pad(padding));
  tensor_conversion_cost(a.sum(reduce));
}

#ifdef __clang__
#pragma clang diagnostic pop
#endif
