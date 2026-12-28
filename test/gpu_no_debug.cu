// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Compiles as a release build of user code does: without assertions and, through EIGEN_TESTING_PLAINOBJECT_CTOR,
// without the EIGEN_INTERNAL_DEBUGGING that main.h otherwise defines. Matrix is then trivially default constructible,
// and before C++20 nvcc rejects a constexpr constructor that leaves such a base uninitialized.
#define EIGEN_NO_DEBUG
#define EIGEN_TESTING_PLAINOBJECT_CTOR
#define EIGEN_USE_GPU
#include "main.h"
#include "gpu_common.h"

#ifndef EIGEN_INITIALIZE_COEFFS
static_assert(std::is_trivially_default_constructible<Eigen::Vector3f>::value,
              "This test requires a trivially default constructible Matrix.");
#endif

template <typename Scalar>
struct matrix_constructors {
  static constexpr int kOutputs = 21;

  EIGEN_DEVICE_FUNC void operator()(int, const Scalar* in, Scalar* out) const {
    const Matrix<Scalar, 1, 1> coeffs1(in[0]);
    const Matrix<Scalar, 2, 1> coeffs2(in[0], in[1]);
    const Matrix<Scalar, 3, 1> coeffs3(in[0], in[1], in[2]);
    const Matrix<Scalar, 4, 1> coeffs4(in[0], in[1], in[2], in[3]);
    const Matrix<Scalar, 5, 1> coeffs5(in[0], in[1], in[2], in[3], in[4]);
    const Matrix<Scalar, 3, 1> from_pointer(in);
    const Matrix<Scalar, 3, 1> from_expression(coeffs3 + from_pointer);
    out[0] = coeffs1(0);
    Map<Matrix<Scalar, 2, 1>>(out + 1) = coeffs2;
    Map<Matrix<Scalar, 3, 1>>(out + 3) = coeffs3;
    Map<Matrix<Scalar, 4, 1>>(out + 6) = coeffs4;
    Map<Matrix<Scalar, 5, 1>>(out + 10) = coeffs5;
    Map<Matrix<Scalar, 3, 1>>(out + 15) = from_pointer;
    Map<Matrix<Scalar, 3, 1>>(out + 18) = from_expression;
  }
};

template <typename Scalar>
void test_matrix_constructors() {
  using Kernel = matrix_constructors<Scalar>;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  Vector in(5), expected(static_cast<int>(Kernel::kOutputs));
  in << Scalar(1), Scalar(2), Scalar(3), Scalar(4), Scalar(5);
  expected << in.head(1), in.head(2), in.head(3), in.head(4), in, in.head(3), Scalar(2) * in.head(3);

  Vector cpu = Vector::Zero(expected.size());
  Vector gpu = cpu;
  run_on_cpu(Kernel(), 1, in, cpu);
  run_on_gpu(Kernel(), 1, in, gpu);
  VERIFY_IS_CWISE_EQUAL(cpu, expected);
  VERIFY_IS_CWISE_EQUAL(gpu, expected);
}

EIGEN_DECLARE_TEST(gpu_no_debug) {
  ei_test_init_gpu();
  CALL_SUBTEST(test_matrix_constructors<float>());
  CALL_SUBTEST(test_matrix_constructors<double>());
  CALL_SUBTEST(test_matrix_constructors<int>());
  CALL_SUBTEST(test_matrix_constructors<std::complex<float>>());
}
