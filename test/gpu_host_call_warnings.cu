// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// EIGEN_SHOW_HOST_CALL_WARNINGS keeps Eigen from hiding nvcc's warnings 20011 and 20014. They are errors here, so a
// call to a host function in one of the operations below fails the build.
#define EIGEN_SHOW_HOST_CALL_WARNINGS
#if defined(__NVCC__) && defined(__CUDACC__)
#pragma nv_diag_error 20011, 20014
#endif
#define EIGEN_USE_GPU
#include "main.h"
#include "gpu_common.h"
#include <Eigen/Geometry>
#include <Eigen/Jacobi>
#include <Eigen/LU>

template <typename Scalar>
struct supported_operations {
  static constexpr int kInputs = 12;
  static constexpr int kOutputs = 31;

  EIGEN_DEVICE_FUNC void operator()(int, const Scalar* in, Scalar* out) const {
    using Matrix3 = Matrix<Scalar, 3, 3>;
    using Vector3 = Matrix<Scalar, 3, 1>;
    const Map<const Matrix3> a(in);
    const Map<const Vector3> x(in + 9);
    const Map<const Matrix<Scalar, Dynamic, Dynamic>> dynamic_a(in, 3, 3);
    const Map<const Matrix<Scalar, Dynamic, 1>> dynamic_x(in + 9, 3);

    Map<Matrix<Scalar, Dynamic, 1>>(out, 3).noalias() = dynamic_a * dynamic_x;
    Map<Matrix<Scalar, 1, Dynamic>>(out + 3, 3).noalias() = dynamic_x.transpose() * dynamic_a;
    Map<Matrix3> inverse(out + 6);
    inverse = a.inverse();
    out[15] = a.determinant();
    Map<Vector3> solution(out + 16);
    solution = a.template triangularView<Lower>().solve(x);
    JacobiRotation<Scalar> rotation;
    rotation.makeJacobi(numext::real(in[0]), in[1], numext::real(in[4]));
    out[19] = rotation.c();
    out[20] = rotation.s();
    // Without an off-diagonal entry, the rotation is the identity.
    rotation.makeJacobi(numext::real(in[0]), Scalar(0), numext::real(in[4]));
    out[21] = rotation.c();
    Map<Vector3> cross(out + 22);
    cross = a.col(0).cross(x);
    Map<Matrix<Scalar, Dynamic, 1>>(out + 25, 3).noalias() = dynamic_a.template triangularView<Upper>() * dynamic_x;
    Map<Matrix<Scalar, Dynamic, 1>>(out + 28, 3).noalias() =
        dynamic_a.transpose().template triangularView<Upper>() * dynamic_x;
  }
};

template <typename Scalar>
void test_supported_operations() {
  using Kernel = supported_operations<Scalar>;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  Vector in(static_cast<int>(Kernel::kInputs));
  in << Scalar(4), Scalar(1), Scalar(2), Scalar(-1), Scalar(5), Scalar(1), Scalar(3), Scalar(-2), Scalar(6), Scalar(1),
      Scalar(-2), Scalar(3);
  Vector cpu = Vector::Zero(static_cast<int>(Kernel::kOutputs));
  Vector gpu = cpu;
  run_on_cpu(Kernel(), 1, in, cpu);
  run_on_gpu(Kernel(), 1, in, gpu);
  VERIFY_IS_APPROX(cpu, gpu);
}

EIGEN_DECLARE_TEST(gpu_host_call_warnings) {
  ei_test_init_gpu();
  CALL_SUBTEST(test_supported_operations<float>());
  CALL_SUBTEST(test_supported_operations<double>());
  CALL_SUBTEST(test_supported_operations<std::complex<float>>());
}
