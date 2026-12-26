// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Built without nvcc's --expt-relaxed-constexpr, which every other GPU test gets. nvcc then only warns about device
// code that calls a constexpr function without EIGEN_DEVICE_FUNC, and the kernel can leave its output untouched or skip
// an assignment.
#define EIGEN_USE_GPU
#include "main.h"
#include "gpu_common.h"
#include <Eigen/Householder>

#if defined(__NVCC__) && defined(__CUDACC_RELAXED_CONSTEXPR__)
#error "This test must be compiled without --expt-relaxed-constexpr."
#endif

// The reflector of in[0..2] times a scale that selects one path of makeHouseholder: direct, or scaled because the
// squared norm underflows or overflows.
template <typename Scalar>
struct make_householder {
  EIGEN_DEVICE_FUNC void operator()(int i, const Scalar* in, Scalar* out) const {
    const Scalar tiny = numext::sqrt((std::numeric_limits<Scalar>::min)()) / Scalar(8);
    const Scalar scale = i == 0 ? Scalar(1) : i == 1 ? tiny : Scalar(1) / tiny;
    // A block inside a matrix, so that makeHouseholder unwinds a block of a block.
    Matrix<Scalar, 4, 2> m;
    m.setZero();
    m.template block<3, 1>(1, 1) = scale * Map<const Matrix<Scalar, 3, 1>>(in);
    Matrix<Scalar, 2, 1> essential;
    Scalar tau, beta;
    m.template block<3, 1>(1, 1).makeHouseholder(essential, tau, beta);
    Map<Matrix<Scalar, 4, 1>> result(out + 4 * i);
    result << tau, beta / scale, essential;
  }
};

// Assignments that ask is_constant_evaluated() which loop to run, with sizes that are only known at run time.
template <typename Scalar>
struct bounded_vector_assignment {
  EIGEN_DEVICE_FUNC void operator()(int, const Scalar* in, Scalar* out) const {
    using Vector = Matrix<Scalar, Dynamic, 1, ColMajor, 4, 1>;
    const Index size = in[0] == Scalar(0) ? 2 : 3;
    Vector x;
    x.resize(size);
    x.setConstant(in[1]);
    const Vector y = x + Map<const Vector>(in, size);
    Vector z;
    z = y;
    Map<Vector>(out, size) = z;
  }
};

template <typename Kernel, typename Scalar>
void compare_to_cpu(int n, int outputs) {
  Matrix<Scalar, Dynamic, 1> in(3), cpu, gpu;
  in << Scalar(0.75), Scalar(1.5), Scalar(-2);
  cpu.setConstant(outputs, Scalar(-7));
  gpu = cpu;
  run_on_cpu(Kernel(), n, in, cpu);
  run_on_gpu(Kernel(), n, in, gpu);
  VERIFY((cpu.array() != Scalar(-7)).all());
  VERIFY_IS_CWISE_APPROX(gpu, cpu);
}

EIGEN_DECLARE_TEST(gpu_no_relaxed_constexpr) {
  ei_test_init_gpu();
  CALL_SUBTEST((compare_to_cpu<make_householder<float>, float>(3, 12)));
  CALL_SUBTEST((compare_to_cpu<make_householder<double>, double>(3, 12)));
  CALL_SUBTEST((compare_to_cpu<bounded_vector_assignment<float>, float>(1, 3)));
  CALL_SUBTEST((compare_to_cpu<bounded_vector_assignment<double>, double>(1, 3)));
}
