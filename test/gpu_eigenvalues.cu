// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015-2016 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// Self-adjoint eigenvalues in device code.

#define EIGEN_TEST_NO_LONGDOUBLE
#define EIGEN_DEFAULT_DENSE_INDEX_TYPE int

#define EIGEN_USE_GPU
#include "main.h"
#include "gpu_common.h"

#include <Eigen/Eigenvalues>

template <typename T>
struct eigenvalues_direct {
  EIGEN_DEVICE_FUNC void operator()(int i, const typename T::Scalar* in, typename T::Scalar* out) const {
    using namespace Eigen;
    using Vec = Matrix<typename T::Scalar, T::RowsAtCompileTime, 1>;
    T M(in + i);
    Map<Vec> res(out + i * Vec::MaxSizeAtCompileTime);
    T A = M * M.adjoint();
    SelfAdjointEigenSolver<T> eig;
    eig.computeDirect(A);
    res = eig.eigenvalues();
  }
};

template <typename T>
struct eigenvalues {
  EIGEN_DEVICE_FUNC void operator()(int i, const typename T::Scalar* in, typename T::Scalar* out) const {
    using namespace Eigen;
    using Vec = Matrix<typename T::Scalar, T::RowsAtCompileTime, 1>;
    T M(in + i);
    Map<Vec> res(out + i * Vec::MaxSizeAtCompileTime);
    T A = M * M.adjoint();
    SelfAdjointEigenSolver<T> eig;
    eig.compute(A);
    res = eig.eigenvalues();
  }
};

EIGEN_DECLARE_TEST(gpu_eigenvalues) {
  ei_test_init_gpu();

  constexpr int nthreads = 100;
  VectorXf in, out;
  init_gpu_buffers(nthreads, in, out);
  VectorXcf cfin, cfout;
  init_gpu_buffers(nthreads, cfin, cfout);

  CALL_SUBTEST(run_and_compare_to_gpu(eigenvalues_direct<Matrix3f>(), nthreads, in, out));
  CALL_SUBTEST(run_and_compare_to_gpu(eigenvalues_direct<Matrix2f>(), nthreads, in, out));
#if EIGEN_COMP_NVCC && !EIGEN_COMP_MSVC
  // The solver instantiates a call to a host function that it never reaches, which other device compilers reject. MSVC
  // rejects the operator += between complex values in the rank-2 update.
  // The iterative solver needs more than the default stack of 1 KiB per thread.
  VERIFY(cudaDeviceSetLimit(cudaLimitStackSize, 8192) == cudaSuccess);
  CALL_SUBTEST(run_and_compare_to_gpu(eigenvalues<Matrix3cf>(), nthreads, cfin, cfout));
#endif
}
