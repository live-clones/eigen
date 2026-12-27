// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015-2016 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// Self-adjoint views in device code: products, updates, permutations and norms.

#define EIGEN_TEST_NO_LONGDOUBLE
#define EIGEN_DEFAULT_DENSE_INDEX_TYPE int

#define EIGEN_USE_GPU
#include "main.h"
#include "gpu_common.h"

template <typename MatrixType, int UpLo>
struct selfadjoint_permutation {
  EIGEN_DEVICE_FUNC void operator()(int i, const typename MatrixType::Scalar* in,
                                    typename MatrixType::Scalar* out) const {
    using namespace Eigen;
    MatrixType matrix = Map<const MatrixType>(in + i);
    PermutationMatrix<4> permutation;
    permutation.indices() << 1, 3, 0, 2;
    matrix.template selfadjointView<UpLo>().applyPermutation(permutation);
    Map<MatrixType>(out + 48 * i) = matrix;
    matrix.template selfadjointView<UpLo>().applyPermutation(permutation.inverse());
    Map<MatrixType>(out + 48 * i + 16) = matrix;
    matrix.template selfadjointView<UpLo>().applyTransposition(3, 0);
    Map<MatrixType>(out + 48 * i + 32) = matrix;
  }
};

template <int Order>
struct scaled_selfadjoint_diagonal_product {
  EIGEN_DEVICE_FUNC void operator()(int i, const std::complex<float>* in, std::complex<float>* out) const {
    using Scalar = std::complex<float>;
    using Mat = Eigen::Matrix<Scalar, 3, 3, Order>;
    const Eigen::Map<const Mat> matrix(in + i);
    const Eigen::Vector3cf diagonal = Eigen::Vector3cf::Constant(Scalar(2, 1));
    const Scalar alpha(2, 3);
    Eigen::Map<Mat> result(out + i * 9);
    result = (alpha * matrix.template selfadjointView<Eigen::Lower>()) * diagonal.asDiagonal() + Mat::Zero();
    result += diagonal.asDiagonal() * (alpha * matrix.template selfadjointView<Eigen::Upper>()) + Mat::Zero();
  }
};

template <typename Scalar, int Order, int Size = 9>
struct selfadjoint_products {
  EIGEN_DEVICE_FUNC void operator()(int i, const Scalar* in, Scalar* out) const {
    using namespace Eigen;
    using Mat = Matrix<Scalar, Size, Size, Order>;
    using Vec = Matrix<Scalar, Size, 1>;
    using DynamicMat = Matrix<Scalar, Dynamic, Dynamic, Order>;
    using DynamicVec = Matrix<Scalar, Dynamic, 1>;
    const Map<const Mat> a(in + i), b(in + i + 1);
    const Map<const Vec> x(in + i + 2);
    const Scalar s = in[i];
    Map<Mat> r0(out + 512 * i), r1(r0.data() + a.size()), r2(r1.data() + a.size());
    Map<Vec> v0(r2.data() + a.size()), v1(v0.data() + Size), v2(v1.data() + Size), v3(v2.data() + Size);

    r0.noalias() = a.template selfadjointView<Lower>() * b;
    r0 -= (a.adjoint().template selfadjointView<Lower>() * b.conjugate()) * s;
    r1.noalias() = b * (s * a).template selfadjointView<Upper>();
    r1.noalias() += Map<const DynamicMat>(b.data(), Size, Size) *
                    Map<const DynamicMat>(a.data(), Size, Size).template selfadjointView<Lower>();
    r2 = a.template selfadjointView<Lower>() * b.template selfadjointView<Upper>();

    v0.noalias() = a.template selfadjointView<Upper>() * x;
    v1.noalias() = (s * a).template selfadjointView<Lower>() * b.row(1).adjoint();
    v2.transpose().noalias() = x.adjoint() * a.template selfadjointView<Lower>();
    Map<Matrix<Scalar, 1, Dynamic>>(v3.data(), Size).noalias() =
        Map<const DynamicVec>(x.data(), Size).transpose() *
        Map<const DynamicMat>(a.data(), Size, Size).template selfadjointView<Upper>();
  }
};

template <typename T, int UpLo>
struct selfadjoint_rank2_update {
  EIGEN_DEVICE_FUNC void operator()(int i, const typename T::Scalar* in, typename T::Scalar* out) const {
    using namespace Eigen;
    using Vec = Matrix<typename T::Scalar, T::RowsAtCompileTime, 1>;
    T M(in + i);
    Vec u(in + i + T::MaxSizeAtCompileTime);
    Vec v(in + i + T::MaxSizeAtCompileTime + Vec::MaxSizeAtCompileTime);
    Map<T> res(out + i * T::MaxSizeAtCompileTime);
    res = M;
    res.template selfadjointView<UpLo>().rankUpdate(u, v, typename T::Scalar(0.25));
  }
};

template <typename T, int UpLo>
struct selfadjoint_l1_norm {
  EIGEN_DEVICE_FUNC void operator()(int i, const typename T::Scalar* in, typename T::Scalar* out) const {
    using namespace Eigen;
    T M(in + i);
    // l1Norm() has a separate device implementation, so the host result is the reference.
    out[i] = M.template selfadjointView<UpLo>().l1Norm();
  }
};

EIGEN_DECLARE_TEST(gpu_selfadjoint) {
  ei_test_init_gpu();

  constexpr int nthreads = 100;
  VectorXf in, out;
  init_gpu_buffers(nthreads, in, out);
  VectorXcf cfin, cfout;
  init_gpu_buffers(nthreads, cfin, cfout);

  CALL_SUBTEST(run_and_compare_to_gpu(scaled_selfadjoint_diagonal_product<RowMajor>(), nthreads, cfin, cfout));
  CALL_SUBTEST(run_and_compare_to_gpu(scaled_selfadjoint_diagonal_product<ColMajor>(), nthreads, cfin, cfout));
  CALL_SUBTEST((run_and_compare_to_gpu(selfadjoint_products<float, ColMajor>(), nthreads, in, out)));
  CALL_SUBTEST((run_and_compare_to_gpu(selfadjoint_products<std::complex<float>, RowMajor>(), nthreads, cfin, cfout)));

  using Matrix6f = Matrix<float, 6, 6>;
  CALL_SUBTEST(run_and_compare_to_gpu(selfadjoint_rank2_update<Matrix4f, Lower>(), nthreads, in, out));
  CALL_SUBTEST(run_and_compare_to_gpu(selfadjoint_rank2_update<Matrix4f, Upper>(), nthreads, in, out));
  CALL_SUBTEST(run_and_compare_to_gpu(selfadjoint_rank2_update<Matrix6f, Lower>(), nthreads, in, out));
  CALL_SUBTEST(run_and_compare_to_gpu(selfadjoint_rank2_update<Matrix6f, Upper>(), nthreads, in, out));

  CALL_SUBTEST((run_and_compare_to_gpu(selfadjoint_permutation<Matrix4f, Lower>(), nthreads, in, out)));
  CALL_SUBTEST(
      (run_and_compare_to_gpu(selfadjoint_permutation<Matrix<float, 4, 4, RowMajor>, Upper>(), nthreads, in, out)));
  CALL_SUBTEST((run_and_compare_to_gpu(selfadjoint_permutation<Matrix4cf, Upper>(), nthreads, cfin, cfout)));
  CALL_SUBTEST((run_and_compare_to_gpu(selfadjoint_permutation<Matrix<std::complex<float>, 4, 4, RowMajor>, Lower>(),
                                       nthreads, cfin, cfout)));

  CALL_SUBTEST(run_and_compare_to_gpu(selfadjoint_l1_norm<Matrix4f, Lower>(), nthreads, in, out));
  CALL_SUBTEST(run_and_compare_to_gpu(selfadjoint_l1_norm<Matrix4f, Upper>(), nthreads, in, out));
  CALL_SUBTEST(run_and_compare_to_gpu(selfadjoint_l1_norm<Matrix6f, Lower>(), nthreads, in, out));
  CALL_SUBTEST(run_and_compare_to_gpu(selfadjoint_l1_norm<Matrix6f, Upper>(), nthreads, in, out));
}
