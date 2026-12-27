// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015-2016 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// Triangular views in device code: products, solves, updates and copies.

#define EIGEN_TEST_NO_LONGDOUBLE
#define EIGEN_DEFAULT_DENSE_INDEX_TYPE int

#define EIGEN_USE_GPU
#include "main.h"
#include "gpu_common.h"

template <int Order>
struct scaled_structured_product {
  EIGEN_DEVICE_FUNC void operator()(int i, const float* in, float* out) const {
    using Mat = Eigen::Matrix<float, 3, 3, Order>;
    const Eigen::Map<const Mat> matrix(in + i);
    Eigen::Map<Mat> result(out + i * 9);
    result.noalias() = 3.0f * (matrix.template triangularView<Eigen::UnitLower>() * matrix.diagonal().asDiagonal());
    result += 2.0f * (matrix.diagonal().asDiagonal() * matrix) + Mat::Zero();
  }
};

// The device multiplies coefficient by coefficient at every size, where the host packs for Size = 9.
template <typename Scalar, int Order, int Size = 9>
struct triangular_products {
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

    r0.noalias() = a.template triangularView<Lower>() * b;
    r0 -= (a.adjoint().template triangularView<StrictlyLower>() * b.conjugate()) * s;
    r1.noalias() = b * (s * a).template triangularView<UnitUpper>();
    r1.noalias() += Map<const DynamicMat>(b.data(), Size, Size) *
                    Map<const DynamicMat>(a.data(), Size, Size).template triangularView<Upper>();
    r2 = a.template triangularView<Lower>() * b.template triangularView<Upper>();
    r2 += a.template triangularView<UnitLower>() * b.template selfadjointView<Upper>();
    r2 += b.template selfadjointView<Lower>() * a.template triangularView<Upper>();
    // Two views of the same part have their own kernel on the host.
    r2 += a.template triangularView<Lower>() * b.template triangularView<UnitLower>();
    r2.noalias() -= (s * a).template triangularView<Upper>() * b.template triangularView<Upper>() *
                    a.adjoint().template triangularView<StrictlyUpper>();

    v0.noalias() = a.template triangularView<Upper>() * x;
    v1.noalias() = (s * a).template triangularView<UnitLower>() * b.row(1).adjoint();
    v2.transpose().noalias() = x.adjoint() * a.template triangularView<Lower>();
    Map<DynamicVec>(v3.data(), Size).noalias() =
        Map<const DynamicMat>(a.data(), Size, Size).template triangularView<Lower>() *
        Map<const DynamicVec>(x.data(), Size);
  }
};

// The device solves one coefficient at a time, where the host runs its kernels for Size = 9.
template <typename Scalar, int Order, int Size = 9>
struct triangular_solves {
  EIGEN_DEVICE_FUNC void operator()(int i, const Scalar* in, Scalar* out) const {
    using namespace Eigen;
    using Mat = Matrix<Scalar, Size, Size, Order>;
    using Vec = Matrix<Scalar, Size, 1>;
    using DynamicMat = Matrix<Scalar, Dynamic, Dynamic, Order>;
    using DynamicVec = Matrix<Scalar, Dynamic, 1>;
    Mat a = Map<const Mat>(in + i);
    a.diagonal().array() += Scalar(Size);
    const Map<const Mat> b(in + i + 1);
    const Map<const Vec> x(in + i + 2);
    const Scalar s = in[i];
    Map<Mat> r0(out + 512 * i), r1(r0.data() + a.size()), r2(r1.data() + a.size()), r3(r2.data() + a.size());
    Map<Vec> v0(r3.data() + a.size()), v1(v0.data() + Size), v2(v1.data() + Size);

    r0 = a.template triangularView<Lower>().solve(b);
    r1 = a.adjoint().template triangularView<Lower>().template solve<OnTheRight>(b);
    r2 = (s * a).template triangularView<UnitUpper>().solve(b);
    r3 = b;
    Map<const DynamicMat>(a.data(), Size, Size)
        .template triangularView<Upper>()
        .template solveInPlace<OnTheRight>(Map<DynamicMat>(r3.data(), Size, Size));
    const auto upper = a.template triangularView<Upper>();
    r0 += (upper * upper).solve(b);
    r1 += (upper * upper).template solve<OnTheRight>(b);

    v0 = a.template triangularView<Upper>().solve(x);
    v1.transpose() = x.transpose();
    a.template triangularView<UnitLower>().template solveInPlace<OnTheRight>(v1.transpose());
    v2 = x;
    Map<const DynamicMat>(a.data(), Size, Size)
        .template triangularView<Lower>()
        .solveInPlace(Map<DynamicVec>(v2.data(), Size));

    // A fixed-size vector of up to 8 coefficients is solved by the unrolled solver.
    Map<Matrix<Scalar, 1, 4>> v3(v2.data() + Size);
    v3 = x.template head<4>().transpose();
    a.template topLeftCorner<4, 4>().template triangularView<Upper>().template solveInPlace<OnTheRight>(v3);
    // These views have no linear access.
    a.template topLeftCorner<4, 4>().template triangularView<Lower>().template solveInPlace<OnTheRight>(
        v3.colwise().reverse());
    Map<Matrix<Scalar, 4, 1>> v4(v3.data() + 4);
    v4 = x.template tail<4>();
    a.template topLeftCorner<4, 4>().template triangularView<Upper>().solveInPlace(v4.rowwise().reverse());
  }
};

template <typename Scalar, int Order, int Size = 9>
struct triangular_updates {
  EIGEN_DEVICE_FUNC void operator()(int i, const Scalar* in, Scalar* out) const {
    using namespace Eigen;
    using Mat = Matrix<Scalar, Size, Size, Order>;
    using Vec = Matrix<Scalar, Size, 1>;
    using DynamicMat = Matrix<Scalar, Dynamic, Dynamic, Order>;
    const Map<const Mat> a(in + i), b(in + i + 1);
    const Map<const Vec> x(in + i + 2);
    const Scalar s = in[i];
    Map<Mat> r0(out + 512 * i), r1(r0.data() + a.size()), r2(r1.data() + a.size()), r3(r2.data() + a.size());

    r0.setZero();
    r0.template selfadjointView<Lower>().rankUpdate(x, s);
    r0.template selfadjointView<Upper>().rankUpdate(s * b.row(1));
    r1.setZero();
    r1.template selfadjointView<Upper>().rankUpdate(a.adjoint(), s);
    Map<DynamicMat>(r1.data(), Size, Size)
        .template selfadjointView<Lower>()
        .rankUpdate(Map<const DynamicMat>(b.data(), Size, Size));
    r2.setZero();
    r2.template triangularView<Lower>() = a * b;
    r2.template triangularView<StrictlyUpper>() += s * a * b.adjoint();
    r3.setZero();
    r3.template triangularView<Upper>() = x * b.row(0);
    r3.template triangularView<Lower>() -= x * (s * x).adjoint();
    r3.template triangularView<Upper>() += a.template triangularView<Lower>() * b;
    r3.template triangularView<StrictlyLower>() -= s * (a * b.template triangularView<UnitUpper>());
    r3.template triangularView<Upper>() += a.template triangularView<Upper>() * b.template triangularView<Upper>();
    r3.template selfadjointView<Lower>().rankUpdate(b.template leftCols<Dynamic>(0),
                                                    Scalar(NumTraits<Scalar>::infinity()));
  }
};

// The copy constructors of the structured plain types are device-callable.
struct structured_copies {
  EIGEN_DEVICE_FUNC void operator()(int i, const float* in, float* out) const {
    using namespace Eigen;
    const DiagonalMatrix<float, 3> d(in[i], in[i + 1], in[i + 2]);
    const DiagonalMatrix<float, 3> diagonalCopy(d);
    const SkewSymmetricMatrix3<float> s(in[i + 3], in[i + 4], in[i + 5]);
    const SkewSymmetricMatrix3<float> skewCopy(s);
    Map<Vector3f>(out + i * 6) = diagonalCopy.diagonal();
    Map<Vector3f>(out + i * 6 + 3) = skewCopy.vector();
  }
};

EIGEN_DECLARE_TEST(gpu_triangular) {
  ei_test_init_gpu();

  constexpr int nthreads = 100;
  VectorXf in, out;
  init_gpu_buffers(nthreads, in, out);
  VectorXcf cfin, cfout;
  init_gpu_buffers(nthreads, cfin, cfout);

  CALL_SUBTEST(run_and_compare_to_gpu(scaled_structured_product<RowMajor>(), nthreads, in, out));
  CALL_SUBTEST(run_and_compare_to_gpu(scaled_structured_product<ColMajor>(), nthreads, in, out));

  CALL_SUBTEST((run_and_compare_to_gpu(triangular_products<float, ColMajor>(), nthreads, in, out)));
  CALL_SUBTEST((run_and_compare_to_gpu(triangular_products<std::complex<float>, RowMajor>(), nthreads, cfin, cfout)));
  CALL_SUBTEST((run_and_compare_to_gpu(triangular_solves<float, ColMajor>(), nthreads, in, out)));
  CALL_SUBTEST((run_and_compare_to_gpu(triangular_solves<std::complex<float>, RowMajor>(), nthreads, cfin, cfout)));
  CALL_SUBTEST((run_and_compare_to_gpu(triangular_updates<float, ColMajor>(), nthreads, in, out)));
  CALL_SUBTEST((run_and_compare_to_gpu(triangular_updates<std::complex<float>, RowMajor>(), nthreads, cfin, cfout)));
  CALL_SUBTEST(run_and_compare_to_gpu(structured_copies(), nthreads, in, out));
}
