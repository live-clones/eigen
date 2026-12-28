// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2016 Benoit Steiner <benoit.steiner.goog@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_TEST_NO_LONGDOUBLE

#define EIGEN_USE_GPU

#include "main.h"
#include <contrib/Eigen/Tensor>

using Eigen::Tensor;

template <typename T>
void test_cuda_complex_cwise_ops() {
  const int kNumItems = 2;
  std::size_t complex_bytes = kNumItems * sizeof(std::complex<T>);

  std::complex<T>* d_in1;
  std::complex<T>* d_in2;
  std::complex<T>* d_out;
  cudaMalloc((void**)(&d_in1), complex_bytes);
  cudaMalloc((void**)(&d_in2), complex_bytes);
  cudaMalloc((void**)(&d_out), complex_bytes);

  Eigen::GpuStreamDevice stream;
  Eigen::GpuDevice gpu_device(&stream);

  Eigen::TensorMap<Eigen::Tensor<std::complex<T>, 1, 0, int>, Eigen::Aligned> gpu_in1(d_in1, kNumItems);
  Eigen::TensorMap<Eigen::Tensor<std::complex<T>, 1, 0, int>, Eigen::Aligned> gpu_in2(d_in2, kNumItems);
  Eigen::TensorMap<Eigen::Tensor<std::complex<T>, 1, 0, int>, Eigen::Aligned> gpu_out(d_out, kNumItems);

  const std::complex<T> a(static_cast<T>(3.14), static_cast<T>(2.7));
  const std::complex<T> b(static_cast<T>(-10.6), static_cast<T>(1.4));

  gpu_in1.device(gpu_device) = gpu_in1.constant(a);
  gpu_in2.device(gpu_device) = gpu_in2.constant(b);

  enum CwiseOp { Add = 0, Sub, Mul, Div, Neg, NbOps };

  Tensor<std::complex<T>, 1, 0, int> actual(kNumItems);
  for (int op = Add; op < NbOps; op++) {
    std::complex<T> expected;
    switch (static_cast<CwiseOp>(op)) {
      case Add:
        gpu_out.device(gpu_device) = gpu_in1 + gpu_in2;
        expected = a + b;
        break;
      case Sub:
        gpu_out.device(gpu_device) = gpu_in1 - gpu_in2;
        expected = a - b;
        break;
      case Mul:
        gpu_out.device(gpu_device) = gpu_in1 * gpu_in2;
        expected = a * b;
        break;
      case Div:
        gpu_out.device(gpu_device) = gpu_in1 / gpu_in2;
        expected = a / b;
        break;
      case Neg:
        gpu_out.device(gpu_device) = -gpu_in1;
        expected = -a;
        break;
      case NbOps:
        break;
    }
    assert(cudaMemcpyAsync(actual.data(), d_out, complex_bytes, cudaMemcpyDeviceToHost, gpu_device.stream()) ==
           cudaSuccess);
    assert(cudaStreamSynchronize(gpu_device.stream()) == cudaSuccess);

    for (int i = 0; i < kNumItems; ++i) {
      VERIFY_IS_APPROX(actual(i), expected);
    }
  }

  cudaFree(d_in1);
  cudaFree(d_in2);
  cudaFree(d_out);
}

// Compares z.pow(n) on the device with the host's. Either is within about half an epsilon of z^n, relative to |z^n|.
template <typename T>
void test_cuda_complex_pow_integer_exponent() {
  using Complex = std::complex<T>;
  const int size = 64;
  Tensor<Complex, 1, 0, int> in(size), actual(size), expected(size);
  Complex* d_in;
  Complex* d_out;
  cudaMalloc((void**)(&d_in), size * sizeof(Complex));
  cudaMalloc((void**)(&d_out), size * sizeof(Complex));
  Eigen::GpuStreamDevice stream;
  Eigen::GpuDevice gpu_device(&stream);
  Eigen::TensorMap<Tensor<Complex, 1, 0, int>, Eigen::Aligned> gpu_in(d_in, size), gpu_out(d_out, size);

  for (int exponent : {-1000, -100, -3, -1, 3, 100, 1000}) {
    // |z|^n lies in 2^[-50, 50].
    const T range = T(numext::mini(1.0, 50.0 / numext::abs(exponent)));
    for (int i = 0; i < size; ++i) {
      in(i) = std::polar(std::exp2(internal::random<T>(-range, range)), internal::random<T>(T(-EIGEN_PI), T(EIGEN_PI)));
    }
    expected = in.pow(exponent);
    cudaMemcpy(d_in, in.data(), size * sizeof(Complex), cudaMemcpyHostToDevice);
    gpu_out.device(gpu_device) = gpu_in.pow(exponent);
    gpu_device.synchronize();
    cudaMemcpy(actual.data(), d_out, size * sizeof(Complex), cudaMemcpyDeviceToHost);
    for (int i = 0; i < size; ++i) {
      VERIFY(std::abs(actual(i) - expected(i)) <= T(2) * NumTraits<T>::epsilon() * std::abs(expected(i)));
    }
  }

  cudaFree(d_in);
  cudaFree(d_out);
}

EIGEN_DECLARE_TEST(test_tensor_complex_cwise_ops) {
  CALL_SUBTEST(test_cuda_complex_cwise_ops<float>());
  CALL_SUBTEST(test_cuda_complex_cwise_ops<double>());
  CALL_SUBTEST(test_cuda_complex_pow_integer_exponent<float>());
  CALL_SUBTEST(test_cuda_complex_pow_integer_exponent<double>());
}
