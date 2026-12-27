// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015-2016 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// Eigen::half and bfloat16 in device code.

#define EIGEN_TEST_NO_LONGDOUBLE
#define EIGEN_DEFAULT_DENSE_INDEX_TYPE int

#define EIGEN_USE_GPU
#include "main.h"
#include "gpu_common.h"

#if defined(EIGEN_CUDACC)
// The four __shfl_*_sync(bfloat16) overloads of BFloat16.h move the 16 raw bits and return a bfloat16, not a float.
// The tensor reducers shuffle only float, double and half, so nothing else instantiates them.
struct bfloat16_shuffle_test {
  __device__ void operator()(int i, const numext::uint16_t* in, numext::uint16_t* out) const {
    const Eigen::bfloat16 v = numext::bit_cast<Eigen::bfloat16>(in[i]);
    const unsigned mask = 0xffffffffu;
    const auto from5 = __shfl_sync(mask, v, 5);
    const auto up3 = __shfl_up_sync(mask, v, 3);
    const auto down3 = __shfl_down_sync(mask, v, 3);
    const auto xor1 = __shfl_xor_sync(mask, v, 1);
    static_assert(std::is_same<decltype(from5), const Eigen::bfloat16>::value, "__shfl_sync(bfloat16)");
    static_assert(std::is_same<decltype(up3), const Eigen::bfloat16>::value, "__shfl_up_sync(bfloat16)");
    static_assert(std::is_same<decltype(down3), const Eigen::bfloat16>::value, "__shfl_down_sync(bfloat16)");
    static_assert(std::is_same<decltype(xor1), const Eigen::bfloat16>::value, "__shfl_xor_sync(bfloat16)");
    out[4 * i + 0] = numext::bit_cast<numext::uint16_t>(from5);
    out[4 * i + 1] = numext::bit_cast<numext::uint16_t>(up3);
    out[4 * i + 2] = numext::bit_cast<numext::uint16_t>(down3);
    out[4 * i + 3] = numext::bit_cast<numext::uint16_t>(xor1);
  }
};

void test_bfloat16_shuffle() {
  constexpr int warp = 32;  // one full warp: all 32 lanes take part in the shuffles
  Eigen::Array<numext::uint16_t, Eigen::Dynamic, 1> in(warp), out(4 * warp);
  // Distinct patterns with both the sign bit and the low byte set, so that a 8-bit or float-converted path fails.
  for (int i = 0; i < warp; ++i) in(i) = static_cast<numext::uint16_t>(0x8001u + 0x0f0fu * static_cast<unsigned>(i));
  out.setConstant(0xa5a5);

  run_on_gpu(bfloat16_shuffle_test(), warp, in, out);

#if !defined(EIGEN_GPU_COMPILE_PHASE)
  for (int i = 0; i < warp; ++i) {
    VERIFY_IS_EQUAL(out(4 * i + 0), in(5));
    VERIFY_IS_EQUAL(out(4 * i + 1), in(i >= 3 ? i - 3 : i));
    VERIFY_IS_EQUAL(out(4 * i + 2), in(i + 3 < warp ? i + 3 : i));
    VERIFY_IS_EQUAL(out(4 * i + 3), in(i ^ 1));
  }
#endif
}
#endif  // EIGEN_CUDACC

// Eigen::half != is true when either operand is NaN, on the device as on the host.
struct half_nan_not_equal_test {
  EIGEN_DEVICE_FUNC void operator()(int i, const float* in, float* out) const {
    EIGEN_UNUSED_VARIABLE(i);
    const Eigen::half nan(in[0]), one(in[1]);
    out[0] = float(nan != nan);
    out[1] = float(nan != one);
    out[2] = float(one != nan);
    out[3] = float(one != one);
  }
};

void test_half_nan_not_equal() {
  Eigen::ArrayXf in(2), out_ref(4), out_gpu(4);
  in << std::numeric_limits<float>::quiet_NaN(), 1.f;
  run_on_cpu(half_nan_not_equal_test(), 1, in, out_ref);
  run_on_gpu(half_nan_not_equal_test(), 1, in, out_gpu);
#if !defined(EIGEN_GPU_COMPILE_PHASE)
  VERIFY_IS_CWISE_EQUAL(out_gpu, Eigen::Array4f(1.f, 1.f, 1.f, 0.f));
  VERIFY_IS_CWISE_EQUAL(out_ref, out_gpu);
#endif
}

#if defined(EIGEN_HAS_GPU_FP16) && !defined(EIGEN_GPU_COMPILE_PHASE)
// Host-side check that converting between Eigen::half and the vendor __half type preserves the
// raw bits. This is a regression test for builds where Eigen::half stores a native fp16 type
// (e.g. __fp16 on arm64): the host phase used to perform numeric value conversions instead of
// bit reinterpretations, corrupting every raw-bit constant (NumTraits, numeric_limits, ...).
void test_half_raw_bit_interop() {
  const numext::uint16_t raw_bits[] = {0x0000, 0x3c00 /*1*/, 0x7c00 /*inf*/, 0x7e00 /*qNaN*/, 0xfbff /*lowest*/};
  for (int i = 0; i < 5; ++i) {
    const numext::uint16_t raw = raw_bits[i];
    const Eigen::half h = numext::bit_cast<Eigen::half>(raw);
    // Eigen::half -> __half must preserve the bits (sizeof(__half) == 2 on both CUDA and HIP).
    // Call the conversion operator explicitly: a static_cast would be ambiguous because
    // Eigen::half also converts to __half via operator float() and __half(float).
    const __half v = h.operator __half();
    VERIFY_IS_EQUAL(numext::bit_cast<numext::uint16_t>(v), raw);
    // __half -> Eigen::half must preserve the bits as well.
    const Eigen::half h2(v);
    VERIFY_IS_EQUAL(numext::bit_cast<numext::uint16_t>(h2), raw);
  }
  // Raw-bit constants must survive the host phase of a GPU build.
  VERIFY((numext::isinf)(NumTraits<Eigen::half>::infinity()));
  VERIFY((numext::isnan)(NumTraits<Eigen::half>::quiet_NaN()));
}
#endif

template <bool Wide>
struct half_fma_variants_test {
  EIGEN_DEVICE_FUNC void operator()(int i, const float* /*in*/, float* out) const {
#if defined(EIGEN_GPU_COMPILE_PHASE) && defined(EIGEN_HAS_GPU_FP16)
    using namespace Eigen::internal;
    using Packet = std::conditional_t<Wide, Packet4h2, half2>;
    constexpr int size = unpacket_traits<Packet>::size;
    Eigen::half a[size], b[size], result[size];
    for (int lane = 0; lane < size; ++lane) {
      const float delta = lane % 2 ? 0.0078125f : 0.015625f;
      a[lane] = Eigen::half(1.0f + delta);
      b[lane] = Eigen::half(1.0f - delta);
    }
    const Packet pa = ploadu<Packet>(a), pb = ploadu<Packet>(b);
    const Packet one = pset1<Packet>(Eigen::half(1));
    pstoreu(result, pmsub(pa, pb, one));
    for (int lane = 0; lane < size; ++lane) out[32 * i + lane] = float(result[lane]);
    pstoreu(result, pnmadd(pa, pb, one));
    for (int lane = 0; lane < size; ++lane) out[32 * i + 8 + lane] = float(result[lane]);
    pstoreu(result, pnmsub(pa, pb, pnegate(one)));
    for (int lane = 0; lane < size; ++lane) out[32 * i + 16 + lane] = float(result[lane]);
    const Packet zero = pset1<Packet>(Eigen::half(0));
    pstoreu(result, pnmsub(zero, one, zero));
    for (int lane = 0; lane < size; ++lane)
      out[32 * i + 24 + lane] = Eigen::numext::bit_cast<Eigen::numext::uint16_t>(result[lane]) == 0x8000 ? 1 : 0;
#else
    constexpr int size = Wide ? 8 : 2;
    for (int lane = 0; lane < size; ++lane) {
      const float delta = lane % 2 ? 0.0078125f : 0.015625f;
      out[32 * i + lane] = -delta * delta;
      out[32 * i + 8 + lane] = delta * delta;
      out[32 * i + 16 + lane] = delta * delta;
      out[32 * i + 24 + lane] = 1;
    }
#endif
  }
};

template <bool Wide>
void test_half_fma_variants() {
  // CMake disables nvcc contraction; both deltas leave a nonzero residual only with explicit fusion.
  Eigen::VectorXf in = Eigen::VectorXf::Zero(1);
  Eigen::VectorXf expected = Eigen::VectorXf::Constant(32, -1), actual = expected;
  run_on_cpu(half_fma_variants_test<Wide>(), 1, in, expected);
  run_on_gpu(half_fma_variants_test<Wide>(), 1, in, actual);
  for (int i = 0; i < 32; ++i) VERIFY_IS_EQUAL(actual[i], expected[i]);
}

EIGEN_DECLARE_TEST(gpu_half) {
  ei_test_init_gpu();

#if defined(EIGEN_HAS_GPU_FP16) && !defined(EIGEN_GPU_COMPILE_PHASE)
  // Eigen::half <-> __half raw-bit interop on the host.
  CALL_SUBTEST(test_half_raw_bit_interop());
#endif
  CALL_SUBTEST(test_half_nan_not_equal());
#if defined(EIGEN_CUDACC)
  CALL_SUBTEST(test_bfloat16_shuffle());
#endif
  CALL_SUBTEST(test_half_fma_variants<false>());
  CALL_SUBTEST(test_half_fma_variants<true>());
}
