// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2014 Benoit Steiner <benoit.steiner.goog@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_USE_THREADS

#include "main.h"
#include <atomic>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <Eigen/Tensor>

#include "tensor_contraction_test_helpers.h"

using Eigen::Tensor;

class TestAllocator : public Allocator {
 public:
  ~TestAllocator() EIGEN_OVERRIDE {}
  EIGEN_DEVICE_FUNC void* allocate(size_t num_bytes) const EIGEN_OVERRIDE {
    alloc_count_++;
    alloc_bytes_.fetch_add(num_bytes, std::memory_order_relaxed);
    return internal::aligned_malloc(num_bytes);
  }
  EIGEN_DEVICE_FUNC void deallocate(void* buffer) const EIGEN_OVERRIDE {
    dealloc_count_++;
    internal::aligned_free(buffer);
  }

  int alloc_count() const { return alloc_count_.load(); }
  int dealloc_count() const { return dealloc_count_.load(); }
  size_t alloc_bytes() const { return alloc_bytes_.load(std::memory_order_relaxed); }

 private:
  // Pool workers allocate through the device concurrently.
  mutable std::atomic<int> alloc_count_{0};
  mutable std::atomic<int> dealloc_count_{0};
  mutable std::atomic<size_t> alloc_bytes_{0};
};

// A thread pool and a ThreadPoolDevice that runs on it.
struct PoolDevice {
  PoolDevice(int pool_threads, int device_threads, Allocator* allocator = nullptr)
      : pool(pool_threads), device(&pool, device_threads, allocator) {}
  explicit PoolDevice(int num_threads, Allocator* allocator = nullptr)
      : PoolDevice(num_threads, num_threads, allocator) {}

  // Evaluates dst = expr on the device; with Async, through the asynchronous interface, waiting for its callback.
  template <bool Async, typename Dst, typename Expr>
  void assign(Dst& dst, const Expr& expr) const {
    EIGEN_IF_CONSTEXPR (Async) {
      Eigen::Barrier done(1);
      dst.device(device, [&done]() { done.Notify(); }) = expr;
      done.Wait();
    } else {
      dst.device(device) = expr;
    }
  }

  Eigen::ThreadPool pool;
  Eigen::ThreadPoolDevice device;
};

template <bool Async>
void test_multithread_elementwise() {
  Tensor<float, 3> in1(200, 30, 70);
  Tensor<float, 3> in2(200, 30, 70);
  Tensor<double, 3> out(200, 30, 70);

  in1.setRandom();
  in2.setRandom();

  PoolDevice pool(internal::random<int>(3, 11), internal::random<int>(3, 11));
  pool.assign<Async>(out, (in1 + in2 * 3.14f).cast<double>());

  for (int i = 0; i < 200; ++i) {
    for (int j = 0; j < 30; ++j) {
      for (int k = 0; k < 70; ++k) {
        VERIFY_IS_APPROX(out(i, j, k), static_cast<double>(in1(i, j, k) + in2(i, j, k) * 3.14f));
      }
    }
  }
}

// The synchronous counterpart is covered by test_execute_chipping_rvalue in tensor_executor.cpp.
template <typename = void>
void test_async_multithread_chip() {
  Tensor<float, 5> in(2, 3, 5, 7, 11);
  Tensor<float, 4> out(3, 5, 7, 11);

  in.setRandom();

  PoolDevice pool(internal::random<int>(3, 11), internal::random<int>(3, 11));
  pool.assign<true>(out, in.chip(1, 0));

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 5; ++j) {
      for (int k = 0; k < 7; ++k) {
        for (int l = 0; l < 11; ++l) {
          VERIFY_IS_EQUAL(out(i, j, k, l), in(1, i, j, k, l));
        }
      }
    }
  }
}

// A trace has no block or packet access of its own, so the thread-pool executor sizes the work from its cost alone.
template <int DataLayout>
void test_multithread_trace() {
  Tensor<float, 3, DataLayout> in(30, 40, 30);
  in.setRandom();
  Tensor<float, 1, DataLayout> out(40);

  PoolDevice pool(internal::random<int>(3, 11), internal::random<int>(3, 11));
  out.device(pool.device) = in.trace(array<Index, 2>{{0, 2}}) * 2.0f;

  for (int j = 0; j < 40; ++j) {
    float sum = 0.0f;
    for (int i = 0; i < 30; ++i) {
      sum += in(i, j, i);
    }
    VERIFY_IS_APPROX(out(j), 2.0f * sum);
  }
}

// A TensorRef is a lazily evaluated read through a virtual coefficient accessor.
template <int DataLayout>
void test_multithread_tensor_ref() {
  Tensor<float, 2, DataLayout> in(50, 60);
  in.setRandom();
  TensorRef<Tensor<float, 2, DataLayout>> ref(in);
  Tensor<float, 2, DataLayout> out(50, 60);

  PoolDevice pool(internal::random<int>(3, 11), internal::random<int>(3, 11));
  out.device(pool.device) = ref * 2.0f;
  for (Index i = 0; i < in.size(); ++i) {
    VERIFY_IS_EQUAL(out.data()[i], 2.0f * in.data()[i]);
  }

  out.device(pool.device) = ref;
  for (Index i = 0; i < in.size(); ++i) {
    VERIFY_IS_EQUAL(out.data()[i], in.data()[i]);
  }
}

// Every worker copies the evaluator, and with it the TensorRef whose reference count it shares. The tensor must be
// large enough that the cost model starts several workers; ThreadSanitizer reports a race on the count otherwise.
template <int DataLayout, bool Async>
void test_multithread_tensor_ref_shared_count() {
  using Tensor2 = Tensor<float, 2, DataLayout>;
  Tensor2 in(1024, 1024);
  in.setRandom();
  TensorRef<Tensor2> ref(in);
  Tensor2 out(1024, 1024);

  PoolDevice pool(8, 8);
  const auto expr = ref * 2.0f;
  {
    TensorEvaluator<const decltype(expr), ThreadPoolDevice> evaluator(expr, pool.device);
    VERIFY(TensorCostModel<ThreadPoolDevice>::numThreads(static_cast<double>(in.size()), evaluator.costPerCoeff(false),
                                                         8) >= 2);
  }
  for (int iter = 0; iter < 10; ++iter) {
    pool.assign<Async>(out, expr);
    for (Index i = 0; i < in.size(); ++i) {
      VERIFY_IS_EQUAL(out.data()[i], 2.0f * in.data()[i]);
    }
  }
  // The reference must still be alive and usable after the copies were destroyed.
  VERIFY_IS_EQUAL(ref(0, 0), in(0, 0));
}

struct SumOfCoordinates {
  float operator()(const array<Index, 2>& coords) const { return static_cast<float>(10 * coords[0] + coords[1]); }
};

// Evaluates expr asynchronously and compares the result with the one of the default device.
template <typename Output, typename Expression>
void verify_async_matches_default_device(const PoolDevice& pool, const Expression& expr) {
  Output expected = expr;
  Output actual(expected.dimensions());
  actual.setZero();
  pool.assign<true>(actual, expr);
  for (Index i = 0; i < expected.size(); ++i) {
    VERIFY_IS_EQUAL(actual.data()[i], expected.data()[i]);
  }
}

// Evaluators that forward the asynchronous evaluation of their argument.
template <int DataLayout>
void test_async_forwarding_evaluators() {
  using Tensor2 = Tensor<float, 2, DataLayout>;
  Tensor2 a(40, 30);
  Tensor2 b(20, 30);
  a.setRandom();
  b.setRandom();
  Tensor<float, 3, DataLayout> c(10, 11, 10);
  c.setRandom();
  PoolDevice pool(internal::random<int>(3, 11), internal::random<int>(3, 11));

  verify_async_matches_default_device<Tensor2>(pool, a.stride(array<Index, 2>{{2, 3}}));
  verify_async_matches_default_device<Tensor2>(
      pool, a.stridedSlice(array<Index, 2>{{1, 2}}, array<Index, 2>{{37, 29}}, array<Index, 2>{{3, 2}}));
  verify_async_matches_default_device<Tensor2>(pool, a.concatenate(b, 0));
  verify_async_matches_default_device<Tensor2>(pool, a.inflate(array<Index, 2>{{2, 1}}));
  verify_async_matches_default_device<Tensor<float, 2, DataLayout == ColMajor ? RowMajor : ColMajor>>(pool,
                                                                                                      a.swap_layout());
  verify_async_matches_default_device<Tensor<float, 1, DataLayout>>(pool, c.trace(array<Index, 2>{{0, 2}}) * 2.0f);
  verify_async_matches_default_device<Tensor<float, 3, DataLayout>>(pool, a.extract_patches(array<Index, 2>{{3, 2}}));
  verify_async_matches_default_device<Tensor2>(pool, a.generate(SumOfCoordinates()));
  verify_async_matches_default_device<Tensor<Index, 1, DataLayout>>(pool, a.argmax(0));
  verify_async_matches_default_device<Tensor2>(pool, TensorRef<Tensor2>(a) * 2.0f);
}

template <bool Async>
void test_multithread_volume_patch() {
  Tensor<float, 5> in(4, 2, 3, 5, 7);
  Tensor<float, 6> out(4, 1, 1, 1, 2 * 3 * 5, 7);

  in.setRandom();

  PoolDevice pool(internal::random<int>(3, 11), internal::random<int>(3, 11));
  pool.assign<Async>(out, in.extract_volume_patches(1, 1, 1));

  for (int i = 0; i < in.size(); ++i) {
    VERIFY_IS_EQUAL(in.data()[i], out.data()[i]);
  }
}

// Stateful-but-copyable unary functor: flags an overlap when two threads call
// the same instance concurrently. The executors must copy the evaluator (and
// with it the functor) into each task, so no instance is ever called
// concurrently even though the expression is evaluated by multiple threads.
struct OverlapDetectingOp {
  explicit OverlapDetectingOp(std::atomic<int>* overlaps) : overlaps_(overlaps) {}
  OverlapDetectingOp(const OverlapDetectingOp& other) : overlaps_(other.overlaps_) {}

  float operator()(const float& x) const {
    if (busy_.exchange(true)) overlaps_->fetch_add(1);
    const float result = x + 1.0f;
    busy_.store(false);
    return result;
  }

  std::atomic<int>* overlaps_;
  mutable std::atomic<bool> busy_{false};
};

// The driver expression uses reverse() because its block() has always read
// the argument through coeff() with BlockAccess independent of the argument,
// so these tests exercise the tiled executor's per-task evaluator copy
// regardless of how any one evaluator's traits evolve.
template <bool Async>
void test_multithread_tiled_stateful_functor() {
  Tensor<float, 4> in(64, 64, 64, 8);
  in.setRandom();

  const array<bool, 4> rev = {{false, true, true, false}};
  Tensor<float, 4> expected(64, 64, 64, 8);
  expected = (in + 1.0f).reverse(rev);

  std::atomic<int> overlaps(0);
  PoolDevice pool(4);

  Tensor<float, 4> out(64, 64, 64, 8);
  pool.assign<Async>(out, in.unaryExpr(OverlapDetectingOp(&overlaps)).reverse(rev));

  VERIFY_IS_EQUAL(overlaps.load(), 0);
  for (int i = 0; i < out.size(); ++i) {
    VERIFY_IS_EQUAL(out.data()[i], expected.data()[i]);
  }
}

template <typename = void>
void test_multithread_compound_assignment() {
  Tensor<float, 3> in1(2, 3, 7);
  Tensor<float, 3> in2(2, 3, 7);

  in1.setRandom();
  in2.setRandom();

  PoolDevice pool(internal::random<int>(3, 11), internal::random<int>(3, 11));
  Tensor<float, 3> out(in1.dimensions());
  out.device(pool.device) = in1;
  out.device(pool.device) += in2 * 3.14f;

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 7; ++k) {
        VERIFY_IS_APPROX(out(i, j, k), in1(i, j, k) + in2(i, j, k) * 3.14f);
      }
    }
  }
}

template <int DataLayout>
void test_multithread_contraction() {
  Tensor<float, 4, DataLayout> t_left(30, 50, 37, 31);
  Tensor<float, 5, DataLayout> t_right(37, 31, 70, 2, 10);
  Tensor<float, 5, DataLayout> t_result(30, 50, 70, 2, 10);

  t_left.setRandom();
  t_right.setRandom();

  // this contraction should be equivalent to a single matrix multiplication
  using DimPair = Tensor<float, 1>::DimensionPair;
  Eigen::array<DimPair, 2> dims{{DimPair(2, 0), DimPair(3, 1)}};

  using MapXf = Map<Matrix<float, Dynamic, Dynamic, DataLayout>>;
  MapXf m_left(t_left.data(), 1500, 1147);
  MapXf m_right(t_right.data(), 1147, 1400);
  Matrix<float, Dynamic, Dynamic, DataLayout> m_result(1500, 1400);

  PoolDevice pool(4);

  // compute results by separate methods
  t_result.device(pool.device) = t_left.contract(t_right, dims);
  m_result = m_left * m_right;

  // The tensor contraction and the matrix product sum the k=1147 terms in different orders; their results differ
  // by a small multiple of eps, covered here as absolute slack before the relative check.
  for (ptrdiff_t i = 0; i < t_result.size(); i++) {
    VERIFY(&t_result.data()[i] != &m_result.data()[i]);
    if (fabsf(t_result(i) - m_result(i)) < 128 * NumTraits<float>::epsilon()) {
      continue;
    }
    if (Eigen::internal::isApprox(t_result(i), m_result(i), 128 * NumTraits<float>::epsilon())) {
      continue;
    }
    std::cout << "mismatch detected at index " << i << ": " << t_result(i) << " vs " << m_result(i) << std::endl;
    assert(false);
  }
}

// Issue #1648: lock the threaded dispatch of small gemv-shape contractions
// (TensorContractionThreadPool forces num_threads = 1 for n == 1 and routes
// through evalProductSequential, which now selects one of four direct GEMV
// fast paths). Covers y = A^T * x where the LHS contracted dim is the
// contiguous one — the path that motivated the fix.
template <int DataLayout>
void test_multithread_gemv_transpose() {
  for (int M : {17, 64, 129}) {
    for (int N : {16, 33, 100}) {
      Tensor<float, 2, DataLayout> t_left(M, N);
      Tensor<float, 1, DataLayout> t_right(M);
      t_left.setRandom();
      t_right.setRandom();

      using DimPair = Tensor<float, 1>::DimensionPair;
      Eigen::array<DimPair, 1> dims{{DimPair(0, 0)}};

      PoolDevice pool(4);
      Tensor<float, 1, DataLayout> t_result(N);
      t_result.device(pool.device) = t_left.contract(t_right, dims);

      using MapMat = Map<const Matrix<float, Dynamic, Dynamic, DataLayout>>;
      using MapVec = Map<const Matrix<float, Dynamic, 1>>;
      MapMat m_left(t_left.data(), M, N);
      MapVec m_right(t_right.data(), M);
      Matrix<float, Dynamic, 1> m_result = m_left.transpose() * m_right;

      for (int j = 0; j < N; ++j) {
        VERIFY(internal::isApprox(t_result(j), m_result(j), 16 * NumTraits<float>::epsilon()));
      }
    }
  }
}

template <bool Async>
struct ThreadPoolAssign {
  Eigen::ThreadPoolDevice& device;
  template <typename Dst, typename Expr>
  void operator()(Dst& dst, const Expr& expr, bool /*forbid_malloc*/) const {
    dst.device(device) = expr;
  }
};

template <>
struct ThreadPoolAssign<true> {
  struct NotifyBarrier {
    Eigen::Barrier* done;
    void operator()() const { done->Notify(); }
  };
  Eigen::ThreadPoolDevice& device;
  template <typename Dst, typename Expr>
  void operator()(Dst& dst, const Expr& expr, bool /*forbid_malloc*/) const {
    Eigen::Barrier done(1);
    dst.device(device, NotifyBarrier{&done}) = expr;
    done.Wait();
  }
};

template <int DataLayout, typename Scalar, bool Async>
void test_multithread_gemv_const_and_output_kernel() {
  Eigen::ThreadPool tp(4);
  Eigen::ThreadPoolDevice device(&tp, 4);
  tensor_test::test_gemv_const_and_output_kernel<DataLayout, Scalar>(ThreadPoolAssign<Async>{device});
}

// Adds to each coefficient its position in the output vector, and counts its calls. With `fail`, all calls throw, and
// the one for the first rows, which the calling thread evaluates, waits for one on another thread.
struct PositionOutputKernel {
  std::atomic<int>* calls;
  bool fail;
  template <typename Idx, typename ResScalar>
  void operator()(const internal::blas_data_mapper<ResScalar, Idx, ColMajor>& output, const TensorContractionParams&,
                  Idx i, Idx j, Idx num_rows, Idx num_cols) const {
    ++*calls;
    if (fail) {
      while (i + j == 0 && *calls < 2) std::this_thread::yield();
      EIGEN_THROW_X(std::runtime_error("PositionOutputKernel"));
    }
    for (Idx col = 0; col < num_cols; ++col) {
      for (Idx row = 0; row < num_rows; ++row) output(row, col) += ResScalar(static_cast<float>(i + j + row + col));
    }
  }
};

// A large matrix-vector contraction is split into chunks of rows, without allocating on the device. The matrix is
// either operand, in either layout, with two contracted and two free dimensions. All sums are exact.
template <typename Scalar, int DataLayout>
void test_parallel_gemv() {
  using Matrix = Eigen::Matrix<Scalar, Dynamic, Dynamic, DataLayout>;
  using Vector = Eigen::Matrix<Scalar, Dynamic, 1>;
  using Dims = Eigen::array<Eigen::IndexPair<Index>, 2>;
  const Index f0 = 33, f1 = 35, c0 = 17;
  // A single column is split from 32 MB.
  const Index c1 = (Index(1) << 25) / (f0 * f1 * c0 * static_cast<Index>(sizeof(Scalar))) + 1;
  const auto small_integer = []() { return Scalar(static_cast<float>(internal::random<int>(-8, 8))); };
  const Matrix free_rows = Matrix::NullaryExpr(f0 * f1, c0 * c1, small_integer);
  const Matrix contracted_rows = free_rows.transpose();
  const Vector x = Vector::NullaryExpr(c0 * c1, small_integer);
  Vector expected = free_rows.lazyProduct(x);
  for (Index i = 0; i < expected.size(); ++i) expected(i) += Scalar(static_cast<float>(i));
  const TensorMap<Tensor<const Scalar, 4, DataLayout>> a(free_rows.data(), f0, f1, c0, c1);
  const TensorMap<Tensor<const Scalar, 4, DataLayout>> b(contracted_rows.data(), c0, c1, f0, f1);
  const TensorMap<Tensor<const Scalar, 2, DataLayout>> v(x.data(), c0, c1);

  TestAllocator allocator;
  PoolDevice pool(8, &allocator);
  Tensor<Scalar, 2, DataLayout> result(f0, f1);
  std::atomic<int> calls(0);
  const PositionOutputKernel kernel{&calls, false};
  const auto verify = [&](bool parallel) {
#if !defined(EIGEN_USE_BLAS) && !defined(EIGEN_VECTORIZE_SME)
    if (parallel) {
      VERIFY(calls > 1);
      VERIFY_IS_EQUAL(allocator.alloc_count(), 0);
    }
#endif
    VERIFY_IS_EQUAL(Eigen::Map<const Vector>(result.data(), result.size()), expected);
    calls = 0;
    result.setZero();
  };
  result.device(pool.device) = a.contract(v, Dims{{{2, 0}, {3, 1}}}, kernel);
  verify(true);
  result.device(pool.device) = b.contract(v, Dims{{{0, 0}, {1, 1}}}, kernel);
  verify(true);
  result.device(pool.device) = v.contract(a, Dims{{{0, 2}, {1, 3}}}, kernel);
  verify(true);
  result.device(pool.device) = v.contract(b, Dims{{{0, 0}, {1, 1}}}, kernel);
  verify(true);
  // The kernel cannot read a vector whose dimensions are in another order.
  const Tensor<Scalar, 2, DataLayout> reordered = v.shuffle(Eigen::array<Index, 2>{{1, 0}});
  result.device(pool.device) = a.contract(reordered, Dims{{{2, 1}, {3, 0}}}, kernel);
  verify(false);

#if defined(EIGEN_EXCEPTIONS) && !defined(EIGEN_USE_BLAS) && !defined(EIGEN_VECTORIZE_SME)
  bool threw = false;
  try {
    result.device(pool.device) = a.contract(v, Dims{{{2, 0}, {3, 1}}}, PositionOutputKernel{&calls, true});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  VERIFY(threw);
#endif
}

// Evaluates a contraction to a single row or column of `rows` coefficients on 8 threads. Returns the number of chunks,
// which is the number of calls of the output kernel.
template <int DataLayout>
int gemv_chunks(bool single_row, Index rows, Index depth) {
  // RowMajor contractions swap the operands, and with them a single row and a single column.
  const bool vector_first = single_row == (DataLayout == ColMajor);
  Tensor<float, 2, DataLayout> lhs(vector_first ? 1 : rows, depth), rhs(depth, vector_first ? rows : 1);
  Tensor<float, 2, DataLayout> result(lhs.dimension(0), rhs.dimension(1));
  lhs.setConstant(1.0f);
  rhs.setConstant(2.0f);
  PoolDevice pool(8);
  std::atomic<int> calls(0);
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  result.device(pool.device) = lhs.contract(rhs, dims, PositionOutputKernel{&calls, false});
  for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(result.data()[i], static_cast<float>(2 * depth + i));
  return calls;
}

template <int DataLayout>
void test_gemv_chunks() {
  // One thread is faster for a small single column. A small single row would be packed, so it is split.
  VERIFY_IS_EQUAL(gemv_chunks<DataLayout>(/*single_row=*/false, 1024, 1024), 1);
  VERIFY(gemv_chunks<DataLayout>(/*single_row=*/true, 1024, 1024) > 1);
  // All threads take part from 32 MB, but a few coefficients are left to sharding by the inner dimension.
  VERIFY_IS_EQUAL(gemv_chunks<DataLayout>(/*single_row=*/true, 32, 1 << 18), 8);
  VERIFY_IS_EQUAL(gemv_chunks<DataLayout>(/*single_row=*/true, 4, 1 << 21), 1);
}

template <int DataLayout>
void test_contraction_corner_cases() {
  Tensor<float, 2, DataLayout> t_left(32, 500);
  Tensor<float, 2, DataLayout> t_right(32, 28 * 28);
  Tensor<float, 2, DataLayout> t_result(500, 28 * 28);

  t_left = (t_left.constant(-0.5f) + t_left.random()) * 2.0f;
  t_right = (t_right.constant(-0.6f) + t_right.random()) * 2.0f;
  t_result = t_result.constant(NAN);

  // this contraction should be equivalent to a single matrix multiplication
  using DimPair = Tensor<float, 1>::DimensionPair;
  Eigen::array<DimPair, 1> dims{{DimPair(0, 0)}};

  using MapXf = Map<Matrix<float, Dynamic, Dynamic, DataLayout>>;
  MapXf m_left(t_left.data(), 32, 500);
  MapXf m_right(t_right.data(), 32, 28 * 28);
  Matrix<float, Dynamic, Dynamic, DataLayout> m_result(500, 28 * 28);

  PoolDevice pool(12);

  // compute results by separate methods
  t_result.device(pool.device) = t_left.contract(t_right, dims);
  m_result = m_left.transpose() * m_right;

  for (ptrdiff_t i = 0; i < t_result.size(); i++) {
    assert(!(numext::isnan)(t_result.data()[i]));
    if (fabsf(t_result.data()[i] - m_result.data()[i]) >= 256 * NumTraits<float>::epsilon()) {
      std::cout << "mismatch detected at index " << i << " : " << t_result.data()[i] << " vs " << m_result.data()[i]
                << std::endl;
      assert(false);
    }
  }

  t_left.resize(32, 1);
  t_left = (t_left.constant(-0.5f) + t_left.random()) * 2.0f;
  t_result.resize(1, 28 * 28);
  t_result = t_result.constant(NAN);
  t_result.device(pool.device) = t_left.contract(t_right, dims);
  new (&m_left) MapXf(t_left.data(), 32, 1);
  m_result = m_left.transpose() * m_right;
  for (ptrdiff_t i = 0; i < t_result.size(); i++) {
    assert(!(numext::isnan)(t_result.data()[i]));
    if (fabsf(t_result.data()[i] - m_result.data()[i]) >= 256 * NumTraits<float>::epsilon()) {
      std::cout << "mismatch detected: " << t_result.data()[i] << " vs " << m_result.data()[i] << std::endl;
      assert(false);
    }
  }

  t_left.resize(32, 500);
  t_right.resize(32, 4);
  t_left = (t_left.constant(-0.5f) + t_left.random()) * 2.0f;
  t_right = (t_right.constant(-0.6f) + t_right.random()) * 2.0f;
  t_result.resize(500, 4);
  t_result = t_result.constant(NAN);
  t_result.device(pool.device) = t_left.contract(t_right, dims);
  new (&m_left) MapXf(t_left.data(), 32, 500);
  new (&m_right) MapXf(t_right.data(), 32, 4);
  m_result = m_left.transpose() * m_right;
  for (ptrdiff_t i = 0; i < t_result.size(); i++) {
    assert(!(numext::isnan)(t_result.data()[i]));
    if (fabsf(t_result.data()[i] - m_result.data()[i]) >= 256 * NumTraits<float>::epsilon()) {
      std::cout << "mismatch detected: " << t_result.data()[i] << " vs " << m_result.data()[i] << std::endl;
      assert(false);
    }
  }

  t_left.resize(32, 1);
  t_right.resize(32, 4);
  t_left = (t_left.constant(-0.5f) + t_left.random()) * 2.0f;
  t_right = (t_right.constant(-0.6f) + t_right.random()) * 2.0f;
  t_result.resize(1, 4);
  t_result = t_result.constant(NAN);
  t_result.device(pool.device) = t_left.contract(t_right, dims);
  new (&m_left) MapXf(t_left.data(), 32, 1);
  new (&m_right) MapXf(t_right.data(), 32, 4);
  m_result = m_left.transpose() * m_right;
  for (ptrdiff_t i = 0; i < t_result.size(); i++) {
    assert(!(numext::isnan)(t_result.data()[i]));
    if (fabsf(t_result.data()[i] - m_result.data()[i]) >= 256 * NumTraits<float>::epsilon()) {
      std::cout << "mismatch detected: " << t_result.data()[i] << " vs " << m_result.data()[i] << std::endl;
      assert(false);
    }
  }
}

template <int DataLayout, bool Async>
void test_multithread_contraction_agrees_with_singlethread() {
  int contract_size = internal::random<int>(1, 5000);

  Tensor<float, 3, DataLayout> left(internal::random<int>(1, 80), contract_size, internal::random<int>(1, 100));

  Tensor<float, 4, DataLayout> right(internal::random<int>(1, 25), internal::random<int>(1, 37), contract_size,
                                     internal::random<int>(1, 51));

  left.setRandom();
  right.setRandom();

  // add constants to shift values away from 0 for more precision
  left += left.constant(1.5f);
  right += right.constant(1.5f);

  using DimPair = Tensor<float, 1>::DimensionPair;
  Eigen::array<DimPair, 1> dims{{DimPair(1, 2)}};

  PoolDevice pool(internal::random<int>(2, 11), Async ? internal::random<int>(8, 32) : internal::random<int>(2, 11));

  Tensor<float, 5, DataLayout> st_result;
  st_result = left.contract(right, dims);

  Tensor<float, 5, DataLayout> tp_result(st_result.dimensions());
  pool.assign<Async>(tp_result, left.contract(right, dims));

  VERIFY(dimensions_match(st_result.dimensions(), tp_result.dimensions()));
  for (ptrdiff_t i = 0; i < st_result.size(); i++) {
    // if both of the values are very small, then do nothing (because the test will fail
    // due to numerical precision issues when values are small)
    if (numext::abs(st_result.data()[i] - tp_result.data()[i]) >= 1024 * NumTraits<float>::epsilon()) {
      VERIFY_IS_APPROX(st_result.data()[i], tp_result.data()[i]);
    }
  }
}

template <int DataLayout, bool Async>
static void test_multithread_contraction_with_output_kernel() {
  PoolDevice pool(internal::random<int>(2, 11));
  tensor_test::test_large_contraction_with_output_kernel<DataLayout>(
      [&](auto& dst, const auto& expr) { pool.assign<Async>(dst, expr); });
}

template <typename Contraction>
struct AsyncContractionEvalToProbe;

namespace Eigen {
namespace internal {
template <typename Contraction>
struct traits<AsyncContractionEvalToProbe<Contraction>> : traits<TensorEvaluator<const Contraction, ThreadPoolDevice>> {
};
}  // namespace internal
}  // namespace Eigen

template <typename Contraction>
struct AsyncContractionEvalToProbe : Eigen::TensorContractionEvaluatorBase<AsyncContractionEvalToProbe<Contraction>> {
  using Base = Eigen::TensorContractionEvaluatorBase<AsyncContractionEvalToProbe<Contraction>>;
  using Scalar = typename Base::Scalar;

  AsyncContractionEvalToProbe(const Contraction& op, const Eigen::ThreadPoolDevice& device) : Base(op, device) {}

  template <int Alignment>
  void evalProduct(Scalar*) const {}

  template <typename EvalToCallback, int Alignment>
  void evalProductAsync(Scalar* buffer, EvalToCallback done) const {
    static int shared_instantiation_calls = 0;
    last_instantiation_calls = ++shared_instantiation_calls;
    last_buffer = buffer;
    done();
  }

  mutable Scalar* last_buffer = nullptr;
  mutable int last_instantiation_calls = 0;
};

template <int DataLayout>
void test_async_contraction_eval_subexprs_dedup() {
  using DimPair = typename Tensor<float, 1>::DimensionPair;
  PoolDevice pool(4);

  Tensor<float, 2, DataLayout> left(4, 4);
  Tensor<float, 2, DataLayout> right(4, 4);
  Tensor<float, 2, DataLayout> dest(4, 4);
  left.setRandom();
  right.setRandom();

  Eigen::array<DimPair, 1> dims{{DimPair(1, 0)}};
  auto expr = left.contract(right, dims);
  AsyncContractionEvalToProbe<decltype(expr)> probe(expr, pool.device);

  bool need_assign = true;
  auto on_done = [&need_assign](bool na) { need_assign = na; };

  probe.evalSubExprsIfNeededAsync(dest.data(), on_done);
  VERIFY_IS_EQUAL(need_assign, false);
  VERIFY_IS_EQUAL(probe.last_buffer, dest.data());
  VERIFY_IS_EQUAL(probe.data(), static_cast<float*>(nullptr));
  VERIFY_IS_EQUAL(probe.last_instantiation_calls, 1);

  probe.evalSubExprsIfNeededAsync(nullptr, on_done);
  VERIFY_IS_EQUAL(need_assign, true);
  VERIFY(probe.data() != nullptr);
  VERIFY_IS_EQUAL(probe.last_buffer, probe.data());
  VERIFY_IS_EQUAL(probe.last_instantiation_calls, 2);
  probe.cleanup();
  VERIFY_IS_EQUAL(probe.data(), static_cast<float*>(nullptr));

  // Verify real ThreadPoolDevice evaluation along the dest == nullptr branch
  // (nested contraction subexpression) across parallel GEMM, inner-dim sharded,
  // and k = 0 shapes.
  const int shapes[][3] = {{64, 64, 64}, {2, 2048, 10}, {10, 0, 20}};
  for (const auto& shape : shapes) {
    const int m = shape[0];
    const int k = shape[1];
    const int n = shape[2];
    Tensor<float, 2, DataLayout> t_left(m, k);
    Tensor<float, 2, DataLayout> t_right(k, n);
    Tensor<float, 2, DataLayout> t_bias(m, n);
    t_left.setRandom();
    t_right.setRandom();
    t_bias.setRandom();
    t_left += t_left.constant(1.5f);
    t_right += t_right.constant(1.5f);
    t_bias += t_bias.constant(1.5f);

    Tensor<float, 2, DataLayout> st_result(m, n);
    Tensor<float, 2, DataLayout> tp_result(m, n);
    tp_result.setZero();

    st_result = t_left.contract(t_right, dims) + t_bias;

    Eigen::Barrier barrier(1);
    tp_result.device(pool.device, [&barrier]() { barrier.Notify(); }) = t_left.contract(t_right, dims) + t_bias;
    barrier.Wait();

    for (Index i = 0; i < st_result.size(); ++i) {
      VERIFY_IS_APPROX(tp_result.data()[i], st_result.data()[i]);
    }
  }
}

template <typename Left, typename Right, typename Dims>
auto contract_with_optional_sqrt(const Left& left, const Right& right, const Dims& dims, std::false_type) {
  return left.contract(right, dims);
}

template <typename Left, typename Right, typename Dims>
auto contract_with_optional_sqrt(const Left& left, const Right& right, const Dims& dims, std::true_type) {
  return left.contract(right, dims, tensor_test::SqrtOutputKernel());
}

// We are triggering 'evalShardedByInnerDim' optimization, with and without an output kernel.
template <int DataLayout, bool Async, bool WithOutputKernel>
static void test_sharded_by_inner_dim_contraction() {
  using DimPair = typename Tensor<float, 1>::DimensionPair;

  PoolDevice pool(internal::random<int>(4, 16));

  const Index k = 30000 * PacketType<float, Eigen::ThreadPoolDevice>::size;
  Tensor<float, 2, DataLayout> t_left(2, k);
  Tensor<float, 2, DataLayout> t_right(k, 10);
  Tensor<float, 2, DataLayout> t_result(2, 10);

  t_left.setRandom();
  t_right.setRandom();
  // Put trash in t_result to verify contraction clears output memory.
  t_result.setRandom();

  // Add a little offset so that the results won't be close to zero.
  t_left += t_left.constant(1.0f);
  t_right += t_right.constant(1.0f);

  using MapXf = Map<Eigen::Matrix<float, Dynamic, Dynamic, DataLayout>>;
  MapXf m_left(t_left.data(), 2, k);
  MapXf m_right(t_right.data(), k, 10);
  Eigen::Matrix<float, Dynamic, Dynamic, DataLayout> m_result(2, 10);

  // this contraction should be equivalent to a single matrix multiplication
  Eigen::array<DimPair, 1> dims{{DimPair(1, 0)}};

  auto contraction = contract_with_optional_sqrt(t_left, t_right, dims, internal::bool_constant<WithOutputKernel>());
  using ContractionEval = TensorEvaluator<const decltype(contraction), Eigen::ThreadPoolDevice>;
  ContractionEval eval(contraction, pool.device);
  const int nt_k = eval.numThreadsInnerDim(2, 10, k);
  VERIFY(nt_k > 1);
  VERIFY(ContractionEval::shardByInnerDim(2, 10, k, /*num_threads=*/1, nt_k));

  // compute results by separate methods
  pool.assign<Async>(t_result, contraction);
  m_result = m_left * m_right;

  for (Index i = 0; i < t_result.dimensions().TotalSize(); i++) {
    VERIFY_IS_APPROX(t_result.data()[i], WithOutputKernel ? std::sqrt(m_result.data()[i]) : m_result.data()[i]);
  }
}

template <int DataLayout>
static void test_sharded_by_inner_dim_cost_model() {
  using DimPair = typename Tensor<float, 1>::DimensionPair;
  Eigen::array<DimPair, 1> dims{{DimPair(1, 0)}};

  PoolDevice pool(8);

  Tensor<float, 2, DataLayout> t_left(2, 2);
  Tensor<float, 2, DataLayout> t_right(2, 2);
  auto expr = t_left.contract(t_right, dims);
  using ContractionEval = TensorEvaluator<const decltype(expr), Eigen::ThreadPoolDevice>;
  ContractionEval eval(expr, pool.device);

  // Scale k by the packet width, up to 16 scalars, so the cost stays moderate and below the sharding threshold of
  // 2 * kStartupCycles = 2.0e5 cycles at every packet width, with or without FMA: at most 1.8e5 cycles for the
  // float shape and 1.7e5 for the bfloat16 shape.
  const Index f32_packet_size = PacketType<float, Eigen::ThreadPoolDevice>::size;
  const Index moderate_f32_k = 64 * numext::mini<Index>(f32_packet_size, 16);
  VERIFY_IS_EQUAL(eval.numThreadsInnerDim(32, 64, moderate_f32_k), 1);
  VERIFY(!ContractionEval::shardByInnerDim(32, 64, moderate_f32_k, /*num_threads=*/1,
                                           eval.numThreadsInnerDim(32, 64, moderate_f32_k)));

  // Cover the bfloat16 contraction shape (16 x 128 x k) that motivated the fix.
  Tensor<Eigen::bfloat16, 2, DataLayout> bf16_left(2, 2);
  Tensor<Eigen::bfloat16, 2, DataLayout> bf16_right(2, 2);
  auto bf16_expr = bf16_left.contract(bf16_right, dims);
  using Bf16ContractionEval = TensorEvaluator<const decltype(bf16_expr), Eigen::ThreadPoolDevice>;
  Bf16ContractionEval bf16_eval(bf16_expr, pool.device);
  const Index bf16_packet_size = PacketType<Eigen::bfloat16, Eigen::ThreadPoolDevice>::size;
  const Index moderate_bf16_k = 64 * numext::mini<Index>(bf16_packet_size, 16);
  VERIFY_IS_EQUAL(bf16_eval.numThreadsInnerDim(16, 128, moderate_bf16_k), 1);
  VERIFY(!Bf16ContractionEval::shardByInnerDim(16, 128, moderate_bf16_k, /*num_threads=*/1,
                                               bf16_eval.numThreadsInnerDim(16, 128, moderate_bf16_k)));

  // Deep inner dimension with tiny outer dimensions should still shard by k.
  const Index deep_f32_k = 30000 * f32_packet_size;
  const int nt_k = eval.numThreadsInnerDim(2, 10, deep_f32_k);
  VERIFY(nt_k > 1);
  VERIFY(ContractionEval::shardByInnerDim(2, 10, deep_f32_k, /*num_threads=*/1, nt_k));

  // Issue #3233: with few columns, packing the lhs costs as much as the kernel, so these shapes hold enough work to
  // shard by k with or without FMA. On a wide pool, the thread count must still leave each thread the steps that
  // shardByInnerDim() requires, and must be the number of blocks that run, which the minimum block size bounds.
  Eigen::ThreadPoolDevice wide_device(&pool.pool, 112);
  ContractionEval wide_eval(expr, wide_device);
  for (Index m : {256, 1024}) {
    const int skinny_nt_k = wide_eval.numThreadsInnerDim(m, 4, 1536);
    VERIFY(skinny_nt_k > 1);
    VERIFY(ContractionEval::shardByInnerDim(m, 4, 1536, /*num_threads=*/1, skinny_nt_k));
    VERIFY_IS_EQUAL(numext::div_ceil<Index>(1536, ContractionEval::innerDimBlockSize(1536, skinny_nt_k)),
                    Index(skinny_nt_k));
  }
}

template <int DataLayout>
void test_full_contraction() {
  int contract_size1 = internal::random<int>(1, 500);
  int contract_size2 = internal::random<int>(1, 500);

  Tensor<float, 2, DataLayout> left(contract_size1, contract_size2);
  Tensor<float, 2, DataLayout> right(contract_size1, contract_size2);
  left.setRandom();
  right.setRandom();

  // add constants to shift values away from 0 for more precision
  left += left.constant(1.5f);
  right += right.constant(1.5f);

  using DimPair = Tensor<float, 2>::DimensionPair;
  Eigen::array<DimPair, 2> dims{{DimPair(0, 0), DimPair(1, 1)}};

  PoolDevice pool(internal::random<int>(2, 11), internal::random<int>(2, 11));

  Tensor<float, 0, DataLayout> st_result;
  st_result = left.contract(right, dims);

  Tensor<float, 0, DataLayout> tp_result;
  tp_result.device(pool.device) = left.contract(right, dims);

  VERIFY(dimensions_match(st_result.dimensions(), tp_result.dimensions()));
  // if both of the values are very small, then do nothing (because the test will fail
  // due to numerical precision issues when values are small)
  if (numext::abs(st_result() - tp_result()) >= 1024 * NumTraits<float>::epsilon()) {
    VERIFY_IS_APPROX(st_result(), tp_result());
  }
}

template <int DataLayout>
void test_multithreaded_reductions() {
  const int num_threads = internal::random<int>(3, 11);
  PoolDevice pool(num_threads);

  const int num_rows = internal::random<int>(13, 732);
  const int num_cols = internal::random<int>(13, 732);
  Tensor<float, 2, DataLayout> t1(num_rows, num_cols);
  t1.setRandom();

  Tensor<float, 0, DataLayout> full_redux;
  full_redux = t1.sum();

  Tensor<float, 0, DataLayout> full_redux_tp;
  full_redux_tp.device(pool.device) = t1.sum();

  // Check that the single threaded and the multi threaded reductions return
  // the same result.
  VERIFY_IS_APPROX(full_redux(), full_redux_tp());
}

// The identity, which throws for a negative value.
struct ThrowingIdentity {
  float operator()(float x) const {
    if (x < 0.0f) EIGEN_THROW_X(std::runtime_error("ThrowingIdentity"));
    return x;
  }
};

// A pool whose Schedule() throws from the fail_at-th call on.
struct FailingSchedulePool : Eigen::ThreadPoolInterface {
  explicit FailingSchedulePool(int num_threads) : pool(num_threads) {}
  void Schedule(std::function<void()> fn) override {
    if (++calls >= fail_at) EIGEN_THROW_X(std::bad_alloc());
    pool.Schedule(std::move(fn));
  }
  int NumThreads() const override { return pool.NumThreads(); }
  int CurrentThreadId() const override { return pool.CurrentThreadId(); }

  std::atomic<int> calls{0};
  int fail_at = 0;
  Eigen::ThreadPool pool;
};

// The coefficients that no shard of a full reduction takes are reduced on the calling thread before it schedules the
// shards, which use its frame, so an exception from them reaches the caller. When shards cannot be scheduled, the
// calling thread reduces them.
template <typename = void>
void test_multithreaded_full_reduction_throws() {
#ifdef EIGEN_EXCEPTIONS
  constexpr int num_threads = 4;
  FailingSchedulePool pool(num_threads);
  Eigen::ThreadPoolDevice device(&pool, num_threads);

  // One coefficient more than the shards take.
  Tensor<float, 1> t(num_threads * (1 << 18) + 1);
  t.setConstant(1.0f);
  Tensor<float, 0> sum;

  t(t.size() - 1) = -1.0f;
  pool.fail_at = num_threads + 1;
  bool threw = false;
  try {
    sum.device(device) = t.unaryExpr(ThrowingIdentity()).sum();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  VERIFY(threw);
  VERIFY_IS_EQUAL(pool.calls.load(), 0);

  t(t.size() - 1) = 1.0f;
  for (pool.fail_at = 1; pool.fail_at <= num_threads; ++pool.fail_at) {
    pool.calls = 0;
    sum.device(device) = t.sum();
    VERIFY_IS_EQUAL(sum(), static_cast<float>(t.size()));
  }
#endif
}

// A sum whose initialize() throws once, when armed. The sharded full reduction calls it first to set up its shards.
struct ThrowingInitSumReducer {
  static bool armed;
  void reduce(const float t, float* accum) const { *accum += t; }
  float initialize() const {
    if (armed) {
      armed = false;
      EIGEN_THROW_X(std::runtime_error("ThrowingInitSumReducer"));
    }
    return 0;
  }
  float finalize(const float accum) const { return accum; }
};
bool ThrowingInitSumReducer::armed = false;

namespace Eigen {
namespace internal {
// The sharded full reduction merges its shards through reduce(), which this sum permits.
template <>
struct reducer_can_reorder_accumulators<ThrowingInitSumReducer> : std::true_type {};
}  // namespace internal
}  // namespace Eigen

// A full reduction that throws while it sets up its shards, before it has enqueued any, must not leave its barrier
// waiting for notifications that will never arrive.
template <typename = void>
void test_multithreaded_full_reduction_throws_in_setup() {
#ifdef EIGEN_EXCEPTIONS
  PoolDevice pool(4);
  Tensor<float, 1> t(1 << 20);
  t.setConstant(1.0f);
  Tensor<float, 0> result;
  result.setConstant(-1.0f);

  ThrowingInitSumReducer::armed = true;
  bool threw = false;
  try {
    result.device(pool.device) = t.reduce(array<Index, 1>{{0}}, ThrowingInitSumReducer());
  } catch (const std::runtime_error&) {
    threw = true;
  }
  VERIFY(threw);

  result.device(pool.device) = t.reduce(array<Index, 1>{{0}}, ThrowingInitSumReducer());
  VERIFY_IS_EQUAL(result(), static_cast<float>(t.size()));
#endif
}

// reduce() squares each value, so partial results cannot be merged through it.
struct SquaredSumReducer {
  void reduce(const double t, double* accum) const { *accum += t * t; }
  double initialize() const { return 0; }
  double finalize(const double accum) const { return accum; }
};

template <typename = void>
void test_multithreaded_value_transforming_full_reduction() {
  PoolDevice pool(4);
  Tensor<double, 1> t(1 << 20);
  t.setConstant(1.0);
  Tensor<double, 0> result;
  result.device(pool.device) = t.reduce(array<Index, 1>{{0}}, SquaredSumReducer());
  VERIFY_IS_EQUAL(result(), static_cast<double>(t.size()));
}

// argmax()/argmin() take the sharded full reduction; each extremum recurs in every shard, so the
// merge must keep the first occurrence.
template <typename = void>
void test_multithreaded_argmax() {
  STATIC_CHECK((internal::reducer_can_reorder_accumulators<internal::ArgMaxPairReducer<Pair<Index, float>>>::value));
  STATIC_CHECK((internal::reducer_can_reorder_accumulators<internal::ArgMinPairReducer<Pair<Index, float>>>::value));
  PoolDevice pool(4);
  Tensor<float, 1> t(1 << 20);
  for (Index i = 0; i < t.size(); ++i) t(i) = static_cast<float>((i + 500) % 1000);
  Tensor<Index, 0> result;
  result.device(pool.device) = t.argmax();
  VERIFY_IS_EQUAL(result(), Index(499));
  result.device(pool.device) = t.argmin();
  VERIFY_IS_EQUAL(result(), Index(500));
}

template <typename = void>
void test_multithreaded_complex_reduction() {
  using Scalar = std::complex<float>;
  constexpr Index size = 4096;

  // Preserve the mapped source and fixed-size mapped destination from the issue #1647 backtrace: this exact
  // instantiation triggers the old GCC compiler bug.
  Tensor<Scalar, 1, RowMajor> storage(size);
  storage.setConstant(Scalar(1.0f, 2.0f));
  TensorMap<Tensor<Scalar, 1, RowMajor>> input(storage.data(), size);
  EIGEN_ALIGN_MAX Scalar output_storage;
  TensorMap<TensorFixedSize<Scalar, Sizes<>, RowMajor>, Aligned> output(&output_storage);

  PoolDevice pool(2);
  output.device(pool.device) = input.sum();

  VERIFY_IS_EQUAL(output(), Scalar(static_cast<float>(size), static_cast<float>(2 * size)));
}

template <typename = void>
void test_multithreaded_complex_partial_reductions() {
  using Scalar = std::complex<float>;
  constexpr Index outer_size = 32;
  constexpr Index reduced_size = 257;

  Tensor<Scalar, 2, RowMajor> input(outer_size, reduced_size);
  for (Index i = 0; i < outer_size; ++i) {
    for (Index j = 0; j < reduced_size; ++j) {
      input(i, j) = Scalar(static_cast<float>(i + 1), static_cast<float>(2 * i + 1));
    }
  }

  PoolDevice pool(2);

  IndexList<type2index<1>> static_reduction_dim;
  Tensor<Scalar, 1, RowMajor> static_result(outer_size);
  static_result.device(pool.device) = input.sum(static_reduction_dim);

  array<Index, 1> runtime_reduction_dim{1};
  Tensor<Scalar, 1, RowMajor> runtime_result(outer_size);
  runtime_result.device(pool.device) = input.sum(runtime_reduction_dim);

  for (Index i = 0; i < outer_size; ++i) {
    const Scalar expected = static_cast<float>(reduced_size) * input(i, 0);
    VERIFY_IS_EQUAL(static_result(i), expected);
    VERIFY_IS_EQUAL(runtime_result(i), expected);
  }
}

template <typename = void>
void test_memcpy() {
  for (int i = 0; i < 5; ++i) {
    const int num_threads = internal::random<int>(3, 11);
    PoolDevice pool(num_threads);

    const int size = internal::random<int>(13, 7632);
    Tensor<float, 1> t1(size);
    t1.setRandom();
    std::vector<float> result(static_cast<std::size_t>(size));
    pool.device.memcpy(&result[0], t1.data(), static_cast<std::size_t>(size) * sizeof(float));
    for (int j = 0; j < size; j++) {
      VERIFY_IS_EQUAL(t1(j), result[static_cast<std::size_t>(j)]);
    }
  }

  // An empty tensor has a null data pointer; UBSan reports it if it reaches ::memcpy.
  PoolDevice pool(2);
  Tensor<float, 1> empty(0);
  float untouched = 1.0f;
  pool.device.memcpy(&untouched, empty.data(), 0);
  VERIFY_IS_EQUAL(untouched, 1.0f);
}

// The executors copy the evaluator per task; a copy must not destroy the forced-eval buffer's elements. The async path
// also constructs the buffer's non-POD elements before evaluating into them.
template <bool Async>
void test_multithread_forced_eval_non_pod() {
  PoolDevice pool(4);
  Tensor<std::string, 1, ColMajor, int> in(64);
  Tensor<std::string, 2, ColMajor, int> out(8, 8);
  for (int i = 0; i < 64; ++i) in(i) = std::string(40, static_cast<char>('a' + i % 26));
  const array<std::int64_t, 2> shape{{8, 8}};
  pool.assign<Async>(out, in.reshape(shape).eval());
  for (int i = 0; i < 64; ++i) VERIFY_IS_EQUAL(out(i % 8, i / 8), in(i));
}

// A scalar that requires initialization: its constructors set a magic value that operator= checks, and it counts
// live instances so that missing destructor calls are detected.
struct TrackedScalar {
  static constexpr unsigned kMagic = 0x5EEDu;
  static std::atomic<int> instances;
  static std::atomic<int> unconstructed_assignments;
  // Assignments on threads other than test_thread, to check that the work ran on the pool.
  static std::atomic<int> pool_assignments;
  // When positive, the throw_countdown-th default construction on test_thread throws.
  static std::atomic<int> throw_countdown;
  // When positive, the multiply_countdown-th multiplication on test_thread throws.
  static std::atomic<int> multiply_countdown;
  static std::thread::id test_thread;
  float v;
  unsigned magic;
  TrackedScalar() : v(0.0f), magic(kMagic) {
    if (throw_countdown.load() > 0 && std::this_thread::get_id() == test_thread) {
      const int remaining = --throw_countdown;
      if (remaining == 0) EIGEN_THROW_X(std::runtime_error("TrackedScalar"));
    }
    ++instances;
  }
  TrackedScalar(float f) : v(f), magic(kMagic) { ++instances; }
  TrackedScalar(const TrackedScalar& o) : TrackedScalar(o.v) {}
  ~TrackedScalar() {
    magic = 0;
    --instances;
  }
  TrackedScalar& operator=(const TrackedScalar& o) {
    if (magic != kMagic) ++unconstructed_assignments;
    if (std::this_thread::get_id() != test_thread) ++pool_assignments;
    v = o.v;
    return *this;
  }
  TrackedScalar operator+(const TrackedScalar& o) const { return TrackedScalar(v + o.v); }
  TrackedScalar operator-(const TrackedScalar& o) const { return TrackedScalar(v - o.v); }
  TrackedScalar operator*(const TrackedScalar& o) const {
    if (multiply_countdown.load() > 0 && std::this_thread::get_id() == test_thread) {
      const int remaining = --multiply_countdown;
      if (remaining == 0) EIGEN_THROW_X(std::runtime_error("TrackedScalar"));
    }
    return TrackedScalar(v * o.v);
  }
  TrackedScalar operator-() const { return TrackedScalar(-v); }
  TrackedScalar& operator+=(const TrackedScalar& o) { return *this = *this + o; }
  TrackedScalar& operator*=(const TrackedScalar& o) { return *this = *this * o; }
  bool operator==(const TrackedScalar& o) const { return v == o.v; }
  bool operator!=(const TrackedScalar& o) const { return v != o.v; }
};
std::atomic<int> TrackedScalar::instances(0);
std::atomic<int> TrackedScalar::unconstructed_assignments(0);
std::atomic<int> TrackedScalar::pool_assignments(0);
std::atomic<int> TrackedScalar::throw_countdown(0);
std::atomic<int> TrackedScalar::multiply_countdown(0);
std::thread::id TrackedScalar::test_thread;

namespace Eigen {
template <>
struct NumTraits<TrackedScalar> : GenericNumTraits<TrackedScalar> {
  using Real = TrackedScalar;
  using NonInteger = TrackedScalar;
  using Literal = TrackedScalar;
  using Nested = TrackedScalar;
  static constexpr int IsComplex = 0;
  static constexpr int IsInteger = 0;
  static constexpr int IsSigned = 1;
  static constexpr int RequireInitialization = 1;
  static constexpr int ReadCost = 1;
  static constexpr int AddCost = 1;
  static constexpr int MulCost = 1;
};
}  // namespace Eigen

// The thread pool contraction paths, identified by the allocations of one direct contraction: parallel packing
// allocates its packed blocks once, thread-local packing (parallelize_by_sharding_dim_only) also allocates the
// thread-local blocks, and sharding by the inner dimension allocates a buffer and packed blocks per block.
enum class ContractionPath { ParallelPack, ThreadLocalPack, ShardByInnerDim };

// The path depends on the cache sizes, so the tests that check it pin them to typical x86 values.
struct ScopedCacheSizes {
  explicit ScopedCacheSizes(std::ptrdiff_t new_l2 = 1024 * 1024, std::ptrdiff_t new_l3 = 32 * 1024 * 1024)
      : l1(l1CacheSize()), l2(l2CacheSize()), l3(l3CacheSize()) {
    setCpuCacheSizes(32 * 1024, new_l2, new_l3);
  }
  ~ScopedCacheSizes() { setCpuCacheSizes(l1, l2, l3); }
  std::ptrdiff_t l1, l2, l3;
};

// Issue #2714: the threaded contraction paths, async evaluation and temporary results construct and destruct scalars
// that require initialization.
template <int DataLayout>
static void test_multithread_contraction_require_initialization(Index m, Index k, Index n, ContractionPath path) {
  using DimPair = typename Tensor<float, 1>::DimensionPair;
  const ScopedCacheSizes cache_sizes;
  TestAllocator test_allocator;
  TrackedScalar::test_thread = std::this_thread::get_id();

  Tensor<float, 2, DataLayout> left(m, k);
  Tensor<float, 2, DataLayout> right(k, n);
  left.setRandom();
  right.setRandom();
  Eigen::array<DimPair, 1> dims{{DimPair(1, 0)}};
  Tensor<float, 2, DataLayout> expected = left.contract(right, dims);

  TrackedScalar::instances = 0;
  TrackedScalar::unconstructed_assignments = 0;
  {
    // Destroying the pool at the end of this block joins the workers before the checks below: the kernel task that
    // sends the final notification still holds alpha and beta until its frame unwinds.
    PoolDevice pool(4, &test_allocator);
    Tensor<TrackedScalar, 2, DataLayout> t_left = left.template cast<TrackedScalar>();
    Tensor<TrackedScalar, 2, DataLayout> t_right = right.template cast<TrackedScalar>();
    Tensor<TrackedScalar, 2, DataLayout> result(m, n);
    const auto check = [&](float scale) {
      for (Index i = 0; i < result.size(); ++i) {
        VERIFY_IS_APPROX(result.data()[i].v, scale * expected.data()[i]);
      }
    };

    TrackedScalar::pool_assignments = 0;
    const int allocations_before = test_allocator.alloc_count();
    const size_t bytes_before = test_allocator.alloc_bytes();
    result.device(pool.device) = t_left.contract(t_right, dims);
    check(1);
    VERIFY(TrackedScalar::pool_assignments.load() > 0);
    const int allocations = test_allocator.alloc_count() - allocations_before;
    const size_t full_sharded_slice_bytes =
        static_cast<size_t>(k) * static_cast<std::size_t>(numext::maxi(m, n)) * sizeof(TrackedScalar);
    switch (path) {
      case ContractionPath::ParallelPack:
        VERIFY_IS_EQUAL(allocations, 1);
        break;
      case ContractionPath::ThreadLocalPack:
        VERIFY_IS_EQUAL(allocations, 2);
        // With a single k slice, the sharded operand packs into thread-local blocks without a global packed slice.
        VERIFY(test_allocator.alloc_bytes() - bytes_before < full_sharded_slice_bytes);
        break;
      case ContractionPath::ShardByInnerDim:
        VERIFY(allocations >= 3);
        break;
    }
    // A contraction nested in another expression evaluates into a temporary result buffer. The buffer does not
    // depend on the path, so the slowest shape skips it.
    const bool nested = path != ContractionPath::ThreadLocalPack;
    if (nested) {
      result.device(pool.device) = t_left.contract(t_right, dims) + t_left.contract(t_right, dims);
      check(2);
    }

    const size_t async_bytes_before = test_allocator.alloc_bytes();
    Eigen::Barrier done(1);
    result.device(pool.device, [&done]() { done.Notify(); }) = t_left.contract(t_right, dims);
    done.Wait();
    check(1);
    if (path == ContractionPath::ThreadLocalPack) {
      VERIFY(test_allocator.alloc_bytes() - async_bytes_before < full_sharded_slice_bytes);
    }
    if (nested) {
      Eigen::Barrier done_nested(1);
      result.device(pool.device, [&done_nested]() { done_nested.Notify(); }) =
          t_left.contract(t_right, dims) + t_left.contract(t_right, dims);
      done_nested.Wait();
      check(2);
    }
  }
  VERIFY_IS_EQUAL(TrackedScalar::unconstructed_assignments.load(), 0);
  VERIFY_IS_EQUAL(TrackedScalar::instances.load(), 0);
}

// Issue #3436: with full queues, ThreadPool::Schedule() runs a task in place, so the next slice can be packed while the
// kernels of the current one still need their thread-local packed block.
template <int DataLayout, bool Async>
static void test_contraction_with_full_queues(Index m, Index k, Index n) {
  using DimPair = typename Tensor<float, 1>::DimensionPair;
  // Small L2 and L3 caches, so that these shapes pack the sharded operand into thread-local blocks. That path also
  // needs 32 tasks along the sharded dimension: the generic packets give 31 for a size of 8000 and 52 for 16000.
  const ScopedCacheSizes cache_sizes(256 * 1024, 1024 * 1024);

  // Small integers, so that all sums are exact.
  Tensor<float, 2, DataLayout> left(m, k);
  Tensor<float, 2, DataLayout> right(k, n);
  for (Index i = 0; i < left.size(); ++i) left.data()[i] = static_cast<float>(i % 17 - 8);
  for (Index i = 0; i < right.size(); ++i) right.data()[i] = static_cast<float>(i % 13 - 6);
  Eigen::array<DimPair, 1> dims{{DimPair(1, 0)}};
  const Tensor<float, 2, DataLayout> expected = left.contract(right, dims);
  Tensor<float, 2, DataLayout> result(m, n);

  const int num_threads = 4;
  Eigen::Notification release;
  Eigen::Barrier blocked(num_threads);
  TestAllocator test_allocator;
  PoolDevice pool(num_threads, &test_allocator);
  // Block the workers and fill their queues, so that every task of the contraction runs inside Schedule().
  for (int i = 0; i < num_threads; ++i) {
    pool.pool.Schedule([&]() {
      blocked.Notify();
      release.Wait();
    });
  }
  blocked.Wait();
  const int queue_capacity = 1024;
  for (int i = 0; i < num_threads; ++i) {
    for (int j = 0; j < queue_capacity; ++j) pool.pool.ScheduleWithHint([]() {}, i, i + 1);
  }

  pool.assign<Async>(result, left.contract(right, dims));
  release.Notify();

  // A thread-local block can be overwritten only in ContractionPath::ThreadLocalPack, identified by its two
  // allocations, and with more than one k slice. The slices then also share global packed blocks of the sharded
  // operand, which are much larger than the thread-local ones.
  VERIFY_IS_EQUAL(test_allocator.alloc_count(), 2);
  const size_t sharded_bytes = static_cast<size_t>(k) * static_cast<size_t>(numext::maxi(m, n)) * sizeof(float);
  VERIFY(test_allocator.alloc_bytes() > sharded_bytes / 4);
  for (Index i = 0; i < result.size(); ++i) VERIFY_IS_EQUAL(result.data()[i], expected.data()[i]);
}

// A TestAllocator whose throw_countdown-th allocation on TrackedScalar::test_thread throws.
class ThrowingAllocator : public TestAllocator {
 public:
  EIGEN_DEVICE_FUNC void* allocate(size_t num_bytes) const EIGEN_OVERRIDE {
    if (throw_countdown.load() > 0 && std::this_thread::get_id() == TrackedScalar::test_thread) {
      const int remaining = --throw_countdown;
      if (remaining == 0) EIGEN_THROW_X(std::runtime_error("ThrowingAllocator"));
    }
    return TestAllocator::allocate(num_bytes);
  }
  mutable std::atomic<int> throw_countdown{0};
};

// Issue #2714: if a constructor throws partway through constructing the contraction buffers, the elements constructed
// so far are destructed and the buffers are freed.
template <int DataLayout>
static void test_contraction_require_initialization_throws() {
#ifdef EIGEN_EXCEPTIONS
  using DimPair = typename Tensor<float, 1>::DimensionPair;
  const ScopedCacheSizes cache_sizes;
  Eigen::ThreadPool tp(4);
  ThrowingAllocator test_allocator;
  Eigen::ThreadPoolDevice device(&tp, 4, &test_allocator);
  TrackedScalar::test_thread = std::this_thread::get_id();

  // Runs f with the count-th default construction on this thread throwing; returns whether it threw.
  const auto throws_at = [](int count, const auto& f) {
    TrackedScalar::throw_countdown = count;
    bool threw = false;
    try {
      f();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    TrackedScalar::throw_countdown = 0;
    return threw;
  };
  const auto verify_released = [&](int instances) {
    VERIFY_IS_EQUAL(TrackedScalar::instances.load(), instances);
    VERIFY_IS_EQUAL(test_allocator.alloc_count(), test_allocator.dealloc_count());
  };

  // Throws at every element the allocator constructs. With float lhs blocks, only the rhs blocks are constructed.
  const auto sweep_allocator = [&](auto* lhs_tag, int lhs_constructed) {
    using LhsScalar = std::remove_pointer_t<decltype(lhs_tag)>;
    using BlockAllocator = internal::TensorContractionBlockMemAllocator<LhsScalar, TrackedScalar>;
    const Index bm = 3, bk = 4, bn = 5;
    const Index block_elements = lhs_constructed * bm * bk + bn * bk;
    for (int count = 1; count <= block_elements; ++count) {
      LhsScalar* lhs = nullptr;
      TrackedScalar* rhs = nullptr;
      VERIFY(throws_at(count, [&]() { BlockAllocator::allocate(device, bm, bk, bn, &lhs, &rhs); }));
      verify_released(0);
    }

    const Index num_lhs = 2, num_rhs = 3, num_slices = 2;
    const Index slice_elements = (lhs_constructed * num_lhs * bm * bk + num_rhs * bn * bk) * num_slices;
    for (int count = 1; count <= slice_elements; ++count) {
      std::vector<LhsScalar*> lhs_blocks[num_slices];
      std::vector<TrackedScalar*> rhs_blocks[num_slices];
      VERIFY(throws_at(count, [&]() {
        BlockAllocator::allocateSlices(device, bm, bk, bn, num_lhs, num_rhs, num_slices, lhs_blocks, rhs_blocks);
      }));
      verify_released(0);
    }
  };
  TrackedScalar::instances = 0;
  sweep_allocator(static_cast<TrackedScalar*>(nullptr), 1);
  sweep_allocator(static_cast<float*>(nullptr), 0);

  // Parallel evaluation: the EvalParallelContext constructor allocates the packed blocks and, with thread-local
  // packing, the thread-local blocks, all on this thread and before any task starts. A throw while constructing the
  // first block, or from either allocation, releases what the constructor allocated.
  {
    Eigen::array<DimPair, 1> dims{{DimPair(1, 0)}};
    const auto parallel_throws = [&](Index pm, Index pk, Index pn, int allocations) {
      Tensor<TrackedScalar, 2, DataLayout> t_left(pm, pk);
      Tensor<TrackedScalar, 2, DataLayout> t_right(pk, pn);
      Tensor<TrackedScalar, 2, DataLayout> result(pm, pn);
      t_left.setConstant(TrackedScalar(1.0f));
      t_right.setConstant(TrackedScalar(1.0f));
      const auto contract = [&]() { result.device(device) = t_left.contract(t_right, dims); };
      const int live = TrackedScalar::instances.load();
      VERIFY(throws_at(1, contract));
      verify_released(live);
      for (int allocation = 1; allocation <= allocations; ++allocation) {
        test_allocator.throw_countdown = allocation;
        VERIFY(throws_at(0, contract));
        test_allocator.throw_countdown = 0;
        verify_released(live);
      }
    };
    // The paths of these shapes are checked in test_multithread_contraction_require_initialization.
    parallel_throws(131, 67, 509, /*allocations=*/1);
    parallel_throws(3, 127, 20001, /*allocations=*/2);
  }

  // Sharded by the inner dimension: the result of a nested contraction, then the per-block buffers.
  const Index m = 3, k = 100003, n = 11;
  Tensor<float, 2, DataLayout> left(m, k);
  Tensor<float, 2, DataLayout> right(k, n);
  left.setRandom();
  right.setRandom();
  Eigen::array<DimPair, 1> dims{{DimPair(1, 0)}};
  Tensor<float, 2, DataLayout> expected = left.contract(right, dims);
  {
    Tensor<TrackedScalar, 2, DataLayout> t_left = left.template cast<TrackedScalar>();
    Tensor<TrackedScalar, 2, DataLayout> t_right = right.template cast<TrackedScalar>();
    Tensor<TrackedScalar, 2, DataLayout> result(m, n);
    const int live = TrackedScalar::instances.load();
    const int allocations_before = test_allocator.alloc_count();
    result.device(device) = t_left.contract(t_right, dims);
    // Sharding by the inner dimension allocates a buffer and packed blocks per block (see ContractionPath).
    VERIFY(test_allocator.alloc_count() - allocations_before >= 3);
    const int result_elements = static_cast<int>(m * n);
    for (int count : {1, result_elements, result_elements + 1}) {
      VERIFY(throws_at(count, [&]() { result.device(device) = t_left.contract(t_right, dims); }));
      verify_released(live);
      VERIFY(throws_at(
          count, [&]() { result.device(device) = t_left.contract(t_right, dims) + t_left.contract(t_right, dims); }));
      verify_released(live);
    }

    result.device(device) = t_left.contract(t_right, dims);
    for (Index i = 0; i < result.size(); ++i) VERIFY_IS_APPROX(result.data()[i].v, expected.data()[i]);
    verify_released(live);
  }
  VERIFY_IS_EQUAL(TrackedScalar::instances.load(), 0);

  // A throw in the multiplication of a sequential contraction releases the packed blocks, the temporary result and
  // the operands, here a nested contraction with its own temporary result. A throw in a later operand of an
  // expression releases the operands evaluated before it.
  {
    Tensor<TrackedScalar, 2, DataLayout> t_left(9, 10);
    Tensor<TrackedScalar, 2, DataLayout> t_right(10, 11);
    Tensor<TrackedScalar, 2, DataLayout> t_square(11, 11);
    Tensor<TrackedScalar, 2, DataLayout> result(9, 11);
    Tensor<TrackedScalar, 2, DataLayout> concatenated(18, 11);
    t_left.setConstant(TrackedScalar(1.0f));
    t_right.setConstant(TrackedScalar(2.0f));
    t_square.setConstant(TrackedScalar(1.0f));
    // Runs f with the count-th multiplication on this thread throwing; returns whether it threw.
    const auto throws_in_multiply = [](int count, const auto& f) {
      TrackedScalar::multiply_countdown = count;
      bool threw = false;
      try {
        f();
      } catch (const std::runtime_error&) {
        threw = true;
      }
      TrackedScalar::multiply_countdown = 0;
      return threw;
    };
    const int live = TrackedScalar::instances.load();
    TrackedScalar::pool_assignments = 0;
    const int countdown = std::numeric_limits<int>::max();
    TrackedScalar::multiply_countdown = countdown;
    result.device(device) = t_left.contract(t_right, dims);
    const int multiplications = countdown - TrackedScalar::multiply_countdown.load();
    TrackedScalar::multiply_countdown = 0;
    VERIFY_IS_EQUAL(TrackedScalar::pool_assignments.load(), 0);
    VERIFY_IS_EQUAL(result(0, 0).v, 20.0f);

    VERIFY(throws_in_multiply(1, [&]() { result.device(device) = t_left.contract(t_right, dims); }));
    verify_released(live);
    VERIFY(throws_in_multiply(1, [&]() { result.device(device) = t_left.contract(t_right, dims) + result; }));
    verify_released(live);
    // The nested contraction is the operand: it completes, then the outer contraction throws.
    VERIFY(throws_in_multiply(multiplications + 1, [&]() {
      result.device(device) = t_left.contract(t_right, dims).contract(t_square, dims);
    }));
    verify_released(live);

    // A later operand throws after an earlier one completed: the earlier operand's temporary result is released.
    const auto contraction = [&]() { return t_left.contract(t_right, dims); };
    VERIFY(throws_in_multiply(multiplications + 1, [&]() { result.device(device) = contraction() + contraction(); }));
    verify_released(live);
    VERIFY(throws_in_multiply(multiplications + 1, [&]() {
      result.device(device) = contraction().contract(t_square.contract(t_square, dims), dims);
    }));
    verify_released(live);
    Tensor<bool, 2, DataLayout> t_cond(9, 11);
    t_cond.setConstant(true);
    VERIFY(throws_in_multiply(multiplications + 1,
                              [&]() { result.device(device) = t_cond.select(contraction(), contraction()); }));
    verify_released(live);
    VERIFY(throws_in_multiply(multiplications + 1,
                              [&]() { concatenated.device(device) = contraction().concatenate(contraction(), 0); }));
    verify_released(live);

    // A throw in the DefaultDevice executor's own loop, after the operands were evaluated, releases them. The
    // ThreadPoolDevice executor is not covered: its loop can still be running on other threads when this one throws.
    Eigen::DefaultDevice default_device;
    TrackedScalar::multiply_countdown = countdown;
    result.device(default_device) = t_left.contract(t_right, dims);
    const int default_multiplications = countdown - TrackedScalar::multiply_countdown.load();
    TrackedScalar::multiply_countdown = 0;
    VERIFY(throws_in_multiply(default_multiplications + 1,
                              [&]() { result.device(default_device) = contraction() * result; }));
    verify_released(live);
  }
  VERIFY_IS_EQUAL(TrackedScalar::instances.load(), 0);
#endif
}

template <typename = void>
void test_enqueue_with_args() {
  PoolDevice pool(2);
  Eigen::Barrier barrier(2);
  std::atomic<int> sum(0);
  pool.device.enqueue([&sum](Eigen::Barrier* b, int x) { sum += x, b->Notify(); }, &barrier, 3);
  pool.device.enqueueNoNotification([&sum](Eigen::Barrier* b) { sum += 4, b->Notify(); }, &barrier);
  barrier.Wait();
  VERIFY_IS_EQUAL(sum.load(), 7);
}

// The single-block async path frees its scratch before the done callback, after which the device may be destroyed.
template <typename = void>
void test_async_single_block_scratch_freed_before_done() {
  TestAllocator allocator;
  PoolDevice pool(4, &allocator);
  Tensor<float, 3> src(4, 5, 6), other(6, 5, 4), dst(6, 5, 4);
  src.setRandom();
  other.setRandom();
  Eigen::array<Index, 3> perm{{2, 1, 0}};
  // The binary op does not hand the destination buffer to the shuffle, so its block is materialized in scratch.
  const auto expr = src.shuffle(perm) + other;
  int deallocs_at_done = -1;
  Eigen::Barrier done(1);
  auto on_done = [&]() {
    deallocs_at_done = allocator.dealloc_count();
    done.Notify();
  };
  using Assign = TensorAssignOp<decltype(dst), const decltype(expr)>;
  using Executor = internal::TensorAsyncExecutor<const Assign, ThreadPoolDevice, decltype(on_done),
                                                 /*Vectorizable=*/true, internal::TiledEvaluation::On>;
  // With no async subexpressions and a single block, runAsync evaluates and signals on this thread.
  Executor::runAsync(Assign(dst, expr), pool.device, on_done);
  done.Wait();
  VERIFY(allocator.alloc_count() > 0);
  VERIFY_IS_EQUAL(allocator.dealloc_count(), deallocs_at_done);
}

template <typename = void>
void test_multithread_random() {
  PoolDevice pool(2);
  Tensor<float, 1> t(1 << 20);
  t.device(pool.device) = t.random<Eigen::internal::NormalRandomGenerator<float>>();
}

template <int DataLayout>
void test_multithread_shuffle(Allocator* allocator) {
  Tensor<float, 4, DataLayout> tensor(17, 5, 7, 11);
  tensor.setRandom();

  const int num_threads = internal::random<int>(2, 11);
  PoolDevice pool(num_threads, allocator);

  Tensor<float, 4, DataLayout> shuffle(7, 5, 11, 17);
  array<ptrdiff_t, 4> shuffles = {{2, 1, 3, 0}};
  shuffle.device(pool.device) = tensor.shuffle(shuffles);

  for (int i = 0; i < 17; ++i) {
    for (int j = 0; j < 5; ++j) {
      for (int k = 0; k < 7; ++k) {
        for (int l = 0; l < 11; ++l) {
          VERIFY_IS_EQUAL(tensor(i, j, k, l), shuffle(k, j, l, i));
        }
      }
    }
  }
}

template <typename T>
T make_mt_shuffle_val(Index i) {
  return static_cast<T>((i * 13 + 5) % 251);
}

template <>
inline std::string make_mt_shuffle_val<std::string>(Index i) {
  return "s" + std::to_string(i);
}

template <typename T, int N, int DataLayout, bool Async>
void check_mt_shuffle(PoolDevice& pool, const DSizes<Index, N>& dims,
                      const array<int, static_cast<std::size_t>(N)>& perm) {
  DSizes<Index, N> out_dims;
  for (std::size_t i = 0; i < N; ++i) out_dims[i] = dims[static_cast<std::size_t>(perm[i])];
  Tensor<T, N, DataLayout> in(dims);
  Tensor<T, N, DataLayout> out(out_dims);
  for (Index i = 0; i < in.size(); ++i) in.data()[i] = make_mt_shuffle_val<T>(i);
  pool.assign<Async>(out, in.shuffle(perm));

  const auto in_strides = internal::strides<DataLayout>(dims);
  const bool rm = (DataLayout == RowMajor);
  array<Index, static_cast<std::size_t>(N)> coords{};
  Index s = 0;
  for (Index o = 0; o < out.size(); ++o) {
    VERIFY_IS_EQUAL(out.data()[o], in.data()[s]);
    if (o + 1 == out.size()) break;
    for (std::size_t k = 0; k < N; ++k) {
      const std::size_t d = rm ? (N - 1 - k) : k;
      if (++coords[d] < out_dims[d]) {
        s += in_strides[static_cast<std::size_t>(perm[d])];
        break;
      }
      coords[d] = 0;
      s -= in_strides[static_cast<std::size_t>(perm[d])] * (out_dims[d] - 1);
    }
  }
}

class CountingThreadPool : public Eigen::ThreadPoolInterface {
 public:
  explicit CountingThreadPool(int num_threads) : pool_(num_threads) {}
  void Schedule(std::function<void()> fn) override {
    scheduled_.fetch_add(1, std::memory_order_relaxed);
    pool_.Schedule(std::move(fn));
  }
  void ScheduleWithHint(std::function<void()> fn, int start, int limit) override {
    scheduled_.fetch_add(1, std::memory_order_relaxed);
    pool_.ScheduleWithHint(std::move(fn), start, limit);
  }
  void Cancel() override { pool_.Cancel(); }
  int NumThreads() const override { return pool_.NumThreads(); }
  int CurrentThreadId() const override { return pool_.CurrentThreadId(); }
  int scheduled() const { return scheduled_.load(std::memory_order_relaxed); }

 private:
  Eigen::ThreadPool pool_;
  std::atomic<int> scheduled_{0};
};

template <int DataLayout, bool Async>
void test_multithread_shuffle_fast_path() {
  PoolDevice pool(8);
  check_mt_shuffle<uint16_t, 2, DataLayout, Async>(pool, DSizes<Index, 2>(1024, 1025), array<int, 2>{1, 0});
  check_mt_shuffle<double, 2, DataLayout, Async>(pool, DSizes<Index, 2>(521, 523), array<int, 2>{1, 0});
  check_mt_shuffle<double, 2, DataLayout, Async>(pool, DSizes<Index, 2>(528, 528), array<int, 2>{1, 0});
  check_mt_shuffle<uint16_t, 3, DataLayout, Async>(pool, DSizes<Index, 3>(1, 1024, 1025), array<int, 3>{1, 0, 2});
  check_mt_shuffle<float, 2, DataLayout, Async>(pool, DSizes<Index, 2>(262144, 3), array<int, 2>{1, 0});
  check_mt_shuffle<float, 2, DataLayout, Async>(pool, DSizes<Index, 2>(3, 262144), array<int, 2>{1, 0});
  check_mt_shuffle<uint8_t, 4, DataLayout, Async>(pool, DSizes<Index, 4>(4, 3, 512, 512), array<int, 4>{0, 2, 3, 1});
  check_mt_shuffle<uint16_t, 4, DataLayout, Async>(pool, DSizes<Index, 4>(2, 128, 256, 32), array<int, 4>{0, 3, 1, 2});
  check_mt_shuffle<uint8_t, 2, DataLayout, Async>(pool, DSizes<Index, 2>(1000, 1027), array<int, 2>{1, 0});
  check_mt_shuffle<uint8_t, 4, DataLayout, Async>(pool, DSizes<Index, 4>(4, 511, 513, 4), array<int, 4>{0, 2, 1, 3});
  // Row strips with middle axes, middle-axis splits, and large-word / sub-word splits.
  check_mt_shuffle<float, 3, DataLayout, Async>(pool, DSizes<Index, 3>(256, 256, 8), array<int, 3>{2, 1, 0});
  check_mt_shuffle<float, 4, DataLayout, Async>(pool, DSizes<Index, 4>(4, 128, 256, 4), array<int, 4>{0, 3, 2, 1});
  check_mt_shuffle<float, 4, DataLayout, Async>(pool, DSizes<Index, 4>(3, 256, 128, 4), array<int, 4>{3, 2, 1, 0});
  // Middle-axis strip partitioning keeps full 80-row ranges per task so each
  // layout enters the page-strided middle-axis strip path on the 8-thread pool.
  check_mt_shuffle<float, 4, DataLayout, Async>(pool, DSizes<Index, 4>(8, 80, 129, 8), array<int, 4>{0, 3, 2, 1});
  check_mt_shuffle<float, 4, DataLayout, Async>(pool, DSizes<Index, 4>(8, 129, 80, 8), array<int, 4>{2, 1, 0, 3});
  check_mt_shuffle<float, 3, DataLayout, Async>(pool, DSizes<Index, 3>(8, 10, 4096), array<int, 3>{1, 0, 2});
  check_mt_shuffle<float, 3, DataLayout, Async>(pool, DSizes<Index, 3>(2, 3, 65536), array<int, 3>{1, 0, 2});
  // Words whose length is not a multiple of the partition's word strip.
  check_mt_shuffle<float, 3, DataLayout, Async>(pool, DSizes<Index, 3>(3, 5, 40003), array<int, 3>{1, 0, 2});
  check_mt_shuffle<std::string, 3, DataLayout, Async>(pool, DSizes<Index, 3>(3, 5, 2003), array<int, 3>{1, 0, 2});
  // Non-trivially copyable scalars both below and above the parallel threshold, plus contiguous copy.
  check_mt_shuffle<std::string, 3, DataLayout, Async>(pool, DSizes<Index, 3>(4, 5, 7), array<int, 3>{2, 0, 1});
  check_mt_shuffle<std::string, 2, DataLayout, Async>(pool, DSizes<Index, 2>(256, 257), array<int, 2>{1, 0});
  check_mt_shuffle<std::string, 3, DataLayout, Async>(pool, DSizes<Index, 3>(1, 200, 201), array<int, 3>{1, 0, 2});
  // Compound expression ensures evalSubExprsIfNeededAsync passes a const-callable callback.
  {
    Tensor<float, 3, DataLayout> a(4, 5, 7), b(4, 5, 7), out(7, 4, 5);
    a.setRandom();
    b.setRandom();
    pool.assign<Async>(out, (a + b).shuffle(array<int, 3>{2, 0, 1}));
    for (Index i = 0; i < 4; ++i)
      for (Index j = 0; j < 5; ++j)
        for (Index k = 0; k < 7; ++k) VERIFY_IS_EQUAL(out(k, i, j), a(i, j, k) + b(i, j, k));
  }
}

template <typename = void>
void test_multithread_shuffle_partitioning() {
  auto expect_parallel = [](auto dims, auto perm) {
    constexpr int N = internal::array_size<decltype(perm)>::value;
    DSizes<Index, N> out_dims;
    for (std::size_t i = 0; i < N; ++i) out_dims[i] = dims[static_cast<std::size_t>(perm[i])];
    Tensor<float, N, RowMajor> in(dims), out(out_dims);
    in.setZero();
    CountingThreadPool pool(8);
    Eigen::ThreadPoolDevice dev(&pool, 8);
    out.device(dev) = in.shuffle(perm);
    VERIFY_IS_NOT_EQUAL(pool.scheduled(), 0);
  };
  expect_parallel(DSizes<Index, 3>(256, 256, 8), array<int, 3>{2, 1, 0});
  expect_parallel(DSizes<Index, 3>(8, 10, 4096), array<int, 3>{1, 0, 2});
  expect_parallel(DSizes<Index, 3>(2, 3, 65536), array<int, 3>{1, 0, 2});
  expect_parallel(DSizes<Index, 4>(4, 128, 256, 4), array<int, 4>{0, 3, 2, 1});
  expect_parallel(DSizes<Index, 4>(3, 256, 128, 4), array<int, 4>{3, 2, 1, 0});
  expect_parallel(DSizes<Index, 4>(8, 80, 129, 8), array<int, 4>{0, 3, 2, 1});

  // The blocks parallelFor cuts must be even at thread counts that do not divide
  // the number of words or slabs. Dealt in rounds of `threads`, the blocks give
  // a parallel efficiency of total_units / (rounds * threads * max_block).
  auto expect_balanced = [](auto dims, auto perm, int threads) {
    constexpr int N = internal::array_size<decltype(perm)>::value;
    using Executor = internal::TensorTransposeExecutor<float, N, Index, Eigen::ThreadPoolDevice>;
    Eigen::ThreadPool pool(threads);
    Eigen::ThreadPoolDevice dev(&pool, threads);
    internal::TensorTransposePlan<N, Index> balanced_plan;
    balanced_plan.build(dims, perm, RowMajor);
    internal::TransposeTaskPartition<N, Index> balanced_part;
    TensorOpCost unit_cost;
    VERIFY(Executor::buildParallelPlan(dev, balanced_plan, balanced_part, unit_cost));
    std::mutex mu;
    Index blocks = 0;
    Index max_block = 0;
    dev.parallelFor(balanced_part.total_units, unit_cost, [&](Index first, Index last) {
      std::lock_guard<std::mutex> lock(mu);
      ++blocks;
      max_block = numext::maxi(max_block, last - first);
    });
    const Index rounds = numext::div_ceil<Index>(blocks, threads);
    VERIFY(10 * balanced_part.total_units >= 9 * rounds * threads * max_block);
  };
  for (int threads : {2, 3, 4, 6, 8}) {
    expect_balanced(DSizes<Index, 3>(8, 10, 32768), array<int, 3>{1, 0, 2}, threads);
    expect_balanced(DSizes<Index, 3>(2, 3, 262144), array<int, 3>{1, 0, 2}, threads);
    expect_balanced(DSizes<Index, 4>(5, 2, 3, 262144), array<int, 4>{0, 2, 1, 3}, threads);
    expect_balanced(DSizes<Index, 3>(5, 512, 512), array<int, 3>{0, 2, 1}, threads);
    expect_balanced(DSizes<Index, 3>(9, 512, 512), array<int, 3>{0, 2, 1}, threads);
    expect_balanced(DSizes<Index, 4>(5, 1024, 1024, 8), array<int, 4>{0, 3, 2, 1}, threads);
  }

  // Page-strided rows with several middle-axis slices per cache line are split
  // across whole middle-axis strips, not across rows or narrow column strips.
  {
    internal::TensorTransposePlan<3, Index> strip_plan;
    strip_plan.build(DSizes<Index, 3>(1024, 1024, 8), array<int, 3>{2, 1, 0}, RowMajor);
    using StripPartition = internal::TransposeTaskPartition<3, Index>;
    StripPartition strip_part;
    strip_part.template init<float>(strip_plan, 8);
    VERIFY(strip_part.mode == StripPartition::Mode::kBelowB);
    VERIFY_IS_EQUAL(strip_part.strip_size, internal::transpose_middle_axis_strip<float>(strip_plan));

    internal::TensorTransposePlan<4, Index> batch_strip_plan;
    batch_strip_plan.build(DSizes<Index, 4>(5, 1024, 1024, 8), array<int, 4>{0, 3, 2, 1}, RowMajor);
    using BatchStripPartition = internal::TransposeTaskPartition<4, Index>;
    BatchStripPartition batch_strip_part;
    batch_strip_part.template init<float>(batch_strip_plan, 4);
    VERIFY(batch_strip_part.mode == BatchStripPartition::Mode::kBelowB);
    VERIFY_IS_EQUAL(batch_strip_part.strip_size, internal::transpose_middle_axis_strip<float>(batch_strip_plan));
  }

  // Large batches of small matrices still keep whole outer slabs per unit.
  {
    internal::TensorTransposePlan<3, Index> batch_plan;
    batch_plan.build(DSizes<Index, 3>(65536, 16, 16), array<int, 3>{0, 2, 1}, RowMajor);
    using BatchPartition = internal::TransposeTaskPartition<3, Index>;
    BatchPartition batch_part;
    batch_part.template init<float>(batch_plan, 8);
    VERIFY(batch_part.mode == BatchPartition::Mode::kAboveB);
    VERIFY_IS_EQUAL(batch_part.total_units, 65536);
  }

  // Ensure 32-bit signed Index partitioning does not overflow on many outer slabs.
  internal::TensorTransposePlan<3, int> plan;
  plan.build(DSizes<int, 3>(1 << 28, 2, 2), array<int, 3>{0, 2, 1}, RowMajor);
  internal::TransposeTaskPartition<3, int> part;
  part.template init<uint8_t>(plan, 8);
  VERIFY_IS_EQUAL(part.total_units, 1 << 28);

  // Also verify 32-bit Index execution directly on a ThreadPoolDevice.
  {
    PoolDevice pool(4);
    const DSizes<int, 3> dims(1024, 512, 4);
    std::vector<uint8_t> in(static_cast<size_t>(dims.TotalSize()));
    std::vector<uint8_t> out(static_cast<size_t>(dims.TotalSize()), 0);
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<uint8_t>(i * 17 + 3);
    internal::TensorTransposeExecutor<uint8_t, 3, int, Eigen::ThreadPoolDevice>::run(
        pool.device, dims, array<int, 3>{0, 2, 1}, RowMajor, in.data(), out.data());
    for (int i = 0; i < 1024; ++i)
      for (int j = 0; j < 512; ++j)
        for (int k = 0; k < 4; ++k)
          VERIFY_IS_EQUAL(out[static_cast<size_t>((i * 4 + k) * 512 + j)],
                          in[static_cast<size_t>((i * 512 + j) * 4 + k)]);
  }
}

template <typename = void>
void test_threadpool_allocate(TestAllocator* allocator) {
  const int num_threads = internal::random<int>(2, 11);
  const int num_allocs = internal::random<int>(2, 11);
  PoolDevice pool(num_threads, allocator);

  for (int a = 0; a < num_allocs; ++a) {
    void* ptr = pool.device.allocate(512);
    pool.device.deallocate(ptr);
  }
  VERIFY(allocator != nullptr);
  VERIFY_IS_EQUAL(allocator->alloc_count(), num_allocs);
  VERIFY_IS_EQUAL(allocator->dealloc_count(), num_allocs);
}

template <int DataLayout, bool Async>
void test_multithread_zero_dim_contraction() {
  PoolDevice pool(internal::random<int>(2, 11));
  const auto assign = [&](auto& dst, const auto& expr) { pool.assign<Async>(dst, expr); };
  tensor_test::test_zero_dim_contraction_matrices<DataLayout, float>(assign);
  tensor_test::test_zero_dim_contraction_multidims<DataLayout, float>(assign);
  tensor_test::test_zero_dim_contraction_outer_zeros<DataLayout, float>(assign);
  tensor_test::test_zero_dim_contraction_output_kernel<DataLayout, float>(assign);
  tensor_test::test_rank0_operand_contraction<DataLayout>(assign);
}

namespace {
struct DisabledDirectEvalKernel {
  static constexpr bool HasDirectEval = false;
};

struct DirectEvalScalar {
  float v = 0.0f;
  DirectEvalScalar() = default;
  DirectEvalScalar(float val) : v(val) {}
  // GCC 13.3 for AArch64 stops with "unrecognizable insn" in (a + a).contract(b) when this is inlined.
  EIGEN_DONT_INLINE DirectEvalScalar operator+(const DirectEvalScalar& o) const { return DirectEvalScalar(v + o.v); }
  DirectEvalScalar operator*(const DirectEvalScalar& o) const { return DirectEvalScalar(v * o.v); }
  DirectEvalScalar& operator+=(const DirectEvalScalar& o) {
    v += o.v;
    return *this;
  }
  bool operator==(const DirectEvalScalar& o) const { return v == o.v; }
};

// How a contraction that the hook declined was evaluated.
enum class DeclinedPath { Gemv, Gemm, ShardByInnerDim, ParallelContext };

struct DirectEvalState {
  bool should_handle = false;
  int calls = 0;
  // Counted on the pool threads too. evalGemmPartial() allocates blocks once per call, and only EvalParallelContext
  // allocates slices.
  std::atomic<int> block_allocations{0};
  std::atomic<int> slice_allocations{0};
  std::atomic<int> output_kernel_calls{0};
  int last_threads = 0;
  bool last_swapped = false;
  // The number of coefficients of an operand without raw access, else 0.
  Index last_non_raw_lhs_size = 0;
  Index last_non_raw_rhs_size = 0;

  static DirectEvalState& get() {
    static DirectEvalState state;
    return state;
  }

  void reset(bool handle) {
    should_handle = handle;
    calls = 0;
    block_allocations = 0;
    slice_allocations = 0;
    output_kernel_calls = 0;
  }

  // The hook evaluated the whole contraction, and nothing was evaluated after it.
  void verify_handled() const {
    VERIFY_IS_EQUAL(calls, 1);
    VERIFY_IS_EQUAL(block_allocations.load(), 0);
    VERIFY_IS_EQUAL(slice_allocations.load(), 0);
    VERIFY_IS_EQUAL(output_kernel_calls.load(), 1);
  }

  void verify_declined(DeclinedPath expected) const {
    VERIFY_IS_EQUAL(calls, 1);
    const int blocks = block_allocations.load();
    const DeclinedPath path = slice_allocations.load() > 0 ? DeclinedPath::ParallelContext
                              : blocks > 1                 ? DeclinedPath::ShardByInnerDim
                              : blocks == 1                ? DeclinedPath::Gemm
                                                           : DeclinedPath::Gemv;
    VERIFY(path == expected);
  }
};

// Adds 10 * i + j to the output coefficient (i, j).
struct DirectEvalBiasKernel {
  template <typename OutputMapper>
  void operator()(const OutputMapper& output_mapper, const TensorContractionParams&, Index i0, Index j0, Index nr,
                  Index nc) const {
    ++DirectEvalState::get().output_kernel_calls;
    for (Index c = 0; c < nc; ++c)
      for (Index r = 0; r < nr; ++r)
        output_mapper(r, c) += DirectEvalScalar(static_cast<float>(10 * (i0 + r) + j0 + c));
  }
};

template <typename Mapper, std::enable_if_t<!Mapper::DirectOffsets, int> = 0>
Index non_raw_size(const Mapper& mapper) {
  return mapper.get_tensor().evaluator().dimensions().TotalSize();
}
template <typename Mapper, std::enable_if_t<Mapper::DirectOffsets, int> = 0>
Index non_raw_size(const Mapper&) {
  return 0;
}
}  // namespace

namespace Eigen {
template <>
struct NumTraits<DirectEvalScalar> : GenericNumTraits<DirectEvalScalar> {
  static constexpr int RequireInitialization = 0;
};

namespace internal {
template <typename StorageIndex, typename OutputMapper, typename LhsMapper, typename RhsMapper>
struct TensorContractionKernel<DirectEvalScalar, DirectEvalScalar, DirectEvalScalar, StorageIndex, OutputMapper,
                               LhsMapper, RhsMapper> {
  static constexpr bool HasBeta = false;
  static constexpr bool HasDirectEval = true;

  TensorContractionKernel(StorageIndex m_, StorageIndex k_, StorageIndex n_, StorageIndex bm_, StorageIndex bk_,
                          StorageIndex bn_)
      : m(m_), k(k_), n(n_), bm(bm_), bk(bk_), bn(bn_) {}

  using LhsBlock = DirectEvalScalar*;
  using RhsBlock = DirectEvalScalar*;
  using BlockMemAllocator = TensorContractionBlockMemAllocator<DirectEvalScalar, DirectEvalScalar>;
  using BlockMemHandle = typename BlockMemAllocator::BlockMemHandle;
  using Traits = gebp_traits<DirectEvalScalar, DirectEvalScalar>;
  using LhsPacker = gemm_pack_lhs<DirectEvalScalar, StorageIndex, typename LhsMapper::SubMapper, Traits::mr,
                                  Traits::LhsProgress, typename Traits::LhsPacket4Packing, ColMajor>;
  using RhsPacker = gemm_pack_rhs<DirectEvalScalar, StorageIndex, typename RhsMapper::SubMapper, Traits::nr, ColMajor>;
  using GebpKernel =
      gebp_kernel<DirectEvalScalar, DirectEvalScalar, StorageIndex, OutputMapper, Traits::mr, Traits::nr, false, false>;

  template <typename Device>
  BlockMemHandle allocate(Device& d, LhsBlock* lhs_block, RhsBlock* rhs_block) {
    ++DirectEvalState::get().block_allocations;
    return BlockMemAllocator::allocate(d, bm, bk, bn, lhs_block, rhs_block);
  }
  template <typename Device>
  BlockMemHandle allocateSlices(Device& d, const StorageIndex num_lhs, const StorageIndex num_rhs,
                                const StorageIndex num_slices, std::vector<LhsBlock>* lhs_blocks,
                                std::vector<RhsBlock>* rhs_blocks) {
    ++DirectEvalState::get().slice_allocations;
    return BlockMemAllocator::allocateSlices(d, bm, bk, bn, num_lhs, num_rhs, num_slices, lhs_blocks, rhs_blocks);
  }
  template <typename Device>
  static void deallocate(Device& d, const BlockMemHandle& handle) {
    BlockMemAllocator::deallocate(d, handle);
  }
  EIGEN_DONT_INLINE void packLhs(LhsBlock* lhsBlock, const typename LhsMapper::SubMapper& data_mapper,
                                 const StorageIndex depth, const StorageIndex rows) {
    LhsPacker()(*lhsBlock, data_mapper, depth, rows, 0, 0);
  }
  EIGEN_DONT_INLINE void packRhs(RhsBlock* rhsBlock, const typename RhsMapper::SubMapper& data_mapper,
                                 const StorageIndex depth, const StorageIndex cols) {
    RhsPacker()(*rhsBlock, data_mapper, depth, cols);
  }
  EIGEN_DONT_INLINE void invoke(const OutputMapper& output_mapper, const LhsBlock& lhsBlock, const RhsBlock& rhsBlock,
                                const StorageIndex rows, const StorageIndex depth, const StorageIndex cols,
                                const DirectEvalScalar alpha, const DirectEvalScalar /*beta*/) {
    GebpKernel()(output_mapper, lhsBlock, rhsBlock, rows, depth, cols, alpha, -1, -1, 0, 0);
  }

  template <typename Device, typename OutputKernelType>
  static bool evalDirect(const Device& device, const LhsMapper& lhs, const RhsMapper& rhs, const OutputMapper& output,
                         const OutputKernelType& output_kernel, const TensorContractionParams& params, StorageIndex m,
                         StorageIndex n, StorageIndex k) {
    ++DirectEvalState::get().calls;
    DirectEvalState::get().last_threads = device.numThreads();
    DirectEvalState::get().last_swapped = params.swapped_arguments;
    DirectEvalState::get().last_non_raw_lhs_size = non_raw_size(lhs);
    DirectEvalState::get().last_non_raw_rhs_size = non_raw_size(rhs);
    if (!DirectEvalState::get().should_handle) {
      // The evaluator must overwrite what a declining kernel wrote.
      output(m - 1, n - 1) = DirectEvalScalar(-1.0f);
      return false;
    }
    for (StorageIndex j = 0; j < n; ++j) {
      for (StorageIndex i = 0; i < m; ++i) {
        DirectEvalScalar acc(0.0f);
        for (StorageIndex p = 0; p < k; ++p) acc += lhs(i, p) * rhs(p, j);
        output(i, j) = acc;
      }
    }
    output_kernel(output, params, StorageIndex(0), StorageIndex(0), m, n);
    return true;
  }

  const StorageIndex m, k, n, bm, bk, bn;
};
}  // namespace internal
}  // namespace Eigen

template <int Layout>
void test_contraction_direct_eval_hook() {
  static_assert(!internal::TensorContractionKernelDirectEval<int>::value, "kernels without the flag opt out");
  static_assert(!internal::TensorContractionKernelDirectEval<DisabledDirectEvalKernel>::value, "false opts out");

  // End-to-end evalProductImpl dispatch test (tp has 4 threads, device capped at 2).
  constexpr bool row_major = (Layout == RowMajor);
  Eigen::ThreadPool tp(4);
  Eigen::ThreadPoolDevice device(&tp, 2);
  using DimPair = typename Tensor<float, 1>::DimensionPair;
  const Eigen::array<DimPair, 1> dims{{DimPair(1, 0)}};

  Tensor<DirectEvalScalar, 2, Layout> a(4, 3);
  Tensor<DirectEvalScalar, 2, Layout> b(3, 2);
  for (Index i = 0; i < 4; ++i)
    for (Index j = 0; j < 3; ++j) a(i, j) = DirectEvalScalar(static_cast<float>(i + j + 1));
  for (Index i = 0; i < 3; ++i)
    for (Index j = 0; j < 2; ++j) b(i, j) = DirectEvalScalar(static_cast<float>(i * 2 + j + 1));

  Tensor<DirectEvalScalar, 2, Layout> expected(4, 2);
  DirectEvalState::get().reset(/*handle=*/false);
  expected.device(device) = a.contract(b, dims);
  DirectEvalState::get().verify_declined(DeclinedPath::Gemm);
  VERIFY_IS_EQUAL(DirectEvalState::get().last_threads, 2);
  VERIFY_IS_EQUAL(DirectEvalState::get().last_swapped, row_major);
  VERIFY_IS_EQUAL(DirectEvalState::get().last_non_raw_lhs_size, 0);
  VERIFY_IS_EQUAL(DirectEvalState::get().last_non_raw_rhs_size, 0);

  // Handled with an asymmetric OutputKernel and non-RawAccess LHS expression (a + a).
  Tensor<DirectEvalScalar, 2, Layout> got(4, 2);
  got.setConstant(DirectEvalScalar(-999.0f));
  DirectEvalState::get().reset(/*handle=*/true);
  got.device(device) = (a + a).contract(b, dims, DirectEvalBiasKernel());
  DirectEvalState::get().verify_handled();
  VERIFY_IS_EQUAL(DirectEvalState::get().last_non_raw_lhs_size, row_major ? 0 : a.size());
  VERIFY_IS_EQUAL(DirectEvalState::get().last_non_raw_rhs_size, row_major ? a.size() : 0);
  for (Index i = 0; i < 4; ++i) {
    for (Index j = 0; j < 2; ++j) {
      const Index bi = row_major ? j : i;
      const Index bj = row_major ? i : j;
      VERIFY_IS_EQUAL(got(i, j).v, 2.0f * expected(i, j).v + static_cast<float>(10 * bi + bj));
    }
  }

  // Async evaluation must bypass evalDirect.
  DirectEvalState::get().calls = 0;
  Tensor<DirectEvalScalar, 2, Layout> async_out(4, 2);
  Eigen::Barrier done(1);
  async_out.device(device, [&done]() { done.Notify(); }) = a.contract(b, dims);
  done.Wait();
  VERIFY_IS_EQUAL(DirectEvalState::get().calls, 0);
  for (Index i = 0; i < 4; ++i)
    for (Index j = 0; j < 2; ++j) VERIFY_IS_EQUAL(async_out(i, j).v, expected(i, j).v);

  // Zero-size contractions must bypass evalDirect.
  DirectEvalState::get().calls = 0;
  Tensor<DirectEvalScalar, 2, Layout> k0_a(4, 0), k0_b(0, 2), k0_out(4, 2);
  k0_out.device(device) = k0_a.contract(k0_b, dims);
  Tensor<DirectEvalScalar, 2, Layout> m0_a(0, 3), m0_b(3, 2), m0_out(0, 2);
  m0_out.device(device) = m0_a.contract(m0_b, dims);
  VERIFY_IS_EQUAL(DirectEvalState::get().calls, 0);
}

// A kernel that reads its operands through the mappers of the hook computes what the declined contraction does. The
// hook runs before the evaluator chooses a path, and `path` is the one that this shape takes without it.
template <int Layout, int LDims, int RDims, int ContractDims>
void verify_direct_eval_matches_declined(
    const Eigen::array<Index, static_cast<std::size_t>(LDims)>& lhs_dims,
    const Eigen::array<Index, static_cast<std::size_t>(RDims)>& rhs_dims,
    const Eigen::array<Tensor<float, 1>::DimensionPair, static_cast<std::size_t>(ContractDims)>& dims,
    const Eigen::array<Index, static_cast<std::size_t>(LDims + RDims - 2 * ContractDims)>& result_dims,
    DeclinedPath path) {
  const ScopedCacheSizes cache_sizes;
  const PoolDevice pool(4);
  Tensor<DirectEvalScalar, LDims, Layout> lhs(lhs_dims);
  Tensor<DirectEvalScalar, RDims, Layout> rhs(rhs_dims);
  // Small integers, so that every partial sum is exact and the order of the additions does not matter.
  for (Index i = 0; i < lhs.size(); ++i) lhs.data()[i] = DirectEvalScalar(static_cast<float>(1 + i % 23));
  for (Index i = 0; i < rhs.size(); ++i) rhs.data()[i] = DirectEvalScalar(static_cast<float>(1 + i % 19));

  const auto expr = lhs.contract(rhs, dims, DirectEvalBiasKernel());
  Tensor<DirectEvalScalar, LDims + RDims - 2 * ContractDims, Layout> declined(result_dims), handled(result_dims);
  DirectEvalState::get().reset(/*handle=*/false);
  declined.device(pool.device) = expr;
  DirectEvalState::get().verify_declined(path);
  DirectEvalState::get().reset(/*handle=*/true);
  handled.device(pool.device) = expr;
  DirectEvalState::get().verify_handled();
  for (Index i = 0; i < declined.size(); ++i) VERIFY_IS_EQUAL(handled.data()[i].v, declined.data()[i].v);
}

template <int Layout>
void test_contraction_direct_eval_shapes() {
  using DimPair = typename Tensor<float, 1>::DimensionPair;
  // One operand has two free dimensions on either side of the contracted one.
  verify_direct_eval_matches_declined<Layout, 3, 2, 1>({{2, 4, 3}}, {{4, 5}}, {{DimPair(1, 0)}}, {{2, 3, 5}},
                                                       DeclinedPath::Gemm);
  // Two contracted dimensions, not adjacent in lhs and in the opposite order in rhs.
  verify_direct_eval_matches_declined<Layout, 3, 3, 2>({{4, 3, 2}}, {{2, 4, 5}}, {{DimPair(0, 1), DimPair(2, 0)}},
                                                       {{3, 5}}, DeclinedPath::Gemm);
  verify_direct_eval_matches_declined<Layout, 2, 2, 1>({{3, 30011}}, {{30011, 11}}, {{DimPair(1, 0)}}, {{3, 11}},
                                                       DeclinedPath::ShardByInnerDim);
  verify_direct_eval_matches_declined<Layout, 2, 2, 1>({{120, 70}}, {{70, 100}}, {{DimPair(1, 0)}}, {{120, 100}},
                                                       DeclinedPath::ParallelContext);
  // n == 1. The evaluator swaps the operands for RowMajor, so there n counts the rows of the result.
  const Index rows = Layout == RowMajor ? 1 : 7;
  const Index cols = Layout == RowMajor ? 7 : 1;
  verify_direct_eval_matches_declined<Layout, 2, 2, 1>({{rows, 5}}, {{5, cols}}, {{DimPair(1, 0)}}, {{rows, cols}},
                                                       DeclinedPath::Gemv);
}

EIGEN_DECLARE_TEST(tensor_thread_pool) {
  CALL_SUBTEST_1(test_multithread_elementwise<false>());
  CALL_SUBTEST_1(test_multithread_elementwise<true>());
  CALL_SUBTEST_1(test_multithread_compound_assignment<>());

  CALL_SUBTEST_2(test_multithread_contraction<ColMajor>());
  CALL_SUBTEST_2(test_multithread_contraction<RowMajor>());
  CALL_SUBTEST_2(test_multithread_gemv_transpose<ColMajor>());
  CALL_SUBTEST_2(test_multithread_gemv_transpose<RowMajor>());

  CALL_SUBTEST_3(test_async_multithread_chip<>());
  CALL_SUBTEST_3(test_multithread_trace<ColMajor>());
  CALL_SUBTEST_3(test_multithread_trace<RowMajor>());
  CALL_SUBTEST_3(test_multithread_tensor_ref<ColMajor>());
  CALL_SUBTEST_3(test_multithread_tensor_ref<RowMajor>());
  CALL_SUBTEST_3((test_multithread_tensor_ref_shared_count<ColMajor, false>()));
  CALL_SUBTEST_3((test_multithread_tensor_ref_shared_count<RowMajor, false>()));
  CALL_SUBTEST_3((test_multithread_tensor_ref_shared_count<ColMajor, true>()));
  CALL_SUBTEST_3(test_async_forwarding_evaluators<ColMajor>());
  CALL_SUBTEST_3(test_async_forwarding_evaluators<RowMajor>());

  CALL_SUBTEST_4(test_multithread_volume_patch<false>());
  CALL_SUBTEST_4(test_multithread_volume_patch<true>());
  CALL_SUBTEST_4(test_multithread_tiled_stateful_functor<false>());
  CALL_SUBTEST_4(test_multithread_tiled_stateful_functor<true>());

  CALL_SUBTEST_5((test_multithread_contraction_agrees_with_singlethread<ColMajor, false>()));
  CALL_SUBTEST_5((test_multithread_contraction_agrees_with_singlethread<RowMajor, false>()));
  CALL_SUBTEST_5((test_multithread_contraction_with_output_kernel<ColMajor, false>()));
  CALL_SUBTEST_5((test_multithread_contraction_with_output_kernel<RowMajor, false>()));
  CALL_SUBTEST_5((test_contraction_with_full_queues<ColMajor, false>(16, 700, 16000)));
  CALL_SUBTEST_5((test_contraction_with_full_queues<ColMajor, false>(16000, 700, 16)));
  CALL_SUBTEST_5((test_contraction_with_full_queues<RowMajor, false>(16, 700, 16000)));
  CALL_SUBTEST_5((test_contraction_with_full_queues<RowMajor, false>(16000, 700, 16)));

  CALL_SUBTEST_6((test_multithread_contraction_agrees_with_singlethread<ColMajor, true>()));
  CALL_SUBTEST_6((test_multithread_contraction_agrees_with_singlethread<RowMajor, true>()));
  CALL_SUBTEST_6((test_multithread_contraction_with_output_kernel<ColMajor, true>()));
  CALL_SUBTEST_6((test_multithread_contraction_with_output_kernel<RowMajor, true>()));
  CALL_SUBTEST_6((test_contraction_with_full_queues<ColMajor, true>(16, 700, 16000)));
  CALL_SUBTEST_6((test_contraction_with_full_queues<ColMajor, true>(16000, 700, 16)));
  CALL_SUBTEST_6((test_contraction_with_full_queues<RowMajor, true>(16, 700, 16000)));
  CALL_SUBTEST_6((test_contraction_with_full_queues<RowMajor, true>(16000, 700, 16)));
  CALL_SUBTEST_6(test_async_contraction_eval_subexprs_dedup<ColMajor>());
  CALL_SUBTEST_6(test_async_contraction_eval_subexprs_dedup<RowMajor>());

  // Test EvalShardedByInnerDimContext parallelization strategy.
  CALL_SUBTEST_7((test_sharded_by_inner_dim_contraction<ColMajor, false, false>()));
  CALL_SUBTEST_7((test_sharded_by_inner_dim_contraction<RowMajor, false, false>()));
  CALL_SUBTEST_7((test_sharded_by_inner_dim_contraction<ColMajor, false, true>()));
  CALL_SUBTEST_7((test_sharded_by_inner_dim_contraction<RowMajor, false, true>()));
  CALL_SUBTEST_7(test_sharded_by_inner_dim_cost_model<ColMajor>());
  CALL_SUBTEST_7(test_sharded_by_inner_dim_cost_model<RowMajor>());

  CALL_SUBTEST_8((test_sharded_by_inner_dim_contraction<ColMajor, true, false>()));
  CALL_SUBTEST_8((test_sharded_by_inner_dim_contraction<RowMajor, true, false>()));
  CALL_SUBTEST_8((test_sharded_by_inner_dim_contraction<ColMajor, true, true>()));
  CALL_SUBTEST_8((test_sharded_by_inner_dim_contraction<RowMajor, true, true>()));

  // Exercise various cases that have been problematic in the past.
  CALL_SUBTEST_9(test_contraction_corner_cases<ColMajor>());
  CALL_SUBTEST_9(test_contraction_corner_cases<RowMajor>());
  CALL_SUBTEST_9(test_contraction_direct_eval_hook<ColMajor>());
  CALL_SUBTEST_9(test_contraction_direct_eval_hook<RowMajor>());
  CALL_SUBTEST_9(test_contraction_direct_eval_shapes<ColMajor>());
  CALL_SUBTEST_9(test_contraction_direct_eval_shapes<RowMajor>());
  CALL_SUBTEST_9((test_multithread_gemv_const_and_output_kernel<ColMajor, float, false>()));
  CALL_SUBTEST_9((test_multithread_gemv_const_and_output_kernel<RowMajor, float, true>()));

  CALL_SUBTEST_10(test_full_contraction<ColMajor>());
  CALL_SUBTEST_10(test_full_contraction<RowMajor>());

  CALL_SUBTEST_11(test_multithreaded_reductions<ColMajor>());
  CALL_SUBTEST_11(test_multithreaded_reductions<RowMajor>());
  CALL_SUBTEST_11(test_multithreaded_full_reduction_throws<>());
  CALL_SUBTEST_11(test_multithreaded_full_reduction_throws_in_setup<>());
  CALL_SUBTEST_11(test_multithreaded_complex_reduction<>());
  CALL_SUBTEST_11(test_multithreaded_value_transforming_full_reduction<>());
  CALL_SUBTEST_11(test_multithreaded_argmax<>());
  CALL_SUBTEST_11(test_multithreaded_complex_partial_reductions<>());

  CALL_SUBTEST_12(test_memcpy<>());
  CALL_SUBTEST_12(test_multithread_random<>());
  CALL_SUBTEST_12(test_multithread_forced_eval_non_pod<false>());
  CALL_SUBTEST_12(test_enqueue_with_args<>());
  CALL_SUBTEST_12(test_multithread_forced_eval_non_pod<true>());
  CALL_SUBTEST_12(test_async_single_block_scratch_freed_before_done<>());
  CALL_SUBTEST_12(
      test_multithread_contraction_require_initialization<ColMajor>(131, 67, 509, ContractionPath::ParallelPack));
  CALL_SUBTEST_12(
      test_multithread_contraction_require_initialization<RowMajor>(131, 67, 509, ContractionPath::ParallelPack));
  CALL_SUBTEST_12(
      test_multithread_contraction_require_initialization<ColMajor>(3, 127, 20001, ContractionPath::ThreadLocalPack));
  CALL_SUBTEST_12(
      test_multithread_contraction_require_initialization<RowMajor>(3, 127, 20001, ContractionPath::ThreadLocalPack));
  CALL_SUBTEST_12(
      test_multithread_contraction_require_initialization<ColMajor>(3, 100003, 11, ContractionPath::ShardByInnerDim));
  CALL_SUBTEST_12(
      test_multithread_contraction_require_initialization<RowMajor>(3, 100003, 11, ContractionPath::ShardByInnerDim));
  CALL_SUBTEST_12(test_contraction_require_initialization_throws<ColMajor>());
  CALL_SUBTEST_12(test_contraction_require_initialization_throws<RowMajor>());

  TestAllocator test_allocator;
  CALL_SUBTEST_13(test_multithread_shuffle<ColMajor>(nullptr));
  CALL_SUBTEST_13(test_multithread_shuffle<RowMajor>(&test_allocator));
  CALL_SUBTEST_13(test_threadpool_allocate<>(&test_allocator));
  CALL_SUBTEST_13((test_multithread_shuffle_fast_path<ColMajor, false>()));
  CALL_SUBTEST_13((test_multithread_shuffle_fast_path<RowMajor, false>()));
  CALL_SUBTEST_13((test_multithread_shuffle_fast_path<ColMajor, true>()));
  CALL_SUBTEST_13((test_multithread_shuffle_fast_path<RowMajor, true>()));
  CALL_SUBTEST_13(test_multithread_shuffle_partitioning<>());

  CALL_SUBTEST_14((test_multithread_zero_dim_contraction<ColMajor, false>()));
  CALL_SUBTEST_14((test_multithread_zero_dim_contraction<RowMajor, false>()));
  CALL_SUBTEST_14((test_multithread_zero_dim_contraction<ColMajor, true>()));
  CALL_SUBTEST_14((test_multithread_zero_dim_contraction<RowMajor, true>()));
  CALL_SUBTEST_14((test_parallel_gemv<float, ColMajor>()));
  CALL_SUBTEST_14((test_parallel_gemv<float, RowMajor>()));
  CALL_SUBTEST_14((test_parallel_gemv<std::complex<float>, ColMajor>()));
  CALL_SUBTEST_14((test_parallel_gemv<double, RowMajor>()));
#if !defined(EIGEN_USE_BLAS) && !defined(EIGEN_VECTORIZE_SME)
  CALL_SUBTEST_14(test_gemv_chunks<ColMajor>());
  CALL_SUBTEST_14(test_gemv_chunks<RowMajor>());
#endif

  // Force CMake to split this test.
  // EIGEN_SUFFIXES;1;2;3;4;5;6;7;8;9;10;11;12;13;14
}
