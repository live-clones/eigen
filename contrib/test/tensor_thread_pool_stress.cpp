// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Random operations on a ThreadPoolDevice from many threads at once, see thread_pool_stress.h.

#define EIGEN_USE_THREADS
#include "main.h"
#include <Eigen/Tensor>

#include "thread_pool_stress.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <vector>

using Eigen::Index;
using Eigen::Tensor;
using Eigen::ThreadPoolDevice;
using thread_pool_stress::HostilePool;
using thread_pool_stress::random_int;
using thread_pool_stress::Settings;

using FloatMatrix = Tensor<float, 2>;
using ProductDims = Eigen::array<Eigen::IndexPair<Index>, 1>;

static const Eigen::TensorOpCost kExpensive(0, 0, 1e6);
static const ProductDims kDims{{Eigen::IndexPair<Index>(1, 0)}};

// Small integers, so that all sums are exact.
static FloatMatrix integers(Index rows, Index cols, int modulus) {
  FloatMatrix m(rows, cols);
  Index offset = modulus / 2;
  for (Index i = 0; i < m.size(); ++i) m.data()[i] = static_cast<float>(i % modulus - offset);
  return m;
}

template <int Rank>
static bool equal(const Tensor<float, Rank>& a, const Tensor<float, Rank>& b) {
  return std::equal(a.data(), a.data() + a.size(), b.data());
}

struct TestProduct {
  TestProduct(Index m, Index k, Index n) : a(integers(m, k, 17)), b(integers(k, n, 13)), c(a.contract(b, kDims)) {}
  FloatMatrix a, b, c;
};

struct Data {
  // With these sizes, the products below take the same paths on any machine.
  struct SmallCaches {
    SmallCaches() { Eigen::setCpuCacheSizes(32 << 10, 256 << 10, 1 << 20); }
  } small_caches;
  // Sharded by the inner dimension.
  TestProduct inner{2, 60000, 2};
  // Sharded by rows, by columns, and by either, with one slice of the inner dimension.
  std::vector<TestProduct> single_slice{{600, 40, 24}, {24, 40, 600}, {150, 40, 150}};
  // The same with slices that depend on each other. The first two pack into memory of the thread.
  std::vector<TestProduct> slices{{2000, 700, 16}, {16, 700, 2000}, {150, 700, 150}};
  FloatMatrix x = integers(300, 400, 11);
  FloatMatrix y = x * 3.0f + 1.0f;
  Tensor<float, 0> sum = x.sum();
};

static const char* contract(const ThreadPoolDevice& device, const TestProduct& p) {
  FloatMatrix c(p.c.dimensions());
  c.setConstant(-1.0f);
  c.device(device) = p.a.contract(p.b, kDims);
  return equal(c, p.c) ? nullptr : "wrong contraction";
}

static const char* contract_async(const ThreadPoolDevice& device, const TestProduct& p) {
  FloatMatrix c(p.c.dimensions());
  c.setConstant(-1.0f);
  Eigen::Notification done;
  c.device(device, [&done]() { done.Notify(); }) = p.a.contract(p.b, kDims);
  done.Wait();
  return equal(c, p.c) ? nullptr : "wrong asynchronous contraction";
}

static bool all_visited_once(const std::vector<std::atomic<int>>& visits) {
  return std::all_of(visits.begin(), visits.end(), [](const std::atomic<int>& v) { return v == 1; });
}

static const char* run_operation(const Data& data, HostilePool& pool, const Settings& settings,
                                 thread_pool_stress::Random& random, bool on_pool, int depth) {
  ThreadPoolDevice device(&pool, settings.num_device_threads);
  // A thread of the pool must not wait for an asynchronous operation, which may need that thread.
  switch (random_int(random, 0, on_pool ? 7 : 11)) {
    case 0: {
      std::vector<std::atomic<int>> visits(static_cast<std::size_t>(random_int(random, 1, 300)));
      for (auto& v : visits) v = 0;
      device.parallelFor(static_cast<Index>(visits.size()), kExpensive, [&](Index first, Index last) {
        for (Index i = first; i < last; ++i) ++visits[static_cast<std::size_t>(i)];
      });
      return all_visited_once(visits) ? nullptr : "parallelFor did not visit each index once";
    }
    case 1: {
      // Operations nested in the blocks of another one.
      if (depth == 2) return nullptr;
      unsigned seed = static_cast<unsigned>(random());
      std::atomic<const char*> error(nullptr);
      device.parallelFor(4, kExpensive, [&](Index first, Index last) {
        for (Index i = first; i < last; ++i) {
          thread_pool_stress::Random local(seed + static_cast<unsigned>(i));
          bool in_pool = pool.CurrentThreadId() != -1;
          const char* e = run_operation(data, pool, settings, local, in_pool, depth + 1);
          if (e != nullptr) error = e;
        }
      });
      return error;
    }
    case 2: {
      std::vector<int> src(1 << 20, random_int(random, 1, 100)), dst(src.size());
      device.memcpy(dst.data(), src.data(), src.size() * sizeof(int));
      return dst == src ? nullptr : "wrong memcpy";
    }
    case 3: {
      FloatMatrix y(data.x.dimensions());
      y.device(device) = data.x * 3.0f + 1.0f;
      return equal(y, data.y) ? nullptr : "wrong assignment";
    }
    case 4: {
      Tensor<float, 0> sum;
      sum.device(device) = data.x.sum();
      return sum() == data.sum() ? nullptr : "wrong sum";
    }
    case 5:
      return contract(device, data.inner);
    case 6:
      return contract(device, data.single_slice[static_cast<std::size_t>(random_int(random, 0, 2))]);
    case 7:
      return contract(device, data.slices[static_cast<std::size_t>(random_int(random, 0, 2))]);
    case 8:
      return contract_async(device, data.single_slice[static_cast<std::size_t>(random_int(random, 0, 2))]);
    case 9:
      return contract_async(device, data.inner);
    case 10:
      return contract_async(device, data.slices[static_cast<std::size_t>(random_int(random, 0, 2))]);
    default: {
      std::vector<std::atomic<int>> visits(static_cast<std::size_t>(random_int(random, 1, 300)));
      for (auto& v : visits) v = 0;
      Eigen::Notification done;
      device.parallelForAsync(
          static_cast<Index>(visits.size()), kExpensive,
          [&](Index first, Index last) {
            for (Index i = first; i < last; ++i) ++visits[static_cast<std::size_t>(i)];
          },
          [&done]() { done.Notify(); });
      done.Wait();
      return all_visited_once(visits) ? nullptr : "parallelForAsync did not visit each index once";
    }
  }
}

EIGEN_DECLARE_TEST(tensor_thread_pool_stress) {
  std::ptrdiff_t l1 = Eigen::l1CacheSize(), l2 = Eigen::l2CacheSize(), l3 = Eigen::l3CacheSize();
  Data data;
  for (int i = 0; i < 5 * g_repeat; ++i) {
    unsigned seed = g_seed + 1000003u * static_cast<unsigned>(i);
    thread_pool_stress::stress_round(
        seed, 20,
        [&data](HostilePool& pool, const Settings& settings, thread_pool_stress::Random& random, bool on_pool) {
          return run_operation(data, pool, settings, random, on_pool, 0);
        });
  }
  Eigen::setCpuCacheSizes(l1, l2, l3);
}
