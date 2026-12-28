// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Synchronous evaluation on a ThreadPoolDevice by the threads of its own pool. When all of them evaluate at once, none
// is left to run what they schedule, so each has to be able to complete its evaluation alone.

#define EIGEN_USE_THREADS
#include "main.h"
#include <Eigen/Tensor>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

using Eigen::Index;
using Eigen::Tensor;
using Eigen::ThreadPoolDevice;

// Runs evaluate(device) on every thread of a pool at the same time, or on every thread of two pools, each with the
// device of the other. Ends the process if they do not finish, since the pool could not be destroyed.
template <typename Evaluate>
static void run_on_all_threads(const char* name, const Evaluate& evaluate, bool two_pools = false) {
  for (int num_threads : {2, 4, 7}) {
    Eigen::ThreadPool pool(num_threads), other_pool(num_threads);
    const ThreadPoolDevice device(&pool, num_threads), other_device(&other_pool, num_threads);
    const int num_tasks = two_pools ? 2 * num_threads : num_threads;
    std::atomic<int> started(0), finished(0);
    for (int i = 0; i < num_tasks; ++i) {
      const bool swap = two_pools && i < num_threads;
      (i < num_threads ? pool : other_pool).Schedule([&, swap]() {
        ++started;
        while (started < num_tasks) std::this_thread::yield();
        evaluate(swap ? other_device : device);
        ++finished;
      });
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
    while (finished < num_tasks) {
      if (std::chrono::steady_clock::now() > deadline) {
        std::cerr << name << " deadlocked on " << num_threads << " threads" << std::endl;
        std::_Exit(EXIT_FAILURE);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
}

static const Eigen::TensorOpCost kExpensive(0, 0, 1e6);

static void test_parallel_for() {
  // At most, and more than, one block per thread.
  for (Index n : {Index(2), Index(1000)}) {
    run_on_all_threads("parallelFor", [n](const ThreadPoolDevice& device) {
      std::vector<std::atomic<int>> visits(static_cast<std::size_t>(n));
      for (auto& v : visits) v = 0;
      device.parallelFor(n, kExpensive, [&](Index first, Index last) {
        for (Index i = first; i < last; ++i) ++visits[static_cast<std::size_t>(i)];
      });
      for (auto& v : visits) VERIFY_IS_EQUAL(v.load(), 1);
    });
  }
}

// The last block must end at n even if a whole block would end above the largest Index.
static void test_parallel_for_largest_range() {
  Index n = (std::numeric_limits<Index>::max)();
  Eigen::ThreadPool pool(2);
  const ThreadPoolDevice device(&pool, 2);
  for (bool async : {false, true}) {
    std::mutex mutex;
    std::vector<std::pair<Index, Index>> blocks;
    auto record = [&](Index first, Index last) {
      std::lock_guard<std::mutex> lock(mutex);
      blocks.emplace_back(first, last);
    };
    if (async) {
      Eigen::Notification done;
      device.parallelForAsync(n, Eigen::TensorOpCost(0, 0, 1), record, [&]() { done.Notify(); });
      done.Wait();
    } else {
      device.parallelFor(n, Eigen::TensorOpCost(0, 0, 1), record);
    }
    std::sort(blocks.begin(), blocks.end());
    VERIFY(blocks.size() > 1);
    Index end = 0;
    for (const auto& block : blocks) {
      VERIFY_IS_EQUAL(block.first, end);
      VERIFY(block.second > block.first);
      end = block.second;
    }
    VERIFY_IS_EQUAL(end, n);
  }
}

static void test_nested_parallel_for() {
  run_on_all_threads("nested parallelFor", [](const ThreadPoolDevice& device) {
    std::atomic<Index> sum(0);
    device.parallelFor(16, kExpensive, [&](Index first, Index last) {
      for (Index i = first; i < last; ++i) {
        device.parallelFor(16, kExpensive, [&](Index a, Index b) { sum += b - a; });
      }
    });
    VERIFY_IS_EQUAL(sum.load(), Index(256));
  });
}

// Counts the calls to Schedule(), and those that have not returned, and notes one that begins after `closed` is set.
struct TrackingPool : Eigen::ThreadPoolInterface {
  explicit TrackingPool(Eigen::ThreadPool& p) : pool(p) {}
  void Schedule(std::function<void()> fn) override {
    ++active;
    ++calls;
    if (closed) late = true;
    if (std::this_thread::get_id() != prompt_thread) std::this_thread::sleep_for(delay);
    pool.Schedule(std::move(fn));
    --active;
  }
  int NumThreads() const override { return pool.NumThreads(); }
  int CurrentThreadId() const override { return pool.CurrentThreadId(); }

  Eigen::ThreadPool& pool;
  std::atomic<int> active{0}, calls{0};
  std::atomic<bool> closed{false}, late{false};
  // Schedule() takes at least this long, except on prompt_thread.
  std::chrono::microseconds delay{100};
  std::thread::id prompt_thread;
};

// The threads of a pool can outlive the ThreadPoolInterface that a device uses, so no helper may use the interface once
// the evaluation has returned. `evaluate` returns the number of calls that are active at that point.
template <typename Evaluate>
static void check_pool_unused_after_return(int num_threads, int repeats, const Evaluate& evaluate) {
  std::vector<std::unique_ptr<TrackingPool>> trackers;
  bool active = false;
  {
    Eigen::ThreadPool pool(num_threads);
    for (int i = 0; i < repeats; ++i) {
      trackers.emplace_back(new TrackingPool(pool));
      TrackingPool& tracker = *trackers.back();
      if (evaluate(pool, tracker, ThreadPoolDevice(&tracker, num_threads)) != 0) active = true;
    }
  }
  VERIFY(!active);
  for (const auto& tracker : trackers) VERIFY(!tracker->late);
}

static void test_pool_unused_after_return() {
  check_pool_unused_after_return(8, 200,
                                 [](Eigen::ThreadPool&, TrackingPool& tracker, const ThreadPoolDevice& device) -> int {
                                   device.parallelFor(8, kExpensive, [](Index, Index) {});
                                   tracker.closed = true;
                                   return tracker.active;
                                 });
}

// Runs its first task inside Schedule(), as ThreadPool does while a queue is full.
struct FirstInPlacePool : TrackingPool {
  explicit FirstInPlacePool(Eigen::ThreadPool& p) : TrackingPool(p) {}
  void Schedule(std::function<void()> fn) override {
    if (calls++ > 0) {
      pool.Schedule(std::move(fn));
      return;
    }
    inside = true;
    fn();
    calls_inside = calls - 1;
    inside = false;
  }
  // Used by the calling thread only.
  bool inside = false;
  int calls_inside = 0;
};

// A helper that runs inside Schedule() must run no block, since the other helpers are not scheduled yet, but must
// schedule those that depend on it.
static void test_helper_run_in_place() {
  Eigen::ThreadPool pool(7);
  FirstInPlacePool in_place(pool);
  const ThreadPoolDevice device(&in_place, 8);
  const std::thread::id caller = std::this_thread::get_id();
  std::atomic<int> visits(0), visits_inside(0);
  device.parallelFor(1000, kExpensive, [&](Index first, Index last) {
    visits += static_cast<int>(last - first);
    if (std::this_thread::get_id() == caller && in_place.inside) ++visits_inside;
  });
  VERIFY_IS_EQUAL(visits.load(), 1000);
  VERIFY_IS_EQUAL(visits_inside.load(), 0);
  VERIFY(in_place.calls_inside > 0);
}

// A pool whose tasks never start.
class DroppingPool : public Eigen::ThreadPoolInterface {
 public:
  void Schedule(std::function<void()>) override { ++calls; }
  int NumThreads() const override { return 8; }
  int CurrentThreadId() const override { return -1; }
  int calls = 0;
};

// Helpers that are destroyed without a start do not count as queued.
static void test_dropped_helpers() {
  DroppingPool pool;
  const ThreadPoolDevice device(&pool, 8);
  for (int repeat = 0; repeat < 1000; ++repeat) {
    pool.calls = 0;
    device.parallelFor(8, kExpensive, [](Index, Index) {});
    VERIFY(pool.calls > 0);
  }
}

// Evaluates `repeats` times on one thread of a pool whose other threads are busy, so that no helper starts. The queues
// must keep room for other tasks, which would run inside Schedule() otherwise.
template <typename Evaluate>
static void check_room_in_queues(int repeats, const Evaluate& evaluate) {
  const int num_threads = 8;
  Eigen::ThreadPool pool(num_threads);
  const ThreadPoolDevice device(&pool, num_threads);
  Eigen::Barrier busy(num_threads - 1), done(num_threads);
  Eigen::Notification release;
  for (int i = 1; i < num_threads; ++i) {
    pool.Schedule([&]() {
      busy.Notify();
      release.Wait();
      done.Notify();
    });
  }
  busy.Wait();
  bool inside = false, ran_inside = false;
  pool.Schedule([&]() {
    for (int repeat = 0; repeat < repeats; ++repeat) evaluate(device);
    const std::thread::id scheduler = std::this_thread::get_id();
    Eigen::Notification ran;
    inside = true;
    pool.Schedule([&]() {
      if (std::this_thread::get_id() == scheduler) ran_inside = inside;
      ran.Notify();
    });
    inside = false;
    release.Notify();
    ran.Wait();
    done.Notify();
  });
  done.Wait();
  VERIFY(!ran_inside);
}

static void test_room_in_queues() {
  check_room_in_queues(2000, [](const ThreadPoolDevice& device) {
    device.parallelFor(device.numThreads(), kExpensive, [](Index, Index) {});
  });
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  Tensor<float, 2> a(300, 300), c(300, 300);
  a.setConstant(1.0f);
  check_room_in_queues(400, [&](const ThreadPoolDevice& device) { c.device(device) = a.contract(a, dims); });
}

// The body of a fork-join loop can evaluate on the pool that runs the loop.
static void test_evaluation_in_fork_join_loop() {
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  Tensor<float, 2> a(300, 300);
  a.setConstant(1.0f);
  Eigen::ThreadPool pool(4);
  const ThreadPoolDevice device(&pool, 4);
  Eigen::ForkJoinScheduler::ParallelFor(
      0, 32, 1,
      [&](Index first, Index last) {
        for (Index i = first; i < last; ++i) {
          Tensor<float, 2> c(300, 300), d(300, 300);
          c.device(device) = a.contract(a, dims);
          d.device(device) = c + a;
          for (Index j = 0; j < d.size(); ++j) VERIFY_IS_EQUAL(d.data()[j], 301.0f);
        }
      },
      &pool);
}

// Helpers refused at the start of a call are scheduled once the other threads have become free.
static void test_refused_helpers() {
  const int num_threads = 4;
  Eigen::Barrier busy(num_threads - 1);
  Eigen::Notification release, done;
  std::atomic<bool> helped(false);
  bool released = false;
  Eigen::ThreadPool pool(num_threads);
  const ThreadPoolDevice device(&pool, num_threads);
  for (int i = 1; i < num_threads; ++i) {
    pool.Schedule([&]() {
      busy.Notify();
      release.Wait();
    });
  }
  busy.Wait();
  pool.Schedule([&]() {
    for (int repeat = 0; repeat < 200; ++repeat) device.parallelFor(num_threads, kExpensive, [](Index, Index) {});
    const std::thread::id caller = std::this_thread::get_id();
    // The first block frees the other threads, and the caller waits in each later one for a thread to help.
    device.parallelFor(1000, kExpensive, [&](Index, Index) {
      if (std::this_thread::get_id() != caller) {
        helped = true;
        return;
      }
      if (!released) {
        released = true;
        release.Notify();
        return;
      }
      for (int wait = 0; wait < 200 && !helped; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    });
    done.Notify();
  });
  done.Wait();
  VERIFY(helped);
}

// A task of a group never runs inside a call to Schedule().
static void test_task_group_in_place() {
  Eigen::ThreadPool pool(2);
  FirstInPlacePool in_place(pool);
  auto group = std::make_shared<Eigen::internal::TaskGroup>(&in_place, 1);
  bool ran_inside = false;
  std::atomic<int> runs(0);
  group->run([&]() {
    ran_inside = in_place.inside;
    ++runs;
  });
  group->wait();
  VERIFY_IS_EQUAL(runs.load(), 1);
  VERIFY(!ran_inside);
}

static void test_memcpy() {
  const std::vector<int> src(1 << 22, 3);
  run_on_all_threads("memcpy", [&src](const ThreadPoolDevice& device) {
    std::vector<int> dst(src.size());
    device.memcpy(dst.data(), src.data(), src.size() * sizeof(int));
    VERIFY(dst == src);
  });
}

static void test_assignment() {
  Tensor<float, 1> x(1 << 18);
  x.setRandom();
  const Tensor<float, 1> expected = x.exp();
  run_on_all_threads("assignment", [&](const ThreadPoolDevice& device) {
    Tensor<float, 1> y(x.size());
    y.device(device) = x.exp();
    for (Index i = 0; i < x.size(); ++i) VERIFY_IS_APPROX(y(i), expected(i));
  });
}

static void test_full_reduction() {
  Tensor<float, 1> x((1 << 20) + 5);
  x.setConstant(1.0f);
  run_on_all_threads("full reduction", [&](const ThreadPoolDevice& device) {
    Tensor<float, 0> sum;
    sum.device(device) = x.sum();
    VERIFY_IS_EQUAL(sum(), static_cast<float>(x.size()));
  });
}

// A short, wide product with a long inner dimension is sharded by that dimension.
static void test_contraction_sharded_by_inner_dim() {
  Tensor<float, 2> a(2, 200000), b(200000, 2);
  a.setConstant(1.0f);
  b.setConstant(2.0f);
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  run_on_all_threads("contraction", [&](const ThreadPoolDevice& device) {
    Tensor<float, 2> c(2, 2);
    c.device(device) = a.contract(b, dims);
    for (Index i = 0; i < 4; ++i) VERIFY_IS_EQUAL(c.data()[i], 400000.0f);
  });
}

// Products with many rows, many columns, and neither dimension short, which are sharded by rows or columns.
static void test_contraction_sharded_by_outer_dim() {
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  const Index k = 100;
  for (const auto& size : {std::make_pair(2000, 32), std::make_pair(32, 2000), std::make_pair(300, 300)}) {
    Tensor<float, 2> a(size.first, k), b(k, size.second);
    a.setConstant(1.0f);
    b.setConstant(2.0f);
    run_on_all_threads("contraction", [&](const ThreadPoolDevice& device) {
      Tensor<float, 2> c(size.first, size.second);
      c.device(device) = a.contract(b, dims);
      for (Index i = 0; i < c.size(); ++i) VERIFY_IS_EQUAL(c.data()[i], 200.0f);
    });
  }
}

// A matrix-vector product is split into chunks of rows. Threads wait only for chunks that are already running, so those
// of two pools can evaluate on each other's. With a BLAS or SME it is not split, and two pools can deadlock.
static void test_matrix_vector_contraction() {
#if defined(EIGEN_USE_BLAS) || defined(EIGEN_VECTORIZE_SME)
  const int max_pools = 1;
#else
  const int max_pools = 2;
#endif
  Tensor<float, 2> x(1, 1024), a(1024, 4096);
  a.setConstant(1.0f);
  x.setConstant(2.0f);
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  for (int pools = 1; pools <= max_pools; ++pools) {
    run_on_all_threads(
        "matrix-vector contraction",
        [&](const ThreadPoolDevice& device) {
          Tensor<float, 2> y(1, 4096);
          y.device(device) = x.contract(a, dims);
          for (Index i = 0; i < y.size(); ++i) VERIFY_IS_EQUAL(y.data()[i], 2048.0f);
        },
        pools == 2);
  }
}

// A long inner dimension is split into slices that depend on each other.
static void test_contraction_with_dependent_slices() {
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  const Index k = 1500;
  for (const auto& size : {std::make_pair(1000, 40), std::make_pair(40, 1000), std::make_pair(200, 200)}) {
    Tensor<float, 2> a(size.first, k), b(k, size.second);
    a.setRandom();
    b.setRandom();
    const Tensor<float, 2> expected = a.contract(b, dims);
    run_on_all_threads("contraction", [&](const ThreadPoolDevice& device) {
      for (int repeat = 0; repeat < 2; ++repeat) {
        Tensor<float, 2> c(size.first, size.second);
        c.device(device) = a.contract(b, dims);
        const Tensor<float, 0> error = (c - expected).abs().maximum();
        VERIFY(error() < 1e-2f);
      }
    });
  }
}

// Runs all tasks inside Schedule(), as a ThreadPool does when its queues are full.
struct InPlacePool : Eigen::ThreadPoolInterface {
  explicit InPlacePool(Eigen::ThreadPoolInterface& p) : pool(p) {}
  void Schedule(std::function<void()> fn) override {
    ++calls;
    fn();
  }
  int NumThreads() const override { return pool.NumThreads(); }
  int CurrentThreadId() const override { return pool.CurrentThreadId(); }

  Eigen::ThreadPoolInterface& pool;
  std::atomic<int> calls{0};
};

// Evaluates contractions that pack into memory of the thread. They have enough columns for that if the caches are
// small.
class ThreadLocalPacking {
 public:
  ThreadLocalPacking() : a_(16, 700), b_(700, 4000) {
    Eigen::setCpuCacheSizes(32 << 10, 256 << 10, 1 << 20);
    // Small integers, so that all sums are exact.
    for (Index i = 0; i < a_.size(); ++i) a_.data()[i] = static_cast<float>(i % 17 - 8);
    for (Index i = 0; i < b_.size(); ++i) b_.data()[i] = static_cast<float>(i % 13 - 6);
    expected_ = a_.contract(b_, dims_);
  }
  ~ThreadLocalPacking() { Eigen::setCpuCacheSizes(l1_, l2_, l3_); }

  void evaluate(const ThreadPoolDevice& device) const {
    Tensor<float, 2> c(a_.dimension(0), b_.dimension(1));
    c.setZero();
    c.device(device) = a_.contract(b_, dims_);
    VERIFY(std::equal(c.data(), c.data() + c.size(), expected_.data()));
  }

 private:
  const std::ptrdiff_t l1_ = Eigen::l1CacheSize(), l2_ = Eigen::l2CacheSize(), l3_ = Eigen::l3CacheSize();
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims_{{Eigen::IndexPair<Index>(1, 0)}};
  Tensor<float, 2> a_, b_, expected_;
};

// A task that runs inside Schedule() must not overwrite the memory that its caller is using.
static void test_thread_local_packing() {
  const ThreadLocalPacking contraction;
  // Fills the queues of the pool if each contraction leaves many tasks behind.
  run_on_all_threads("repeated contractions", [&](const ThreadPoolDevice& device) {
    for (int repeat = 0; repeat < 30; ++repeat) contraction.evaluate(device);
  });
  run_on_all_threads("contractions on a pool that runs tasks in place", [&](const ThreadPoolDevice& device) {
    InPlacePool pool(*device.getPool());
    contraction.evaluate(ThreadPoolDevice(&pool, device.numThreads()));
    VERIFY(pool.calls > 0);
  });
}

// Slow calls on the other thread give the waiting one time to complete the contraction meanwhile.
static void test_pool_unused_after_contraction() {
  const ThreadLocalPacking contraction;
  check_pool_unused_after_return(
      4, 50, [&](Eigen::ThreadPool& pool, TrackingPool& tracker, const ThreadPoolDevice& device) -> int {
        int active = 0;
        Eigen::Notification done;
        tracker.delay = std::chrono::milliseconds(5);
        pool.Schedule([&]() {
          tracker.prompt_thread = std::this_thread::get_id();
          contraction.evaluate(device);
          tracker.closed = true;
          active = tracker.active;
          done.Notify();
        });
        done.Wait();
        return active;
      });
}

// A thread of the pool that evaluates a contraction shares the work with the others.
static void test_contraction_uses_pool() {
  const Eigen::array<Eigen::IndexPair<Index>, 1> dims{{Eigen::IndexPair<Index>(1, 0)}};
  Tensor<float, 2> a(300, 300), b(300, 300), c(300, 300);
  a.setConstant(1.0f);
  b.setConstant(2.0f);
  Eigen::ThreadPool pool(4);
  TrackingPool tracker(pool);
  const ThreadPoolDevice device(&tracker, 4);
  Eigen::Notification done;
  pool.Schedule([&]() {
    c.device(device) = a.contract(b, dims);
    done.Notify();
  });
  done.Wait();
  VERIFY(tracker.calls > 0);
  for (Index i = 0; i < c.size(); ++i) VERIFY_IS_EQUAL(c.data()[i], 600.0f);
}

// The runtime of Clang's TSan defines operator new itself, so that the program cannot.
#if defined(EIGEN_EXCEPTIONS) && !defined(__SANITIZE_THREAD__) && !__has_feature(thread_sanitizer)
#define EIGEN_TEST_ALLOCATION_FAILURE
#endif

#ifdef EIGEN_TEST_ALLOCATION_FAILURE
// The number of allocations of this thread up to and including the one that throws, or 0 if none does.
static thread_local int allocations_until_failure = 0;

EIGEN_DONT_INLINE void* operator new(std::size_t size) {
  if (allocations_until_failure > 0) {
    --allocations_until_failure;
    if (allocations_until_failure == 0) throw std::bad_alloc();
  }
  void* result = std::malloc(size > 0 ? size : 1);
  if (result == nullptr) throw std::bad_alloc();
  return result;
}
EIGEN_DONT_INLINE void* operator new[](std::size_t size) { return operator new(size); }
EIGEN_DONT_INLINE void operator delete(void* ptr) noexcept { std::free(ptr); }
EIGEN_DONT_INLINE void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
EIGEN_DONT_INLINE void operator delete[](void* ptr) noexcept { std::free(ptr); }
EIGEN_DONT_INLINE void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

// Lets each allocation of a contraction fail in turn, up to the request for the memory of its packed blocks. The caller
// must be able to catch the exception.
static void test_contraction_allocation_failure() {
  struct PackingAllocator : Eigen::Allocator {
    void* allocate(std::size_t num_bytes) const override {
      allocations_until_failure = 0;
      return Eigen::internal::aligned_malloc(num_bytes);
    }
    void deallocate(void* buffer) const override { Eigen::internal::aligned_free(buffer); }
  };
  const ThreadLocalPacking contraction;
  PackingAllocator allocator;
  Eigen::ThreadPool pool(4);
  const ThreadPoolDevice device(&pool, 4, &allocator);
  int failures = 0;
  for (bool failed = true; failed;) {
    failed = false;
    Eigen::Notification done;
    pool.Schedule([&]() {
      allocations_until_failure = failures + 1;
      try {
        contraction.evaluate(device);
      } catch (const std::bad_alloc&) {
        failed = true;
      }
      allocations_until_failure = 0;
      done.Notify();
    });
    done.Wait();
    if (failed) ++failures;
  }
  VERIFY(failures > 0);
}
#endif

EIGEN_DECLARE_TEST(tensor_thread_pool_nested) {
  CALL_SUBTEST(test_parallel_for());
  CALL_SUBTEST(test_parallel_for_largest_range());
  CALL_SUBTEST(test_nested_parallel_for());
  CALL_SUBTEST(test_pool_unused_after_return());
  CALL_SUBTEST(test_helper_run_in_place());
  CALL_SUBTEST(test_dropped_helpers());
  CALL_SUBTEST(test_room_in_queues());
  CALL_SUBTEST(test_refused_helpers());
  CALL_SUBTEST(test_task_group_in_place());
  CALL_SUBTEST(test_evaluation_in_fork_join_loop());
  CALL_SUBTEST(test_memcpy());
  CALL_SUBTEST(test_assignment());
  CALL_SUBTEST(test_full_reduction());
  CALL_SUBTEST(test_contraction_sharded_by_inner_dim());
  CALL_SUBTEST(test_contraction_sharded_by_outer_dim());
  CALL_SUBTEST(test_matrix_vector_contraction());
  CALL_SUBTEST(test_contraction_with_dependent_slices());
  CALL_SUBTEST(test_thread_local_packing());
  CALL_SUBTEST(test_pool_unused_after_contraction());
  CALL_SUBTEST(test_contraction_uses_pool());
#ifdef EIGEN_TEST_ALLOCATION_FAILURE
  CALL_SUBTEST(test_contraction_allocation_failure());
#endif
}
