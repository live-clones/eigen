// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Runs random operations on all threads of a pool, and on threads outside it, at the same time. The pool misbehaves in
// every way that its interface allows. Include this after main.h and Eigen/ThreadPool.
//
// The operations and the settings of a round follow from the seed. The interleaving does not, so a failure may need
// several runs to reproduce. EIGEN_REPEAT=1000 runs for longer.

#ifndef EIGEN_TEST_THREAD_POOL_STRESS_H
#define EIGEN_TEST_THREAD_POOL_STRESS_H

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace thread_pool_stress {

struct Settings {
  int num_threads;         // of the pool
  int num_device_threads;  // of the device, which can exceed those of the pool
  int num_callers;         // threads outside the pool
  int percent_in_place;    // tasks that run inside Schedule()
  int percent_delayed;     // calls to Schedule(), and starts of tasks, that are delayed
  bool flood;              // whether the queues are full when the round starts
};

// The caller must be able to print this while other threads still run.
inline std::ostream& operator<<(std::ostream& s, const Settings& t) {
  return s << "seed " << Eigen::g_seed << ", " << t.num_threads << " pool threads, " << t.num_device_threads
           << " device threads, " << t.num_callers << " outside callers, " << t.percent_in_place << "% in place, "
           << t.percent_delayed << "% delayed" << (t.flood ? ", flooded" : "");
}

// Ends the process: other threads may be stuck, so nothing can be destroyed.
[[noreturn]] inline void fail(const Settings& settings, const char* what) {
  static std::atomic<bool> failed(false);
  // The first failure is reported. The others wait for the process to end.
  while (failed.exchange(true)) std::this_thread::sleep_for(std::chrono::seconds(1));
  std::cerr << "FAILED: " << what << " (" << settings << ")" << std::endl;
  std::_Exit(EXIT_FAILURE);
}

class HostilePool : public Eigen::ThreadPoolInterface {
 public:
  HostilePool(Eigen::ThreadPool& pool, const Settings& settings, std::uint64_t seed)
      : pool_(pool), settings_(settings), random_(seed) {}

  void Schedule(std::function<void()> fn) override {
    ++active_;
    if (closed_) fail(settings_, "the pool was used after the operation had returned");
    if (chance(settings_.percent_delayed)) delay();
    if (chance(settings_.percent_in_place)) {
      fn();
    } else if (chance(settings_.percent_delayed)) {
      pool_.Schedule([this, fn]() {
        delay();
        fn();
      });
    } else {
      pool_.Schedule(std::move(fn));
    }
    if (chance(settings_.percent_delayed)) delay();
    --active_;
  }
  int NumThreads() const override { return pool_.NumThreads(); }
  int CurrentThreadId() const override { return pool_.CurrentThreadId(); }

  // The operation has returned, so no call to Schedule() may begin.
  void close() { closed_ = true; }
  // Whether a call to Schedule() has not returned.
  bool active() const { return active_ != 0; }

 private:
  // SplitMix64 (Steele, Lea and Flood, 2014) on a counter that the threads share.
  std::uint64_t next() {
    std::uint64_t z = random_.fetch_add(0x9E3779B97F4A7C15ULL, std::memory_order_relaxed);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  bool chance(int percent) { return percent > 0 && next() % 100 < static_cast<unsigned>(percent); }
  void delay() {
    std::uint64_t r = next() % 100;
    if (r < 50) {
      std::this_thread::yield();
    } else if (r < 95) {
      std::this_thread::sleep_for(std::chrono::microseconds(r));
    } else {
      // Long enough for the other threads to complete an operation.
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
  }

  Eigen::ThreadPool& pool_;
  Settings settings_;
  std::atomic<std::uint64_t> random_;
  std::atomic<int> active_{0};
  std::atomic<bool> closed_{false};
};

using Random = std::mt19937;
inline int random_int(Random& random, int first, int last) {
  return std::uniform_int_distribution<int>(first, last)(random);
}

inline Settings random_settings(Random& random) {
  Settings s;
  s.num_threads = random_int(random, 1, 8);
  s.num_device_threads = random_int(random, 2, 2 * s.num_threads + 2);
  s.num_callers = random_int(random, 0, 3);
  s.percent_in_place = random_int(random, 0, 1) * random_int(random, 1, 100);
  s.percent_delayed = random_int(random, 0, 1) * random_int(random, 1, 30);
  s.flood = random_int(random, 0, 3) == 0;
  return s;
}

// Calls run(pool, settings, random, on_pool) num_operations times on each thread of a pool and on each outside caller.
// It performs one operation and returns null, or a description of what went wrong. All operations on a thread of the
// pool must be synchronous.
template <typename Run>
void stress_round(unsigned seed, int num_operations, const Run& run) {
  Random random(seed);
  Settings settings = random_settings(random);
  std::vector<std::thread> callers;
  std::atomic<int> started(0), finished(0);
  int num_evaluators = settings.num_threads + settings.num_callers;
  // One for each operation. They outlive the threads of the pool, so that a late use is detected and not undefined.
  std::vector<std::vector<std::unique_ptr<HostilePool>>> hostile(static_cast<std::size_t>(num_evaluators));
  {
    Eigen::ThreadPool pool(settings.num_threads);
    const auto evaluate = [&](unsigned id, bool on_pool) {
      ++started;
      while (started < num_evaluators) std::this_thread::yield();
      Random local(seed + 7919u * (id + 1));
      for (int i = 0; i < num_operations; ++i) {
        hostile[id].emplace_back(new HostilePool(pool, settings, local()));
        HostilePool& operation_pool = *hostile[id].back();
        const char* error = run(operation_pool, settings, local, on_pool);
        // An operation from outside the pool can return while a thread of the pool is still leaving Schedule().
        if (on_pool && operation_pool.active()) error = "an operation returned during a call to Schedule()";
        operation_pool.close();
        if (error != nullptr) fail(settings, error);
      }
      ++finished;
    };
    for (int i = 0; i < settings.num_threads; ++i) {
      pool.Schedule([&evaluate, i]() { evaluate(static_cast<unsigned>(i), true); });
    }
    // The threads of the pool wait for the outside callers, so these tasks stay queued until all are ready. A queue
    // holds 1024 tasks.
    if (settings.flood) {
      while (started < settings.num_threads) std::this_thread::yield();
      for (int i = 0; i < 1100 * settings.num_threads; ++i) pool.Schedule([]() {});
    }
    for (int i = 0; i < settings.num_callers; ++i) {
      callers.emplace_back(
          [&evaluate, &settings, i]() { evaluate(static_cast<unsigned>(settings.num_threads + i), false); });
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
    while (finished < num_evaluators) {
      if (std::chrono::steady_clock::now() > deadline) fail(settings, "deadlock");
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    for (std::thread& caller : callers) caller.join();
  }
}

}  // namespace thread_pool_stress

#endif  // EIGEN_TEST_THREAD_POOL_STRESS_H
