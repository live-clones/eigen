// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_THREADPOOL_QUEUED_HELPER_H
#define EIGEN_THREADPOOL_QUEUED_HELPER_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// Counts a helper from before it is scheduled until it starts.
//
// A thread that takes part in its own work can finish it before its helpers start. They stay in the queues of the pool
// and do nothing once they start, but if the other threads are busy, enough of them fill a queue, and then the pool
// runs unrelated tasks inside Schedule(). So a thread schedules no more helpers while kMaxQueued have not started.
//
// Create one before scheduling a helper, and schedule it only if this converts to true. The task owns the object and
// calls started() first. A task that is destroyed without running, as after ThreadPool::Cancel(), is not counted
// either.
class QueuedHelper {
 public:
  static constexpr int kMaxQueued = 64;

  QueuedHelper() : count_(&count_of_this_thread()) {
    if (count_->fetch_add(1, std::memory_order_relaxed) >= kMaxQueued) started();
  }
  // std::function needs copies.
  QueuedHelper(const QueuedHelper& other) : count_(other.count_) {
    if (count_) count_->fetch_add(1, std::memory_order_relaxed);
  }
  QueuedHelper& operator=(const QueuedHelper&) = delete;
  ~QueuedHelper() { started(); }

  explicit operator bool() const { return count_ != nullptr; }

  void started() {
    if (count_) count_->fetch_sub(1, std::memory_order_relaxed);
    count_ = nullptr;
  }

 private:
  // A few threads can share a count, which lowers their limit. Unlike a thread_local object, the counts outlive every
  // thread and every pool.
  static std::atomic<int>& count_of_this_thread() {
    static constexpr int kLogNumCounts = 6;
    struct EIGEN_ALIGN_TO_AVOID_FALSE_SHARING Count {
      std::atomic<int> value;
    };
    static Count counts[1 << kLogNumCounts];
    // Fibonacci hashing. The hash of libc++ is the id itself, often an aligned address, whose low bits are all equal.
    std::uint64_t hash = std::hash<std::thread::id>()(std::this_thread::get_id());
    return counts[(hash * 0x9E3779B97F4A7C15ull) >> (64 - kLogNumCounts)].value;
  }

  std::atomic<int>* count_;
};

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_QUEUED_HELPER_H
