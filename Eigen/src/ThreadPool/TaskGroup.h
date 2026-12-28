// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_THREADPOOL_TASK_GROUP_H
#define EIGEN_THREADPOOL_TASK_GROUP_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// A mutex for short sections, in which a thread that waits should not go to sleep. The threads that share one should
// have the same priority.
class SpinMutex {
 public:
  void lock() {
    unsigned num_loads = 0;
    while (locked_.exchange(true, std::memory_order_acquire)) {
      while (locked_.load(std::memory_order_relaxed)) {
        // The owner may not be running if there are more threads than cores.
        if (++num_loads % kLoadsPerYield == 0) EIGEN_THREAD_YIELD();
      }
    }
  }
  void unlock() { locked_.store(false, std::memory_order_release); }

 private:
  static constexpr int kLoadsPerYield = 64;
  std::atomic<bool> locked_{false};
};

// Tasks that can add further tasks to their group. The thread that waits for the group runs its tasks meanwhile, so it
// sleeps only while every unfinished task is running on another thread. If no task waits for another one, all threads
// of a pool can wait like this at once.
class TaskGroup : public std::enable_shared_from_this<TaskGroup> {
 public:
  // At most max_helpers threads of `pool` run tasks at a time, besides the waiting thread.
  TaskGroup(ThreadPoolInterface* pool, int max_helpers) : pool_(pool), max_helpers_(max_helpers) {}

  // Called by the waiting thread before wait(), and by tasks of the group.
  void run(std::function<void()> f) {
    {
      std::unique_lock<SpinMutex> lock(mutex_);
      ready_.push_back(std::move(f));
      ++unfinished_;
      if (sleeping_) wake_.notify_one();
      // A helper that has not started yet, or that is running a task, will find f.
      if (num_helpers_ == max_helpers_) return;
      ++num_helpers_;
    }
    QueuedHelper queued;
    if (!queued) {
      // The waiting thread, or a helper that has started, will find f.
      std::unique_lock<SpinMutex> lock(mutex_);
      --num_helpers_;
      return;
    }
    std::thread::id scheduler = std::this_thread::get_id();
    pool_->Schedule([self = shared_from_this(), scheduler, queued]() mutable {
      queued.started();
      self->help(scheduler);
    });
  }

  // Returns when all tasks have returned, so none of them is using the pool or its operands any more.
  void wait() {
    int num_yields = 0;
    bool ran_task = false;
    std::function<void()> task;
    while (true) {
      {
        std::unique_lock<SpinMutex> lock(mutex_);
        if (std::exchange(ran_task, false)) --unfinished_;
        if (!ready_.empty()) {
          task = take_oldest();
        } else if (unfinished_ == 0) {
          return;
        } else if (num_yields == kMaxYields) {
          sleeping_ = true;
          wake_.wait(lock);
          sleeping_ = false;
          continue;
        }
      }
      if (task) {
        task();
        task = nullptr;
        ran_task = true;
        num_yields = 0;
      } else {
        ++num_yields;
        EIGEN_THREAD_YIELD();
      }
    }
  }

 private:
  // Sleeping and waking up take longer than most waits for the next task.
  static constexpr int kMaxYields = 300;

  // Can start long after wait() has returned, and then finds no task.
  void help(std::thread::id scheduler) {
    // A pool runs what it cannot queue inside Schedule(). The waiting thread will run the tasks in that case.
    bool in_place = std::this_thread::get_id() == scheduler;
    bool ran_task = false;
    std::function<void()> task;
    while (true) {
      {
        std::unique_lock<SpinMutex> lock(mutex_);
        if (ran_task && --unfinished_ == 0 && sleeping_) wake_.notify_one();
        if (in_place || ready_.empty()) {
          --num_helpers_;
          return;
        }
        task = take_oldest();
      }
      task();
      task = nullptr;
      ran_task = true;
    }
  }

  // Contractions on 16 or more threads were up to 1.2 times as slow with the newest first.
  std::function<void()> take_oldest() {
    std::function<void()> task = std::move(ready_.front());
    ready_.pop_front();
    return task;
  }

  ThreadPoolInterface* const pool_;
  const int max_helpers_;
  // All threads that work on the group take this once or twice per task. With EIGEN_MUTEX, contractions on 16 or more
  // threads were up to 1.5 times as slow.
  SpinMutex mutex_;
  std::condition_variable_any wake_;
  std::deque<std::function<void()>> ready_;
  // Tasks that have not returned.
  Index unfinished_ = 0;
  int num_helpers_ = 0;
  bool sleeping_ = false;
};

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_TASK_GROUP_H
