// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_THREADPOOL_PARALLEL_BLOCKS_H
#define EIGEN_THREADPOOL_PARALLEL_BLOCKS_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// The state of one parallel_blocks() call. A helper that starts after the call has returned finds no block to claim and
// touches only this state. `f` and `pool` may be gone by then, so a helper uses them only while its thread
// holds a claimed block that has not finished, which the caller waits for.
template <typename BlockFn>
class ClaimedBlocks : public std::enable_shared_from_this<ClaimedBlocks<BlockFn>> {
 public:
  ClaimedBlocks(ThreadPoolInterface* pool, Index count, const BlockFn& f)
      : pool_(pool), f_(f), count_(count), next_(1), refused_(0), barrier_(convert_index<unsigned int>(count)) {}

  // Schedules `helpers` helpers by halves, so that they share the cost of waking each other.
  void spawn(Index helpers) {
    // The blocks can finish without a helper that could not be scheduled.
    EIGEN_TRY {
      while (helpers > 0 && next_.load(std::memory_order_relaxed) < count_) {
        QueuedHelper queued;
        if (!queued) {
          refused_.fetch_add(helpers, std::memory_order_relaxed);
          return;
        }
        Index half = (helpers + 1) / 2;
        std::thread::id scheduler = std::this_thread::get_id();
        pool_->Schedule([self = this->shared_from_this(), half, scheduler, queued]() mutable {
          queued.started();
          // A pool with a full queue runs this inside Schedule(). Running blocks there would delay the helpers that are
          // not scheduled yet, and the scheduling thread runs every block that is left anyway.
          if (std::this_thread::get_id() == scheduler) {
            self->spawn(half - 1);
            return;
          }
          Index i = self->next_.fetch_add(1, std::memory_order_relaxed);
          if (i >= self->count_) return;
          self->spawn(half - 1);
          self->run(i);
          self->work();
        });
        helpers -= half;
      }
    }
    EIGEN_CATCH(...) {}
  }

  // The calling thread's share. Block 0 is reserved for it.
  void work_and_wait() {
    run(0);
    work();
    barrier_.Wait();
  }

 private:
  void work() {
    for (Index i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < count_;) {
      // Threads may have become free since QueuedHelper refused these.
      if (refused_.load(std::memory_order_relaxed) > 0) spawn(refused_.exchange(0, std::memory_order_relaxed));
      run(i);
    }
  }

  // Other threads may be using the caller's frame, so a throw cannot unwind.
  void run(Index i) noexcept {
    f_(i);
    barrier_.Notify();
  }

  ThreadPoolInterface* const pool_;
  const BlockFn& f_;
  const Index count_;
  std::atomic<Index> next_;
  // Helpers that are yet to be scheduled.
  std::atomic<Index> refused_;
  Barrier barrier_;
};

// Runs f(i) once for each i in [0, count) on the calling thread and at most max_threads - 1 threads of
// `pool`, and returns when all have finished. f(0) runs on the calling thread. A throw from f terminates.
//
// The caller claims blocks like any other thread, so it waits only for blocks that are already running, never for a
// task in the queue of the pool. All threads of a pool can therefore call this at once, and calls can nest. f must not
// wait for another block.
template <typename BlockFn>
void parallel_blocks(ThreadPoolInterface* pool, Index count, int max_threads, const BlockFn& f) {
  if (count <= 0) return;
  auto blocks = std::make_shared<ClaimedBlocks<BlockFn>>(pool, count, f);
  blocks->spawn(numext::mini<Index>(count, max_threads) - 1);
  blocks->work_and_wait();
}

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_PARALLEL_BLOCKS_H
