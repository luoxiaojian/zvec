// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <utility>

namespace zvec {
namespace ailego {

/*! Multi-Thread list
 */
template <typename T>
class MultiThreadList {
 public:
  MultiThreadList(size_t size_limit = 1000) : size_limit_(size_limit) {}

  bool produce(const T &item, const std::atomic<bool> *stop_flag = nullptr) {
    return produce_impl(item, stop_flag);
  }

  bool produce(T &&item, const std::atomic<bool> *stop_flag = nullptr) {
    return produce_impl(std::move(item), stop_flag);
  }

  bool consume(T *item, const std::atomic<bool> *stop_flag = nullptr) {
    std::unique_lock<std::mutex> lk(lock_);
    auto ready = [&]() {
      return !list_.empty() || done_.load() || consume_stopped_.load();
    };
    if (!wait(not_empty_, lk, stop_flag, ready) || list_.empty() ||
        consume_stopped_.load()) {
      return false;
    }
    *item = std::move(list_.front());
    list_.pop_front();
    not_full_.notify_one();
    return true;
  }

  void done() {
    std::unique_lock<std::mutex> lk(lock_);
    done_.store(true);
    not_empty_.notify_all();
    not_full_.notify_all();
  }

  void reset() {
    done_.store(false);
    list_.clear();
  }

  void stop_consume() {
    std::unique_lock<std::mutex> lk(lock_);
    consume_stopped_.store(true);
    not_empty_.notify_all();
  }

  void resume_consume() {
    consume_stopped_.store(false);
  }

 private:
  template <typename Ready>
  static bool wait(std::condition_variable &cv,
                   std::unique_lock<std::mutex> &lk,
                   const std::atomic<bool> *stop_flag, Ready ready) {
    if (!stop_flag) {
      cv.wait(lk, ready);
      return true;
    }
    // A signal handler can set the flag without notifying the queue.
    while (!stop_flag->load(std::memory_order_relaxed)) {
      if (ready()) return true;
      cv.wait_for(lk, std::chrono::milliseconds(5));
    }
    // Pass on a wakeup if this waiter was cancelled as work became available.
    if (ready()) cv.notify_one();
    return false;
  }

  template <typename U>
  bool produce_impl(U &&item, const std::atomic<bool> *stop_flag) {
    std::unique_lock<std::mutex> lk(lock_);
    auto ready = [&]() { return list_.size() < size_limit_ || done_.load(); };
    if (!wait(not_full_, lk, stop_flag, ready) || done_.load()) {
      return false;
    }
    list_.emplace_back(std::forward<U>(item));
    not_empty_.notify_one();
    return true;
  }

  std::deque<T> list_;
  size_t size_limit_{0};
  std::mutex lock_;
  std::condition_variable not_empty_, not_full_;

  std::atomic<bool> done_{false};
  std::atomic<bool> consume_stopped_{false};
};

}  // namespace ailego
}  // namespace zvec
