// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::ailego {

// Account heap backing against process RSS while the allocation is owned.
class ProcessRssReservation {
 public:
  ProcessRssReservation() = default;
  ProcessRssReservation(const ProcessRssReservation &) = delete;
  ProcessRssReservation &operator=(const ProcessRssReservation &) = delete;
  ProcessRssReservation(ProcessRssReservation &&other) noexcept {
    swap(other);
  }
  ProcessRssReservation &operator=(ProcessRssReservation &&other) noexcept {
    swap(other);
    return *this;
  }
  ~ProcessRssReservation() {
    if (bytes_)
      MemoryLimitPool::get_instance().release_heap_process_backing(bytes_,
                                                                   stamp_);
  }
  void adopt(size_t bytes,
             ProcessRssBudget::MaterializationStamp stamp) noexcept {
    ailego_assert(bytes_ == 0);
    bytes_ = bytes;
    stamp_ = stamp;
  }

  void release_with(size_t bytes,
                    ProcessRssBudget::MaterializationStamp stamp) {
    using Projection = ProcessRssBudget::HeapProjection;
    auto projection = Projection::Full(bytes_, stamp_);
    projection.append(Projection::Full(bytes, stamp));
    MemoryLimitPool::get_instance().release_projected_heap_process_backing(
        std::exchange(bytes_, 0) + bytes, projection);
  }

  template <typename T>
  T *create() {
    T *value;
    allocate(sizeof(T), [&] {
      value = new T();
      return sizeof(T);
    });
    return value;
  }

  void resize(std::string &value, size_t size) {
    if (size <= value.capacity()) {
      value.resize(size);
      return;
    }
    // A fresh sized string avoids geometric growth. The supported standard
    // libraries round its backing up by less than a cache line, including
    // the terminator. Settle the charge against the allocated capacity.
    constexpr size_t kAllocationSlack = 64;
    if (size > value.max_size() ||
        size > (std::numeric_limits<size_t>::max)() - kAllocationSlack)
      throw std::bad_alloc();
    ProcessRssReservation replacement_charge;
    std::string replacement;
    replacement_charge.allocate(size + kAllocationSlack, [&] {
      replacement = std::string(size, '\0');
      return replacement.capacity() + 1;
    });
    value.swap(replacement);
    swap(replacement_charge);
  }

  template <typename T>
  void reserve(std::vector<T> &value, size_t count) {
    if (count <= value.capacity()) return;
    constexpr auto max_count = (std::numeric_limits<size_t>::max)() / sizeof(T);
    if (count > max_count) throw std::bad_alloc();
    ProcessRssReservation replacement_charge;
    std::vector<T> replacement;
    replacement_charge.allocate(count * sizeof(T), [&] {
      replacement.reserve(count);
      return replacement.capacity() * sizeof(T);
    });
    replacement.assign(value.begin(), value.end());
    value.swap(replacement);
    swap(replacement_charge);
  }

  // Admit one aggregate reservation for related allocations.
  template <typename Allocate>
  void allocate(size_t maximum, Allocate &&allocate) {
    ailego_assert(bytes_ == 0);
    auto &pool = MemoryLimitPool::get_instance();
    if (!pool.try_reserve_process_backing(maximum)) throw std::bad_alloc();
    size_t actual;
    try {
      actual = allocate();
      if (actual > maximum) throw std::bad_alloc();
    } catch (...) {
      pool.finish_process_backing(maximum, false);
      throw;
    }
    bytes_ = actual;
    stamp_ = pool.finish_reserved_process_backing(maximum, actual);
  }

 private:
  void swap(ProcessRssReservation &other) noexcept {
    std::swap(bytes_, other.bytes_);
    std::swap(stamp_, other.stamp_);
  }
  size_t bytes_{0};
  ProcessRssBudget::MaterializationStamp stamp_{};
};

}  // namespace zvec::ailego
