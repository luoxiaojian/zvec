// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace zvec::core {

// The worst retained score only decreases. Radix buckets track that boundary
// while a four-way min-heap tracks the best unexpanded record. Popping changes
// only the latter, so expanded records still count towards the search window.
class RadixBeam {
 public:
  void reset(int32_t capacity, int32_t block_size);
  void push_block(const float *scores, const uint32_t *ids, int32_t count);

  size_t capacity() const {
    return capacity_;
  }
  size_t size() const {
    return size_;
  }
  bool has_next() const {
    return !pending_.empty() &&
           (size_ < capacity_ || !worst().before(pending_.front()));
  }
  uint32_t pop();
  uint32_t pop_with_next(uint32_t *next) {
    const auto id = pop();
    if (next) *next = has_next() ? pending_.front().id : UINT32_MAX;
    return id;
  }
  template <typename Fn>
  void for_each_sorted(size_t count, Fn &&fn) const {
    if (count == 0 || size_ == 0) return;
    for (const auto &record : sorted_prefix(std::min(count, size_))) {
      if (!fn(record.id, record.score)) break;
    }
  }

 private:
  struct Record {
    float score;
    uint32_t id;
    uint64_t serial;

    bool before(const Record &other) const {
      return score < other.score ||
             (score == other.score && serial > other.serial);
    }
  };

  static uint32_t rank(float score);
  void retain(const Record &record);
  const Record &worst() const {
    return retained_[0][oldest_];
  }
  void remove_worst();
  void find_worst();
  void sift_down(size_t slot, const Record &record);
  void compact_pending();
  void insert(uint32_t id, float score);
  std::vector<Record> sorted_prefix(size_t count) const;

  static constexpr size_t kArity = 4;
  std::array<std::vector<Record>, 33> retained_;
  std::vector<Record> pending_;
  uint32_t nonempty_{0};
  uint32_t frontier_{0};
  uint64_t serial_{0};
  size_t oldest_{0};
  size_t size_{0};
  size_t capacity_{0};
};

}  // namespace zvec::core
