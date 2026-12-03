// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include <zvec/ailego/internal/platform.h>

#if (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#define ZVEC_GRAPH_BEAM_AVX512 1
#define ZVEC_GRAPH_BEAM_TARGET __attribute__((target("avx512f")))
#endif

namespace zvec::core {

// Query once before selecting a SIMD beam. The traversal loop then operates on
// the concrete type without indirect calls.
bool graph_beam_available();

#if defined(ZVEC_GRAPH_BEAM_AVX512)
// Both layouts retain expanded records and insert new equal scores first.
// Ordered comparison drops NaNs and accepts infinities as distances.
template <typename Derived>
class GraphBeamOperations {
 public:
  void push_block(const float *scores, const uint32_t *ids, int32_t count) {
    Derived &pool = static_cast<Derived &>(*this);
    if (count == 1) {
      if (pool.capacity() && *scores <= pool.top_dist()) {
        pool.insert_qualified(*ids, *scores);
      }
    } else {
      pool.push_filtered_block(scores, ids, count);
    }
  }

  uint32_t pop_with_next(uint32_t *next) {
    Derived &pool = static_cast<Derived &>(*this);
    const uint32_t id = pool.pop();
    if (next) *next = pool.has_next() ? pool.next_id() : UINT32_MAX;
    return id;
  }
};

class FlatBeam : public GraphBeamOperations<FlatBeam> {
 public:
  static constexpr unsigned kMaxCapacity = 128;
  FlatBeam() = default;
  FlatBeam(FlatBeam &&other) noexcept
      : state_(std::exchange(other.state_, {})) {}
  FlatBeam &operator=(FlatBeam &&other) noexcept {
    state_ = std::exchange(other.state_, {});
    return *this;
  }
  void reset(int32_t capacity, int32_t block_size);

  ZVEC_GRAPH_BEAM_TARGET void push_filtered_block(const float *scores,
                                                  const uint32_t *ids,
                                                  int32_t count);

  unsigned capacity() const {
    return state_.capacity;
  }
  unsigned size() const {
    return state_.size;
  }
  bool has_next() const {
    return state_.cursor < state_.size;
  }
  uint32_t next_id() const {
    return state_.storage->ids[state_.cursor];
  }

  uint32_t pop() {
    const uint32_t id = next_id();
    state_.storage->ids[state_.cursor] |= kChecked;
    do {
      ++state_.cursor;
    } while (has_next() && (state_.storage->ids[state_.cursor] & kChecked));
    return id;
  }

  template <typename Fn>
  void for_each_sorted(size_t limit, Fn &&fn) const {
    const size_t end = std::min<size_t>(state_.size, limit);
    for (size_t i = 0; i < end; ++i) {
      if (!fn(state_.storage->ids[i] & ~kChecked, state_.storage->scores[i]))
        break;
    }
  }

 private:
  friend class GraphBeamOperations<FlatBeam>;
  static constexpr uint32_t kChecked = uint32_t{1} << 31;
  float top_dist() const {
    return state_.storage->scores[state_.capacity - 1];
  }
  ZVEC_GRAPH_BEAM_TARGET void insert_qualified(uint32_t id, float score);

  template <unsigned Groups>
  ZVEC_GRAPH_BEAM_TARGET void push_registers(const float *scores,
                                             const uint32_t *ids,
                                             int32_t count);
  ZVEC_GRAPH_BEAM_TARGET void push_window(const float *scores,
                                          const uint32_t *ids, int32_t count);
  // The SIMD rows have their own alignment so contexts embedding this pool
  // retain their natural alignment. Reuse the allocation between queries.
  struct Storage {
    alignas(64) float scores[kMaxCapacity];
    alignas(64) uint32_t ids[kMaxCapacity];
  };
  struct State {
    std::unique_ptr<Storage> storage;
    unsigned capacity{0}, blocks{0}, size{0}, cursor{0};
  } state_;
};

class BlockBeam : public GraphBeamOperations<BlockBeam> {
  static constexpr unsigned kWidth = 16;
  static constexpr unsigned kGroupedLookupMinCapacity = 1024;

  struct Block {
    alignas(64) float scores[kWidth]{};
    alignas(64) uint32_t ids[kWidth]{};
    unsigned size{0};
    unsigned pending{0};
  };

 public:
  static constexpr unsigned kMaxCapacity = 98304;
  BlockBeam() = default;
  BlockBeam(const BlockBeam &) = delete;
  BlockBeam &operator=(const BlockBeam &) = delete;
  BlockBeam(BlockBeam &&) = default;
  BlockBeam &operator=(BlockBeam &&) = default;
  void reset(int32_t capacity, int32_t block_size);

  ZVEC_GRAPH_BEAM_TARGET void push_filtered_block(const float *scores,
                                                  const uint32_t *ids,
                                                  int32_t count);

  unsigned capacity() const {
    return capacity_;
  }
  unsigned size() const {
    return size_;
  }
  bool has_next() const {
    return cursor_ < count_;
  }

  uint32_t next_id() const {
    const Block &block = *order_[cursor_];
    return block.ids[ailego_ctz32(block.pending)];
  }

  uint32_t pop() {
    const uint32_t id = next_id();
    auto &pending = order_[cursor_]->pending;
    pending &= pending - 1;
    if (!pending) {
      do {
        ++cursor_;
      } while (has_next() && !order_[cursor_]->pending);
    }
    return id;
  }

  template <typename Fn>
  void for_each_sorted(size_t limit, Fn &&fn) const {
    for (unsigned i = 0; i < count_ && limit > 0; ++i) {
      const Block &block = *order_[i];
      const size_t n = std::min<size_t>(limit, block.size);
      for (size_t j = 0; j < n; ++j) {
        if (!fn(block.ids[j], block.scores[j])) return;
      }
      limit -= n;
    }
  }

 private:
  friend class GraphBeamOperations<BlockBeam>;
  float top_dist() const {
    return size_ == capacity_ ? maxima_[count_ - 1]
                              : std::numeric_limits<float>::infinity();
  }
  ZVEC_GRAPH_BEAM_TARGET void insert_qualified(uint32_t id, float score);
  ZVEC_GRAPH_BEAM_TARGET unsigned insert_slot(float score);
  ZVEC_GRAPH_BEAM_TARGET void insert_at(unsigned index, uint32_t id,
                                        float score);
  void trim_tail();
  void remove_worst();
  void split(unsigned block);
  ZVEC_GRAPH_BEAM_TARGET unsigned find_block(float score) const;

  std::vector<Block> storage_;
  // The sorted prefix owns live leaves. Its unused suffix supplies spare
  // leaves.
  std::vector<Block *> order_;
  std::vector<float> maxima_;
  // Last leaf maximum of each complete group of 16 leaves.
  std::vector<float> group_maxima_;
  unsigned capacity_{0}, size_{0}, count_{0}, cursor_{0};
};
#endif  // ZVEC_GRAPH_BEAM_AVX512

}  // namespace zvec::core
