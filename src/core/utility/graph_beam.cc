// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "graph_beam.h"

#if defined(ZVEC_GRAPH_BEAM_AVX512)
#include <immintrin.h>
#include <cstring>
#include <stdexcept>
#include <ailego/internal/cpu_features.h>
#endif

namespace zvec::core {

bool graph_beam_available() {
#if defined(ZVEC_GRAPH_BEAM_AVX512)
  // The compiler check additionally verifies OS support for the opmask and
  // ZMM register state.
  return ailego::internal::CpuFeatures::static_flags_.AVX512F &&
         __builtin_cpu_supports("avx512f");
#else
  return false;
#endif
}

#if defined(ZVEC_GRAPH_BEAM_AVX512)
namespace {
// Scores before the insertion position are strictly smaller. Expanding the old
// lanes around one hole inserts the new pair and shifts the suffix to the
// right.
ZVEC_GRAPH_BEAM_TARGET unsigned insert_lanes(float *scores, uint32_t *ids,
                                             float score, uint32_t id) {
  const __m512 old_scores = _mm512_load_ps(scores);
  const __m512 value = _mm512_set1_ps(score);
  const unsigned lower = _mm512_cmp_ps_mask(old_scores, value, _CMP_LT_OQ);
  const unsigned hole = lower + 1;
  const __mmask16 keep = static_cast<__mmask16>(~hole);
  _mm512_store_ps(scores, _mm512_mask_expand_ps(value, keep, old_scores));
  _mm512_store_si512(ids, _mm512_mask_expand_epi32(_mm512_set1_epi32(id), keep,
                                                   _mm512_load_si512(ids)));
  return hole;
}
}  // namespace

void FlatBeam::reset(int32_t capacity, int32_t /*block_size*/) {
  if (static_cast<unsigned>(capacity) > kMaxCapacity) {
    throw std::length_error("flat beam capacity out of range");
  }
  if (capacity && !state_.storage) state_.storage = std::make_unique<Storage>();
  state_.capacity = static_cast<unsigned>(capacity);
  state_.size = state_.cursor = 0;
  state_.blocks = (state_.capacity + 15) / 16;
  if (!state_.capacity) return;
  std::fill_n(state_.storage->scores, state_.blocks * 16,
              std::numeric_limits<float>::infinity());
  std::fill_n(state_.storage->ids, state_.blocks * 16, kChecked);
}

ZVEC_GRAPH_BEAM_TARGET void FlatBeam::insert_qualified(uint32_t id,
                                                       float score) {
  state_.size += state_.size < state_.capacity;

  auto *scores = state_.storage->scores;
  auto *ids = state_.storage->ids;
  unsigned block = 0;
  while (block + 1 < state_.blocks && scores[16 * block + 15] < score) ++block;
  // Copy from the preceding lane before it is overwritten. All loads, even
  // those spanning two blocks, stay inside the initialized arrays.
  for (unsigned b = state_.blocks - 1; b > block; --b) {
    _mm512_store_ps(scores + 16 * b, _mm512_loadu_ps(scores + 16 * b - 1));
    _mm512_store_si512(ids + 16 * b, _mm512_loadu_si512(ids + 16 * b - 1));
  }
  const unsigned offset = 16 * block;
  const unsigned hole = insert_lanes(scores + offset, ids + offset, score, id);
  state_.cursor = std::min(state_.cursor,
                           offset + static_cast<unsigned>(ailego_ctz32(hole)));
}

void BlockBeam::reset(int32_t capacity, int32_t /*block_size*/) {
  if (static_cast<unsigned>(capacity) > kMaxCapacity) {
    throw std::length_error("block beam capacity out of range");
  }
  if (capacity == 0) {
    capacity_ = size_ = count_ = cursor_ = 0;
    return;
  }
  // Splitting leaves eight records in either half. Only the last block can
  // later shrink below eight since eviction always removes the global worst.
  const size_t needed = capacity / (kWidth / 2) + 2;
  if (needed > storage_.size()) {
    // Growing storage invalidates block pointers. Rebuild the directory
    // before starting a new query, including after a failed allocation.
    order_.resize(needed);
    maxima_.resize((needed + kWidth - 1) / kWidth * kWidth);
    // An unaligned load of 16 consecutive group keys may start in the
    // last group. Pad past the final key even for the widest window.
    const size_t group_count = (needed + kWidth - 1) / kWidth;
    group_maxima_.resize(group_count + kWidth);
    storage_.resize(needed);
    for (size_t i = 0; i < needed; ++i) order_[i] = &storage_[i];
  }
  capacity_ = static_cast<unsigned>(capacity);
  size_ = 0;
  count_ = 1;
  cursor_ = 1;
  order_[0]->size = order_[0]->pending = 0;
  // Unused lanes sort after any finite score.
  std::fill_n(order_[0]->scores, kWidth,
              std::numeric_limits<float>::infinity());
  maxima_[0] = std::numeric_limits<float>::infinity();
}

void BlockBeam::remove_worst() {
  Block &tail = *order_[count_ - 1];
  --tail.size;
  tail.scores[tail.size] = std::numeric_limits<float>::infinity();
  tail.pending &= (1u << tail.size) - 1;
  if (tail.size) {
    maxima_[count_ - 1] = tail.scores[tail.size - 1];
  } else if (count_ > 1) {
    --count_;
  }
}

ZVEC_GRAPH_BEAM_TARGET unsigned BlockBeam::find_block(float score) const {
  // The last block also receives scores greater than every existing key
  // while the window is still filling.
  unsigned first_group = 0;
  unsigned groups = (count_ + kWidth - 1) / kWidth;
  const unsigned limit = capacity_ >= kGroupedLookupMinCapacity ? kWidth : 1;
  while (groups > limit) {
    const unsigned half = groups / 2;
    groups -= half;
    if (maxima_[(first_group + half) * kWidth - 1] < score) first_group += half;
  }
  if (groups > 1) {
    // The last group is the fallback. Its maximum may still be changing
    // as new entries arrive or the tail is evicted.
    const unsigned valid = (1u << (groups - 1)) - 1;
    const __m512 keys = _mm512_loadu_ps(group_maxima_.data() + first_group);
    const unsigned lower =
        _mm512_cmp_ps_mask(keys, _mm512_set1_ps(score), _CMP_LT_OQ) & valid;
    first_group += ailego_ctz32(~lower);
  }
  const unsigned first = first_group * kWidth;
  const __m512 maxima = _mm512_loadu_ps(maxima_.data() + first);
  const unsigned lower =
      _mm512_cmp_ps_mask(maxima, _mm512_set1_ps(score), _CMP_LT_OQ);
  const unsigned slot = ailego_ctz32(~lower);
  return std::min(first + slot, count_ - 1);
}

void BlockBeam::split(unsigned block) {
  constexpr unsigned half = kWidth / 2;
  Block &left = *order_[block];
  Block *right = order_[count_];
  std::copy_n(left.scores + half, half, right->scores);
  std::copy_n(left.ids + half, half, right->ids);
  std::fill_n(left.scores + half, half, std::numeric_limits<float>::infinity());
  std::fill_n(right->scores + half, half,
              std::numeric_limits<float>::infinity());
  left.size = right->size = half;
  right->pending = left.pending >> half;
  left.pending &= (1u << half) - 1;

  const unsigned after = count_ - block - 1;
  std::memmove(order_.data() + block + 2, order_.data() + block + 1,
               after * sizeof(Block *));
  std::memmove(maxima_.data() + block + 2, maxima_.data() + block + 1,
               after * sizeof(float));
  order_[block + 1] = right;
  maxima_[block + 1] = maxima_[block];
  maxima_[block] = left.scores[half - 1];
  ++count_;
  if (capacity_ >= kGroupedLookupMinCapacity) {
    // Only a split can change which interior block ends a group.
    for (unsigned g = block / kWidth; g < count_ / kWidth; ++g) {
      group_maxima_[g] = maxima_[(g + 1) * kWidth - 1];
    }
  }
  // Pending records from the cursor block may all have moved right.
  if (cursor_ > block || (cursor_ == block && !left.pending)) ++cursor_;
}

ZVEC_GRAPH_BEAM_TARGET void BlockBeam::insert_qualified(uint32_t id,
                                                        float score) {
  if (size_ == capacity_)
    remove_worst();
  else
    ++size_;

  unsigned index = find_block(score);
  if (order_[index]->size == kWidth) {
    split(index);
    if (maxima_[index] < score) ++index;
  }
  Block &b = *order_[index];
  const unsigned hole = insert_lanes(b.scores, b.ids, score, id);
  const unsigned before = b.pending & (hole - 1);
  b.pending = before | hole | ((b.pending ^ before) << 1);
  // Equal scores are inserted before the old ones, so the previous
  // maximum also preserves the last record's sign bit on a zero tie.
  if (!b.size || maxima_[index] < score) maxima_[index] = score;
  ++b.size;
  cursor_ = std::min(cursor_, index);
}

template <typename Derived>
ZVEC_GRAPH_BEAM_TARGET void GraphBeamOperations<Derived>::push_filtered_block(
    const float *scores, const uint32_t *ids, int32_t count) {
  Derived &pool = static_cast<Derived &>(*this);
  if (pool.capacity() == 0 || count <= 0) return;
  int32_t i = 0;
  for (; i <= count - 16; i += 16) {
    const __m512 distances = _mm512_loadu_ps(scores + i);
    const __m512 bound = _mm512_set1_ps(pool.top_dist());
    unsigned mask = _mm512_cmp_ps_mask(distances, bound, _CMP_LE_OQ);
    while (mask) {
      const int32_t j = i + ailego_ctz32(mask);
      mask &= mask - 1;
      if (scores[j] <= pool.top_dist())
        pool.insert_qualified(ids[j], scores[j]);
    }
  }
  for (; i < count; ++i) {
    if (scores[i] <= pool.top_dist()) pool.insert_qualified(ids[i], scores[i]);
  }
}

template void GraphBeamOperations<FlatBeam>::push_filtered_block(
    const float *, const uint32_t *, int32_t);
template void GraphBeamOperations<BlockBeam>::push_filtered_block(
    const float *, const uint32_t *, int32_t);
#endif  // ZVEC_GRAPH_BEAM_AVX512

}  // namespace zvec::core
