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

namespace {
ZVEC_GRAPH_BEAM_TARGET inline unsigned qualifying_lanes(const float *scores,
                                                        unsigned count,
                                                        __m512 bound) {
  const unsigned valid = (1u << count) - 1;
  return _mm512_mask_cmp_ps_mask(valid, _mm512_maskz_loadu_ps(valid, scores),
                                 bound, _CMP_LE_OQ);
}

// The group index stays constant at each expansion so the compiler can keep
// both arrays in vector registers. A full mask advances to the next group.
template <unsigned Index, unsigned Groups>
ZVEC_GRAPH_BEAM_TARGET __attribute__((always_inline)) inline unsigned
insert_group(__m512 (&values)[Groups], __m512i (&keys)[Groups], __m512 v,
             __m512i id) {
  const unsigned lower = _mm512_cmp_ps_mask(values[Index], v, _CMP_LT_OQ);
  if (lower == 0xffff) {
    if constexpr (Index + 1 < Groups)
      return insert_group<Index + 1, Groups>(values, keys, v, id);
    return Groups * 16;
  }
#pragma GCC unroll 8
  for (unsigned k = Groups - 1; k > Index; --k) {
    values[k] = _mm512_castsi512_ps(
        _mm512_alignr_epi32(_mm512_castps_si512(values[k]),
                            _mm512_castps_si512(values[k - 1]), 15));
    keys[k] = _mm512_alignr_epi32(keys[k], keys[k - 1], 15);
  }
  const unsigned hole = lower + 1;
  values[Index] = _mm512_mask_expand_ps(v, ~hole, values[Index]);
  keys[Index] = _mm512_mask_expand_epi32(id, ~hole, keys[Index]);
  return Index * 16 + static_cast<unsigned>(ailego_ctz32(hole));
}
}  // namespace

// For small windows the entire sorted pool fits in a few register pairs.
template <unsigned Groups>
ZVEC_GRAPH_BEAM_TARGET void FlatBeam::push_registers(const float *scores,
                                                     const uint32_t *ids,
                                                     int32_t count) {
  auto &base = *state_.storage;
  const __m512 bound = _mm512_set1_ps(top_dist());

  // Empty packets are common. Load the pool only after the first survivor.
  unsigned n = 0, mask = 0;
  while (count > 0) {
    n = std::min(16, count);
    mask = qualifying_lanes(scores, n, bound);
    if (mask) break;
    scores += n;
    ids += n;
    count -= n;
  }
  if (!mask) return;
  unsigned size = state_.size, cursor = state_.cursor;
  __m512 values[Groups];
  __m512i keys[Groups];
#pragma GCC unroll 8
  for (unsigned g = 0; g < Groups; ++g) {
    values[g] = _mm512_load_ps(base.scores + g * 16);
    keys[g] = _mm512_load_si512(base.ids + g * 16);
  }
  // Each inserted item still displaces the suffix, entirely within registers.
  // A now-worse candidate can only alter padding outside the logical capacity.
  while (true) {
    size = std::min(state_.capacity,
                    size + static_cast<unsigned>(ailego_popcount32(mask)));
    while (mask) {
      const unsigned lane = ailego_ctz32(mask);
      mask &= mask - 1;
      cursor = std::min(cursor, insert_group<0, Groups>(
                                    values, keys, _mm512_set1_ps(scores[lane]),
                                    _mm512_set1_epi32(ids[lane])));
    }
    scores += n;
    ids += n;
    count -= n;
    if (!count) break;
    n = std::min(16, count);
    mask = qualifying_lanes(scores, n, bound);
  }
#pragma GCC unroll 8
  for (unsigned g = 0; g < Groups; ++g) {
    _mm512_store_ps(base.scores + g * 16, values[g]);
    _mm512_store_si512(base.ids + g * 16, keys[g]);
  }
  state_.cursor = cursor;
  state_.size = size;
}

ZVEC_GRAPH_BEAM_TARGET void FlatBeam::push_filtered_block(const float *scores,
                                                          const uint32_t *ids,
                                                          int32_t count) {
  if (!state_.capacity || count <= 0) return;
  // Bound the amount of work admitted by a stale cutoff on large input arrays.
  // Ordinary graph batches need one load and one write of the retained rows.
  constexpr int32_t kBatchSize = 128;
  while (count > kBatchSize) {
    push_window(scores, ids, kBatchSize);
    scores += kBatchSize;
    ids += kBatchSize;
    count -= kBatchSize;
  }
  push_window(scores, ids, count);
}

ZVEC_GRAPH_BEAM_TARGET void FlatBeam::push_window(const float *scores,
                                                  const uint32_t *ids,
                                                  int32_t count) {
  if (state_.blocks == 1) return push_registers<1>(scores, ids, count);
  if (state_.blocks == 2) return push_registers<2>(scores, ids, count);
  if (state_.blocks == 3) return push_registers<3>(scores, ids, count);
  if (state_.blocks == 4) return push_registers<4>(scores, ids, count);
  if (state_.blocks == 5) return push_registers<5>(scores, ids, count);
  if (state_.blocks == 6) return push_registers<6>(scores, ids, count);
  if (state_.blocks == 7) return push_registers<7>(scores, ids, count);
  return push_registers<8>(scores, ids, count);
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
  // One packet may temporarily add kWidth entries before the tail is trimmed.
  const size_t needed = (capacity + kWidth) / (kWidth / 2) + 2;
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

  insert_at(insert_slot(score), id, score);
}

ZVEC_GRAPH_BEAM_TARGET unsigned BlockBeam::insert_slot(float score) {
  unsigned index = find_block(score);
  if (order_[index]->size == kWidth) {
    split(index);
    if (maxima_[index] < score) ++index;
  }
  return index;
}

ZVEC_GRAPH_BEAM_TARGET void BlockBeam::insert_at(unsigned index, uint32_t id,
                                                 float score) {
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

void BlockBeam::trim_tail() {
  unsigned remaining = size_ - capacity_;
  size_ = capacity_;
  while (remaining) {
    Block &tail = *order_[count_ - 1];
    const unsigned drop = std::min(remaining, tail.size);
    tail.size -= drop;
    remaining -= drop;
    if (tail.size == 0) {
      // trim_tail is called only with a positive capacity. At least one
      // leaf containing retained records survives.
      --count_;
      continue;
    }
    std::fill_n(tail.scores + tail.size, drop,
                std::numeric_limits<float>::infinity());
    tail.pending &= (1u << tail.size) - 1;
    maxima_[count_ - 1] = tail.scores[tail.size - 1];
  }
  cursor_ = std::min(cursor_, count_);
  while (cursor_ < count_ && !order_[cursor_]->pending) ++cursor_;
}

ZVEC_GRAPH_BEAM_TARGET void BlockBeam::push_filtered_block(const float *scores,
                                                           const uint32_t *ids,
                                                           int32_t count) {
  if (!capacity_ || count <= 0) return;
  for (int32_t first = 0; first < count;) {
    const unsigned width = std::min<int32_t>(kWidth, count - first);
    const __mmask16 live = (1u << width) - 1;
    const __m512 distances = _mm512_maskz_loadu_ps(live, scores + first);
    unsigned mask = _mm512_mask_cmp_ps_mask(
        live, distances, _mm512_set1_ps(top_dist()), _CMP_LE_OQ);
    if (mask) {
      // No pop or export observes this packet before the cutoff is restored.
      // The best capacity_ of (old + all admitted lanes) are exactly the
      // sequential result, including the input order of equal distances.
      const unsigned admitted = static_cast<unsigned>(__builtin_popcount(mask));
      if (admitted < 3) {
        do {
          const unsigned lane = ailego_ctz32(mask);
          const float score = scores[first + lane];
          insert_at(insert_slot(score), ids[first + lane], score);
          mask &= mask - 1;
        } while (mask);
      } else {
        alignas(64) float keys[kWidth];
        alignas(64) uint32_t nodes[kWidth];
        alignas(64) unsigned slots[kWidth];
        const __mmask16 valid = (1u << admitted) - 1;
        _mm512_mask_compressstoreu_ps(keys, mask, distances);
        _mm512_mask_compressstoreu_epi32(
            nodes, mask, _mm512_maskz_loadu_epi32(live, ids + first));
        const __m512 packet_keys = _mm512_maskz_load_ps(valid, keys);
        // Independent directory lookups can overlap. Insertion leaves the
        // interior separators intact until a leaf splits.
        for (unsigned j = 0; j < admitted; ++j) slots[j] = find_block(keys[j]);
        for (unsigned j = 0; j < admitted; ++j) {
          unsigned index = slots[j];
          if (order_[index]->size == kWidth) {
            split(index);
            const float pivot = maxima_[index];
            const __m512i where = _mm512_maskz_load_epi32(valid, slots);
            const __m512i split_index = _mm512_set1_epi32(index);
            const __mmask16 after = _mm512_cmpgt_epi32_mask(where, split_index);
            const __mmask16 same = _mm512_cmpeq_epi32_mask(where, split_index);
            const __mmask16 right = _mm512_cmp_ps_mask(
                packet_keys, _mm512_set1_ps(pivot), _CMP_GT_OQ);
            // Existing slots after the split shift by one. Requests for the
            // split leaf move right only on a strictly greater key.
            const __m512i updated = _mm512_mask_add_epi32(
                where, after | (same & right), where, _mm512_set1_epi32(1));
            _mm512_mask_store_epi32(slots, valid, updated);
            if (pivot < keys[j]) ++index;
          }
          insert_at(index, nodes[j], keys[j]);
        }
      }
      size_ += admitted;
      if (size_ > capacity_) trim_tail();
    }
    first += width;
  }
}

#endif  // ZVEC_GRAPH_BEAM_AVX512

}  // namespace zvec::core
