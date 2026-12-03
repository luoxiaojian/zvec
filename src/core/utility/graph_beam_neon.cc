// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "graph_beam_neon.h"

#if defined(ZVEC_GRAPH_BEAM_NEON)
#include <arm_neon.h>

namespace zvec::core {
namespace {
constexpr unsigned kLanes = 4;

unsigned lane_mask(uint32x4_t matches) {
  const uint32x4_t bits = {1, 2, 4, 8};
  return vaddvq_u32(vandq_u32(matches, bits));
}

unsigned qualifying_lanes(const float *scores, unsigned count, float cutoff) {
  if (count == kLanes)
    return lane_mask(vcleq_f32(vld1q_f32(scores), vdupq_n_f32(cutoff)));
  unsigned mask = 0;
  for (unsigned i = 0; i < count; ++i)
    mask |= static_cast<unsigned>(scores[i] <= cutoff) << i;
  return mask;
}

// Each row holds four sorted pairs, padded with +infinity. Locate the first
// equal or greater lane. Move the following rows back to front, then open a
// slot in the insertion row with a lane shift and a pair of selects.
unsigned insert_sorted(float *scores, uint32_t *ids, unsigned rows, float score,
                       uint32_t id) {
  unsigned row = 0;
  while (row < rows && scores[kLanes * row + kLanes - 1] < score) ++row;
  if (row == rows) return rows * kLanes;
  for (unsigned r = rows - 1; r > row; --r) {
    const unsigned offset = kLanes * r;
    vst1q_f32(scores + offset, vld1q_f32(scores + offset - 1));
    vst1q_u32(ids + offset, vld1q_u32(ids + offset - 1));
  }
  const unsigned offset = kLanes * row;
  const float32x4_t old = vld1q_f32(scores + offset);
  const uint32x4_t keys = vld1q_u32(ids + offset);
  const float32x4_t value = vdupq_n_f32(score);
  const uint32x4_t before = vcltq_f32(old, value);
  // Inclusive prefix up to the insertion position.
  const uint32x4_t through = vextq_u32(vdupq_n_u32(UINT32_MAX), before, 3);
  vst1q_f32(scores + offset, vbslq_f32(through, vbslq_f32(before, old, value),
                                       vextq_f32(old, old, 3)));
  vst1q_u32(ids + offset,
            vbslq_u32(through, vbslq_u32(before, keys, vdupq_n_u32(id)),
                      vextq_u32(keys, keys, 3)));
  return offset + vaddvq_u32(vshrq_n_u32(before, 31));
}

}  // namespace

void FlatBeamNeon::insert_qualified(uint32_t id, float score) {
  const unsigned rows = std::min(state_.blocks, state_.size / kLanes + 1);
  auto &storage = *state_.storage;
  const unsigned pos =
      insert_sorted(storage.scores, storage.ids, rows, score, id);
  state_.size += state_.size < state_.capacity;
  state_.cursor = std::min(state_.cursor, pos);
}

void FlatBeamNeon::push_filtered_block(const float *scores, const uint32_t *ids,
                                       int32_t count) {
  if (!capacity()) return;
  while (count > 0) {
    const unsigned n = std::min<unsigned>(count, kLanes);
    unsigned mask = qualifying_lanes(scores, n, top_dist());
    while (mask) {
      const unsigned lane = ailego_ctz32(mask);
      mask &= mask - 1;
      insert_qualified(ids[lane], scores[lane]);
    }
    scores += n;
    ids += n;
    count -= n;
  }
}

unsigned BlockBeamNeon::find_block(float score) const {
  unsigned first = 0;
  unsigned groups = (count_ + kLanes - 1) / kLanes;
  const unsigned limit = capacity_ >= kGroupedLookupMinCapacity ? kLanes : 1;
  while (groups > limit) {
    const unsigned half = groups / 2;
    groups -= half;
    if (maxima_[(first + half) * kLanes - 1] < score) first += half;
  }
  const float32x4_t value = vdupq_n_f32(score);
  if (groups > 1) {
    const auto maxima = vld1q_f32(group_maxima_.data() + first);
    const unsigned before = lane_mask(vcltq_f32(maxima, value));
    first += std::min<unsigned>(ailego_ctz32(~before), groups - 1);
  }
  first *= kLanes;
  const auto maxima = vld1q_f32(maxima_.data() + first);
  const unsigned before = lane_mask(vcltq_f32(maxima, value));
  return std::min<unsigned>(first + ailego_ctz32(~before), count_ - 1);
}

void BlockBeamNeon::insert_in_leaf(uint32_t id, float score) {
  unsigned index = find_block(score);
  if (order_[index]->size == kWidth) {
    split(index);
    if (maxima_[index] < score) ++index;
  }
  Block &block = *order_[index];
  const unsigned pos = insert_sorted(block.scores, block.ids,
                                     block.size / kLanes + 1, score, id);
  record_insert(block, index, 1u << pos, score);
}

void BlockBeamNeon::insert_qualified(uint32_t id, float score) {
  if (size_ == capacity_)
    remove_worst();
  else
    ++size_;
  insert_in_leaf(id, score);
}

void BlockBeamNeon::push_filtered_block(const float *scores,
                                        const uint32_t *ids, int32_t count) {
  if (!capacity()) return;
  while (count > 0) {
    const unsigned n = std::min<unsigned>(count, kLanes);
    unsigned mask = qualifying_lanes(scores, n, top_dist());
    size_ += ailego_popcount32(mask);
    while (mask) {
      const unsigned lane = ailego_ctz32(mask);
      mask &= mask - 1;
      insert_in_leaf(ids[lane], scores[lane]);
    }
    if (size_ > capacity_) trim_tail();
    scores += n;
    ids += n;
    count -= n;
  }
}

}  // namespace zvec::core
#endif  // ZVEC_GRAPH_BEAM_NEON
