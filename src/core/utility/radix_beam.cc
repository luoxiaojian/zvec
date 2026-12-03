// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "radix_beam.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <zvec/ailego/internal/platform.h>

namespace zvec::core {

static_assert(sizeof(float) == sizeof(uint32_t) &&
              std::numeric_limits<float>::is_iec559);

void RadixBeam::reset(int32_t capacity, int32_t /*block_size*/) {
  capacity_ = capacity;
  for (auto &bucket : retained_) bucket.clear();
  pending_.clear();
  nonempty_ = 0;
  frontier_ = rank(std::numeric_limits<float>::infinity());
  serial_ = oldest_ = size_ = 0;
}

void RadixBeam::push_block(const float *scores, const uint32_t *ids,
                           int32_t count) {
  if (!capacity_) return;
  for (int32_t i = 0; i < count; ++i) {
    const float score = scores[i];
    if (std::isnan(score) || (size_ == capacity_ && score > worst().score))
      continue;
    insert(ids[i], score);
  }
}

uint32_t RadixBeam::rank(float distance) {
  uint32_t raw;
  std::memcpy(&raw, &distance, sizeof(raw));
  // Equality of the two IEEE zeros matters for insertion order.
  if (distance == 0.0F) raw = 0;
  return raw ^ ((raw >> 31) ? UINT32_MAX : uint32_t{1} << 31);
}

void RadixBeam::retain(const Record &record) {
  const uint32_t difference = frontier_ ^ rank(record.score);
  const size_t index = difference ? 32U - ailego_clz32(difference) : 0;
  retained_[index].push_back(record);
  if (index) nonempty_ |= uint32_t{1} << (index - 1);
}

void RadixBeam::remove_worst() {
  auto &ties = retained_[0];
  ++oldest_;
  if (oldest_ == ties.size()) {
    ties.clear();
    oldest_ = 0;
  } else if (oldest_ == capacity_) {
    // A long stream of equal scores must not grow the consumed prefix.
    ties.erase(ties.begin(), ties.begin() + oldest_);
    oldest_ = 0;
  }
}

void RadixBeam::find_worst() {
  if (!retained_[0].empty()) return;
  const unsigned index = ailego_ctz32(nonempty_) + 1;
  auto &bucket = retained_[index];
  nonempty_ &= ~(uint32_t{1} << (index - 1));
  frontier_ = 0;
  for (const auto &record : bucket)
    frontier_ = std::max(frontier_, rank(record.score));
  // With the new common prefix, every item moves to a strictly lower,
  // previously empty bucket. Iteration preserves serial order on ties.
  for (const auto &record : bucket) retain(record);
  bucket.clear();
}

void RadixBeam::sift_down(size_t slot, const Record &record) {
  const size_t count = pending_.size();
  while (slot * kArity + 1 < count) {
    const size_t first = slot * kArity + 1;
    const size_t end = std::min(first + kArity, count);
    size_t best = first;
    for (size_t child = first + 1; child < end; ++child) {
      if (pending_[child].before(pending_[best])) best = child;
    }
    if (!pending_[best].before(record)) break;
    pending_[slot] = pending_[best];
    slot = best;
  }
  pending_[slot] = record;
}

void RadixBeam::compact_pending() {
  const Record limit = worst();
  auto discarded = std::remove_if(
      pending_.begin(), pending_.end(),
      [&limit](const Record &record) { return limit.before(record); });
  pending_.erase(discarded, pending_.end());
  if (pending_.size() < 2) return;
  size_t parents = (pending_.size() - 2) / kArity + 1;
  while (parents) {
    const size_t i = --parents;
    const Record record = pending_[i];
    sift_down(i, record);
  }
}

void RadixBeam::insert(uint32_t id, float dist) {
  const Record record{dist, id, ++serial_};
  if (size_ == capacity_)
    remove_worst();
  else
    ++size_;
  retain(record);
  if (size_ == capacity_) find_worst();

  size_t slot = pending_.size();
  pending_.push_back(record);
  while (slot) {
    const size_t parent = (slot - 1) / kArity;
    if (!record.before(pending_[parent])) break;
    pending_[slot] = pending_[parent];
    slot = parent;
  }
  pending_[slot] = record;
  // At most ef pending records can qualify. Keep O(ef) space even when
  // many unchecked records have been evicted behind the heap minimum.
  if (pending_.size() > capacity_ && pending_.size() - capacity_ >= capacity_) {
    compact_pending();
  }
}

uint32_t RadixBeam::pop() {
  const uint32_t id = pending_.front().id;
  const Record replacement = pending_.back();
  pending_.pop_back();
  if (!pending_.empty()) sift_down(0, replacement);
  return id;
}

std::vector<RadixBeam::Record> RadixBeam::sorted_prefix(size_t count) const {
  std::vector<Record> sorted;
  sorted.reserve(size_);
  for (size_t i = 0; i < retained_.size(); ++i) {
    const auto &bucket = retained_[i];
    sorted.insert(sorted.end(), bucket.begin() + (i == 0 ? oldest_ : 0),
                  bucket.end());
  }
  auto before = [](const Record &a, const Record &b) { return a.before(b); };
  if (count < sorted.size()) {
    std::nth_element(sorted.begin(), sorted.begin() + count, sorted.end(),
                     before);
    sorted.resize(count);
  }
  std::sort(sorted.begin(), sorted.end(), before);
  return sorted;
}

}  // namespace zvec::core
