// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "portable_beam.h"
#include <array>
#include <limits>

namespace zvec::core {
namespace {
constexpr size_t kPacketSize = 32;
}  // namespace

void PortableBeam::push_block(const float *scores, const uint32_t *ids,
                              int32_t count) {
  if (capacity_ == 0) return;
  while (count > 0) {
    const int32_t n = std::min(count, static_cast<int32_t>(kPacketSize));
    const float cutoff = size_ < capacity_
                             ? std::numeric_limits<float>::infinity()
                             : data_[size_ - 1].distance;
    std::array<Candidate, kPacketSize> packet;
    size_t used = 0;
    for (int32_t i = 0; i < n; ++i) {
      if (scores[i] <= cutoff)
        packet[used++] = {static_cast<int>(ids[i]), scores[i]};
    }
    merge(packet.data(), used);
    scores += n;
    ids += n;
    count -= n;
  }
}

void PortableBeam::merge(Candidate *packet, size_t count) {
  if (count < 4 || capacity_ < 96 || size_ < 32) {
    for (size_t i = 0; i < count; ++i) {
      if (size_ == capacity_ && packet[i].distance > data_[size_ - 1].distance)
        continue;
      const size_t pos = rank(packet[i].distance);
      std::memmove(&data_[pos + 1], &data_[pos],
                   (size_ - pos) * sizeof(Candidate));
      data_[pos] = packet[i];
      size_ += size_ < capacity_;
      cur_ = std::min(cur_, static_cast<int>(pos));
    }
    return;
  }
  const size_t old_size = static_cast<size_t>(size_);
  // Successive lower_bound insertions place later equal lanes first.
  for (size_t i = 1; i < count; ++i) {
    const Candidate value = packet[i];
    size_t pos = i;
    while (pos && value.distance <= packet[pos - 1].distance) {
      packet[pos] = packet[pos - 1];
      --pos;
    }
    packet[pos] = value;
  }
  // Rank before moving any intervals. Interleave four independent searches
  // to overlap their score loads.
  std::array<size_t, kPacketSize> ranks{};
  size_t lane = 0;
  for (; lane + 4 <= count; lane += 4) {
    size_t length = old_size;
    while (length > 1) {
      const size_t step = length / 2;
      length -= step;
      for (size_t j = lane; j < lane + 4; ++j) {
        if (data_[ranks[j] + step - 1].distance < packet[j].distance) {
          ranks[j] += step;
        }
      }
    }
    for (size_t j = lane; j < lane + 4; ++j) {
      ranks[j] +=
          ranks[j] < old_size && data_[ranks[j]].distance < packet[j].distance;
    }
  }
  for (; lane < count; ++lane) {
    ranks[lane] = rank(packet[lane].distance);
  }

  size_t old = old_size;
  size_t out = old_size + count;
  const size_t kept = std::min(out, static_cast<size_t>(capacity_));
  while (count) {
    --count;
    const size_t pos = ranks[count];
    const size_t begin = out - (old - pos);
    if (begin < kept) {
      std::memmove(&data_[begin], &data_[pos],
                   (std::min(out, kept) - begin) * sizeof(Candidate));
    }
    out = begin - 1;
    if (out < kept) {
      data_[out] = packet[count];
    }
    old = pos;
  }
  size_ = static_cast<int>(kept);
  cur_ = std::min(cur_, static_cast<int>(out));
}

size_t PortableBeam::rank(float score) const {
  size_t lo = 0;
  size_t length = size_;
  while (length > 1) {
    const size_t step = length / 2;
    length -= step;
    if (data_[lo + step - 1].distance < score) {
      lo += step;
    }
  }
  return lo + (lo < static_cast<size_t>(size_) && data_[lo].distance < score);
}


}  // namespace zvec::core
