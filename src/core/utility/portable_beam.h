// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include "linear_pool.h"

namespace zvec::core {

// Same retained array, expansion cursor and checked-ID bit as LinearPool.
// Equal scores insert before older records. An ordered packet can be merged
// with one move per affected interval instead of one move per candidate.
class PortableBeam : private LinearPool<float> {
 public:
  using LinearPool<float>::capacity;
  using LinearPool<float>::has_next;
  using LinearPool<float>::pop;
  using LinearPool<float>::pop_with_next;
  using LinearPool<float>::reset;
  using LinearPool<float>::size;

  void push_block(const float *scores, const uint32_t *ids, int32_t count);

  template <typename Fn>
  void for_each_sorted(size_t count, Fn &&fn) const {
    count = std::min(count, static_cast<size_t>(size()));
    for (size_t i = 0; i < count; ++i) {
      if (!fn(id(i), dist(i))) break;
    }
  }

 private:
  using Candidate = linear_pool_impl::Neighbor<float>;
  size_t rank(float score) const;
  void merge(Candidate *packet, size_t count);
};

}  // namespace zvec::core
