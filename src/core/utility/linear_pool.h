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
//
// ===========================================================================
// Acknowledgement
// ---------------
// The LinearPool implementation in this file (and the accompanying Neighbor
// helper) is adapted from the pyglass project, with modifications
// (e.g. a BlockHeap-compatible reset()/push_block() interface):
//
//     pyglass — Graph Library for Approximate Similarity Search
//     https://github.com/zilliztech/pyglass
//
// pyglass is distributed under the MIT License. The original copyright notice
// and permission notice are reproduced below as required by that license:
//
//     MIT License
//
//     Copyright (c) 2023 zh Wang
//
//     Permission is hereby granted, free of charge, to any person obtaining a
//     copy of this software and associated documentation files (the
//     "Software"), to deal in the Software without restriction, including
//     without limitation the rights to use, copy, modify, merge, publish,
//     distribute, sublicense, and/or sell copies of the Software, and to
//     permit persons to whom the Software is furnished to do so, subject to
//     the following conditions:
//
//     The above copyright notice and this permission notice shall be included
//     in all copies or substantial portions of the Software.
//
//     THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
//     OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//     MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//     IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//     CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//     TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
//     SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
// ===========================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <zvec/ailego/internal/platform.h>

namespace zvec {
namespace core {

namespace linear_pool_impl {

template <typename dist_t = float>
struct Neighbor {
  uint32_t id;
  dist_t distance;
  bool expanded{false};

  Neighbor() = default;
  Neighbor(uint32_t id, dist_t distance) : id(id), distance(distance) {}

  inline friend bool operator<(const Neighbor &lhs, const Neighbor &rhs) {
    return lhs.distance < rhs.distance ||
           (lhs.distance == rhs.distance && lhs.id < rhs.id);
  }

  inline friend bool operator>(const Neighbor &lhs, const Neighbor &rhs) {
    return !(lhs < rhs);
  }
};

}  // namespace linear_pool_impl

template <typename dist_t>
struct LinearPool {
  using dist_type = dist_t;

  LinearPool() = default;

  LinearPool(size_t ef, size_t capacity) : ef_(ef), capacity_(capacity) {}

  friend void swap(LinearPool &lhs, LinearPool &rhs) {
    using std::swap;
    swap(lhs.cur_, rhs.cur_);
    swap(lhs.ef_, rhs.ef_);
    swap(lhs.capacity_, rhs.capacity_);
    swap(lhs.data_, rhs.data_);
  }

  LinearPool(const LinearPool &) = delete;

  LinearPool(LinearPool &&rhs) {
    swap(*this, rhs);
  }

  LinearPool &operator=(const LinearPool &) = delete;

  LinearPool &operator=(LinearPool &&rhs) {
    swap(*this, rhs);
    return *this;
  }

  // Reset the pool state for a new search round.  `capacity` is the retained
  // top-k size, `block_size` is ignored (kept for API parity with BlockHeap).
  // Visited-node tracking is no longer owned by the pool — the caller passes
  // a VisitFilter reference to the search loop instead.
  void reset(size_t capacity, int32_t /*block_size_ignored*/) {
    cur_ = 0;
    ef_ = capacity;
    capacity_ = capacity;
    // A large query window can exceed the number of reachable nodes.
    data_.clear();
  }

  // Keep candidates ordered as each graph neighbor batch arrives.
  void push_block(const float *distances, const uint32_t *nodes,
                  int32_t block_size) {
    for (int32_t i = 0; i < block_size; ++i) {
      insert(nodes[i], static_cast<dist_t>(distances[i]));
    }
  }

  ailego_force_inline bool insert(uint32_t id, dist_t dist) {
    if (capacity_ == 0 || std::isnan(dist)) {
      return false;
    }
    if (data_.size() == capacity_) {
      if (dist >= data_.back().distance) return false;
      data_.pop_back();
    }
    auto pos = std::upper_bound(
        data_.begin(), data_.end(), dist,
        [](dist_t score, const auto &entry) { return score < entry.distance; });
    const size_t index = pos - data_.begin();
    data_.emplace(pos, id, dist);
    cur_ = std::min(cur_, index);
    return true;
  }

  // Insert one candidate and report whether it moves the expansion cursor
  // backwards, allowing graph-search callers to prefetch the newly exposed
  // graph row without changing the existing insert() interface.
  ailego_force_inline bool insert_with_rewind(uint32_t id, dist_t dist,
                                              bool *rewound) {
    const size_t old_cur = cur_;
    const bool inserted = insert(id, dist);
    if (rewound != nullptr) {
      *rewound = inserted && cur_ < old_cur;
    }
    return inserted;
  }

  uint32_t pop() {
    return pop_with_next(nullptr);
  }

  // Pop one candidate and expose the next unexpanded id for caller-managed
  // prefetch. `next_id` is UINT32_MAX when no candidate remains.
  uint32_t pop_with_next(uint32_t *next_id) {
    const uint32_t id = data_[cur_].id;
    data_[cur_].expanded = true;
    do {
      ++cur_;
    } while (cur_ < data_.size() && data_[cur_].expanded);
    if (next_id != nullptr) {
      *next_id = has_next() ? data_[cur_].id : UINT32_MAX;
    }
    return id;
  }

  bool has_next() const {
    return cur_ < data_.size() && cur_ < ef_;
  }
  uint32_t id(size_t i) const {
    return data_[i].id;
  }
  dist_type dist(size_t i) const {
    return data_[i].distance;
  }
  size_t size() const {
    return data_.size();
  }
  size_t capacity() const {
    return capacity_;
  }

  void to_sorted(int32_t *ids, float *scores, int32_t length) const {
    for (int32_t i = 0; i < length; ++i) {
      ids[i] = id(i);
      if (scores) {
        scores[i] = dist(i);
      }
    }
  }

  size_t cur_ = 0, ef_ = 0, capacity_ = 0;
  std::vector<linear_pool_impl::Neighbor<dist_t>> data_;
};

// Copy a single-heap pool's (LinearPool/BlockHeap) distance-sorted retained
// results into a topk heap. Both the pool and the topk heap are template
// parameters so this helper is independent of any per-algorithm TopkHeap alias
// and can be shared by Vamana and HNSW greedy search.
template <typename PoolType, typename TopkType>
void copy_pool_to_topk(const PoolType &pool, TopkType &topk) {
  const size_t n = pool.size();
  for (size_t i = 0; i < n; ++i) {
    topk.emplace(pool.id(i), pool.dist(i));
  }
}

}  // namespace core
}  // namespace zvec
